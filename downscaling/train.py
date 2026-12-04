"""
train.py
========
Build the training dataset and train per-zone LightGBM quantile-regression
models.

MODEL ARCHITECTURE
------------------
Seven climate variables are modelled independently:
  tmean, tmin, tmax  — temperature (°C)
  rh                 — relative humidity (%)
  precip             — precipitation (mm/day)
  wind               — mean wind speed (m/s)
  gust               — maximum wind gust (m/s)

Temperature and RH (ZONE_VARS) get one LightGBM model per zone and quantile
level: p10 (q=0.1), p50 (q=0.5), p90 (q=0.9).  Wind and gust get a single
pooled model per quantile plus a mean-regression model.  Precipitation gets a
single pooled two-part model (below).  Zone splitting was dropped for
precip/wind/gust: on an island this small it only added variance.

ZONE ARCHITECTURE (temperature and RH only)
-------------------------------------------
N_ZONES independent model families are trained.  For zone k, each donor
station's sample weight is:

    weight = zone_station_similarity_k × zone_membership_k[station]

where:
  zone_station_similarity_k  : how climatically / physiographically similar
                                the station is to the zone-k Delos centroid
                                (from similarity.compute_zone_similarity)
  zone_membership_k[station] : how strongly the station itself belongs to
                                micro-climate zone k (from
                                similarity.compute_zone_memberships, using
                                the station's own coast_dist/elevation/northness)

This gives each zone model a smoothly weighted training set that peaks on
donors most representative of that zone, rather than using a hard station subset.

Prediction time: each Delos point gets predictions from all N_ZONES models,
then takes the membership-weighted average (see predict.py).

Model file naming convention:
  <var>_<tag>_zone<k>.txt   temperature/RH, e.g. tmean_p50_zone0.txt
  <var>_<tag>.txt           wind/gust/precip, e.g. wind_p50.txt, wind_mean.txt

Before a variable is trained, every existing <var>_*.txt in model_dir is
removed, so files from an older architecture (e.g. precip_occ_zone*.txt) can
never be picked up by predict.py alongside the new ones.

PRECIPITATION MODEL
-------------------
One pooled model set:
  1. Occurrence classifier: P(daily precip > PRECIP_OCCURRENCE_MM, 0.1 mm)
  2. Conditional quantile regressors: p10, p50, p90, p95, p99 on wet days
  3. Conditional mean (Gamma objective) on wet days

FEATURE MATRIX
--------------
Each row represents one station × one day.
Features = CERRA predictors + geographic features (from config).

Derived features (add_derived_features, shared with prediction and validation):
  month_sin/cos     : harmonic month encoding
  delta_elev_m      : elevation_m − cerra_elev_m  (sub-grid elevation residual)
  lapse_correction_c: delta_elev_m × MONTHLY_LAPSE_RATES[month] / 1000
                      (expected temperature offset in °C from terrain mismatch)
  gust_factor_cerra : cerra_gust / cerra_wind, clipped to [1, 10]
  wind_terrain_align: cerra_u10·dem_eastness + cerra_v10·dem_northness
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from downscaling.config import (
    EARLY_STOPPING_PATIENCE,
    EXTRA_QUANTILES,
    EXTREME_SAMPLE_WEIGHT,
    GEO_FEATURES,
    INNER_VALIDATION_FRACTION,
    INNER_VALIDATION_SPLITS,
    MONTHLY_LAPSE_RATES,
    PRECIP_OCCURRENCE_MM,
    QUANTILES,
    RESIDUAL_BASELINE,
    RH_FROM_DEWPOINT,
    VARIABLE_CERRA_FEATURES,
    VARIABLE_GEO_FEATURES,
)
from downscaling.similarity import N_ZONES

# ---------------------------------------------------------------------------
# LightGBM hyperparameters
# ---------------------------------------------------------------------------
# Reproducible training: multithreaded histogram sums otherwise differ in the
# last bits from run to run and can flip a split, so a rerun (a resumed fold,
# a regenerated reference) would not reproduce its predictions. LightGBM asks
# for a forced row- or column-wise layout with deterministic=True; row-wise
# measured as fast as the automatic choice on 2M rows.
_REPRODUCIBLE = dict(deterministic=True, force_row_wise=True, seed=0)

# No row subsampling: bagging only runs with bagging_freq > 0, so the former
# subsample=0.8 never took effect, and enabling it would change the models.

_LGB_BASE = dict(
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=50,
    n_estimators=500,
    colsample_bytree=0.8,
    verbosity=-1,
    num_threads=-1,
    **_REPRODUCIBLE,
)

# Wind/gust mean model: more leaves and more estimators to resolve fine-scale
# spatial structure (coast_dist_km, directional fetch, cerra_u10/v10).
_LGB_MEAN = dict(
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=20,
    n_estimators=800,
    colsample_bytree=0.8,
    verbosity=-1,
    num_threads=-1,
    **_REPRODUCIBLE,
)

_MIN_ROWS = 1000   # minimum training rows to fit a model (per zone)
# A tmean within 0.05 °C of the tmin/tmax midpoint (the archive's 0.1 °C
# precision) on more than 90 % of a station's days: the station reports the
# midpoint. 82 of 709 stations with all three values did in the 18 Oct archive.
_MIDPOINT_TOL_C = 0.051
_MIDPOINT_SHARE = 0.9

# The variable sets every model consumer (predict, oof, LOOCV) reads from here.
# Wind and gust also get an L2 mean model.
MEAN_VARS = {"wind", "gust"}

# Variables trained with the zone ensemble (N_ZONES independent models).
# precip / wind / gust use a single model trained on all stations uniformly —
# the spatial signal on a small island is too weak and noisy to benefit from
# zone splitting, which only reduces effective sample size and adds variance.
ZONE_VARS = {"tmean", "tmin", "tmax", "rh", "dtr", "skew"}
# Trained at the median only: they define the tmin / tmax point estimate
# (predict.reconstruct_extremes); the p10 / p90 spread stays with tmin / tmax.
POINT_ONLY_VARS = {"dtr", "skew"}


def quantile_tag(q: float) -> str:
    """Model-name tag of quantile level q, e.g. 0.9 -> "p90"."""
    return f"p{int(q * 100):02d}"


QUANTILE_TAGS = [quantile_tag(q) for q in QUANTILES]
# Upper-tail quantiles trained for precipitation only.
PRECIP_EXTRA_TAGS = [quantile_tag(q) for q in EXTRA_QUANTILES]

_TARGET_COL = {
    "tmean":  "tmean_c",
    "tmin":   "tmin_c",
    "tmax":   "tmax_c",
    "rh":     "rh_pct",
    "precip": "prcp_mm",
    "wind":   "wdsp_ms",
    "gust":   "gust_ms",
    "dtr":    "dtr_c",
    "skew":   "skew_frac",
}
ALL_VARS = list(_TARGET_COL)

# The narrowest diurnal range taken at face value (°C); below it the log ratio
# and the skew are dominated by rounding.
MIN_DTR_C = 0.5
_SKEW_CLIP = (0.02, 0.98)


def _logit(x):
    x = np.clip(x, *_SKEW_CLIP)
    return np.log(x / (1.0 - x))


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def _log_dtr(x):
    return np.log(np.maximum(x, MIN_DTR_C))


# Residual variables whose correction is learnt in a transformed space:
# var -> (forward, inverse). The model learns forward(obs) − forward(baseline)
# and the prediction is inverse(output + forward(baseline)); identity otherwise.
TARGET_TRANSFORM = {
    "dtr":  (_log_dtr, np.exp),
    "skew": (_logit, _expit),
}

# ---------------------------------------------------------------------------
# Feature stamp: which feature definition a model directory's boosters use
# ---------------------------------------------------------------------------
# A booster only means something on the features it was trained on. A changed
# geo/CERRA-static derivation (GEO_CACHE_VERSION), feature list or derived-
# feature formula silently changes those features, so every model directory
# (production, and each CV fold) records the definition it was built with,
# and nothing loads or extends a directory built with another one.
FEATURE_STAMP_FILE = "FEATURE_STAMP"
# Bump when add_derived_features changes a formula.
_DERIVED_FEATURES_VERSION = 1


def feature_stamp() -> str:
    """Short identifier of the current feature definition."""
    from downscaling.cache import GEO_CACHE_VERSION
    features = {var: VARIABLE_CERRA_FEATURES[var] + VARIABLE_GEO_FEATURES.get(var, GEO_FEATURES)
                for var in ALL_VARS}
    # A residual booster predicts obs − baseline, so the baselines are part of
    # what its output means.
    definition = {"features": features, "residual_baseline": RESIDUAL_BASELINE,
                  "rh_from_dewpoint": RH_FROM_DEWPOINT}
    digest = hashlib.sha1(json.dumps(definition, sort_keys=True).encode()).hexdigest()[:8]
    return f"geo-v{GEO_CACHE_VERSION} derived-v{_DERIVED_FEATURES_VERSION} features-{digest}"


def read_feature_stamp(model_dir: Path) -> str | None:
    path = Path(model_dir) / FEATURE_STAMP_FILE
    return path.read_text().strip() if path.exists() else None


def check_feature_stamp(model_dir: Path, remedy: str) -> None:
    """Raise unless model_dir's boosters were built on the current features."""
    found, current = read_feature_stamp(model_dir), feature_stamp()
    if found != current:
        raise RuntimeError(
            f"{model_dir}: its boosters were built on features "
            f"'{found or 'unstamped (older code)'}', this code builds '{current}': {remedy}."
        )


# ---------------------------------------------------------------------------
# Training DataFrame construction
# ---------------------------------------------------------------------------

def build_training_df(
    stations: pd.DataFrame,
    cerra: pd.DataFrame,
    geo: pd.DataFrame,
    zone_weights: dict[int, pd.Series],
    station_memberships: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge station observations, CERRA predictors, geographic features, and
    per-zone similarity weights into one flat training DataFrame.

    Parameters
    ----------
    stations            : station obs from archive_ingest.load_station_observations()
    cerra               : CERRA-at-stations from cerra_extract.extract_all()
    geo                 : geographic features from geo_features.compute_geo_features(),
                          enriched with cerra_elev_m / cerra_northness / cerra_eastness
                          from cerra_extract.extract_cerra_static()
    zone_weights        : dict zone_k → pd.Series(station_id → weight)
                          from similarity.compute_zone_similarity()
    station_memberships : DataFrame (station_id × zone_k columns) from
                          similarity.compute_zone_memberships(station_features)

    Returns
    -------
    DataFrame with one row per station × day.  Contains all feature columns,
    target variable columns, and per-zone combined weight columns:
      zone_weight_0, zone_weight_1, …, zone_weight_{N_ZONES-1}
    """
    cerra_renamed = cerra.rename(columns={"id": "station_id"})
    geo_renamed   = geo.rename(  columns={"id": "station_id"})

    # Select all geo columns to carry forward (drop id after rename)
    geo_cols = [c for c in geo_renamed.columns if c != "station_id"] + ["station_id"]

    df = (
        stations
        .merge(cerra_renamed, on=["station_id", "date"], how="inner",
               suffixes=("", "_cerra"))
        .merge(geo_renamed[geo_cols], on="station_id", how="left",
               suffixes=("", "_geo"))
    )

    add_derived_features(df)
    add_target_columns(df)

    # --- Per-zone combined training weights --------------------------------
    # weight_k = zone_station_similarity_k × station_membership_k
    # Station memberships give extra weight to stations whose own physiology
    # resembles zone k (e.g. island coastal stations for the N-Coastal zone).
    station_memberships = station_memberships.reset_index()
    mem_id_col = "station_id" if "station_id" in station_memberships.columns else "id"
    station_memberships = station_memberships.rename(columns={mem_id_col: "station_id"})

    for k in range(N_ZONES):
        sim_k = zone_weights.get(k, pd.Series(dtype=float))
        mem_k = (
            station_memberships.set_index("station_id")[f"zone_{k}"]
            if f"zone_{k}" in station_memberships.columns
            else pd.Series(1.0 / N_ZONES, index=station_memberships["station_id"])
        )
        # Map each row's station_id to its zone-k combined weight
        sim_mapped = df["station_id"].map(sim_k).fillna(1.0)
        mem_mapped = df["station_id"].map(mem_k).fillna(1.0 / N_ZONES)
        raw_weight = sim_mapped * mem_mapped
        # Normalise so the mean equals 1 (preserves LightGBM calibration)
        mean_w = raw_weight.mean()
        df[f"zone_weight_{k}"] = raw_weight / mean_w if mean_w > 0 else 1.0

    return df


def add_derived_features(df: pd.DataFrame) -> None:
    """
    Add the derived predictor columns to ``df`` in place: month_sin/cos,
    delta_elev_m, lapse_correction_c, gust_factor_cerra and wind_terrain_align.

    The one definition for training, prediction and validation (AGENTS.md §5):
    a feature computed differently at stations and on Delos is a silent
    train/predict skew. ``df`` holds CERRA + geo columns and a ``date``.
    """
    month = pd.to_datetime(df["date"]).dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    # How much higher the location sits than the CERRA terrain its predictors
    # come from; positive means it should be cooler than CERRA.
    if "cerra_elev_m" in df.columns:
        df["delta_elev_m"] = df["elevation_m"] - df["cerra_elev_m"]
    else:
        df["delta_elev_m"] = 0.0

    # Expected temperature offset (°C) for that elevation mismatch.
    df["lapse_correction_c"] = df["delta_elev_m"] * month.map(MONTHLY_LAPSE_RATES) / 1000.0

    # Gust factor (INTRIGUE 2023): separates synoptic flow magnitude from
    # boundary-layer amplification for the gust model.
    if "cerra_gust" in df.columns and "cerra_wind" in df.columns:
        df["gust_factor_cerra"] = (
            df["cerra_gust"] / df["cerra_wind"].replace(0.0, np.nan)
        ).clip(1.0, 10.0).fillna(1.0)
    else:
        df["gust_factor_cerra"] = 1.0

    # Wind-terrain alignment (Dujardin 2022): CERRA 10 m wind projected on
    # the direction the DEM slope faces. Negative = wind blowing onto the
    # slope face (windward), positive = blowing down it (leeward). Zero at
    # every station, which lies off the DEM.
    if "cerra_u10" in df.columns and "dem_eastness" in df.columns:
        df["wind_terrain_align"] = (
            df["cerra_u10"] * df["dem_eastness"]
            + df["cerra_v10"] * df["dem_northness"]
        )
    else:
        df["wind_terrain_align"] = 0.0

    # The RH definition a row is predicted in: always the ECA&D daily mean RH
    # (0); only the dew-point training rows carry 1 (_with_dewpoint_rh).
    df["rh_definition"] = 0.0

    # CERRA's own diurnal range and the position of its daily mean in it: the
    # baselines of the dtr and skew models (floored / clipped as the targets are).
    if {"cerra_tmin", "cerra_tmax", "cerra_tmean"} <= set(df.columns):
        df["cerra_dtr"] = np.maximum(df["cerra_tmax"] - df["cerra_tmin"], MIN_DTR_C)
        df["cerra_skew"] = ((df["cerra_tmean"] - df["cerra_tmin"]) / df["cerra_dtr"]).clip(*_SKEW_CLIP)


def _with_dewpoint_rh(training_df: pd.DataFrame, ecad: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    The RH training rows: the ECA&D rows (rh_definition 0) and, with
    RH_FROM_DEWPOINT, the dew-point RH rows as rows of their own
    (rh_definition 1, the value in the target column). A station-day with both
    gives both rows, which is what lets the model learn the definition offset;
    no observation is changed.
    """
    ecad = ecad.assign(rh_definition=0.0)
    if not RH_FROM_DEWPOINT or "rh_dp_pct" not in training_df.columns:
        return ecad
    dewpoint = training_df.dropna(subset=["rh_dp_pct"])
    dewpoint = dewpoint.assign(rh_definition=1.0, **{target_col: dewpoint["rh_dp_pct"]})
    return pd.concat([ecad, dewpoint], ignore_index=True)


def add_target_columns(df: pd.DataFrame) -> None:
    """
    Add the derived observation targets in place: dtr_c = tmax − tmin and
    skew_frac = (tmean − tmin) / dtr_c, from the station's own three values of
    the day (NaN where one is missing or the range is not positive).

    A station that reports tmean as the tmin/tmax midpoint on more than
    _MIDPOINT_SHARE of its days carries no skew information (its skew is 0.5 by
    construction), so its skew_frac is NaN.
    """
    if not {"tmin_c", "tmax_c", "tmean_c"} <= set(df.columns):
        return
    dtr = df["tmax_c"] - df["tmin_c"]
    df["dtr_c"] = dtr.where(dtr > 0)
    skew = (df["tmean_c"] - df["tmin_c"]) / df["dtr_c"]
    midpoint = (df["tmean_c"] - (df["tmin_c"] + df["tmax_c"]) / 2).abs() < _MIDPOINT_TOL_C
    share = midpoint.astype(float).where(skew.notna()).groupby(df["station_id"]).transform("mean")
    df["skew_frac"] = skew.where(share <= _MIDPOINT_SHARE)


# ---------------------------------------------------------------------------
# Per-zone model training
# ---------------------------------------------------------------------------

def train_all(
    training_df: pd.DataFrame,
    model_dir: Path,
    vars: list[str] | None = None,
    fast: bool = False,
    early_stopping: bool = False,
) -> dict[str, lgb.Booster]:
    """
    Train the LightGBM models for all (or a subset of) climate variables.

    Variables in RESIDUAL_BASELINE learn obs − baseline (predict.predict_rows
    adds the baseline back); rows without the baseline are dropped.

    ZONE_VARS get one model per quantile and zone, weighted by that zone's
    zone_weight_k column; precipitation, wind and gust get one pooled,
    unweighted model per quantile. Models are saved as:
      <var>_<tag>_zone<k>.txt     temperature/RH, e.g. tmean_p50_zone0.txt
      <var>_<tag>.txt, <var>_mean.txt
                                  wind/gust, e.g. wind_p50.txt, wind_mean.txt
      precip_occ.txt, precip_<tag>.txt (p10 … p99), precip_mean.txt

    Every <var>_*.txt of a requested variable is deleted first, trained or
    not, so model_dir never mixes runs.

    Parameters
    ----------
    training_df : training DataFrame from build_training_df()
    model_dir   : directory where .txt files are written
    vars        : if not None, only train models for these variable names
    fast        : 20 boosting rounds per model, for tests and development
    early_stopping : for the RESIDUAL_BASELINE variables, choose each booster's
                  number of rounds on whole held-out training folds
                  (inner_validation_splits, per variable; median over the
                  splits), then refit on all rows with it; needs a
                  ``spatial_fold`` column (NaN = a station outside the
                  manifest, always trained on). Other variables keep the
                  fixed number of rounds.

    Returns
    -------
    dict mapping model name → lgb.Booster
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    if vars is not None:
        others = [p.name for p in model_dir.glob("*.txt") if p.stem.split("_")[0] not in vars]
        if others and read_feature_stamp(model_dir) != feature_stamp():
            raise ValueError(
                f"{model_dir} holds boosters of other variables (e.g. {others[0]}) built on "
                f"features '{read_feature_stamp(model_dir) or 'unstamped (older code)'}', not "
                f"'{feature_stamp()}': retrain all variables (no --vars) or use a new model_dir."
            )
    if early_stopping and "spatial_fold" not in training_df.columns:
        raise ValueError("early_stopping needs a spatial_fold column in training_df")
    models: dict[str, lgb.Booster] = {}
    n_boost = 20 if fast else None

    for var, target_col in _TARGET_COL.items():
        if vars is not None and var not in vars:
            continue
        # Before any skip: a variable this run does not train must not keep
        # last run's boosters, which predict_delos would otherwise load.
        _remove_stale_models(model_dir, var)
        if target_col not in training_df.columns:
            warnings.warn(f"{var}: no {target_col} column; no model trained", stacklevel=2)
            continue

        feature_cols = VARIABLE_CERRA_FEATURES[var] + VARIABLE_GEO_FEATURES.get(var, GEO_FEATURES)
        available    = [c for c in feature_cols if c in training_df.columns]
        sub          = training_df.dropna(subset=[target_col])
        if var == "rh":
            sub = _with_dewpoint_rh(training_df, sub, target_col)

        if len(sub) < _MIN_ROWS:
            warnings.warn(f"{var}: {len(sub)} rows with {target_col} (< {_MIN_ROWS}); "
                          "no model trained", stacklevel=2)
            continue

        baseline = RESIDUAL_BASELINE.get(var)
        if baseline is not None:
            if baseline not in sub.columns:
                raise ValueError(f"{var}: residual baseline column {baseline} is missing")
            sub = sub.dropna(subset=[baseline])

        X = sub[available].values
        y = sub[target_col].values
        if baseline is not None:
            forward = TARGET_TRANSFORM.get(var, (lambda v: v, None))[0]
            y = forward(y) - forward(sub[baseline].values)
        # Only residual models are early-stopped: stopping them early leaves
        # CERRA plus an offset, whereas an early-stopped absolute model (e.g.
        # precipitation) loses CERRA's day-to-day signal.
        valid = None
        if early_stopping and baseline is not None:
            valid = [sub["spatial_fold"].isin(held).values
                     for held in inner_validation_splits(sub["spatial_fold"], INNER_VALIDATION_FRACTION)]

        if var in ZONE_VARS:
            levels = [0.5] if var in POINT_ONLY_VARS else QUANTILES
            for k in range(N_ZONES):
                weight_col = f"zone_weight_{k}"
                w = sub[weight_col].values if weight_col in sub.columns else np.ones(len(sub))
                for q in levels:
                    _save(_fit_quantile(X, y, w, q, n_boost, valid), f"{var}_{quantile_tag(q)}_zone{k}",
                          model_dir, models)
        else:
            w = np.ones(len(sub))
            if var == "precip":
                _train_precip(X, y, w, model_dir, models, n_boost=n_boost, valid=valid)
            else:
                for q in QUANTILES:
                    _save(_fit_quantile(X, y, w, q, n_boost, valid), f"{var}_{quantile_tag(q)}",
                          model_dir, models)
                if var in MEAN_VARS:
                    _save(_boost({**_LGB_MEAN, "objective": "regression"}, X, y, w, n_boost, valid),
                          f"{var}_mean", model_dir, models)

    (model_dir / FEATURE_STAMP_FILE).write_text(feature_stamp())
    return models


# ---------------------------------------------------------------------------
# Internal training helpers
# ---------------------------------------------------------------------------

def _remove_stale_models(model_dir: Path, var: str) -> None:
    """Delete every <var>_*.txt so only this run's models exist for var."""
    for old in Path(model_dir).glob(f"{var}_*.txt"):
        old.unlink()


def _save(booster: lgb.Booster, name: str, model_dir: Path, models: dict) -> None:
    booster.save_model(str(Path(model_dir) / f"{name}.txt"))
    models[name] = booster


def inner_validation_splits(folds: pd.Series, fraction: float,
                            n_splits: int = INNER_VALIDATION_SPLITS, seed: int = 0) -> list[set]:
    """
    Up to ``n_splits`` disjoint sets of training folds, each held out once to
    choose the number of boosting rounds. Whole folds are taken in a seeded
    random order until a set holds ``fraction`` of the rows with a fold; a set
    never holds every fold, and a last set short of ``fraction`` is dropped.
    Rows without a fold (stations outside the manifest) are never held out.
    """
    counts = folds.dropna().value_counts().sort_index()
    if len(counts) < 2:
        raise ValueError(f"early stopping needs at least two training folds, found {len(counts)}")
    order = np.random.default_rng(seed).permutation(counts.index.to_numpy())
    splits, chosen, held = [], set(), 0
    for fold in order:
        chosen.add(fold)
        held += counts[fold]
        if held >= fraction * counts.sum() or len(chosen) == len(counts) - 1:
            splits.append(chosen)
            if len(splits) == n_splits:
                break
            chosen, held = set(), 0
    return splits


def _boost(params: dict, X, y, w, n_boost: int | None, valid: list[np.ndarray] | None = None,
           patience: int | None = EARLY_STOPPING_PATIENCE) -> lgb.Booster:
    """
    lgb.train for ``n_boost`` rounds, or the params' n_estimators when None.

    With ``valid`` row masks, each mask's rows are held out in turn and early
    stopping (the objective's own metric) finds the best number of rounds up
    to that cap; the booster is refit on every row with the median of those
    numbers, so one unrepresentative held-out region cannot decide it.
    """
    params = dict(params)
    # n_estimators is a LightGBM alias of num_boost_round that overrides it
    # inside lgb.train, so it must not reach the params.
    n_default = params.pop("n_estimators")
    rounds = n_default if n_boost is None else n_boost
    if valid is not None:
        best = []
        for mask in valid:
            fit = lgb.Dataset(X[~mask], label=y[~mask], weight=w[~mask], free_raw_data=False)
            held = lgb.Dataset(X[mask], label=y[mask], weight=w[mask], reference=fit, free_raw_data=False)
            inner = lgb.train(params, fit, num_boost_round=rounds, valid_sets=[held],
                              callbacks=[lgb.early_stopping(patience, verbose=False)])
            best.append(inner.best_iteration or rounds)
        rounds = int(np.median(best))
    return lgb.train(params, lgb.Dataset(X, label=y, weight=w, free_raw_data=False),
                     num_boost_round=rounds)


def _train_precip(X, y, w, model_dir, models, n_boost: int | None = None,
                  valid: np.ndarray | None = None) -> None:
    """
    Train the precipitation model:
      1. Binary occurrence classifier  — P(prcp > PRECIP_OCCURRENCE_MM), all days
      2. Conditional quantile models   — p10, p50, p90, p95, p99, wet days only
         p90/p95/p99 upweight obs > 95th-pct wet day by EXTREME_SAMPLE_WEIGHT
      3. Conditional mean (Gamma GLM)  — E[prcp | wet], wet days only

    precip_mean × occurrence is the amount source blended with QM(CERRA) to form
    the final precip_best_eqm (see predict.py / bias_correct.blended_precip_eqm).
    """
    # ── 1. Occurrence classifier (wet / dry) ────────────────────────────
    occ_label = (y > PRECIP_OCCURRENCE_MM).astype(float)
    _save(_boost({**_LGB_BASE, "objective": "binary"}, X, occ_label, w, n_boost, valid),
          "precip_occ", model_dir, models)

    wet = y > PRECIP_OCCURRENCE_MM
    if wet.sum() < 50:
        warnings.warn(f"precip: only {int(wet.sum())} wet days (< 50); trained the "
                      "occurrence model only, so precip_best cannot be formed", stacklevel=3)
        return
    X_wet, y_wet, w_wet = X[wet], y[wet], w[wet]
    valid_wet = None if valid is None else valid[wet]

    # ── 2. Conditional quantile models ──────────────────────────────────
    # p90/p95/p99 get extreme-event upweighting (Q-SRDRN, arXiv 2605.12762).
    p95_wet   = np.percentile(y_wet, 95) if len(y_wet) >= 20 else np.inf
    w_extreme = np.where(y_wet > p95_wet, EXTREME_SAMPLE_WEIGHT, 1.0)

    for q in QUANTILES:
        w_q = w_wet * w_extreme if q == 0.9 else w_wet
        _save(_fit_quantile(X_wet, y_wet, w_q, q, n_boost, valid_wet), f"precip_{quantile_tag(q)}",
              model_dir, models)

    for q in EXTRA_QUANTILES:
        _save(_fit_quantile(X_wet, y_wet, w_wet * w_extreme, q, n_boost, valid_wet),
              f"precip_{quantile_tag(q)}", model_dir, models)

    # ── 3. Conditional mean — Gamma GLM ─────────────────────────────────
    _save(_boost({**_LGB_MEAN, "objective": "gamma"}, X_wet, y_wet, w_wet, n_boost, valid_wet),
          "precip_mean", model_dir, models)


def _fit_quantile(X, y, w, q: float, n_boost: int | None = None,
                  valid: np.ndarray | None = None) -> lgb.Booster:
    """Fit one LightGBM quantile-regression model at probability level q."""
    return _boost({**_LGB_BASE, "objective": "quantile", "alpha": q}, X, y, w, n_boost, valid)
