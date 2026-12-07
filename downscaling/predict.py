"""
predict.py
==========
Apply trained per-zone LightGBM models to the Delos target grid and write
the zone-ensemble output as a Zarr store.

ZONE ENSEMBLE PREDICTION
------------------------
For each Delos point p and each climate variable, N_ZONES independent models
are evaluated.  The final prediction is the membership-weighted average:

    prediction[p] = Σ_k (delos_membership_k[p] × zone_k_prediction[p])

where delos_membership_k[p] is the soft zone membership computed in
similarity.compute_zone_memberships().  This avoids hard zone boundaries and
produces spatially smooth output even where zones overlap.

ONE ESTIMATOR FOR PRODUCTION AND VALIDATION
-------------------------------------------
predict_rows is the estimator on any feature rows: the zone ensemble above
for temperature and RH, the pooled models for precipitation, wind and gust,
then apply_constraints (RH in [0, 100], amounts ≥ 0, tmin ≤ tmean ≤ tmax,
p10 ≤ p50 ≤ p90) and the hurdle amount precip_best. predict_delos runs it on
the Delos time × point grid; oof.predict_oof runs it on held-out station
rows, so a cross-validation score describes the field written here. Derived
features come from train.add_derived_features, as at training time.

INPUT
-----
  cerra_delos       : CERRA values at all Delos grid points (from cerra_extract.py)
  delos_geo         : Geographic + CERRA-static features for Delos points
                      (id, lat, lon, elevation_m, …), also the store's coordinates
  delos_memberships : Zone memberships (n_points × n_zones) from similarity.py
  model_dir         : Directory containing <name>.txt LightGBM model files
  output_path       : Zarr store to write

OUTPUT
------
  Zarr store: time (int64 ns), lon, lat, elevation_m, and one (time × point)
  float32 array per predicted quantity, plus precip_best_eqm and, given the
  out-of-fold precipitation calibration, precip_point (AGENTS.md §7).
  Optionally a second store of precipitation realisations (time × point × member).
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import zarr
from numcodecs import Blosc

from downscaling import precip_distribution as pdist
from downscaling.bias_correct import blended_precip_eqm, fit_seasonal_precip_transfers
from downscaling.config import (
    GEO_FEATURES,
    PRECIP_EQM_BLEND,
    PRECIP_EQM_ENABLE,
    PRECIP_EQM_MIN_WET,
    PRECIP_EQM_STEP_DAYS,
    PRECIP_EQM_WINDOW_DAYS,
    PRECIP_OCCURRENCE_MM,
    RESIDUAL_BASELINE,
    VARIABLE_CERRA_FEATURES,
    VARIABLE_GEO_FEATURES,
)
from downscaling.similarity import N_ZONES
from downscaling.train import (
    ALL_VARS,
    MEAN_VARS,
    TARGET_TRANSFORM,
    PRECIP_EXTRA_TAGS,
    QUANTILE_TAGS,
    ZONE_VARS,
    add_derived_features,
    check_feature_stamp,
)

# ---------------------------------------------------------------------------
# Zarr output parameters
# ---------------------------------------------------------------------------
# Zarr layout shared by every store this project writes (time x point chunks).
ZARR_CHUNKS     = (365, 50)
ZARR_COMPRESSOR = Blosc(cname="zstd", clevel=5)
# Fixed, so a production rerun reproduces its realisations.
_REALISATION_SEED = 0


def predict_delos(
    cerra_delos: pd.DataFrame,
    delos_geo: pd.DataFrame,
    model_dir: Path,
    output_path: Path,
    delos_memberships: pd.DataFrame | None = None,
    donor_obs: np.ndarray | None = None,
    donor_cerra: np.ndarray | None = None,
    donor_doy: np.ndarray | None = None,
    precip_calibration: pdist.Calibration | None = None,
    realisations_path: Path | None = None,
    n_realisations: int = 50,
) -> None:
    """
    Run all trained zone models over the Delos feature matrix and write the
    zone-weighted ensemble predictions as a Zarr store.

    Parameters
    ----------
    cerra_delos        : CERRA values at Delos points (id, date, cerra_* columns)
    delos_geo          : Geographic + CERRA-static features (id, lat, lon,
                         elevation_m, …); also the source of the store's
                         lon/lat/elevation_m coordinates
    model_dir          : Directory with .txt LightGBM model files
    output_path        : Path for the output .zarr store
    delos_memberships  : Optional (n_points × n_zones) DataFrame of zone weights;
                         if None, equal weights (1/N_ZONES) are used for all zones.
    donor_obs          : Optional (m,) array of station observed daily precip (mm)
                         used as the donor pool for the precipitation EQM
                         correction (precip_best_eqm).  If None, EQM is skipped.
    donor_cerra        : Optional (m,) CERRA precip paired with donor_obs (same
                         rows) — the QM(CERRA→obs) transfer input, in mm
                         (CERRA tp is kg m⁻², i.e. mm, like the observations).
    donor_doy          : Optional (m,) day-of-year for each donor_obs sample.
    precip_calibration : Optional out-of-fold calibration of the precipitation
                         distribution (oof.fit_precip_calibration). With it the
                         store gains precip_point, the production point
                         precipitation (AGENTS.md §7).
    realisations_path  : With a calibration, also write n_realisations
                         precipitation realisations (time × point × member,
                         float32) to this separate Zarr store. Every point
                         shares each day's random level, so the members keep
                         the island's spatial coherence.
    """
    models = load_models(model_dir)

    # --- Build the full feature matrix ------------------------------------
    # Rows ordered (date, id), so every prediction column reshapes to time x point.
    geo_cols = ["id"] + [c for c in delos_geo.columns if c != "id"]
    feat_df  = (
        cerra_delos
        .drop_duplicates(subset=["date", "id"])
        .sort_values(["date", "id"])
        .reset_index(drop=True)
        .merge(delos_geo[geo_cols].drop_duplicates("id"), on="id", how="left")
    )

    dates     = pd.DatetimeIndex(sorted(feat_df["date"].unique()))
    point_ids = np.sort(feat_df["id"].unique())
    n_times, n_points = len(dates), len(point_ids)
    if len(feat_df) != n_times * n_points:
        raise ValueError(
            f"CERRA at Delos has {len(feat_df)} point-days, not {n_times} days x "
            f"{n_points} points: every point needs every day."
        )

    add_derived_features(feat_df)
    preds = predict_rows(feat_df, delos_memberships, models)
    data_vars = {
        _ZARR_NAMES.get(col, col): preds[col].to_numpy().reshape(n_times, n_points)
        for col in preds.columns
    }

    target_cerra = None
    if "cerra_precip" in feat_df.columns:
        target_cerra = feat_df["cerra_precip"].values.reshape(n_times, n_points)
    _apply_precip_eqm_delos(data_vars, dates, target_cerra,
                            donor_obs, donor_cerra, donor_doy)
    delos_coords = (delos_geo.drop_duplicates("id").set_index("id")
                    .loc[point_ids, ["lon", "lat", "elevation_m"]])

    if precip_calibration is not None:
        p_raw = preds["precip_occ_prob"].to_numpy()
        wet_q = preds[list(pdist.WET_COLUMNS)].to_numpy()
        data_vars["precip_point"] = (pdist.point(precip_calibration, p_raw, wet_q)
                                     .reshape(n_times, n_points).astype(np.float32))
        if realisations_path is not None:
            members = pdist.realisations(
                precip_calibration, p_raw, wet_q, n_realisations,
                day_index=np.repeat(np.arange(n_times), n_points),   # rows are (date, point)
                groups=np.zeros(len(p_raw), dtype=int), seed=_REALISATION_SEED)
            _write_realisations(members.reshape(n_times, n_points, n_realisations),
                                dates, delos_coords, precip_calibration, realisations_path)
    _write_zarr(data_vars, dates, delos_coords, output_path)


# ---------------------------------------------------------------------------
# The estimator: models -> bounded, ordered predictions, row by row
# ---------------------------------------------------------------------------

# Booster name -> prediction column, where the two differ.
_PRED_NAMES = {"precip_occ": "precip_occ_prob"}
# Prediction column -> Zarr variable, where the two differ.
_ZARR_NAMES = {"precip_occ_prob": "precip_occurrence_prob"}


def predict_rows(
    features: pd.DataFrame,
    memberships: pd.DataFrame | None,
    models: dict[str, lgb.Booster],
) -> pd.DataFrame:
    """
    The production estimator on any set of feature rows: every model applied,
    the zone models blended by each row's location membership, then
    apply_constraints, then the hurdle amount precip_best = occ × mean.

    Production (predict_delos), cross-validation (oof.predict_oof) and the
    LOOCV script all score this one function, so a skill number describes
    the field that is actually written.

    Parameters
    ----------
    features    : rows carrying the model feature columns (after
                  train.add_derived_features) and a location id column,
                  ``station_id`` if present, else ``id``.
    memberships : zone memberships indexed by that id, columns zone_0 …
                  (similarity.compute_zone_memberships), or None for equal
                  weights. An id it lacks raises.
    models      : name -> booster, as train_all / load_models return them.

    Returns
    -------
    DataFrame on ``features``' index: <var>_<qtag>, <var>_mean,
    precip_occ_prob, precip_mean and precip_best (float32).
    """
    id_col = "station_id" if "station_id" in features.columns else "id"
    lacking = sorted(f"{var} ({baseline})" for var, baseline in RESIDUAL_BASELINE.items()
                     if baseline not in features.columns and any(n.startswith(f"{var}_") for n in models))
    if lacking:
        raise ValueError("residual models need their baseline column, which the prediction "
                         f"rows lack: {', '.join(lacking)}")
    zone_w = _row_zone_weights(features[id_col], memberships)

    out: dict[str, np.ndarray] = {}
    for var in ALL_VARS:
        feature_cols = VARIABLE_CERRA_FEATURES[var] + VARIABLE_GEO_FEATURES.get(var, GEO_FEATURES)
        available = [c for c in feature_cols if c in features.columns]
        if not available:
            continue
        X = features[available].to_numpy(dtype=np.float64)

        if var in ZONE_VARS:
            for qtag in QUANTILE_TAGS:
                arr = _zone_ensemble(X, models, f"{var}_{qtag}", zone_w)
                if arr is not None:
                    out[f"{var}_{qtag}"] = arr
            continue

        names = [f"{var}_{qtag}" for qtag in QUANTILE_TAGS]
        if var == "precip":
            names = ["precip_occ"] + names + [f"precip_{t}" for t in PRECIP_EXTRA_TAGS] + ["precip_mean"]
        elif var in MEAN_VARS:
            names.append(f"{var}_mean")
        for name in names:
            if name in models:
                out[_PRED_NAMES.get(name, name)] = models[name].predict(X).astype(np.float32)

    _add_residual_baselines(out, features)
    if {"tmean_p50", "dtr_p50", "skew_p50"} <= set(out):
        # tmin / tmax from the mean, range and skew models: ordered by construction.
        out["tmin_rec_p50"], out["tmax_rec_p50"] = reconstruct_extremes(
            out["tmean_p50"], out["dtr_p50"], out["skew_p50"])
    preds = apply_constraints(pd.DataFrame(out, index=features.index))
    if "precip_occ_prob" in preds.columns and "precip_mean" in preds.columns:
        # The model-only hurdle amount; on its own it is variance-compressed,
        # and precip_best_eqm blends it with QM(CERRA) (AGENTS.md §7).
        preds.insert(preds.columns.get_loc("precip_mean") + 1, "precip_best",
                     np.clip(preds["precip_occ_prob"] * preds["precip_mean"], 0, None))
    return preds


def _add_residual_baselines(out: dict[str, np.ndarray], features: pd.DataFrame) -> None:
    """Residual boosters (train.RESIDUAL_BASELINE) predict obs − baseline: add
    each variable's baseline back to its quantile and mean columns, in place."""
    for var, baseline in RESIDUAL_BASELINE.items():
        cols = [c for c in [f"{var}_{t}" for t in QUANTILE_TAGS] + [f"{var}_mean"] if c in out]
        if not cols:
            continue
        forward, inverse = TARGET_TRANSFORM.get(var, (None, None))
        base = features[baseline].to_numpy(dtype=np.float64)
        for c in cols:
            if forward is None:
                out[c] = (out[c] + base).astype(np.float32)
            else:
                out[c] = inverse(out[c] + forward(base)).astype(np.float32)


def reconstruct_extremes(tmean, dtr, skew):
    """
    tmin and tmax from the daily mean, the diurnal range and the skew
    (tmean − tmin) / range, inverting Lange's (2019) tasrange / tasskew:
    tmin = tmean − skew·range, tmax = tmean + (1 − skew)·range. With range ≥ 0
    and skew in [0, 1], tmin ≤ tmean ≤ tmax holds by construction.
    """
    tmean, dtr, skew = np.asarray(tmean), np.asarray(dtr), np.asarray(skew)
    return tmean - skew * dtr, tmean + (1.0 - skew) * dtr


def apply_constraints(preds: pd.DataFrame) -> pd.DataFrame:
    """
    Physical bounds and orderings on predict_rows columns (a new frame):
    RH in [0, 100]; wind, gust and precipitation amounts ≥ 0; occurrence
    probability in [0, 1]; tmin and tmax clamped to tmean per quantile
    (tmin ≤ tmean ≤ tmax); p10 ≤ p50 ≤ p90 by sorting, per variable.
    """
    out = preds.copy()
    for col in out.columns:
        var = col.split("_")[0]
        if col == "precip_occ_prob":
            out[col] = out[col].clip(0, 1)
        elif var == "rh":
            out[col] = out[col].clip(0, 100)
        elif var in ("wind", "gust", "precip"):
            out[col] = out[col].clip(lower=0)

    for qtag in QUANTILE_TAGS:
        tmin, tmean, tmax = f"tmin_{qtag}", f"tmean_{qtag}", f"tmax_{qtag}"
        if tmean in out and tmin in out:
            out[tmin] = np.minimum(out[tmin], out[tmean])
        if tmean in out and tmax in out:
            out[tmax] = np.maximum(out[tmax], out[tmean])

    for var in ALL_VARS:
        cols = [f"{var}_{qtag}" for qtag in QUANTILE_TAGS]
        if all(c in out for c in cols):
            out[cols] = np.sort(out[cols].to_numpy(), axis=1)
    return out


def _row_zone_weights(ids: pd.Series, memberships: pd.DataFrame | None) -> np.ndarray:
    """(n_rows, N_ZONES) zone weights for each row's location, rows summing to 1."""
    zone_cols = [f"zone_{k}" for k in range(N_ZONES)]
    if memberships is None:
        return np.full((len(ids), N_ZONES), 1.0 / N_ZONES)
    w = memberships.reindex(ids.to_numpy())[zone_cols].to_numpy()
    missing = np.isnan(w).any(axis=1)
    if missing.any():
        # Equal weights would hide an id mismatch (e.g. int vs str) as a
        # plausible-looking prediction.
        raise ValueError(
            f"{pd.unique(ids[missing]).size} locations (e.g. {ids[missing].iloc[0]!r}) have "
            "no zone membership; memberships must cover every row's id."
        )
    sums = w.sum(axis=1, keepdims=True)
    return w / np.where(sums == 0, 1.0, sums)


def _zone_ensemble(
    X: np.ndarray,
    models: dict[str, lgb.Booster],
    base_name: str,
    zone_w: np.ndarray,
) -> np.ndarray | None:
    """
    Membership-weighted mean of the <base_name>_zone<k> models, over the
    zones that have a model. None when no zone model exists.
    """
    acc = np.zeros(len(X), dtype=np.float32)
    wsum = np.zeros(len(X), dtype=np.float32)
    found = False
    for k in range(N_ZONES):
        name = f"{base_name}_zone{k}"
        if name not in models:
            continue
        found = True
        w = zone_w[:, k].astype(np.float32)
        acc += models[name].predict(X).astype(np.float32) * w
        wsum += w
    if not found:
        return None
    return acc / np.where(wsum == 0, 1.0, wsum)


def _apply_precip_eqm_delos(
    data_vars: dict[str, np.ndarray],
    dates: pd.DatetimeIndex,
    target_cerra: np.ndarray | None,
    donor_obs: np.ndarray | None,
    donor_cerra: np.ndarray | None,
    donor_doy: np.ndarray | None,
) -> None:
    """
    Add ``precip_best_eqm`` — the final blended precipitation — to ``data_vars``
    (in place), one column per Delos point:

        precip_best_eqm = blend · QM_seasonal(CERRA → obs) + (1 − blend) · precip_best

    QM(CERRA) supplies day-matched timing + distribution correction; precip_best
    (occ × mean) supplies sub-grid spatial structure.  No-op if EQM is disabled,
    donors / target CERRA are missing, or precip_best is absent.
    See AGENTS.md §7.
    """
    if not PRECIP_EQM_ENABLE:
        return
    if (donor_obs is None or donor_cerra is None or donor_doy is None
            or len(donor_obs) == 0 or target_cerra is None):
        return
    if "precip_best" not in data_vars:
        return

    src  = data_vars["precip_best"]                # (n_times, n_points)
    doys = pd.DatetimeIndex(dates).dayofyear.values

    d_obs   = np.asarray(donor_obs, dtype=float)
    d_cerra = np.asarray(donor_cerra, dtype=float)
    d_doy   = np.asarray(donor_doy)
    keep = np.isfinite(d_obs) & np.isfinite(d_cerra)
    d_obs, d_cerra, d_doy = d_obs[keep], d_cerra[keep], d_doy[keep]

    # The donors are the same for every point, so fit the seasonal transfers once.
    transfers = fit_seasonal_precip_transfers(
        d_obs, d_cerra, d_doy,
        window_days=PRECIP_EQM_WINDOW_DAYS,
        step_days=PRECIP_EQM_STEP_DAYS,
        min_wet=PRECIP_EQM_MIN_WET,
    )
    n_points = src.shape[1]
    out = np.empty_like(src, dtype="float32")
    for p in range(n_points):
        out[:, p] = blended_precip_eqm(
            target_cerra[:, p], src[:, p], doys,
            donor_obs=None, donor_cerra=None, donor_doy=None,
            alpha=PRECIP_EQM_BLEND,
            transfers=transfers,
        )
    data_vars["precip_best_eqm"] = out


# ---------------------------------------------------------------------------
# Model loading and Zarr writing
# ---------------------------------------------------------------------------

def load_models(model_dir: Path) -> dict[str, lgb.Booster]:
    """
    Load all .txt LightGBM model files from model_dir.

    An unreadable file raises: skipping it would silently drop a zone out of
    the ensemble and change the prediction without a trace. So does a
    directory whose boosters were built on another feature definition
    (train.check_feature_stamp).
    """
    boosters = sorted(Path(model_dir).glob("*.txt"))
    if boosters:
        check_feature_stamp(model_dir, "retrain all variables (run_pipeline without --vars)")
    models = {}
    for txt in boosters:
        try:
            models[txt.stem] = lgb.Booster(model_file=str(txt))
        except lgb.basic.LightGBMError as exc:
            raise RuntimeError(f"Cannot load LightGBM model {txt}: {exc}") from exc
    return models


def _write_zarr(
    data_vars: dict[str, np.ndarray],
    dates: pd.DatetimeIndex,
    delos_coords: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write coordinate arrays and all predicted variables to a new Zarr store."""
    n_times  = len(dates)
    n_points = len(delos_coords)
    store = _open_with_coords(output_path, dates, delos_coords)

    chunk_t = min(n_times,  ZARR_CHUNKS[0])
    chunk_p = min(n_points, ZARR_CHUNKS[1])

    _LONG_NAMES = {
        "precip_occurrence_prob": f"precipitation occurrence probability (P(prcp > {PRECIP_OCCURRENCE_MM} mm))",
        "precip_p10":        "conditional precipitation p10 — wet days only",
        "precip_p50":        "conditional precipitation p50 — wet days only",
        "precip_p90":        "conditional precipitation p90 — wet days only",
        "precip_mean":        "conditional precipitation mean — Gamma GLM, wet days only",
        "precip_p95":         "conditional precipitation p95 — wet days only (upper-tail band)",
        "precip_p99":         "conditional precipitation p99 — wet days only (upper-tail band)",
        "precip_best":        "amount source occ_prob x precip_mean (Hurdle E[Y]); blended into precip_best_eqm",
        "precip_best_eqm":    "former production blend of QM(CERRA->obs) and precip_best, kept for comparison",
        "precip_point":       "daily precipitation point estimate: median of the calibrated predictive "
                              "distribution",
    }

    for name, arr in data_vars.items():
        ds = store.create_dataset(name, data=arr, dtype="float32",
                                  chunks=(chunk_t, chunk_p),
                                  compressor=ZARR_COMPRESSOR)
        if name in _LONG_NAMES:
            ds.attrs["long_name"] = _LONG_NAMES[name]


def _write_realisations(
    members: np.ndarray,
    dates: pd.DatetimeIndex,
    delos_coords: pd.DataFrame,
    calibration: pdist.Calibration,
    output_path: Path,
) -> None:
    """Write (time × point × member) precipitation realisations to a new Zarr store."""
    store = _open_with_coords(output_path, dates, delos_coords)
    chunks = (min(len(dates), ZARR_CHUNKS[0]), min(len(delos_coords), ZARR_CHUNKS[1]), members.shape[2])
    ds = store.create_dataset("precip", data=members, dtype="float32", chunks=chunks,
                              compressor=ZARR_COMPRESSOR)
    ds.attrs.update({
        "units": "mm",
        "long_name": "daily precipitation realisations from the calibrated predictive distribution",
        "_ARRAY_DIMENSIONS": ["time", "point", "member"],
    })
    store.attrs.update({"seed": _REALISATION_SEED, "tail_xi": calibration.tail.xi,
                        "tail_scale": calibration.tail.scale, "phi": calibration.phi})


def _open_with_coords(output_path: Path, dates: pd.DatetimeIndex, delos_coords: pd.DataFrame) -> zarr.Group:
    """A new Zarr store holding the time, lon, lat and elevation_m coordinates."""
    store = zarr.open(str(output_path), mode="w")
    # as_unit("ns"): .asi8 returns the index's own resolution, which pandas may
    # hold as µs; the attribute below promises nanoseconds.
    store.create_dataset("time", data=dates.as_unit("ns").asi8, dtype="int64",
                         chunks=(min(len(dates), ZARR_CHUNKS[0]),),
                         compressor=ZARR_COMPRESSOR)
    store["time"].attrs["units"] = "nanoseconds since 1970-01-01"
    store.create_dataset("lon", data=delos_coords["lon"].values.astype("float64"), dtype="float64")
    store.create_dataset("lat", data=delos_coords["lat"].values.astype("float64"), dtype="float64")
    store.create_dataset("elevation_m", data=delos_coords["elevation_m"].values.astype("float32"),
                         dtype="float32")
    return store
