"""
run_loocv_validation.py
=======================
Legacy leave-one-out validation of the Delos downscaling (AGENTS.md §11.3).

The current evaluation is grouped spatial-fold cross-validation
(run_step2_lightgbm_baseline.py, AGENTS.md §11.1). This script is kept for its
environment-group view (--env-phase: 4 groups × 6 stations). Full per-station
LOOCV (--delos-phase) retrains once per archive station, ~1,200 times, which
is why the spatial folds replaced it.

Each phase is resumable: a station whose output file exists is skipped.

  Phase 1  Station observations (archive_ingest), CERRA at the stations by
           nearest cell (the baseline) and by cubic interpolation (the model
           features), and geographic features, through the shared id-keyed
           cache (downscaling/cache.py) the production pipeline uses.
  Phase 2  For each held-out station: train on every other station and
           predict it with the production estimator (predict.predict_rows),
           one parquet per station.
  Phase 3  Annual and monthly R², RMSE and bias on 13 indices; daily POD, FAR
           and CSI on 7 threshold events; per station and pooled, for the
           LOOCV predictions and the nearest-cell CERRA baseline.

Paths, thresholds and flags: downscaling/validation_config.py.
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from downscaling.archive_ingest import (
    apply_elevation_overrides,
    load_canonical_stations,
    load_elevation_overrides,
    load_pinnable_duplicate_pairs,
    load_station_observations,
)
from downscaling.cache import (
    cerra_at,
    geo_at,
    load_delos_points,
    station_locations,
    write_parquet_atomic,
)
from downscaling.config import (
    ELEVATION_OVERRIDES_PATH,
    PRECIP_EQM_ENABLE,
    STATION_ARCHIVE_DIR,
    VALIDATION_DIR,
    YEAR_END,
    YEAR_START,
)
from downscaling.fold_manifest import merge_duplicate_risk_groups
from downscaling.oof import OBS_COLUMNS, add_precip_eqm, predict_oof, zone_features
from downscaling.similarity import (
    N_ZONES,
    compute_zone_memberships,
    compute_zone_similarity,
)
from downscaling.train import build_training_df, train_all
from downscaling.validation_config import (
    CACHE_OVERWRITE,
    ENV_LOOCV_OVERWRITE,
    ENVIRONMENT_GROUPS,
    LOOCV_FAST_MODE,
    LOOCV_OVERWRITE,
    OCC_PROB_THRESHOLD,
    PR20_MM,
    PR50_MM,
    R99P_PERCENTILE,
    TMAX35_C,
    TMAX37_C,
    TMIN0_C,
    WET_DAY_MM,
)

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
_CACHE_DIR   = VALIDATION_DIR / "cache"
_LOOCV_DIR   = VALIDATION_DIR / "loocv"
_METRICS_DIR = VALIDATION_DIR / "metrics"

# Phase 1 observation cache. CERRA and geo features live in the shared,
# id-keyed cache (config.CACHE_DIR, downscaling/cache.py).
_F_STATION_OBS = _CACHE_DIR / "station_obs.parquet"

_ENV_LOOCV_BASE  = VALIDATION_DIR / "env_loocv"
_ENV_METRICS_DIR = VALIDATION_DIR / "env_metrics"

_MIN_TRAIN_STATIONS = 5

# The cubic-interpolated CERRA precipitation, stored beside the nearest-cell
# cerra_* baseline columns: the precipitation EQM blend must read the series
# the model features use, as production and oof.add_precip_eqm do.
_CUBIC_PRECIP = "cerra_precip_cubic"

# ===========================================================================
# Shared helpers
# ===========================================================================

def _station_file(directory: Path, station_id: str) -> Path:
    """
    Per-station LOOCV parquet path. Canonical ids contain ':' (ecad:000842),
    which Windows cannot hold in a file name -- NTFS would silently write an
    alternate data stream on a file named 'loocv_ecad' instead -- so ':' is
    stored as '__'. _station_id reverses it.
    """
    return Path(directory) / f"loocv_{station_id.replace(':', '__')}.parquet"


def _station_id(path: Path) -> str:
    return Path(path).stem[len("loocv_"):].replace("__", ":")


def _canonical_ids() -> set[str]:
    return set(load_canonical_stations(STATION_ARCHIVE_DIR / "canonical")["canonical_station_id"])


def _station_files(directory: Path) -> list[Path]:
    """
    The LOOCV files in ``directory`` that belong to current archive stations.
    Files from before the archive migration (bare GSOD ids) or for stations
    since merged away are reported and left out, so they are never scored or
    used as precipitation-EQM donors alongside current ones.
    """
    canonical = _canonical_ids()
    files = sorted(Path(directory).glob("loocv_*.parquet"))
    current = [f for f in files if _station_id(f) in canonical]
    if len(current) < len(files):
        print(f"   {Path(directory).name}: ignoring {len(files) - len(current)} LOOCV "
              "files for stations not in the current archive")
    return current


def _precip_point_estimate(df: pd.DataFrame) -> np.ndarray:
    """
    The daily precipitation estimate Phase 3 scores, best available first:
    precip_best_eqm (the production blend, AGENTS.md §7), precip_best (the
    model-only hurdle amount), then occ_prob × precip_p50 gated at
    OCC_PROB_THRESHOLD for files written before either existed.
    """
    if "precip_best_eqm" in df.columns:
        return df["precip_best_eqm"].values
    if "precip_best" in df.columns:
        return df["precip_best"].values
    occ = df["precip_occ_prob"].values if "precip_occ_prob" in df.columns else np.zeros(len(df))
    p50 = df["precip_p50"].values      if "precip_p50"       in df.columns else np.zeros(len(df))
    return np.where(occ > OCC_PROB_THRESHOLD, p50, 0.0)


# ===========================================================================
# Phase 1 — Station dataset preparation
# ===========================================================================

def _canonical_meta() -> pd.DataFrame:
    """Canonical station locations, with the reviewed elevation overrides applied."""
    meta = load_canonical_stations(STATION_ARCHIVE_DIR / "canonical")
    if ELEVATION_OVERRIDES_PATH is not None and Path(ELEVATION_OVERRIDES_PATH).exists():
        meta = apply_elevation_overrides(meta, load_elevation_overrides(ELEVATION_OVERRIDES_PATH))
    return meta[["canonical_station_id", "lat", "lon", "elevation_m"]]


def _snapshot_mismatches(stations: pd.DataFrame, meta: pd.DataFrame) -> int:
    """Stations of the snapshot unknown to the archive or at another location."""
    snap = stations[["station_id", "lat", "lon", "elevation_m"]].drop_duplicates("station_id")
    both = snap.merge(meta.rename(columns={"canonical_station_id": "station_id"}),
                      on="station_id", how="left", suffixes=("", "_archive"))
    same = np.ones(len(both), dtype=bool)
    for col in ("lat", "lon", "elevation_m"):
        same &= np.isclose(both[col], both[f"{col}_archive"], rtol=0, atol=1e-9, equal_nan=True)
    return int((~same | both["lat_archive"].isna()).sum())


def _load_station_obs() -> pd.DataFrame:
    """
    Station observations for the calibration window, cached in _F_STATION_OBS.

    The cache is reused only while every station in it still exists in the
    archive's canonical table at the same coordinates and elevation. A cache
    from before a regeneration that renamed, merged or moved stations is
    rebuilt rather than scored: a stale coordinate would also make the shared
    CERRA cache re-extract that station.
    """
    if _F_STATION_OBS.exists() and not CACHE_OVERWRITE:
        stations = pd.read_parquet(_F_STATION_OBS)
        stale = _snapshot_mismatches(stations, _canonical_meta())
        if not stale:
            print(f"   Phase 1 [1/4]: station observations from cache  ({_F_STATION_OBS.name})")
            return stations
        print(f"   Phase 1 [1/4]: cache {_F_STATION_OBS.name} holds {stale} stations unknown "
              "to the archive or since moved -- rebuilding")
    print(f"   Phase 1 [1/4]: loading station observations from {STATION_ARCHIVE_DIR}")
    stations = load_station_observations(
        STATION_ARCHIVE_DIR, YEAR_START, YEAR_END, ELEVATION_OVERRIDES_PATH
    )
    write_parquet_atomic(stations, _F_STATION_OBS)
    return stations


def phase1_build_dataset() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """
    Load or compute the station-level datasets. Only stations the shared cache
    lacks are extracted.

    Returns
    -------
    stations         : observations (station_id, date, tmean_c, …)
    station_locs     : unique station locations  (id=station_id, lat, lon, elevation_m)
    cerra_nearest    : nearest-cell CERRA values (id, date, cerra_tmean, …) -- baseline
    geo_stations     : geographic + CERRA-static features (id, lat, lon, …)
    cerra_interp     : cubic-interpolated CERRA, the model features
    """
    for d in (_CACHE_DIR, _LOOCV_DIR, _METRICS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    stations = _load_station_obs()
    print(f"   -> {len(stations):,} station-days, {stations['station_id'].nunique()} stations")

    station_locs = station_locations(stations)

    print("   Phase 1 [2/4]: CERRA nearest-cell baseline")
    cerra_nearest = cerra_at(station_locs, "stations", nearest_cell=True)
    print("   Phase 1 [3/4]: geographic + CERRA-static features")
    geo_stations = geo_at(station_locs, "stations")
    print("   Phase 1 [4/4]: cubic-interpolated CERRA (model features)")
    cerra_interp = cerra_at(station_locs, "stations")

    print(f"\n   Phase 1 complete — datasets ready for {len(station_locs)} stations")
    return stations, station_locs, cerra_nearest, geo_stations, cerra_interp


def _duplicate_partners(pairs: pd.DataFrame) -> dict[str, set[str]]:
    """
    Each pinned station -> the other stations of its suspected-duplicate group
    (pairs chained transitively, as fold_manifest pins them to one fold).
    """
    ids = np.array(sorted(set(pairs["a"]) | set(pairs["b"])), dtype=object)
    group = merge_duplicate_risk_groups(np.arange(len(ids)), ids, pairs)
    members = pd.Series(ids).groupby(group).agg(set)
    return {sid: members[g] - {sid} for sid, g in zip(ids, group)}


def _delos_zone_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Delos zone features and memberships, the same for every fold."""
    delos = load_delos_points()
    feats = zone_features(geo_at(delos, "delos"), cerra_at(delos, "delos"))
    return feats, compute_zone_memberships(feats, northness_col="dem_northness")


# ===========================================================================
# Phase 2 — LOOCV
# ===========================================================================

def _fold_output(
    s_stations: pd.DataFrame,
    preds: pd.DataFrame,
    s_cerra: pd.DataFrame,
    s_nearest: pd.DataFrame,
) -> pd.DataFrame:
    """
    One held-out station's LOOCV file: obs_* columns, the predictions, the
    nearest-cell CERRA (cerra_*, the baseline Phase 3 scores) and the cubic
    CERRA precipitation as _CUBIC_PRECIP (the EQM blend's input).
    """
    keys = ["station_id", "date"]
    # rh_dp_pct exists only in archives built with the derived dew-point RH
    obs_cols = [c for c in OBS_COLUMNS if c in s_stations.columns]
    obs = s_stations[keys + obs_cols].rename(columns=OBS_COLUMNS)
    nearest = s_nearest.rename(columns={"id": "station_id"})
    cubic = s_cerra[["id", "date", "cerra_precip"]].rename(
        columns={"id": "station_id", "cerra_precip": _CUBIC_PRECIP}
    )
    return (
        obs.merge(preds, on=keys, how="inner")
        .merge(nearest, on=keys, how="left")
        .merge(cubic, on=keys, how="left")
    )


def _run_fold(
    s: str,
    stations: pd.DataFrame,
    cerra_interp: pd.DataFrame,
    geo_stations: pd.DataFrame,
    cerra_nearest: pd.DataFrame,
    zone_target: tuple[pd.DataFrame, pd.DataFrame] | None = None,
    partners: set[str] = frozenset(),
) -> pd.DataFrame | None:
    """
    Train on every station but ``s`` and its suspected-duplicate ``partners``
    (_duplicate_partners) and predict ``s``; None when ``s`` cannot be scored.
    A partner may be the same physical station, so training on it would leak
    the held-out observations.

    ``zone_target`` (zone features, memberships) is what the donor similarity
    weights are measured against: the Delos grid for the Delos LOOCV, or None
    for ``s`` itself, so the donors that most resemble the held-out station
    weigh most (the environment-group LOOCV).
    """
    s_stations = stations[stations["station_id"] == s]
    s_cerra = cerra_interp[cerra_interp["id"] == s]
    s_geo = geo_stations[geo_stations["id"] == s]
    if s_cerra.empty or s_geo.empty:
        print(f"   {s}: SKIP — no CERRA/geo data for held-out station")
        return None

    held_out = {s} | set(partners)
    train_stations = stations[~stations["station_id"].isin(held_out)]
    n_train = train_stations["station_id"].nunique()
    if n_train < _MIN_TRAIN_STATIONS:
        print(f"   {s}: SKIP — only {n_train} training stations (min {_MIN_TRAIN_STATIONS})")
        return None
    print(f"   Training set: {n_train} stations, {len(train_stations):,} station-days")
    train_cerra = cerra_interp[~cerra_interp["id"].isin(held_out)]
    train_geo = geo_stations[~geo_stations["id"].isin(held_out)]

    s_feats = zone_features(s_geo, s_cerra)
    s_membership = compute_zone_memberships(s_feats, northness_col="cerra_northness")
    if zone_target is None:
        zone_target = (s_feats, s_membership)

    train_feats = zone_features(train_geo, train_cerra)
    training_df = build_training_df(
        train_stations, train_cerra, train_geo,
        compute_zone_similarity(train_feats, *zone_target),
        compute_zone_memberships(train_feats, northness_col="cerra_northness"),
    )
    print(f"   Training DataFrame: {len(training_df):,} rows × {training_df.shape[1]} cols"
          f"  — fitting LightGBM models (fast={LOOCV_FAST_MODE}) …")
    with tempfile.TemporaryDirectory() as tmp_dir:
        models = train_all(training_df, Path(tmp_dir), fast=LOOCV_FAST_MODE)

    # Zone weights are irrelevant for prediction rows; build_training_df is
    # used for the derived features, so they match training exactly.
    pred_input = build_training_df(s_stations, s_cerra, s_geo, {}, s_membership)
    preds = predict_oof(pred_input, s_membership, models)
    return _fold_output(s_stations, preds, s_cerra, cerra_nearest[cerra_nearest["id"] == s])


def _loocv_over(
    station_ids: list[str],
    out_dir: Path,
    overwrite: bool,
    data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame],
    zone_target: tuple[pd.DataFrame, pd.DataFrame] | None,
) -> None:
    """Run _run_fold for each station, writing one file each to out_dir."""
    partners = _duplicate_partners(load_pinnable_duplicate_pairs(STATION_ARCHIVE_DIR))
    n = len(station_ids)
    for i, s in enumerate(station_ids, 1):
        out_path = _station_file(out_dir, s)
        if out_path.exists() and not overwrite:
            print(f"   [{i}/{n}] {s}: skipping (file exists)")
            continue
        t0 = time.time()
        print(f"\n   ── Fold [{i}/{n}]  held-out: {s}")
        merged = _run_fold(s, *data, zone_target=zone_target, partners=partners.get(s, set()))
        if merged is None:
            continue
        write_parquet_atomic(merged, out_path, index=False)
        years = pd.to_datetime(merged["date"]).dt.year
        print(f"   Fold [{i}/{n}] DONE  {s}: {len(merged):,} rows "
              f"({years.min()}–{years.max()}), {time.time() - t0:.0f}s  -> {out_path.name}")


def phase2_loocv(
    stations: pd.DataFrame,
    station_locs: pd.DataFrame,
    cerra_interp: pd.DataFrame,
    geo_stations: pd.DataFrame,
    cerra_nearest: pd.DataFrame,
) -> None:
    """LOOCV over every station, donors weighted towards the Delos zones."""
    print("   Phase 2: Delos CERRA, geo features and zone memberships …")
    delos_target = _delos_zone_inputs()
    print(f"   -> Delos zone memberships computed for {len(delos_target[1])} grid points")

    station_ids = station_locs["id"].tolist()
    print(f"\n   Phase 2: starting LOOCV over {len(station_ids)} stations")
    _loocv_over(station_ids, _LOOCV_DIR, LOOCV_OVERWRITE,
                (stations, cerra_interp, geo_stations, cerra_nearest), delos_target)

    completed = _station_files(_LOOCV_DIR)
    print(f"\n   Phase 2 complete — {len(completed)} station files in {_LOOCV_DIR}")


def phase2_env_loocv(
    stations: pd.DataFrame,
    station_locs: pd.DataFrame,
    cerra_interp: pd.DataFrame,
    geo_stations: pd.DataFrame,
    cerra_nearest: pd.DataFrame,
) -> None:
    """
    LOOCV over the stations of each ENVIRONMENT_GROUPS group, donors weighted
    towards the held-out station itself. The groups choose which stations are
    evaluated; training always uses every other station.

    Outputs: env_loocv/{group_name}/loocv_{station_id}.parquet
    """
    _ENV_LOOCV_BASE.mkdir(parents=True, exist_ok=True)
    _ENV_METRICS_DIR.mkdir(parents=True, exist_ok=True)

    known = set(station_locs["id"])
    data = (stations, cerra_interp, geo_stations, cerra_nearest)
    for env_name, env_cfg in ENVIRONMENT_GROUPS.items():
        env_station_ids = [s for s in env_cfg["stations"] if s in known]
        missing = [s for s in env_cfg["stations"] if s not in known]
        if missing:
            print(f"   Warning [{env_name}]: {len(missing)} station(s) not in dataset: {missing}")
        if not env_station_ids:
            print(f"   Group '{env_name}': no stations found in dataset, skipping")
            continue

        env_dir = _ENV_LOOCV_BASE / env_name
        env_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n   ━━ Environment: {env_cfg['label']}  ({len(env_station_ids)} stations)")
        _loocv_over(env_station_ids, env_dir, ENV_LOOCV_OVERWRITE, data, None)

        env_done = _station_files(env_dir)
        print(f"\n   Group '{env_name}' complete — {len(env_done)} files in {env_dir}")

    total = sorted(_ENV_LOOCV_BASE.glob("*/loocv_*.parquet"))
    print(f"\n   Phase 2 (env) complete — {len(total)} total files in {_ENV_LOOCV_BASE}")


# ===========================================================================
# Phase 3 — Metrics
# ===========================================================================

_SOURCES = ("obs", "pred", "cerra")
_PRED_PRCP = "pred_prcp_estimate"   # _precip_point_estimate, added by _with_scoring_series

# The daily series Phase 3 scores: name -> (obs, prediction, CERRA) columns.
_SERIES = {
    "tmean": ("obs_tmean_c", "tmean_p50", "cerra_tmean"),
    "tmin":  ("obs_tmin_c",  "tmin_p50",  "cerra_tmin"),
    "tmax":  ("obs_tmax_c",  "tmax_p50",  "cerra_tmax"),
    "wind":  ("obs_wdsp_ms", "wind_p50",  "cerra_wind"),
    "gust":  ("obs_gust_ms", "gust_p50",  "cerra_gust"),
    "prcp":  ("obs_prcp_mm", _PRED_PRCP,  "cerra_precip"),
}
# Series whose period mean is an index (precipitation is a total instead).
_MEAN_INDICES = ["tmean", "tmin", "tmax", "wind", "gust"]


def _scored(name: str) -> tuple[str, str, str]:
    """The matched (obs, prediction, CERRA) columns of series ``name``."""
    return tuple(f"{name}_{src}" for src in _SOURCES)


def _events(r99p_thresh: float) -> list[tuple]:
    """
    The threshold events: (event, series, op, threshold), `> threshold`
    except frost (`< 0`). r99p's threshold is the station's own observed
    wet-day percentile.
    """
    return [
        ("wet_1mm", "prcp", ">", WET_DAY_MM),
        ("pr20",    "prcp", ">", PR20_MM),
        ("pr50",    "prcp", ">", PR50_MM),
        ("tmax35",  "tmax", ">", TMAX35_C),
        ("tmax37",  "tmax", ">", TMAX37_C),
        ("r99p",    "prcp", ">", r99p_thresh),
        ("tmin0",   "tmin", "<", TMIN0_C),
    ]


def _exceeds(values, op: str, thr: float):
    return values > thr if op == ">" else values < thr


def _with_scoring_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    A copy of a station file plus, for every _SERIES triple, its matched
    columns (_scored): each NaN except on days where the observation, the
    prediction and the nearest-cell CERRA value all exist. A column the file
    lacks stays NaN and does not restrict the others.

    Rows are station-days on which any variable was observed, and a station
    can report one variable on fewer days than another (GSOD reports a gust
    only on gusty days). Averaging the prediction over every row would set it
    against an observation taken on a different set of days.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out[_PRED_PRCP] = _precip_point_estimate(out)
    for name, cols in _SERIES.items():
        present = [c for c in cols if c in out.columns]
        matched = out[present].notna().all(axis=1)
        for col, scored in zip(cols, _scored(name)):
            out[scored] = out[col].where(matched) if col in out.columns else np.nan
    return out


def _r99p_threshold(df: pd.DataFrame) -> float:
    """The station's R99P_PERCENTILE of observed wet days (999 with ≤ 10)."""
    wet_obs = df.loc[df["obs_prcp_mm"] > WET_DAY_MM, "obs_prcp_mm"]
    return float(np.nanpercentile(wet_obs, R99P_PERCENTILE)) if len(wet_obs) > 10 else 999.0


def _count(values: pd.Series, op: str, thr: float) -> float:
    """Days beyond thr; NaN for a period without a single value, not 0."""
    if not values.notna().any():
        return np.nan
    return int(_exceeds(values, op, thr).sum())


def _thornthwaite_pet(T_monthly: np.ndarray) -> float:
    """
    Annual PET (mm/yr) from 12-element monthly mean temperature array (°C).
    Thornthwaite (1948) method.
    """
    i_m = np.where(T_monthly > 0, (T_monthly / 5.0) ** 1.514, 0.0)
    I   = i_m.sum()
    if I <= 0:
        return 0.0
    a    = 6.75e-7 * I**3 - 7.71e-5 * I**2 + 1.792e-2 * I + 0.49239
    PET_m = np.where(T_monthly > 0, 16.0 * (10.0 * T_monthly / I) ** a, 0.0)
    return float(PET_m.sum())


def _aridity(g: pd.DataFrame, t_col: str, p_col: str) -> float:
    """Annual P / Thornthwaite PET; months without data count as 0 °C."""
    month_means = (
        g.groupby(g["date"].dt.month)[t_col].mean()
        .reindex(range(1, 13), fill_value=0.0)
    )
    pet = _thornthwaite_pet(month_means.to_numpy(dtype=float))
    return g[p_col].sum(min_count=1) / pet if pet > 0 else np.nan


def _period_indices(
    df: pd.DataFrame,
    r99p_thresh: float,
    by: list[str],
    total_name: str,
    aridity: bool = False,
) -> pd.DataFrame:
    """One row per period (grouped by ``by``) of obs_/pred_/cerra_ indices."""
    df = _with_scoring_series(df)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    count_events = [e for e in _events(r99p_thresh) if e[0] != "wet_1mm"]

    rows = []
    for key, g in df.groupby(by):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        for name in _MEAN_INDICES:
            for src, col in zip(_SOURCES, _scored(name)):
                row[f"{src}_{name}"] = g[col].mean()
        for src, col in zip(_SOURCES, _scored("prcp")):
            row[f"{src}_{total_name}"] = g[col].sum(min_count=1)
        for tag, name, op, thr in count_events:
            for src, col in zip(_SOURCES, _scored(name)):
                row[f"{src}_{tag}"] = _count(g[col], op, thr)
        if aridity:
            for src, t_col, p_col in zip(_SOURCES, _scored("tmean"), _scored("prcp")):
                row[f"{src}_aridity"] = _aridity(g, t_col, p_col)
        rows.append(row)
    return pd.DataFrame(rows)


def _annual_indices(df: pd.DataFrame, r99p_thresh: float) -> pd.DataFrame:
    """Annual indices of a station file, one row per calendar year."""
    return _period_indices(df, r99p_thresh, ["year"], "precip_annual", aridity=True)


def _monthly_indices(df: pd.DataFrame, r99p_thresh: float) -> pd.DataFrame:
    """Monthly indices of a station file, one row per (year, month)."""
    return _period_indices(df, r99p_thresh, ["year", "month"], "precip")


def _r2_rmse_bias(obs: np.ndarray, pred: np.ndarray) -> dict:
    mask = np.isfinite(obs) & np.isfinite(pred)
    if mask.sum() < 3:
        return {"R2": np.nan, "RMSE": np.nan, "Bias": np.nan, "n": int(mask.sum())}
    o, p = obs[mask], pred[mask]
    ss_res = ((o - p) ** 2).sum()
    ss_tot = ((o - o.mean()) ** 2).sum()
    r2   = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(ss_res / mask.sum()))
    bias = float((p - o).mean())
    return {"R2": float(r2), "RMSE": rmse, "Bias": bias, "n": int(mask.sum())}


def _hit_counts(obs_event: np.ndarray, pred_event: np.ndarray) -> np.ndarray:
    """(hits, misses, false alarms)."""
    return np.array([
        int(( obs_event &  pred_event).sum()),
        int(( obs_event & ~pred_event).sum()),
        int((~obs_event &  pred_event).sum()),
    ])


def _scores_from_counts(H: int, M: int, F: int) -> dict:
    pod = H / (H + M) if (H + M) > 0 else np.nan
    far = F / (F + H) if (F + H) > 0 else np.nan
    csi = H / (H + M + F) if (H + M + F) > 0 else np.nan
    return {"POD": pod, "FAR": far, "CSI": csi,
            "H": H, "M": M, "F": F, "n_obs_events": H + M}


def _contingency_metrics(obs_event: np.ndarray, pred_event: np.ndarray) -> dict:
    return _scores_from_counts(*(int(c) for c in _hit_counts(obs_event, pred_event)))


# The count indices, in the order the metric tables list them.
_COUNT_INDICES = ["pr20", "pr50", "r99p", "tmax35", "tmax37", "tmin0"]


def _index_columns(names: list[tuple[str, str]]) -> list[tuple[str, str, str, str]]:
    """(index_name, obs_col, pred_col, cerra_col) for (index_name, column stem) pairs."""
    return [(name, f"obs_{stem}", f"pred_{stem}", f"cerra_{stem}") for name, stem in names]


_INDEX_ANNUAL_COLS = _index_columns(
    [(n, n) for n in _MEAN_INDICES + ["precip_annual"] + _COUNT_INDICES]
    + [("aridity_index", "aridity")]
)
# aridity_index is annual-only.
_INDEX_MONTHLY_COLS = _index_columns([(n, n) for n in _MEAN_INDICES + ["precip"] + _COUNT_INDICES])


def _station_events(df: pd.DataFrame, r99p_thresh: float):
    """
    Yield (event, observed, predicted, CERRA) daily event arrays of a
    _with_scoring_series frame, on its matched days. A prediction or CERRA
    column the file lacks gives no events.
    """
    for event, name, op, thr in _events(r99p_thresh):
        if _SERIES[name][0] not in df.columns:
            continue
        obs_c, pred_c, cerra_c = _scored(name)
        df_v = df[df[obs_c].notna()]
        yield event, *(_exceeds(df_v[c], op, thr).to_numpy() for c in (obs_c, pred_c, cerra_c))


def _score_station(fpath: Path) -> tuple[dict, list]:
    """
    One LOOCV file's index tables, {frequency: (table, index columns)}, and
    its daily event arrays (_station_events).
    """
    raw = pd.read_parquet(fpath)
    r99p_thresh = _r99p_threshold(raw)
    tables = {
        "annual":  (_annual_indices(raw, r99p_thresh), _INDEX_ANNUAL_COLS),
        "monthly": (_monthly_indices(raw, r99p_thresh), _INDEX_MONTHLY_COLS),
    }
    return tables, list(_station_events(_with_scoring_series(raw), r99p_thresh))


def _column_or_nan(table: pd.DataFrame, col: str) -> np.ndarray:
    return table[col].to_numpy() if col in table.columns else np.full(len(table), np.nan)


# The estimates every index and event is scored for: the LOOCV prediction and
# the nearest-cell CERRA baseline, on the same matched days.
_ESTIMATES = ("loocv", "cerra")


def _station_metric_rows(sid: str, tables: dict, events: list) -> tuple[list[dict], list[dict]]:
    """
    One station's continuous (R²/RMSE/Bias) and contingency (POD/FAR/CSI)
    rows from its _score_station output, one row per estimate in _ESTIMATES.
    """
    cont, ctg = [], []
    for freq, (table, index_cols) in tables.items():
        for idx_name, obs_c, pred_c, cerra_c in index_cols:
            if obs_c not in table.columns:
                continue
            obs = table[obs_c].to_numpy()
            for source, col in zip(_ESTIMATES, (pred_c, cerra_c)):
                cont.append({"station_id": sid, "index": idx_name, "frequency": freq,
                             "source": source,
                             **_r2_rmse_bias(obs, _column_or_nan(table, col))})
    for event, obs_ev, pred_ev, cerra_ev in events:
        for source, ev in zip(_ESTIMATES, (pred_ev, cerra_ev)):
            ctg.append({"station_id": sid, "event": event, "source": source,
                        **_contingency_metrics(obs_ev, ev)})
    return cont, ctg


def _add_precip_eqm_to_dir(loocv_dir: Path) -> None:
    """
    Write precip_best_eqm, the production precipitation estimate (AGENTS.md
    §7, oof.add_precip_eqm), into every station file in ``loocv_dir``.

    Each station's QM transfers are fitted on the OTHER files' (obs, cubic
    CERRA) pairs (in env-LOOCV, the rest of its group), so its own
    observations never shape them. Rerunning overwrites the column.
    """
    if not PRECIP_EQM_ENABLE:
        return
    files = _station_files(loocv_dir)
    if len(files) < 2:
        print(f"   EQM: <2 station files in {loocv_dir.name}, skipping")
        return
    stale = [f.name for f in files if _CUBIC_PRECIP not in pq.read_schema(f).names]
    if stale:
        raise ValueError(
            f"{loocv_dir}: {len(stale)} LOOCV file(s), e.g. {stale[0]}, lack {_CUBIC_PRECIP}, "
            "the cubic CERRA precipitation the EQM blend reads. They predate it: rerun "
            "Phase 2 for them (LOOCV_OVERWRITE / ENV_LOOCV_OVERWRITE)."
        )

    pairs = pd.concat(
        [pd.read_parquet(f, columns=["station_id", "date", "obs_prcp_mm", _CUBIC_PRECIP])
         for f in files],
        ignore_index=True,
    ).rename(columns={"obs_prcp_mm": "prcp_mm", _CUBIC_PRECIP: "cerra_precip"})

    print(f"   EQM: correcting {len(files)} stations in {loocv_dir.name} "
          "(donors = the other stations)")
    for f in files:
        d = pd.read_parquet(f)
        donors = pairs[pairs["station_id"] != _station_id(f)]
        target = d[["station_id", "date", _CUBIC_PRECIP]].rename(
            columns={"station_id": "id", _CUBIC_PRECIP: "cerra_precip"}
        )
        out = add_precip_eqm(d, donors, donors.rename(columns={"station_id": "id"}), target)
        write_parquet_atomic(out, f, index=False)


def phase3_metrics() -> None:
    """
    Score every LOOCV file: R²/RMSE/Bias and POD/FAR/CSI per station and
    pooled, for LOOCV and the CERRA baseline. Exports 4 CSVs to
    validation/metrics/.
    """
    loocv_files = _station_files(_LOOCV_DIR)
    if not loocv_files:
        print(f"   Phase 3: no LOOCV parquet files found in {_LOOCV_DIR}")
        return
    _add_precip_eqm_to_dir(_LOOCV_DIR)
    n_files = len(loocv_files)
    print(f"   Phase 3: computing metrics from {n_files} station files in {_LOOCV_DIR}")

    cont_rows: list[dict] = []
    ctg_rows: list[dict] = []
    # Pooled over stations: (frequency, source, index) -> (obs, estimate) lists
    # of the finite pairs, and (source, event) -> hit counts.
    pooled_pairs: dict[tuple, tuple[list, list]] = {}
    pooled_counts: dict[tuple, np.ndarray] = {}

    for fi, fpath in enumerate(loocv_files, 1):
        sid = _station_id(fpath)
        print(f"   [{fi}/{n_files}] {sid} …", flush=True)
        tables, events = _score_station(fpath)
        cont, ctg = _station_metric_rows(sid, tables, events)
        cont_rows += cont
        ctg_rows += ctg

        for freq, (table, index_cols) in tables.items():
            for idx_name, obs_c, pred_c, cerra_c in index_cols:
                if obs_c not in table.columns:
                    continue
                for source, col in zip(_ESTIMATES, (pred_c, cerra_c)):
                    if col in table.columns:
                        mask = table[obs_c].notna() & table[col].notna()
                        obs_l, est_l = pooled_pairs.setdefault((freq, source, idx_name), ([], []))
                        obs_l.extend(table.loc[mask, obs_c].tolist())
                        est_l.extend(table.loc[mask, col].tolist())

        for event, obs_ev, *estimates in events:
            for source, ev in zip(_ESTIMATES, estimates):
                counts = pooled_counts.setdefault((source, event), np.zeros(3, dtype=int))
                counts += _hit_counts(obs_ev, ev)

    for (freq, source, idx_name), (obs_l, est_l) in pooled_pairs.items():
        cont_rows.append({
            "station_id": "ALL", "index": idx_name, "frequency": freq, "source": source,
            **_r2_rmse_bias(np.array(obs_l), np.array(est_l)),
        })
    for (source, event), counts in pooled_counts.items():
        ctg_rows.append({
            "station_id": "ALL", "event": event, "source": source,
            **_scores_from_counts(*(int(c) for c in counts)),
        })

    cont_df = pd.DataFrame(cont_rows)
    ctg_df = pd.DataFrame(ctg_rows)
    outputs = {
        "metrics_loocv_continuous.csv":  cont_df[cont_df["source"] == "loocv"],
        "metrics_cerra_continuous.csv":  cont_df[cont_df["source"] == "cerra"],
        "metrics_loocv_contingency.csv": ctg_df[ctg_df["source"] == "loocv"],
        "metrics_cerra_contingency.csv": ctg_df[ctg_df["source"] == "cerra"],
    }
    print(f"\n   Phase 3 complete — metrics written to {_METRICS_DIR}")
    for name, table in outputs.items():
        table.drop(columns="source").to_csv(_METRICS_DIR / name, index=False)
        print(f"   {name}:  {len(table):,} rows")


# ===========================================================================
# Phase 3 (env) — Metrics for environment-specific LOOCV
# ===========================================================================

def phase3_env_metrics() -> None:
    """
    Compute R²/RMSE/Bias and POD/FAR/CSI for all environment LOOCV outputs,
    for the LOOCV prediction and the nearest-cell CERRA baseline on the same
    matched days (column ``source``: loocv or cerra).

    Reads from env_loocv/{group_name}/loocv_*.parquet and writes two CSVs to
    env_metrics/:
      metrics_env_continuous.csv   — group, station_id, index, frequency, source, R2, RMSE, Bias, n
      metrics_env_contingency.csv  — group, station_id, event, source, POD, FAR, CSI, H, M, F, n_obs_events

    A per-group summary table (median monthly R² for key indices, LOOCV and
    CERRA) is printed at the end.
    """
    _ENV_METRICS_DIR.mkdir(parents=True, exist_ok=True)

    cont_rows: list[dict] = []
    ctg_rows:  list[dict] = []

    for env_name, env_cfg in ENVIRONMENT_GROUPS.items():
        env_dir = _ENV_LOOCV_BASE / env_name
        if not env_dir.exists():
            print(f"   Group '{env_name}': directory not found, skipping")
            continue

        loocv_files = _station_files(env_dir)
        if not loocv_files:
            print(f"   Group '{env_name}': no parquet files found, skipping")
            continue

        # The QM donors are the other stations of the group.
        _add_precip_eqm_to_dir(env_dir)

        print(f"\n   ── Group: {env_cfg['label']}  ({len(loocv_files)} files)")

        for fi, fpath in enumerate(loocv_files, 1):
            sid = _station_id(fpath)
            print(f"   [{fi}/{len(loocv_files)}] {sid} …", flush=True)
            cont, ctg = _station_metric_rows(sid, *_score_station(fpath))
            cont_rows += [{"group": env_name, **row} for row in cont]
            ctg_rows += [{"group": env_name, **row} for row in ctg]

    if not cont_rows:
        print("   Phase 3 (env): no data found — run phase 2 (env) first")
        return

    cont_df = pd.DataFrame(cont_rows)
    ctg_df  = pd.DataFrame(ctg_rows)

    f_cont = _ENV_METRICS_DIR / "metrics_env_continuous.csv"
    f_ctg  = _ENV_METRICS_DIR / "metrics_env_contingency.csv"
    cont_df.to_csv(f_cont, index=False, float_format="%.4f")
    ctg_df.to_csv( f_ctg,  index=False, float_format="%.4f")
    print(f"\n   Phase 3 (env) complete — metrics written to {_ENV_METRICS_DIR}")
    print(f"   {f_cont.name}:  {len(cont_df):,} rows")
    print(f"   {f_ctg.name}:   {len(ctg_df):,} rows")

    key_indices = ["tmean", "tmin", "tmax", "precip", "wind"]
    monthly = cont_df[(cont_df["frequency"] == "monthly") & (cont_df["index"].isin(key_indices))]
    if not monthly.empty:
        pivot = (monthly.groupby(["group", "source", "index"])["R2"]
                 .median()
                 .unstack("index")
                 .reindex(columns=key_indices))
        print("\n   Median monthly R² by environment group (LOOCV vs CERRA):")
        print(pivot.to_string(float_format="%.3f"))


# ===========================================================================
# Entry point
# ===========================================================================

def inspect_zone_weights() -> None:
    """
    Compute and export per-station similarity weights for each Delos zone using
    the full station network (no fold held out).

    Output: validation/zone_weights.csv
      Columns: station_id, lat, lon, elevation_m, is_island,
               zone_0_weight, …, zone_{N-1}_weight,
               dominant_zone (zone with highest weight)
    """
    _, station_locs, _, geo_stations, cerra_interp = phase1_build_dataset()
    delos_feats_for_zones, delos_memberships = _delos_zone_inputs()

    train_feats = zone_features(geo_stations, cerra_interp)
    zone_weights = compute_zone_similarity(
        train_feats, delos_feats_for_zones, delos_memberships
    )

    weight_df = pd.DataFrame(
        {f"zone_{k}_weight": zone_weights[k] for k in range(N_ZONES)}
    )
    weight_df.index.name = "station_id"
    weight_df = weight_df.reset_index()

    station_locs = station_locs.rename(columns={"id": "station_id"})
    meta_cols = ["station_id", "lat", "lon", "elevation_m"]
    if "is_island" in train_feats.columns:
        is_island = (
            train_feats[["station_id", "is_island"]]
            .drop_duplicates("station_id")
        )
        station_locs = station_locs.merge(is_island, on="station_id", how="left")
        meta_cols.append("is_island")

    weight_df = station_locs[meta_cols].merge(weight_df, on="station_id", how="right")

    zone_cols = [f"zone_{k}_weight" for k in range(N_ZONES)]
    weight_df["dominant_zone"] = weight_df[zone_cols].idxmax(axis=1).str.replace("_weight", "")

    out = VALIDATION_DIR / "zone_weights.csv"
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    weight_df.to_csv(out, index=False, float_format="%.4f")

    print(f"\nZone weights written to {out}")
    print(f"{len(weight_df)} stations  ×  {N_ZONES} zones\n")
    print(weight_df[["station_id"] + zone_cols + ["dominant_zone"]]
          .sort_values(zone_cols[0], ascending=False)
          .to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Delos LOOCV validation pipeline")
    parser.add_argument(
        "--env-phase", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2, 3],
        help="Environment-group LOOCV phases to run (default: 1 2 3).  "
             "1 = build/load station dataset, 2 = train/predict per group station, "
             "3 = compute group metrics.  Example: --env-phase 3 to rerun metrics only.",
    )
    parser.add_argument(
        "--delos-phase", type=int, nargs="+", choices=[1, 2, 3], default=[],
        help="Run full Delos LOOCV phases (every current archive station with "
             "calibration-window data, ~1,200 retrains; zone target = Delos grid).  "
             "2 = train/predict, 3 = compute metrics.  Example: --delos-phase 2 3",
    )
    parser.add_argument(
        "--inspect-weights", action="store_true",
        help="Export per-station Delos zone similarity weights to validation/zone_weights.csv "
             "and print a summary table.  Builds or loads the Phase 1 data first.",
    )
    args = parser.parse_args()

    if args.inspect_weights:
        inspect_zone_weights()
        return

    env_phases   = set(args.env_phase)
    delos_phases = set(args.delos_phase)

    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("    Delos LOOCV Validation Pipeline")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"   Output directory : {VALIDATION_DIR}")
    print(f"   Year range       : {YEAR_START}–{YEAR_END}")
    if env_phases:
        grp_names = ", ".join(ENVIRONMENT_GROUPS)
        print(f"   Env phases       : {sorted(env_phases)}  ({grp_names})")
    if delos_phases:
        print(f"   Delos phases     : {sorted(delos_phases)}  (all stations, Delos zone target)")
    print(f"   LOOCV overwrite  : {LOOCV_OVERWRITE}  |  Env overwrite: {ENV_LOOCV_OVERWRITE}")
    print(f"   Cache overwrite  : {CACHE_OVERWRITE}   |  Fast mode: {LOOCV_FAST_MODE}")

    # Phase 3 reads only the LOOCV files; every other phase needs the data.
    if (env_phases | delos_phases) - {3}:
        print("\n━━ Phase 1  Station dataset preparation")
        (stations, station_locs,
         cerra_nearest, geo_stations, cerra_interp) = phase1_build_dataset()

    if 2 in env_phases:
        print("\n━━ Env Phase 2  Environment-group LOOCV training and prediction")
        print(f"   Groups: {', '.join(ENVIRONMENT_GROUPS)}")
        phase2_env_loocv(stations, station_locs, cerra_interp, geo_stations, cerra_nearest)

    if 3 in env_phases:
        print("\n━━ Env Phase 3  Environment-group skill metrics")
        phase3_env_metrics()

    if 2 in delos_phases:
        print("\n━━ Delos Phase 2  Full LOOCV training and prediction (all stations)")
        phase2_loocv(stations, station_locs, cerra_interp, geo_stations, cerra_nearest)

    if 3 in delos_phases:
        print("\n━━ Delos Phase 3  Full LOOCV skill metrics")
        phase3_metrics()

    print("\n━━ Done ━━")


if __name__ == "__main__":
    main()
