"""
oof.py
======
Common out-of-fold (OOF) prediction runner shared by every Step 2 benchmark
candidate. Reads the frozen fold manifest (downscaling.fold_manifest) and
never invents its own split (AGENTS.md (Part B), "Architecture
guardrails").

Today this drives the LightGBM zone-ensemble architecture (downscaling.train)
under grouped spatial-fold cross-validation (every model, LightGBM included --
see the Step 2 Design Decision Record for why single-station LOOCV was
replaced). The output schema (station_id, date, obs_*, <var>_<qtag>
predictions, spatial_fold, model_name) is model-agnostic, so a future TabM or
patch-CNN candidate's OOF archive concatenates onto the same table.

Feature engineering (month encoding, delta_elev_m, lapse_correction_c,
gust_factor_cerra, wind_terrain_align, zone weighting) is delegated to
downscaling.train.build_training_df so train-fold and held-out-fold rows go
through the identical code path -- for held-out rows, zone_weights is passed
as {} (donor-similarity weighting is meaningless for prediction rows; only
the derived feature columns are used, via downscaling.predict-style
zone-ensemble prediction in predict_oof below).
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from downscaling.bias_correct import blended_precip_eqm, fit_seasonal_precip_transfers
from downscaling.config import (
    GEO_FEATURES,
    PRECIP_EQM_BLEND,
    PRECIP_EQM_ENABLE,
    PRECIP_EQM_MIN_WET,
    PRECIP_EQM_STEP_DAYS,
    PRECIP_EQM_WINDOW_DAYS,
    VARIABLE_CERRA_FEATURES,
    VARIABLE_GEO_FEATURES,
)
from downscaling.similarity import N_ZONES, compute_zone_memberships, compute_zone_similarity
from downscaling.train import build_training_df, train_all

_ZONE_VARS = {"tmean", "tmin", "tmax", "rh"}
_MEAN_VARS = {"wind", "gust"}
_ALL_VARS = ["tmean", "tmin", "tmax", "rh", "precip", "wind", "gust"]
_Q_TAGS = ["p10", "p50", "p90"]

_OBS_COL = {
    "tmean_c": "obs_tmean_c", "tmin_c": "obs_tmin_c", "tmax_c": "obs_tmax_c",
    "rh_pct": "obs_rh_pct", "prcp_mm": "obs_prcp_mm",
    "wdsp_ms": "obs_wdsp_ms", "gust_ms": "obs_gust_ms",
}

# Checkpoints inside each fold directory, so an interrupted run resumes.
_FOLD_TRAINED = "TRAINED"     # written once train_all has saved every booster
_FOLD_OOF = "oof.parquet"     # the fold's scored held-out rows


def monthly_climatology(
    df: pd.DataFrame, id_col: str, value_col: str = "cerra_tmean",
) -> pd.DataFrame:
    """
    Per-location monthly mean of value_col, wide (one column per month).
    Used as the climatology input compute_zone_similarity needs to place
    donor stations relative to the Delos zone centroids.
    """
    tmp = df.copy()
    tmp["month"] = pd.to_datetime(tmp["date"]).dt.month
    pivot = tmp.groupby([id_col, "month"])[value_col].mean().unstack("month")
    pivot.columns = [f"{value_col}_m{int(m):02d}" for m in pivot.columns]
    return pivot.reset_index()


def predict_oof(
    feat_df: pd.DataFrame,
    memberships: pd.DataFrame,
    models: dict,
) -> pd.DataFrame:
    """
    Zone-ensemble prediction for an irregular (non-gridded) set of
    station-day feature rows -- the OOF-validation equivalent of
    predict.py's Delos-grid prediction, adapted for rows that don't share a
    common dense time x point layout (each held-out station keeps its own
    date range).

    Parameters
    ----------
    feat_df     : merged station-day rows with CERRA + geo feature columns
                  and a 'station_id' column (e.g. from build_training_df).
    memberships : DataFrame indexed by station_id, columns zone_0..zone_{N-1}
                  (each held-out station's own zone membership, from
                  compute_zone_memberships -- NOT the training-donor weights).
    models      : dict of fitted lgb.Booster, keyed as train.py names them.

    Returns
    -------
    DataFrame with station_id, date, and one column per predicted quantity
    (tmean_p50, precip_occ_prob, wind_mean, ...), matching predict.py /
    run_loocv_validation.predict_at_stations naming.
    """
    zone_cols = [f"zone_{k}" for k in range(N_ZONES)]
    mem = memberships.reindex(feat_df["station_id"])[zone_cols].fillna(1.0 / N_ZONES).values
    row_sums = mem.sum(axis=1, keepdims=True)
    mem = mem / np.where(row_sums == 0, 1.0, row_sums)

    result = feat_df[["station_id", "date"]].copy()

    for var in _ALL_VARS:
        fcols = VARIABLE_CERRA_FEATURES[var] + VARIABLE_GEO_FEATURES.get(var, GEO_FEATURES)
        available = [c for c in fcols if c in feat_df.columns]
        if not available:
            continue
        X = feat_df[available].values.astype(np.float32)

        if var in _ZONE_VARS:
            for qtag in _Q_TAGS:
                base = f"{var}_{qtag}"
                acc = np.zeros(len(feat_df), dtype=np.float32)
                wsum = np.zeros(len(feat_df), dtype=np.float32)
                found = False
                for k in range(N_ZONES):
                    name = f"{base}_zone{k}"
                    if name not in models:
                        continue
                    found = True
                    raw = models[name].predict(X).astype(np.float32)
                    w = mem[:, k].astype(np.float32)
                    acc += raw * w
                    wsum += w
                if found:
                    safe = np.where(wsum == 0, 1.0, wsum)
                    result[base] = acc / safe
        elif var == "precip":
            if "precip_occ" in models:
                result["precip_occ_prob"] = np.clip(models["precip_occ"].predict(X), 0, 1)
            for qtag in _Q_TAGS + ["p95", "p99"]:
                name = f"precip_{qtag}"
                if name in models:
                    result[name] = np.clip(models[name].predict(X), 0, None)
            if "precip_mean" in models:
                result["precip_mean"] = np.clip(models["precip_mean"].predict(X), 0, None)
            if "precip_occ_prob" in result.columns and "precip_mean" in result.columns:
                result["precip_best"] = np.clip(
                    result["precip_occ_prob"] * result["precip_mean"], 0, None
                )
        else:
            for qtag in _Q_TAGS:
                name = f"{var}_{qtag}"
                if name in models:
                    arr = models[name].predict(X)
                    result[name] = np.clip(arr, 0, None) if var in _MEAN_VARS else arr
            if var in _MEAN_VARS:
                name = f"{var}_mean"
                if name in models:
                    result[name] = np.clip(models[name].predict(X), 0, None)

    return result


def add_precip_eqm(
    rows: pd.DataFrame,
    donor_stations: pd.DataFrame,
    donor_cerra: pd.DataFrame,
    target_cerra: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add ``precip_best_eqm`` -- the production precipitation estimate
    (predict._apply_precip_eqm_delos, AGENTS.md A.8) -- to held-out OOF rows.

    The quantile-mapping donors are the TRAINING fold's (obs, CERRA) pairs
    only, so the held-out stations' observations never shape the transfer.
    CERRA tp is kg m-2, i.e. mm, like the observations. No-op when the EQM is disabled or the
    rows carry no ``precip_best``.
    """
    if not PRECIP_EQM_ENABLE or "precip_best" not in rows.columns:
        return rows

    donors = donor_stations[["station_id", "date", "prcp_mm"]].merge(
        donor_cerra[["id", "date", "cerra_precip"]].rename(columns={"id": "station_id"}),
        on=["station_id", "date"], how="inner",
    ).dropna(subset=["prcp_mm", "cerra_precip"])
    if donors.empty:
        return rows
    transfers = fit_seasonal_precip_transfers(
        donors["prcp_mm"].to_numpy(),
        donors["cerra_precip"].to_numpy(),
        pd.to_datetime(donors["date"]).dt.dayofyear.to_numpy(),
        window_days=PRECIP_EQM_WINDOW_DAYS,
        step_days=PRECIP_EQM_STEP_DAYS,
        min_wet=PRECIP_EQM_MIN_WET,
    )

    # Left join keeps the row order of `rows`.
    target = rows[["station_id", "date"]].merge(
        target_cerra[["id", "date", "cerra_precip"]].rename(columns={"id": "station_id"}),
        on=["station_id", "date"], how="left",
    )
    out = rows.copy()
    out["precip_best_eqm"] = blended_precip_eqm(
        target["cerra_precip"].to_numpy(),
        rows["precip_best"].to_numpy(),
        pd.to_datetime(rows["date"]).dt.dayofyear.to_numpy(),
        None, None, None,
        alpha=PRECIP_EQM_BLEND,
        transfers=transfers,
    )
    return out


def run_grouped_cv(
    stations: pd.DataFrame,
    cerra: pd.DataFrame,
    geo: pd.DataFrame,
    fold_manifest: pd.DataFrame,
    delos_feats_for_zones: pd.DataFrame,
    delos_memberships: pd.DataFrame,
    model_name: str,
    model_dir: Path,
    fast: bool = False,
) -> pd.DataFrame:
    """
    Grouped spatial-fold cross-validation: for each included spatial_fold k,
    train on every other included station and predict on fold k's stations.

    Parameters
    ----------
    stations     : wide station-day obs + metadata (downscaling.archive_ingest
                   .load_consolidated_archive output; station_id column).
    cerra        : CERRA at stations (cerra_extract.extract_all output; id column).
    geo          : geo + CERRA-static features at stations (id column).
    fold_manifest: from downscaling.fold_manifest.build_fold_manifest.
                   Only included==True rows participate; excluded stations
                   never enter training or scoring.
    delos_feats_for_zones, delos_memberships : fixed Delos-grid zone inputs
                   (independent of the fold split), as computed for production.
    model_name   : label written into the output's model_name column.
    model_dir    : scratch directory; one subdirectory per fold holds that
                   fold's trained LightGBM boosters and its checkpoints. A
                   fold with a saved oof.parquet is not redone; a fold marked
                   TRAINED reloads its boosters instead of retraining.
    fast         : passed through to train.train_all (reduced boosting rounds).

    Returns
    -------
    Concatenated OOF predictions: station_id, date, spatial_fold, model_name,
    obs_<var> columns, the <var>_<qtag> prediction columns predict_oof
    produces, and precip_best_eqm (add_precip_eqm). Every included station is scored exactly once, from a model
    that never saw its observations during training.
    """
    included = fold_manifest[fold_manifest["included"]]
    folds = sorted(included["spatial_fold"].unique())

    all_results = []
    for k in folds:
        test_ids = set(included.loc[included["spatial_fold"] == k, "canonical_station_id"])
        train_ids = set(included["canonical_station_id"]) - test_ids

        fold_dir = Path(model_dir) / f"fold_{k}"
        if (fold_dir / _FOLD_OOF).exists():
            all_results.append(pd.read_parquet(fold_dir / _FOLD_OOF))
            continue

        train_stations = stations[stations["station_id"].isin(train_ids)]
        train_cerra = cerra[cerra["id"].isin(train_ids)]
        train_geo = geo[geo["id"].isin(train_ids)]
        if train_stations.empty or train_geo.empty:
            continue

        if (fold_dir / _FOLD_TRAINED).exists():
            models = {p.stem: lgb.Booster(model_file=str(p)) for p in sorted(fold_dir.glob("*.txt"))}
        else:
            train_feats = train_geo.rename(columns={"id": "station_id"}).merge(
                monthly_climatology(train_cerra, "id").rename(columns={"id": "station_id"}),
                on="station_id", how="left",
            )
            train_memberships = compute_zone_memberships(train_feats, northness_col="cerra_northness")
            zone_weights = compute_zone_similarity(train_feats, delos_feats_for_zones, delos_memberships)

            training_df = build_training_df(
                train_stations, train_cerra, train_geo, zone_weights, train_memberships,
            )
            models = train_all(training_df, fold_dir, fast=fast)
            (fold_dir / _FOLD_TRAINED).write_text(f"{len(models)} boosters\n")

        test_stations = stations[stations["station_id"].isin(test_ids)]
        test_cerra = cerra[cerra["id"].isin(test_ids)]
        test_geo = geo[geo["id"].isin(test_ids)]
        if test_stations.empty:
            continue

        test_feats = test_geo.rename(columns={"id": "station_id"}).merge(
            monthly_climatology(test_cerra, "id").rename(columns={"id": "station_id"}),
            on="station_id", how="left",
        )
        test_memberships = compute_zone_memberships(test_feats, northness_col="cerra_northness")

        pred_input = build_training_df(test_stations, test_cerra, test_geo, {}, test_memberships)
        preds = predict_oof(pred_input, test_memberships, models)

        obs = test_stations[["station_id", "date"] + list(_OBS_COL)].rename(columns=_OBS_COL)
        fold_result = obs.merge(preds, on=["station_id", "date"], how="left")
        fold_result = add_precip_eqm(fold_result, train_stations, train_cerra, test_cerra)
        fold_result["spatial_fold"] = k
        fold_result["model_name"] = model_name
        fold_result.to_parquet(fold_dir / _FOLD_OOF)
        all_results.append(fold_result)

    if not all_results:
        return pd.DataFrame()
    return pd.concat(all_results, ignore_index=True)
