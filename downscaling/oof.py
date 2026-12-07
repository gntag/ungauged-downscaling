"""
oof.py
======
Common out-of-fold (OOF) prediction runner shared by every Step 2 benchmark
candidate. Reads the frozen fold manifest (downscaling.fold_manifest) and
never invents its own split (AGENTS.md §9, invariant 3).

Today this drives the LightGBM zone-ensemble architecture (downscaling.train)
under grouped spatial-fold cross-validation (every model, LightGBM included;
AGENTS.md §11.1 says why single-station LOOCV was replaced). The output
schema (station_id, date, obs_*, <var>_<qtag> predictions, spatial_fold,
model_name) is model-agnostic, so a future TabM or patch-CNN candidate's OOF
archive concatenates onto the same table.

Train-fold and held-out rows both go through train.build_training_df, so their
derived features (train.add_derived_features) are identical; for held-out rows
zone_weights is {}, since donor weighting means nothing for prediction rows.
Held-out rows are then scored with the production estimator,
predict.predict_rows (predict_oof).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from downscaling import precip_distribution as pdist
from downscaling.bias_correct import blended_precip_eqm, fit_seasonal_precip_transfers
from downscaling.config import (
    EARLY_STOPPING_PATIENCE,
    PRECIP_EQM_BLEND,
    PRECIP_EQM_ENABLE,
    PRECIP_EQM_MIN_WET,
    PRECIP_EQM_STEP_DAYS,
    PRECIP_EQM_WINDOW_DAYS,
)
from downscaling.predict import load_models, predict_rows
from downscaling.similarity import compute_zone_memberships, compute_zone_similarity
from downscaling.train import build_training_df, check_feature_stamp, train_all


# Archive observation column -> its name in the OOF / LOOCV schema.
OBS_COLUMNS = {
    "tmean_c": "obs_tmean_c", "tmin_c": "obs_tmin_c", "tmax_c": "obs_tmax_c",
    "rh_pct": "obs_rh_pct", "prcp_mm": "obs_prcp_mm",
    "wdsp_ms": "obs_wdsp_ms", "gust_ms": "obs_gust_ms",
    "rh_dp_pct": "obs_rh_dp_pct",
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


def zone_features(geo: pd.DataFrame, cerra: pd.DataFrame) -> pd.DataFrame:
    """
    Geo features plus each location's monthly CERRA tmean climatology, keyed
    station_id: what compute_zone_memberships and compute_zone_similarity
    take, for stations and Delos points alike.
    """
    return geo.rename(columns={"id": "station_id"}).merge(
        monthly_climatology(cerra, "id").rename(columns={"id": "station_id"}),
        on="station_id", how="left",
    )


def predict_oof(
    feat_df: pd.DataFrame,
    memberships: pd.DataFrame,
    models: dict,
) -> pd.DataFrame:
    """
    The production estimator (predict.predict_rows: zone ensemble, physical
    constraints, precip_best) on held-out station-day rows, so a CV score
    describes the field predict_delos writes. Each held-out station keeps its
    own date range; no dense time x point layout is needed.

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
    DataFrame on feat_df's index: station_id, date, and one column per
    predicted quantity (tmean_p50, precip_occ_prob, wind_mean, precip_best, ...).
    """
    preds = predict_rows(feat_df, memberships, models)
    return pd.concat([feat_df[["station_id", "date"]], preds], axis=1)


def precip_donor_pairs(stations: pd.DataFrame, cerra: pd.DataFrame) -> pd.DataFrame:
    """
    The precipitation QM donors: station_id, date, prcp_mm and the CERRA
    precipitation of the same station-day (cerra_extract output, id column),
    on days where both exist. CERRA tp is kg m-2, i.e. mm, like the
    observations.
    """
    return stations[["station_id", "date", "prcp_mm"]].merge(
        cerra[["id", "date", "cerra_precip"]].rename(columns={"id": "station_id"}),
        on=["station_id", "date"], how="inner",
    ).dropna(subset=["prcp_mm", "cerra_precip"])


def add_precip_eqm(
    rows: pd.DataFrame,
    donor_stations: pd.DataFrame,
    donor_cerra: pd.DataFrame,
    target_cerra: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add ``precip_best_eqm`` -- the production precipitation estimate
    (predict._apply_precip_eqm_delos, AGENTS.md §7) -- to held-out OOF rows.

    The quantile-mapping donors are the TRAINING fold's (obs, CERRA) pairs
    only, so the held-out stations' observations never shape the transfer.
    CERRA tp is kg m-2, i.e. mm, like the observations. No-op when the EQM is disabled or the
    rows carry no ``precip_best``.
    """
    if not PRECIP_EQM_ENABLE or "precip_best" not in rows.columns:
        return rows

    donors = precip_donor_pairs(donor_stations, donor_cerra)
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
        donor_obs=None, donor_cerra=None, donor_doy=None,
        alpha=PRECIP_EQM_BLEND,
        transfers=transfers,
    )
    return out


_PRECIP_FIT_COLUMNS = ["obs_prcp_mm", "precip_occ_prob", *pdist.WET_COLUMNS]


def fit_precip_calibration(oof: pd.DataFrame) -> pdist.Calibration:
    """
    The precipitation calibration (precip_distribution.fit_calibration) fitted
    on OOF rows (station_id, date, obs_prcp_mm, precip_occ_prob and the wet-day
    quantiles); rows missing any of them are left out.
    """
    rows = oof.dropna(subset=_PRECIP_FIT_COLUMNS)
    days = (pd.to_datetime(rows["date"]) - pd.Timestamp("1970-01-01")).dt.days.to_numpy()
    return pdist.fit_calibration(
        rows["precip_occ_prob"].to_numpy(), rows[list(pdist.WET_COLUMNS)].to_numpy(),
        rows["obs_prcp_mm"].to_numpy(), pd.factorize(rows["station_id"])[0], days)


def add_precip_point(oof: pd.DataFrame) -> pd.DataFrame:
    """
    Add ``precip_point``, the production point precipitation (the predictive
    median, AGENTS.md §7), to OOF rows. The calibration that scores fold k is
    fitted on the other folds' rows only, so no held-out observation shapes
    its own estimate. Needs at least two folds; with fewer the rows come back
    unchanged, with a message.
    """
    if not set(_PRECIP_FIT_COLUMNS) <= set(oof.columns):
        return oof
    folds = sorted(oof["spatial_fold"].dropna().unique())
    if len(folds) < 2:
        print(f"   precip_point needs at least two folds to fit its calibration; found {len(folds)}")
        return oof
    out = oof.copy()
    out["precip_point"] = np.nan
    has_input = oof[["precip_occ_prob", *pdist.WET_COLUMNS]].notna().all(axis=1)
    for k in folds:
        cal = fit_precip_calibration(oof[oof["spatial_fold"] != k])
        rows = has_input & (oof["spatial_fold"] == k)
        out.loc[rows, "precip_point"] = pdist.point(
            cal, oof.loc[rows, "precip_occ_prob"].to_numpy(),
            oof.loc[rows, list(pdist.WET_COLUMNS)].to_numpy())
    out["precip_point"] = out["precip_point"].astype(np.float32)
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
    vars: list[str] | None = None,
    folds: list[int] | None = None,
    early_stopping: bool | None = None,
) -> pd.DataFrame:
    """
    Grouped spatial-fold cross-validation: for each included spatial_fold k,
    train on every other included station and predict on fold k's stations.

    Parameters
    ----------
    stations     : wide station-day obs + metadata
                   (archive_ingest.load_station_observations; station_id column).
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
    vars         : train and score only these variables (train.train_all's
                   vars); None = all. Temperature extremes need tmean beside
                   them for the production ordering constraint. A fold
                   checkpointed for another variable set is refused.
    folds        : hold out only these folds, for a quicker development run;
                   each is still trained on every other included fold.
                   None = every fold.
    early_stopping : choose boosting rounds on whole held-out training folds
                   (train.train_all); None = on when config
                   EARLY_STOPPING_PATIENCE is set. Needs at least two
                   training folds.

    Returns
    -------
    Concatenated OOF predictions: station_id, date, spatial_fold, model_name,
    obs_<var> columns, the <var>_<qtag> prediction columns predict_oof
    produces, and precip_best_eqm (add_precip_eqm). Every included station is scored exactly once, from a model
    that never saw its observations during training.
    """
    included = fold_manifest[fold_manifest["included"]]
    all_folds = sorted(included["spatial_fold"].unique())
    if folds is not None:
        unknown = sorted(set(folds) - set(all_folds))
        if unknown:
            raise ValueError(f"folds {unknown} are not included folds of the manifest {all_folds}")
    # The manifest's own fold values (floats there), so a subset run names its
    # checkpoint directories as a later full run will look for them.
    run_folds = all_folds if folds is None else [f for f in all_folds if f in set(folds)]
    var_spec = _vars_spec(vars)
    if early_stopping is None:
        early_stopping = EARLY_STOPPING_PATIENCE is not None
    fold_of = included.set_index("canonical_station_id")["spatial_fold"]

    all_results = []
    for k in run_folds:
        test_ids = set(included.loc[included["spatial_fold"] == k, "canonical_station_id"])
        train_ids = set(included["canonical_station_id"]) - test_ids

        fold_dir = Path(model_dir) / f"fold_{k}"
        if (fold_dir / _FOLD_OOF).exists() or (fold_dir / _FOLD_TRAINED).exists():
            check_feature_stamp(fold_dir, "move the old output directory aside and rerun")
            _check_checkpoint_vars(fold_dir, k, var_spec)
        if (fold_dir / _FOLD_OOF).exists():
            all_results.append(pd.read_parquet(fold_dir / _FOLD_OOF))
            continue

        train_stations = stations[stations["station_id"].isin(train_ids)]
        train_cerra = cerra[cerra["id"].isin(train_ids)]
        train_geo = geo[geo["id"].isin(train_ids)]
        test_stations = stations[stations["station_id"].isin(test_ids)]
        test_cerra = cerra[cerra["id"].isin(test_ids)]
        test_geo = geo[geo["id"].isin(test_ids)]
        # Skipping a fold would leave its stations scored zero times.
        if train_stations.empty or train_geo.empty:
            raise ValueError(f"fold {k}: no training rows")
        if test_stations.empty:
            raise ValueError(f"fold {k}: none of its {len(test_ids)} included stations has rows")

        if (fold_dir / _FOLD_TRAINED).exists():
            models = load_models(fold_dir)
        else:
            train_feats = zone_features(train_geo, train_cerra)
            train_memberships = compute_zone_memberships(train_feats, northness_col="cerra_northness")
            zone_weights = compute_zone_similarity(train_feats, delos_feats_for_zones, delos_memberships)

            training_df = build_training_df(
                train_stations, train_cerra, train_geo, zone_weights, train_memberships,
            )
            training_df["spatial_fold"] = training_df["station_id"].map(fold_of)
            models = train_all(training_df, fold_dir, vars=vars, fast=fast,
                               early_stopping=early_stopping)
            (fold_dir / _FOLD_TRAINED).write_text(f"{len(models)} boosters\n{_VARS_KEY}{var_spec}\n")

        test_feats = zone_features(test_geo, test_cerra)
        test_memberships = compute_zone_memberships(test_feats, northness_col="cerra_northness")

        pred_input = build_training_df(test_stations, test_cerra, test_geo, {}, test_memberships)
        preds = predict_oof(pred_input, test_memberships, models)

        # rh_dp_pct exists only in archives built with the derived dew-point RH
        obs_cols = [c for c in OBS_COLUMNS if c in test_stations.columns]
        obs = test_stations[["station_id", "date"] + obs_cols].rename(columns=OBS_COLUMNS)
        fold_result = obs.merge(preds, on=["station_id", "date"], how="left")
        fold_result = add_precip_eqm(fold_result, train_stations, train_cerra, test_cerra)
        fold_result["spatial_fold"] = k
        fold_result["model_name"] = model_name
        fold_result.to_parquet(fold_dir / _FOLD_OOF)
        all_results.append(fold_result)

    if not all_results:
        return pd.DataFrame()
    return pd.concat(all_results, ignore_index=True)


_VARS_KEY = "vars: "


def _vars_spec(vars: list[str] | None) -> str:
    """The variable set a fold is trained for, as written in its TRAINED marker."""
    return "all" if vars is None else ",".join(sorted(vars))


def _check_checkpoint_vars(fold_dir: Path, k: int, var_spec: str) -> None:
    """Refuse to resume a fold checkpointed for another variable set, which would
    mix two runs' columns (a marker from before this record means all)."""
    marker = fold_dir / _FOLD_TRAINED
    lines = marker.read_text().splitlines() if marker.exists() else []
    saved = next((ln[len(_VARS_KEY):] for ln in lines if ln.startswith(_VARS_KEY)), "all")
    if saved != var_spec:
        raise ValueError(f"fold {k} in {fold_dir} was trained for variables '{saved}', "
                         f"not '{var_spec}': use another output directory")
