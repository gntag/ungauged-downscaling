"""
metrics.py
==========
The Step 2 metric and guardrail framework (AGENTS.md (Part B)
section 2.3): core skill metrics computed both station-weighted and
region-weighted (region = spatial_fold, so dense mainland clusters don't
dominate island performance), variable-specific guardrails, and paired
station-block bootstrap confidence intervals for the delta between two
models. Operates on the common OOF schema oof.run_grouped_cv produces, so
it is model-agnostic: any future candidate's OOF archive can be scored the
same way once it lands in that schema.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_CORE_METRICS = ["mae", "rmse", "bias", "deseasonalized_spearman", "variance_ratio"]


def compute_core_metrics(df: pd.DataFrame, obs_col: str, pred_col: str) -> dict:
    """
    MAE, RMSE, mean bias, deseasonalized Spearman correlation, and the
    ratio of predicted to observed variability (plan section 2.3's
    "Always include" metric set), computed over every row of df.

    Deseasonalization subtracts each station's own per-calendar-month mean
    from both series before computing Spearman rho, so the metric reflects
    day-to-day skill rather than the trivially strong seasonal cycle.
    """
    valid = df.dropna(subset=[obs_col, pred_col])
    obs = valid[obs_col].to_numpy()
    pred = valid[pred_col].to_numpy()
    err = pred - obs

    mae = float(np.mean(np.abs(err))) if len(err) else np.nan
    rmse = float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan
    bias = float(np.mean(err)) if len(err) else np.nan
    obs_std = np.std(obs)
    variance_ratio = float(np.std(pred) / obs_std) if obs_std > 0 else np.nan

    tmp = valid[["station_id", "date"]].copy()
    tmp["obs"] = obs
    tmp["pred"] = pred
    tmp["month"] = pd.to_datetime(tmp["date"]).dt.month
    obs_anom = tmp["obs"] - tmp.groupby(["station_id", "month"])["obs"].transform("mean")
    pred_anom = tmp["pred"] - tmp.groupby(["station_id", "month"])["pred"].transform("mean")
    if obs_anom.std() > 0 and pred_anom.std() > 0:
        rho, _ = spearmanr(obs_anom, pred_anom)
    else:
        rho = np.nan

    return {
        "mae": mae, "rmse": rmse, "bias": bias,
        "variance_ratio": variance_ratio, "deseasonalized_spearman": float(rho) if rho == rho else np.nan,
    }


def compute_metric_table(oof: pd.DataFrame, variable_spec: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """
    Parameters
    ----------
    oof           : common OOF schema (station_id, date, spatial_fold, obs_*,
                    prediction columns), from oof.run_grouped_cv.
    variable_spec : {variable_name: (obs_col, pred_col)}.

    Returns
    -------
    Tidy DataFrame: variable, weighting ('station_weighted' pools all rows;
    'region_weighted' averages per-spatial_fold metrics so every fold counts
    equally regardless of station density), metric, value.
    """
    rows = []
    for var, (obs_col, pred_col) in variable_spec.items():
        if obs_col not in oof.columns or pred_col not in oof.columns:
            continue
        valid = oof.dropna(subset=[obs_col, pred_col])
        if valid.empty:
            continue

        station_metrics = compute_core_metrics(valid, obs_col, pred_col)
        for metric, value in station_metrics.items():
            rows.append({"variable": var, "weighting": "station_weighted", "metric": metric, "value": value})

        per_fold = [
            compute_core_metrics(g, obs_col, pred_col)
            for _, g in valid.groupby("spatial_fold")
            if len(g) > 0
        ]
        for metric in _CORE_METRICS:
            vals = [m[metric] for m in per_fold if m[metric] == m[metric]]  # drop NaN
            value = float(np.mean(vals)) if vals else np.nan
            rows.append({"variable": var, "weighting": "region_weighted", "metric": metric, "value": value})

    return pd.DataFrame(rows, columns=["variable", "weighting", "metric", "value"])


def compute_guardrails(df: pd.DataFrame, var: str, obs_col: str, pred_col: str) -> dict:
    """
    Variable-specific mandatory guardrails from the plan's metrics table
    (section 2.3): temperature gets TXx/TNn and P05/P95 bias; precipitation
    gets wet-day frequency, SDII, Rx1day, P95/P99 bias; wind/gust/RH get a
    P95/P99 tail-bias guardrail. All values are pred-minus-obs bias in the
    variable's native units.
    """
    tmp = df.dropna(subset=[obs_col, pred_col]).copy()
    if tmp.empty:
        return {}
    tmp["year"] = pd.to_datetime(tmp["date"]).dt.year
    guardrails: dict = {}

    if var in ("tmean", "tmin", "tmax"):
        grp = tmp.groupby(["station_id", "year"])
        guardrails["txx_bias"] = float((grp[pred_col].max() - grp[obs_col].max()).mean())
        guardrails["tnn_bias"] = float((grp[pred_col].min() - grp[obs_col].min()).mean())
        guardrails["p05_bias"] = float(np.percentile(tmp[pred_col], 5) - np.percentile(tmp[obs_col], 5))
        guardrails["p95_bias"] = float(np.percentile(tmp[pred_col], 95) - np.percentile(tmp[obs_col], 95))

    elif var == "precip":
        wet_thresh = 0.1
        obs_wet = tmp[obs_col] > wet_thresh
        pred_wet = tmp[pred_col] > wet_thresh
        guardrails["wet_day_freq_bias"] = float(pred_wet.mean() - obs_wet.mean())

        obs_sdii = tmp.loc[obs_wet, obs_col].mean() if obs_wet.any() else np.nan
        pred_sdii = tmp.loc[pred_wet, pred_col].mean() if pred_wet.any() else np.nan
        guardrails["sdii_bias"] = float(pred_sdii - obs_sdii) if pred_sdii == pred_sdii and obs_sdii == obs_sdii else np.nan

        grp = tmp.groupby(["station_id", "year"])
        guardrails["rx1day_bias"] = float((grp[pred_col].max() - grp[obs_col].max()).mean())

        obs_wet_vals, pred_wet_vals = tmp.loc[obs_wet, obs_col], tmp.loc[pred_wet, pred_col]
        if len(obs_wet_vals) > 0 and len(pred_wet_vals) > 0:
            guardrails["p95_bias"] = float(np.percentile(pred_wet_vals, 95) - np.percentile(obs_wet_vals, 95))
            guardrails["p99_bias"] = float(np.percentile(pred_wet_vals, 99) - np.percentile(obs_wet_vals, 99))
        else:
            guardrails["p95_bias"] = guardrails["p99_bias"] = np.nan

    else:  # wind, gust, rh
        guardrails["p95_bias"] = float(np.percentile(tmp[pred_col], 95) - np.percentile(tmp[obs_col], 95))
        guardrails["p99_bias"] = float(np.percentile(tmp[pred_col], 99) - np.percentile(tmp[obs_col], 99))

    return guardrails


def paired_bootstrap_ci(
    df: pd.DataFrame,
    obs_col: str,
    pred_a_col: str,
    pred_b_col: str,
    metric_fn,
    n_boot: int = 1000,
    seed: int = 0,
    ci: float = 0.9,
) -> tuple[float, float, float]:
    """
    Paired station-block bootstrap confidence interval for
    metric_fn(error_a) - metric_fn(error_b) (plan section 2.3: "Use paired
    station/block bootstrap confidence intervals for every delta from
    LightGBM; a small mean improvement with an interval spanning zero is
    not evidence of superiority.").

    Resamples whole stations with replacement (not individual rows), so
    within-station day-to-day autocorrelation doesn't inflate confidence.

    Parameters
    ----------
    metric_fn : callable(error_array) -> scalar, e.g. lambda e: np.mean(np.abs(e))
                for MAE, or lambda e: np.sqrt(np.mean(e**2)) for RMSE.

    Returns
    -------
    (point_delta, ci_lo, ci_hi) where point_delta = metric_fn(err_a) -
    metric_fn(err_b) on the full sample.
    """
    tmp = df.dropna(subset=[obs_col, pred_a_col, pred_b_col])
    err_a = (tmp[pred_a_col] - tmp[obs_col]).to_numpy()
    err_b = (tmp[pred_b_col] - tmp[obs_col]).to_numpy()
    station_ids = tmp["station_id"].to_numpy()
    unique_stations = np.unique(station_ids)

    point_delta = float(metric_fn(err_a) - metric_fn(err_b))

    station_to_idx = {s: np.where(station_ids == s)[0] for s in unique_stations}
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        sampled = rng.choice(unique_stations, size=len(unique_stations), replace=True)
        idx = np.concatenate([station_to_idx[s] for s in sampled])
        deltas[i] = metric_fn(err_a[idx]) - metric_fn(err_b[idx])

    lo, hi = np.percentile(deltas, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return point_delta, float(lo), float(hi)
