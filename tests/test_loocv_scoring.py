"""
Phase-3 scoring of the legacy LOOCV script (run_loocv_validation.py) on
synthetic per-station files: precipitation indices are scored only on days
with an observed value, and the precipitation EQM blend reads the cubic CERRA
series the model features use, not the nearest-cell baseline.

Run:  pytest tests/test_loocv_scoring.py -q
"""

import numpy as np
import pandas as pd
import pytest

import run_loocv_validation as rl
from downscaling.bias_correct import blended_precip_eqm
from downscaling.config import (
    PRECIP_EQM_BLEND,
    PRECIP_EQM_MIN_WET,
    PRECIP_EQM_STEP_DAYS,
    PRECIP_EQM_WINDOW_DAYS,
)


def _station_frame(sid="ecad:000001", years=(1990, 1991), seed=0):
    """A LOOCV per-station file: obs_*, predictions and nearest-cell CERRA."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    n = len(dates)
    t = 18 + 10 * np.sin(2 * np.pi * (dates.dayofyear - 100) / 365)
    obs_p = np.where(rng.random(n) > 0.7, rng.gamma(0.8, 12, n), 0.0)
    df = pd.DataFrame({
        "station_id": sid, "date": dates,
        "obs_tmean_c": t, "obs_tmin_c": t - 6, "obs_tmax_c": t + 6,
        "obs_prcp_mm": obs_p,
        "obs_wdsp_ms": 5.0, "obs_gust_ms": 12.0,
        "tmean_p50": t + 0.5, "tmin_p50": t - 5, "tmax_p50": t + 7,
        "wind_p50": 5.5, "gust_p50": 13.0,
        "precip_occ_prob": rng.uniform(0, 1, n),
        "precip_mean": rng.gamma(1, 6, n),
        "cerra_tmean": t, "cerra_tmin": t - 6, "cerra_tmax": t + 6,
        "cerra_wind": 4.0, "cerra_gust": 11.0,
        "cerra_precip": np.clip(obs_p * 0.7 + rng.normal(0, 2, n), 0, None),
    })
    df["precip_best"] = df["precip_occ_prob"] * df["precip_mean"]
    return df


# ---------------------------------------------------------------------------
# Fix 1: precipitation indices only on days with an observed value
# ---------------------------------------------------------------------------

def _precip_columns(table, total):
    return [f"{p}_{total}" for p in ("obs", "pred", "cerra")] + [
        f"{p}_{tag}" for p in ("obs", "pred", "cerra") for tag in ("pr20", "pr50", "r99p")
    ]


def test_temperature_only_station_has_no_precipitation_indices():
    df = _station_frame()
    df["obs_prcp_mm"] = np.nan          # the station reports temperature only
    ann = rl._annual_indices(df, 30.0)
    mon = rl._monthly_indices(df, 30.0)

    assert ann[_precip_columns(ann, "precip_annual")].isna().all().all()
    assert ann[["obs_aridity", "pred_aridity", "cerra_aridity"]].isna().all().all()
    assert mon[_precip_columns(mon, "precip")].isna().all().all()
    # temperature is still scored
    assert ann["obs_tmean"].notna().all() and ann["pred_tmean"].notna().all()


def test_precipitation_totals_use_the_observed_days_only():
    df = _station_frame()
    observed = df["date"].dt.day <= 10          # precipitation reported 10 days a month
    df.loc[~observed, "obs_prcp_mm"] = np.nan
    df.loc[df["date"].dt.month == 3, "obs_prcp_mm"] = np.nan   # and never in March
    observed &= df["date"].dt.month != 3

    ann = rl._annual_indices(df, 30.0).set_index("year")
    mon = rl._monthly_indices(df, 30.0).set_index(["year", "month"])
    year = df["date"].dt.year

    exp_pred = df.loc[observed].groupby(year[observed])["precip_best"].sum()
    exp_cerra = df.loc[observed].groupby(year[observed])["cerra_precip"].sum()
    np.testing.assert_allclose(ann["pred_precip_annual"], exp_pred, rtol=1e-6)
    np.testing.assert_allclose(ann["cerra_precip_annual"], exp_cerra, rtol=1e-6)
    exp_pr20 = (df.loc[observed, "precip_best"] > 20).groupby(year[observed]).sum()
    np.testing.assert_array_equal(ann["pred_pr20"], exp_pr20)

    march = mon.xs(3, level="month")
    assert march[_precip_columns(mon, "precip")].isna().all().all()
    assert mon.xs(4, level="month")["pred_precip"].notna().all()


def test_gust_scored_only_on_the_days_it_was_reported():
    df = _station_frame()
    rng = np.random.default_rng(5)
    df["obs_gust_ms"] = rng.uniform(5, 25, len(df))
    df["gust_p50"] = 8.0                         # calm-day prediction
    gusty = df["obs_gust_ms"] > 15
    df.loc[gusty, "gust_p50"] = 20.0             # gusty-day prediction
    df.loc[~gusty, "obs_gust_ms"] = np.nan       # gusts reported on gusty days only
    df.loc[df["date"].dt.month == 7, "obs_gust_ms"] = np.nan   # and none in July
    reported = df["obs_gust_ms"].notna()

    ann = rl._annual_indices(df, 30.0).set_index("year")
    mon = rl._monthly_indices(df, 30.0).set_index(["year", "month"])

    np.testing.assert_allclose(ann["pred_gust"], 20.0)
    year = df["date"].dt.year
    np.testing.assert_allclose(ann["cerra_gust"], df.loc[reported].groupby(year[reported])["cerra_gust"].mean())
    july = mon.xs(7, level="month")
    assert july[["obs_gust", "pred_gust", "cerra_gust"]].isna().all().all()


def test_temperature_means_and_counts_use_the_observed_days_only():
    df = _station_frame()
    df["tmax_p50"] = 36.0                        # a hot prediction every day
    df.loc[df["date"].dt.month == 8, "obs_tmax_c"] = np.nan    # no tmax in August
    df.loc[df["date"].dt.day > 20, "obs_tmean_c"] = np.nan     # tmean only to the 20th

    ann = rl._annual_indices(df, 30.0).set_index("year")
    mon = rl._monthly_indices(df, 30.0).set_index(["year", "month"])

    np.testing.assert_array_equal(ann["pred_tmax35"], [365 - 31, 365 - 31])
    august = mon.xs(8, level="month")
    assert august[["obs_tmax35", "pred_tmax35", "cerra_tmax35", "pred_tmax"]].isna().all().all()
    observed = df["obs_tmean_c"].notna()
    year = df["date"].dt.year
    np.testing.assert_allclose(ann["pred_tmean"], df.loc[observed].groupby(year[observed])["tmean_p50"].mean())


def test_events_use_the_matched_days():
    df = _station_frame()
    df["tmax_p50"] = 36.0
    df.loc[df["date"].dt.month == 8, "obs_tmax_c"] = np.nan
    events = {e: (o, p, c) for e, o, p, c in rl._station_events(rl._with_scoring_series(df), 30.0)}
    obs_ev, pred_ev, cerra_ev = events["tmax35"]
    assert len(obs_ev) == len(pred_ev) == len(cerra_ev) == len(df) - 62
    assert pred_ev.all()


# ---------------------------------------------------------------------------
# Fix 2: the EQM blend reads the cubic CERRA precipitation
# ---------------------------------------------------------------------------

@pytest.fixture
def loocv_dir(tmp_path, monkeypatch):
    """Three station files in tmp_path/loocv, each with a nearest-cell
    cerra_precip that differs from the cubic cerra_precip_cubic."""
    ids = ["ecad:000001", "ecad:000002", "gsod:3"]
    canonical = tmp_path / "archive" / "canonical"
    canonical.mkdir(parents=True)
    pd.DataFrame({"canonical_station_id": ids, "duplicate_risk": False}).to_csv(
        canonical / "canonical_stations.csv", index=False)
    monkeypatch.setattr(rl, "STATION_ARCHIVE_DIR", tmp_path / "archive")

    directory = tmp_path / "loocv"
    directory.mkdir()
    frames = {}
    for i, sid in enumerate(ids):
        df = _station_frame(sid, years=(1990, 1992), seed=i)
        df["cerra_precip_cubic"] = df["cerra_precip"]
        df["cerra_precip"] = df["cerra_precip_cubic"] * 2.0 + 1.0   # the baseline cell
        df.to_parquet(rl._station_file(directory, sid), index=False)
        frames[sid] = df
    return directory, frames


def test_precip_eqm_blend_uses_the_cubic_cerra(loocv_dir):
    directory, frames = loocv_dir
    rl._add_precip_eqm_to_dir(directory)

    for sid, df in frames.items():
        donors = pd.concat([d for s, d in frames.items() if s != sid])
        expected = blended_precip_eqm(
            df["cerra_precip_cubic"].to_numpy(), df["precip_best"].to_numpy(),
            df["date"].dt.dayofyear.to_numpy(),
            donors["obs_prcp_mm"].to_numpy(), donors["cerra_precip_cubic"].to_numpy(),
            donors["date"].dt.dayofyear.to_numpy(),
            alpha=PRECIP_EQM_BLEND, window_days=PRECIP_EQM_WINDOW_DAYS,
            step_days=PRECIP_EQM_STEP_DAYS, min_wet=PRECIP_EQM_MIN_WET,
        )
        got = pd.read_parquet(rl._station_file(directory, sid))
        np.testing.assert_allclose(got["precip_best_eqm"], expected, rtol=1e-5, atol=1e-6)
        # the CERRA baseline column is left as the nearest cell
        np.testing.assert_array_equal(got["cerra_precip"], df["cerra_precip"])


# ---------------------------------------------------------------------------
# Environment-group metrics score the CERRA baseline beside the model
# ---------------------------------------------------------------------------

def test_env_metrics_score_the_cerra_baseline_on_the_same_rows(loocv_dir, tmp_path, monkeypatch):
    directory, frames = loocv_dir                 # one group, "loocv", of three stations
    monkeypatch.setattr(rl, "ENVIRONMENT_GROUPS", {directory.name: {"label": "Test group"}})
    monkeypatch.setattr(rl, "_ENV_LOOCV_BASE", directory.parent)
    monkeypatch.setattr(rl, "_ENV_METRICS_DIR", tmp_path / "env_metrics")

    rl.phase3_env_metrics()

    cont = pd.read_csv(tmp_path / "env_metrics" / "metrics_env_continuous.csv")
    ctg = pd.read_csv(tmp_path / "env_metrics" / "metrics_env_contingency.csv")
    assert set(cont["source"]) == set(ctg["source"]) == {"loocv", "cerra"}

    # _station_frame: the model's tmean is obs + 0.5, CERRA's is obs.
    tmean = cont[(cont["index"] == "tmean") & (cont["frequency"] == "annual")]
    np.testing.assert_allclose(tmean.loc[tmean["source"] == "loocv", "Bias"], 0.5, atol=1e-4)
    np.testing.assert_allclose(tmean.loc[tmean["source"] == "cerra", "Bias"], 0.0, atol=1e-4)
    # each station and index is scored once per source, on the same periods
    pairs = cont.groupby(["station_id", "index", "frequency"])
    assert (pairs["source"].nunique() == 2).all()
    assert (pairs["n"].nunique() == 1).all()
