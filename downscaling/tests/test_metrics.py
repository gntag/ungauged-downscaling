import numpy as np
import pandas as pd
import pytest

from downscaling.metrics import (
    compute_core_metrics,
    compute_guardrails,
    compute_metric_table,
    paired_bootstrap_ci,
)


def _synthetic_oof(n_stations=4, n_days=200, seed=0, bias=0.0, noise=0.0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1990-01-01", periods=n_days, freq="D")
    frames = []
    for i in range(n_stations):
        sid = f"s{i}"
        truth = 15.0 + 10.0 * np.sin(2 * np.pi * dates.dayofyear / 365.0) + rng.normal(0, 1.0, n_days)
        pred = truth + bias + rng.normal(0, noise, n_days)
        frames.append(pd.DataFrame({
            "station_id": sid, "date": dates, "spatial_fold": i % 2,
            "obs_tmean_c": truth, "tmean_p50": pred,
        }))
    return pd.concat(frames, ignore_index=True)


def test_compute_core_metrics_perfect_prediction_is_zero_error():
    df = _synthetic_oof(bias=0.0, noise=0.0)
    m = compute_core_metrics(df, "obs_tmean_c", "tmean_p50")
    assert abs(m["mae"]) < 1e-8
    assert abs(m["rmse"]) < 1e-8
    assert abs(m["bias"]) < 1e-8
    assert abs(m["variance_ratio"] - 1.0) < 1e-6


def test_compute_core_metrics_detects_systematic_bias():
    df = _synthetic_oof(bias=2.0, noise=0.0)
    m = compute_core_metrics(df, "obs_tmean_c", "tmean_p50")
    assert abs(m["bias"] - 2.0) < 1e-6
    assert abs(m["mae"] - 2.0) < 1e-6


def test_compute_core_metrics_spearman_high_for_correlated_series():
    df = _synthetic_oof(bias=0.0, noise=0.01)
    m = compute_core_metrics(df, "obs_tmean_c", "tmean_p50")
    assert m["deseasonalized_spearman"] > 0.9


def test_compute_metric_table_has_station_and_region_weighting():
    oof = _synthetic_oof(bias=1.0, noise=0.5)
    spec = {"tmean": ("obs_tmean_c", "tmean_p50")}
    table = compute_metric_table(oof, spec)
    assert set(table["weighting"]) == {"station_weighted", "region_weighted"}
    assert set(table["variable"]) == {"tmean"}
    mae_rows = table[(table["metric"] == "mae") & (table["weighting"] == "station_weighted")]
    assert len(mae_rows) == 1
    assert abs(mae_rows["value"].iloc[0] - 1.0) < 0.3


def test_compute_guardrails_temperature_txx_tnn_bias():
    n_days = 365
    dates = pd.date_range("1990-01-01", periods=n_days, freq="D")
    truth = 15.0 + 10.0 * np.sin(2 * np.pi * dates.dayofyear / 365.0)
    df = pd.DataFrame({
        "station_id": "s0", "date": dates,
        "obs_tmean_c": truth, "tmean_p50": truth + 1.0,  # uniform +1 warm bias
    })
    g = compute_guardrails(df, "tmean", "obs_tmean_c", "tmean_p50")
    assert abs(g["txx_bias"] - 1.0) < 0.2
    assert abs(g["tnn_bias"] - 1.0) < 0.2


def test_compute_guardrails_precip_wet_day_frequency():
    n_days = 200
    dates = pd.date_range("1990-01-01", periods=n_days, freq="D")
    rng = np.random.default_rng(1)
    obs = np.where(rng.random(n_days) > 0.7, rng.exponential(5, n_days), 0.0)
    pred = obs.copy()  # perfect prediction => zero guardrail bias
    df = pd.DataFrame({"station_id": "s0", "date": dates, "obs_prcp_mm": obs, "precip_best": pred})
    g = compute_guardrails(df, "precip", "obs_prcp_mm", "precip_best")
    assert abs(g["wet_day_freq_bias"]) < 1e-8
    assert abs(g["rx1day_bias"]) < 1e-8


def test_paired_bootstrap_ci_zero_when_models_identical():
    df = _synthetic_oof(bias=1.0, noise=0.3)
    df["tmean_p50_b"] = df["tmean_p50"]
    delta, lo, hi = paired_bootstrap_ci(
        df, "obs_tmean_c", "tmean_p50", "tmean_p50_b",
        metric_fn=lambda err: np.mean(np.abs(err)), n_boot=200, seed=0,
    )
    assert abs(delta) < 1e-8
    assert lo <= 0.0 <= hi


def test_paired_bootstrap_ci_detects_clear_improvement():
    rng = np.random.default_rng(2)
    n = 400
    dates = pd.date_range("1990-01-01", periods=n, freq="D")
    truth = rng.normal(15, 5, n)
    df = pd.DataFrame({
        "station_id": np.repeat([f"s{i}" for i in range(8)], n // 8),
        "date": np.tile(dates[: n // 8], 8),
        "obs_tmean_c": truth,
        "model_a": truth + rng.normal(0, 3.0, n),   # worse model
        "model_b": truth + rng.normal(0, 0.5, n),   # much better model
    })
    delta, lo, hi = paired_bootstrap_ci(
        df, "obs_tmean_c", "model_a", "model_b",
        metric_fn=lambda err: np.mean(np.abs(err)), n_boot=300, seed=0,
    )
    # delta = MAE(a) - MAE(b), should be clearly positive (b is better)
    assert delta > 0
    assert lo > 0  # interval does not span zero


def test_wet_day_guardrail_uses_the_configured_threshold(monkeypatch):
    df = pd.DataFrame({
        "station_id": "s", "date": pd.date_range("1990-01-01", periods=4),
        "obs": [0.0, 0.5, 2.0, 3.0], "pred": [0.5, 0.5, 0.5, 3.0],
    })
    monkeypatch.setattr("downscaling.metrics.PRECIP_OCCURRENCE_MM", 1.0)
    g = compute_guardrails(df, "precip", "obs", "pred")
    assert g["wet_day_freq_bias"] == pytest.approx(0.25 - 0.5)
