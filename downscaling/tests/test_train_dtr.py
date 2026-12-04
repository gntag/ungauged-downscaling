"""
Diurnal temperature range (AGENTS.md §6, after Lange 2019, ISIMIP3BASD):
models for tmean, DTR = tmax − tmin and skew = (tmean − tmin) / DTR, each a
residual over CERRA's own value (DTR in log space, skew in logit space), and
tmin / tmax reconstructed from them, so the ordering holds by construction.

Run:  pytest downscaling/tests/test_train_dtr.py -q
"""

import numpy as np
import pandas as pd
import pytest

from downscaling import train
from downscaling.predict import predict_rows, reconstruct_extremes
from downscaling.train import add_derived_features, add_target_columns, train_all


def test_reconstruction_recovers_tmin_and_tmax_exactly():
    rng = np.random.default_rng(0)
    tmin = rng.uniform(-10, 25, 1000)
    tmax = tmin + rng.uniform(0.5, 20, 1000)
    tmean = tmin + rng.uniform(0, 1, 1000) * (tmax - tmin)
    dtr, skew = tmax - tmin, (tmean - tmin) / (tmax - tmin)
    got_min, got_max = reconstruct_extremes(tmean, dtr, skew)
    np.testing.assert_allclose(got_min, tmin, atol=1e-9)
    np.testing.assert_allclose(got_max, tmax, atol=1e-9)


def test_reconstruction_never_breaks_the_ordering():
    rng = np.random.default_rng(1)
    tmean = rng.normal(15, 8, 5000)
    tmin, tmax = reconstruct_extremes(tmean, rng.uniform(0, 25, 5000), rng.uniform(0, 1, 5000))
    assert (tmin <= tmean + 1e-12).all() and (tmean <= tmax + 1e-12).all()


def test_derived_cerra_range_and_skew():
    df = pd.DataFrame({"date": pd.to_datetime(["1990-01-01"] * 3), "elevation_m": 10.0,
                       "cerra_tmean": [10.0, 20.0, 5.0], "cerra_tmin": [6.0, 19.9, 5.0],
                       "cerra_tmax": [16.0, 20.1, 5.0]})
    add_derived_features(df)
    np.testing.assert_allclose(df["cerra_dtr"], [10.0, 0.5, 0.5])          # floored at MIN_DTR_C
    assert ((df["cerra_skew"] >= 0.02) & (df["cerra_skew"] <= 0.98)).all()
    assert df["cerra_skew"].iloc[0] == pytest.approx(0.4)


def test_target_columns_and_midpoint_stations():
    dates = pd.date_range("1990-01-01", periods=100)
    a = pd.DataFrame({"station_id": "a", "date": dates, "tmin_c": 10.0, "tmax_c": 20.0, "tmean_c": 14.0})
    mid = pd.DataFrame({"station_id": "m", "date": dates, "tmin_c": 10.0, "tmax_c": 20.0, "tmean_c": 15.0})
    df = pd.concat([a, mid], ignore_index=True)
    add_target_columns(df)
    assert (df.loc[df.station_id == "a", "dtr_c"] == 10.0).all()
    np.testing.assert_allclose(df.loc[df.station_id == "a", "skew_frac"], 0.4)
    # a station reporting tmean as the tmin/tmax midpoint carries no skew information
    assert df.loc[df.station_id == "m", "skew_frac"].isna().all()
    assert df.loc[df.station_id == "m", "dtr_c"].notna().all()


def _rows(n_folds=4, n=400, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for f in range(n_folds):
        cmin = rng.uniform(0, 15, n)
        cdtr = rng.uniform(3, 12, n)
        cskew = rng.uniform(0.3, 0.7, n)
        cmean = cmin + cskew * cdtr
        frames.append(pd.DataFrame({
            "station_id": f"s{f}", "date": pd.date_range("1990-01-01", periods=n), "spatial_fold": f,
            "lat": 38.0, "lon": 24.0, "elevation_m": 50.0, "coast_dist_km": 5.0, "is_island": False,
            "cerra_tmin": cmin, "cerra_tmax": cmin + cdtr, "cerra_tmean": cmean,
            "cerra_wind": 4.0, "cerra_rh": 60.0, "cerra_precip": 0.0, "cerra_u10": 1.0, "cerra_v10": 1.0,
            # truth: the same mean, a 1.5x wider range, the same skew
            "tmean_c": cmean, "tmin_c": cmean - cskew * 1.5 * cdtr, "tmax_c": cmean + (1 - cskew) * 1.5 * cdtr,
        }))
    df = pd.concat(frames, ignore_index=True)
    add_derived_features(df)
    add_target_columns(df)
    for k in range(train.N_ZONES):
        df[f"zone_weight_{k}"] = 1.0
    return df


def test_dtr_and_skew_models_reconstruct_wider_extremes(tmp_path):
    df = _rows()
    models = train_all(df, tmp_path, vars=["tmean", "dtr", "skew"], fast=True)
    assert not any(name.startswith(("dtr_p10", "dtr_p90", "skew_p10", "skew_p90")) for name in models)
    new = df.head(5).copy()
    new["cerra_tmin"] -= 10.0                 # a range far wider than any in training
    add_derived_features(new)
    preds = predict_rows(new, None, models)
    np.testing.assert_allclose(preds["dtr_p50"], 1.5 * new["cerra_dtr"], rtol=1e-3)
    np.testing.assert_allclose(preds["skew_p50"], new["cerra_skew"], atol=1e-3)
    tmin, tmax = reconstruct_extremes(preds["tmean_p50"], preds["dtr_p50"], preds["skew_p50"])
    np.testing.assert_allclose(preds["tmin_rec_p50"], tmin, rtol=1e-6)
    np.testing.assert_allclose(preds["tmax_rec_p50"], tmax, rtol=1e-6)
    assert (preds["tmin_rec_p50"] <= preds["tmean_p50"]).all()
    assert (preds["tmean_p50"] <= preds["tmax_rec_p50"]).all()
