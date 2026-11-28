import numpy as np
import pandas as pd
import pytest

from downscaling.train import build_training_df, train_all


def _synthetic_training_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1990-01-01", periods=n, freq="D")
    df = pd.DataFrame({
        "station_id": "s001",
        "date": dates,
        "lat": 38.0,
        "lon": 24.0,
        "elevation_m": 50.0,
        "coast_dist_km": 5.0,
        "is_island": False,
        "similarity_weight": 1.0,
        "tmean_c":  rng.uniform(5, 30, n),
        "tmin_c":   rng.uniform(0, 20, n),
        "tmax_c":   rng.uniform(15, 38, n),
        "rh_pct":   rng.uniform(30, 90, n),
        "prcp_mm":  np.where(rng.random(n) > 0.7, rng.exponential(5, n), 0.0),
        "wdsp_ms":  rng.uniform(0, 15, n),
        "gust_ms":  rng.uniform(0, 25, n),
        "cerra_tmean":  rng.uniform(5, 30, n),
        "cerra_tmin":   rng.uniform(0, 20, n),
        "cerra_tmax":   rng.uniform(15, 38, n),
        "cerra_rh":     rng.uniform(30, 90, n),
        "cerra_precip": np.where(rng.random(n) > 0.7, rng.exponential(5, n), 0.0),
        "cerra_wind":   rng.uniform(0, 15, n),
        "cerra_gust":   rng.uniform(0, 25, n),
    })
    df["month_sin"] = np.sin(2 * np.pi * df["date"].dt.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["date"].dt.month / 12)
    return df


def test_build_training_df_merges_correctly():
    from downscaling.similarity import N_ZONES
    n = 50
    dates = pd.date_range("1990-01-01", periods=n)
    stations = pd.DataFrame({
        "station_id": "s001", "date": dates,
        "lat": 38.0, "lon": 24.0, "elevation_m": 50.0, "name": "",
        "tmean_c": 20.0, "tmin_c": 15.0, "tmax_c": 25.0,
        "rh_pct": 60.0, "prcp_mm": 0.0, "wdsp_ms": 5.0, "gust_ms": np.nan,
    })
    cerra = pd.DataFrame({
        "id": "s001", "date": dates,
        "cerra_tmean": 19.0, "cerra_tmin": 14.0, "cerra_tmax": 24.0,
        "cerra_rh": 58.0, "cerra_precip": 0.0, "cerra_wind": 4.5,
        "cerra_u10": 2.0, "cerra_v10": -3.0, "cerra_gust": np.nan,
    })
    geo = pd.DataFrame({
        "id": ["s001"], "lat": [38.0], "lon": [24.0],
        "elevation_m": [50.0], "coast_dist_km": [10.0], "is_island": [False],
    })
    zone_weights = {k: pd.Series({"s001": 1.0}) for k in range(N_ZONES)}
    station_memberships = pd.DataFrame(
        {f"zone_{k}": [1.0 / N_ZONES] for k in range(N_ZONES)},
        index=pd.Index(["s001"], name="station_id"),
    )

    df = build_training_df(stations, cerra, geo, zone_weights, station_memberships)
    assert len(df) == n
    assert "month_sin" in df.columns
    assert "month_cos" in df.columns
    assert any(c.startswith("zone_weight_") for c in df.columns)


def test_month_encoding_range():
    df = _synthetic_training_df(365)
    assert df["month_sin"].between(-1, 1).all()
    assert df["month_cos"].between(-1, 1).all()


def test_train_all_produces_model_files(tmp_path):
    df = _synthetic_training_df(1200)
    models = train_all(df, tmp_path, fast=True)
    # tmean uses zone models; precip/wind use single models
    assert (tmp_path / "tmean_p50_zone0.txt").exists()
    assert "tmean_p50_zone0" in models


def test_train_all_predictions_correct_shape(tmp_path):
    df = _synthetic_training_df(1200)
    models = train_all(df, tmp_path, fast=True)
    from downscaling.config import VARIABLE_CERRA_FEATURES, VARIABLE_GEO_FEATURES
    booster = models["tmean_p50_zone0"]
    feature_cols = VARIABLE_CERRA_FEATURES["tmean"] + VARIABLE_GEO_FEATURES["tmean"]
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].values
    preds = booster.predict(X)
    assert preds.shape == (1200,)


def test_precip_two_stage_models(tmp_path):
    df = _synthetic_training_df(1200)
    train_all(df, tmp_path, fast=True)
    # precip uses a single non-zone model
    assert (tmp_path / "precip_occ.txt").exists()
    assert (tmp_path / "precip_p50.txt").exists()


def test_retraining_a_variable_removes_its_stale_model_files(tmp_path):
    """Leftover files from an older layout must not survive a retrain."""
    stale = tmp_path / "precip_occ_zone0.txt"
    stale.write_text("stale")
    unrelated = tmp_path / "tmean_p50_zone0.txt"
    unrelated.write_text("keep me")
    from downscaling.train import FEATURE_STAMP_FILE, feature_stamp
    (tmp_path / FEATURE_STAMP_FILE).write_text(feature_stamp())   # same features

    df = _synthetic_training_df(1200)
    train_all(df, tmp_path, vars=["precip"], fast=True)

    assert not stale.exists()
    assert (tmp_path / "precip_occ.txt").exists()
    assert unrelated.read_text() == "keep me"   # other variables untouched


def test_skipped_variable_leaves_no_stale_models(tmp_path):
    """A variable skipped this run must not leave last run's boosters behind,
    or predict_delos would load them alongside this run's models."""
    stale_missing = tmp_path / "rh_p50_zone0.txt"        # target column absent
    stale_short = tmp_path / "gust_p50.txt"              # too few rows
    stale_missing.write_text("stale")
    stale_short.write_text("stale")

    df = _synthetic_training_df(1200).drop(columns=["rh_pct"])
    df.loc[df.index[50:], "gust_ms"] = np.nan
    with pytest.warns(UserWarning, match="no model trained"):
        train_all(df, tmp_path, vars=["rh", "gust"], fast=True)

    assert not stale_missing.exists()
    assert not stale_short.exists()


def test_precip_with_too_few_wet_days_warns(tmp_path):
    df = _synthetic_training_df(1200)
    df["prcp_mm"] = 0.0
    df.loc[df.index[:10], "prcp_mm"] = 5.0
    with pytest.warns(UserWarning, match="wet days"):
        train_all(df, tmp_path, vars=["precip"], fast=True)
    assert (tmp_path / "precip_occ.txt").exists()
    assert not (tmp_path / "precip_mean.txt").exists()


def test_precip_occurrence_uses_the_configured_threshold(tmp_path, monkeypatch):
    df = _synthetic_training_df(1200)
    df["prcp_mm"] = 0.0
    df.loc[df.index[:40], "prcp_mm"] = 5.0
    df.loc[df.index[40:240], "prcp_mm"] = 0.5
    monkeypatch.setattr("downscaling.train.PRECIP_OCCURRENCE_MM", 1.0)
    with pytest.warns(UserWarning, match="40 wet days"):
        train_all(df, tmp_path, vars=["precip"], fast=True)


def test_partial_retrain_refuses_a_model_dir_built_on_other_features(tmp_path):
    """--vars precip beside temperature boosters from older features would mix them."""
    from downscaling.train import FEATURE_STAMP_FILE, feature_stamp
    df = _synthetic_training_df(1200)
    train_all(df, tmp_path, vars=["tmean"], fast=True)
    assert (tmp_path / FEATURE_STAMP_FILE).read_text().strip() == feature_stamp()
    train_all(df, tmp_path, vars=["precip"], fast=True)      # same features: fine

    (tmp_path / FEATURE_STAMP_FILE).write_text("geo-v1 features-00000000")
    with pytest.raises(ValueError, match="retrain all variables"):
        train_all(df, tmp_path, vars=["precip"], fast=True)
    train_all(df, tmp_path, fast=True)                      # a full retrain re-stamps
    assert (tmp_path / FEATURE_STAMP_FILE).read_text().strip() == feature_stamp()


def test_add_derived_features_values():
    """Hand-computed values, including the signs that carry physics."""
    from downscaling.config import MONTHLY_LAPSE_RATES
    from downscaling.train import add_derived_features
    df = pd.DataFrame({
        "date": pd.to_datetime(["1990-03-15", "1990-07-01", "1990-12-31"]),
        "elevation_m": [600.0, 0.0, 50.0],
        "cerra_elev_m": [100.0, 0.0, 250.0],
        "cerra_gust": [12.0, 5.0, 3.0],
        "cerra_wind": [4.0, 0.0, 6.0],
        "cerra_u10": [3.0, 0.0, -2.0],
        "cerra_v10": [-4.0, 1.0, 0.0],
        "dem_eastness": [0.0, 0.0, 1.0],
        "dem_northness": [1.0, 0.0, 0.0],
    })
    add_derived_features(df)
    np.testing.assert_allclose(df["month_sin"], np.sin(2 * np.pi * np.array([3, 7, 12]) / 12))
    np.testing.assert_allclose(df["month_cos"], np.cos(2 * np.pi * np.array([3, 7, 12]) / 12))
    np.testing.assert_allclose(df["delta_elev_m"], [500.0, 0.0, -200.0])
    # 500 m above the CERRA terrain is colder (lapse rates are negative K/km).
    lapse = [MONTHLY_LAPSE_RATES[m] for m in (3, 7, 12)]
    np.testing.assert_allclose(df["lapse_correction_c"], np.array([500.0, 0.0, -200.0]) * lapse / 1000)
    assert df["lapse_correction_c"].iloc[0] < 0 < df["lapse_correction_c"].iloc[2]
    # gust / wind, clipped to [1, 10]; calm CERRA wind gives the neutral 1.
    np.testing.assert_allclose(df["gust_factor_cerra"], [3.0, 1.0, 1.0])
    # A northerly (v < 0) onto a north-facing slope is windward: negative.
    np.testing.assert_allclose(df["wind_terrain_align"], [-4.0, 0.0, -2.0])
