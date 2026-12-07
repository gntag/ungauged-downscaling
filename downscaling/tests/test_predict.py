import numpy as np
import pandas as pd
import pytest
import zarr

from downscaling.predict import predict_delos


def _make_cerra_delos(n_points=10, n_days=30):
    dates = pd.date_range("1990-01-01", periods=n_days)
    rows = []
    rng = np.random.default_rng(1)
    for pid in range(n_points):
        for d in dates:
            rows.append({
                "id": pid, "date": d,
                "cerra_tmean": rng.uniform(10, 25),
                "cerra_tmin":  rng.uniform(5, 15),
                "cerra_tmax":  rng.uniform(20, 35),
                "cerra_rh":    rng.uniform(40, 90),
                "cerra_precip": max(0, rng.normal(1, 2)),
                "cerra_wind":  rng.uniform(1, 10),
                "cerra_gust":  rng.uniform(5, 20),
            })
    return pd.DataFrame(rows)


def _make_delos_geo(n_points=10):
    return pd.DataFrame({
        "id": range(n_points),
        "lat": np.linspace(37.40, 37.42, n_points),
        "lon": np.linspace(25.27, 25.28, n_points),
        "elevation_m": np.zeros(n_points),
        "coast_dist_km": np.full(n_points, 0.3),
        "is_island": True,
    })


def _train_minimal_models(tmp_path, n_points=10, n_days=30):
    """
    Train tiny models on synthetic data so predict_delos has something to load.

    Goes through train.build_training_df -- the real training path -- so the
    derived features (delta_elev_m, lapse_correction_c, gust_factor_cerra,
    wind_terrain_align, month encoding) match what predict_delos builds.
    """
    from downscaling.similarity import N_ZONES
    from downscaling.train import build_training_df, train_all
    rng = np.random.default_rng(2)
    n = 1200   # above train._MIN_ROWS, or no model is trained at all
    dates = pd.date_range("1990-01-01", periods=n)
    stations = pd.DataFrame({
        "station_id": "s001", "date": dates,
        "lat": 38.0, "lon": 24.0, "elevation_m": 50.0, "name": "s001",
        "tmean_c": rng.uniform(5, 30, n),
        "tmin_c":  rng.uniform(0, 20, n),
        "tmax_c":  rng.uniform(15, 38, n),
        "rh_pct":  rng.uniform(30, 90, n),
        "prcp_mm": np.where(rng.random(n) > 0.7, rng.exponential(5, n), 0.0),
        "wdsp_ms": rng.uniform(0, 15, n),
        "gust_ms": rng.uniform(0, 25, n),
    })
    # Same CERRA columns _make_cerra_delos provides at prediction time.
    cerra = pd.DataFrame({
        "id": "s001", "date": dates,
        "cerra_tmean":  rng.uniform(5, 30, n),
        "cerra_tmin":   rng.uniform(0, 20, n),
        "cerra_tmax":   rng.uniform(15, 38, n),
        "cerra_rh":     rng.uniform(30, 90, n),
        "cerra_precip": np.where(rng.random(n) > 0.7, rng.exponential(5, n), 0.0),
        "cerra_wind":   rng.uniform(0, 15, n),
        "cerra_gust":   rng.uniform(0, 25, n),
    })
    # Same geo columns _make_delos_geo provides.
    geo = pd.DataFrame({
        "id": ["s001"], "lat": [38.0], "lon": [24.0], "elevation_m": [50.0],
        "coast_dist_km": [5.0], "is_island": [False],
    })
    zone_weights = {k: pd.Series({"s001": 1.0}) for k in range(N_ZONES)}
    memberships = pd.DataFrame(
        {f"zone_{k}": [1.0 / N_ZONES] for k in range(N_ZONES)},
        index=pd.Index(["s001"], name="station_id"),
    )
    df = build_training_df(stations, cerra, geo, zone_weights, memberships)
    train_all(df, tmp_path / "models", fast=True)
    return tmp_path / "models"


@pytest.fixture
def zarr_output(tmp_path):
    n_points, n_days = 10, 30
    model_dir = _train_minimal_models(tmp_path, n_points, n_days)
    cerra = _make_cerra_delos(n_points, n_days)
    geo = _make_delos_geo(n_points)
    out = tmp_path / "out.zarr"
    predict_delos(cerra, geo, model_dir, out)
    return zarr.open(str(out), mode="r")


def test_output_zarr_has_required_variables(zarr_output):
    keys = list(zarr_output.keys())
    assert "tmean_p50" in keys
    assert "tmin_p50" in keys
    assert "tmax_p50" in keys
    assert "precip_p50" in keys
    assert "precip_occurrence_prob" in keys


def test_output_zarr_has_coords(zarr_output):
    assert "time" in zarr_output
    np.testing.assert_allclose(zarr_output["lon"][:], _make_delos_geo()["lon"])
    np.testing.assert_allclose(zarr_output["lat"][:], _make_delos_geo()["lat"])


def test_rh_clipped_to_valid_range(zarr_output):
    if "rh_p50" not in zarr_output:
        pytest.skip("rh model not trained")
    rh = zarr_output["rh_p50"][:]
    assert np.all(rh >= 0)
    assert np.all(rh <= 100)


def test_tmin_le_tmean_le_tmax(zarr_output):
    tmin = zarr_output["tmin_p50"][:]
    tmean = zarr_output["tmean_p50"][:]
    tmax = zarr_output["tmax_p50"][:]
    assert np.all(tmin <= tmean + 0.01)
    assert np.all(tmean <= tmax + 0.01)


def test_precip_nonnegative(zarr_output):
    precip = zarr_output["precip_p50"][:]
    assert np.all(precip >= 0)


def test_time_written_as_nanoseconds(zarr_output):
    """time must be ns since epoch whatever resolution pandas holds the index in."""
    time = pd.to_datetime(zarr_output["time"][:], unit="ns")
    assert time[0] == pd.Timestamp("1990-01-01")


def test_unreadable_booster_raises_with_its_name(tmp_path):
    """An unreadable booster (e.g. emptied by a crash mid-write) must stop the
    run, not silently drop its zone out of the ensemble."""
    from downscaling.predict import load_models
    model_dir = _train_minimal_models(tmp_path)
    (model_dir / "tmean_p50_zone1.txt").write_text("")
    with pytest.raises(RuntimeError, match="tmean_p50_zone1.txt"):
        load_models(model_dir)


def test_pooled_precip_model_wins_over_legacy_zone_files(tmp_path):
    """
    Leftover precip_*_zone*.txt files (an old layout train_all no longer
    writes) must never be used: precipitation is the pooled model.
    """
    import shutil
    model_dir = _train_minimal_models(tmp_path)
    # Plant "legacy" zone files: copies of an unrelated model, so using them
    # would change precip_occurrence_prob.
    for k in range(4):
        shutil.copy(model_dir / "tmean_p50_zone0.txt", model_dir / f"precip_occ_zone{k}.txt")

    cerra, geo = _make_cerra_delos(), _make_delos_geo()
    predict_delos(cerra, geo, model_dir, tmp_path / "out.zarr")
    occ = zarr.open(str(tmp_path / "out.zarr"), mode="r")["precip_occurrence_prob"][:]
    assert np.all((occ >= 0) & (occ <= 1))
    # tmean-like values (5-30) clipped to [0, 1] would be all 1.0
    assert not np.all(occ == 1.0)


@pytest.mark.parametrize("stamp", [None, "geo-v1 features-00000000"], ids=["missing", "old"])
def test_load_models_refuses_boosters_built_on_other_features(tmp_path, stamp):
    """Boosters trained on another feature definition must not be mixed in."""
    from downscaling.predict import load_models
    from downscaling.train import FEATURE_STAMP_FILE
    model_dir = _train_minimal_models(tmp_path)
    load_models(model_dir)                                  # current stamp: accepted
    if stamp is None:
        (model_dir / FEATURE_STAMP_FILE).unlink()
    else:
        (model_dir / FEATURE_STAMP_FILE).write_text(stamp)
    with pytest.raises(RuntimeError, match="retrain all variables"):
        load_models(model_dir)


def test_calibration_adds_the_point_product_and_writes_realisations(tmp_path):
    """With the out-of-fold calibration, the store gains precip_point (the
    calibrated median of the store's own distribution inputs) and a separate
    time x point x member store of realisations."""
    from downscaling import precip_distribution as pdist
    model_dir = _train_minimal_models(tmp_path)
    levels = np.linspace(0, 1, 11)
    cal = pdist.Calibration(np.array([0.0, 1.0]), np.array([0.05, 0.95]), pdist.TailParams(0.1, 0.5),
                            pdist.LevelMap(levels, levels), 0.5)
    out, real = tmp_path / "out.zarr", tmp_path / "real.zarr"
    predict_delos(_make_cerra_delos(), _make_delos_geo(), model_dir, out,
                  precip_calibration=cal, realisations_path=real, n_realisations=5)
    store = zarr.open(str(out), mode="r")
    n_t, n_p = store["tmean_p50"].shape
    wet_q = np.stack([store[c][:].ravel() for c in pdist.WET_COLUMNS], axis=1)
    expected = pdist.point(cal, store["precip_occurrence_prob"][:].ravel(), wet_q).reshape(n_t, n_p)
    np.testing.assert_allclose(store["precip_point"][:], expected, rtol=1e-6)

    members = zarr.open(str(real), mode="r")
    assert members["precip"].shape == (n_t, n_p, 5)
    assert np.all(members["precip"][:] >= 0)
    np.testing.assert_array_equal(members["time"][:], store["time"][:])
    assert members.attrs["phi"] == 0.5


def test_without_calibration_there_is_no_point_product(zarr_output):
    assert "precip_point" not in zarr_output
