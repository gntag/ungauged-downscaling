"""
Tests for post_processing_cerra_downscaling.py on a synthetic quantile Zarr
(never the real downscaling/output stores).
"""
import numpy as np
import pandas as pd
import pytest
import zarr

import post_processing_cerra_downscaling as pp

_N_DAYS, _N_POINTS = 730, 4


def _write_source(path, with_eqm=True, extra=()):
    dates = pd.date_range("2001-01-01", periods=_N_DAYS, freq="D").as_unit("ns")
    rng = np.random.default_rng(0)
    store = zarr.open(str(path), mode="w")
    store.create_dataset("time", data=dates.asi8, dtype="int64")
    store.create_dataset("lat", data=37.39 + 0.000833 * np.array([0, 0, 1, 1]))
    store.create_dataset("lon", data=25.27 + 0.000833 * np.array([0, 1, 0, 1]))
    store.create_dataset("elevation_m", data=np.array([1.0, 5.0, 9.0, 20.0], "float32"))
    shape = (_N_DAYS, _N_POINTS)
    for name in ("tmean_p50", "tmin_p50", "tmax_p50", "rh_p50", "wind_p50", "gust_p50", *extra):
        store.create_dataset(name, data=rng.uniform(1, 30, shape).astype("float32"))
    store.create_dataset("precip_occurrence_prob", data=rng.uniform(0, 1, shape).astype("float32"))
    store.create_dataset("precip_p50", data=rng.uniform(0.5, 5, shape).astype("float32"))
    store.create_dataset("precip_p90", data=rng.uniform(6, 30, shape).astype("float32"))
    if with_eqm:
        eqm = rng.gamma(0.5, 4.0, shape).astype("float32")
        eqm[10, 2] = np.nan
        store.create_dataset("precip_best_eqm", data=eqm)
    return zarr.open(str(path), mode="r")


class TestProductionEstimates:
    def test_point_product_is_preferred_over_the_blend(self, tmp_path):
        source = _write_source(tmp_path / "src.zarr", extra=("precip_point",))
        daily = pp.write_daily_values(source, tmp_path / "daily.zarr")
        np.testing.assert_array_equal(daily["precip_mm"][:], source["precip_point"][:])
        assert "precip_point" in daily["precip_mm"].attrs["definition"]

    def test_rebuilt_extremes_are_preferred_and_older_stores_fall_back(self, tmp_path):
        source = _write_source(tmp_path / "src.zarr", extra=("tmin_rec_p50", "tmax_rec_p50"))
        daily = pp.write_daily_values(source, tmp_path / "daily.zarr")
        np.testing.assert_array_equal(daily["tmin_c"][:], source["tmin_rec_p50"][:])
        assert daily["tmax_c"].attrs["source"] == "tmax_rec_p50"
        old = _write_source(tmp_path / "old.zarr")
        daily = pp.write_daily_values(old, tmp_path / "daily_old.zarr")
        assert daily["tmin_c"].attrs["source"] == "tmin_p50"

    def test_wind_and_gust_are_the_medians(self, tmp_path):
        source = _write_source(tmp_path / "src.zarr")
        daily = pp.write_daily_values(source, tmp_path / "daily.zarr")
        np.testing.assert_array_equal(daily["gust_ms"][:], source["gust_p50"][:])
        assert daily["wind_ms"].attrs["source"] == "wind_p50"


class TestPrecipDefinition:
    def test_blend_source_keeps_nan(self, tmp_path):
        source = _write_source(tmp_path / "src.zarr")
        daily = pp.write_daily_values(source, tmp_path / "daily.zarr")
        precip = daily["precip_mm"][:]
        assert np.isnan(precip[10, 2])
        assert np.isfinite(np.delete(precip.ravel(), 10 * _N_POINTS + 2)).all()

    def test_blend_source_long_name_names_the_blend(self, tmp_path):
        source = _write_source(tmp_path / "src.zarr")
        daily = pp.write_daily_values(source, tmp_path / "daily.zarr")
        long_name = daily["precip_mm"].attrs["long_name"]
        assert "gamma" not in long_name
        assert "quantile" in long_name.lower() or "blend" in long_name.lower()

    def test_fallback_source_long_name_names_the_gamma_fit(self, tmp_path):
        source = _write_source(tmp_path / "src.zarr", with_eqm=False)
        daily = pp.write_daily_values(source, tmp_path / "daily.zarr")
        assert "gamma" in daily["precip_mm"].attrs["long_name"]
        expected = (source["precip_occurrence_prob"][:]
                    * pp._gamma_conditional_mean(source["precip_p50"][:],
                                                 source["precip_p90"][:]))
        assert np.allclose(daily["precip_mm"][:], expected)

    def test_plots_tolerate_missing_precip_days(self, tmp_path):
        source = _write_source(tmp_path / "src.zarr")
        daily = pp.write_daily_values(source, tmp_path / "daily.zarr")
        pp.write_plots(daily, tmp_path / "plots")
        summary = pd.read_csv(tmp_path / "plots" / "post_processing_plot_summary.csv")
        assert np.isfinite(summary[["min", "mean", "max"]].to_numpy()).all()


class TestDaysAbove:
    def test_missing_days_do_not_count_as_below_threshold(self):
        # 365-day year, every finite day above the threshold, half the days missing
        values = np.full((365, 2), 30.0)
        values[::2, 0] = np.nan
        years = np.full(365, 2001)
        out = pp.average_annual_days_above(values, years, np.array([2001]), 20.0)
        assert out[0] == pytest.approx(365.0)
        assert out[1] == 365.0

    def test_without_nan_it_is_a_plain_count(self):
        values = np.array([[1.0], [30.0], [30.0], [2.0]])
        years = np.array([2001, 2001, 2002, 2002])
        out = pp.average_annual_days_above(values, years, np.array([2001, 2002]), 20.0)
        assert out[0] == 1.0


class TestModes:
    @pytest.mark.parametrize("mode", ["daily", "plots", "both", " Both "])
    def test_valid_modes(self, mode):
        assert pp.normalize_mode(mode) == mode.strip().lower()

    def test_legacy_alias_is_rejected(self):
        with pytest.raises(ValueError):
            pp.normalize_mode("daily_values")
