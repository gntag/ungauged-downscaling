"""
Tests for damage_postprocessing.py

Builds a small synthetic delos_downscaled_daily.zarr-shaped store on disk
(same variable names post_processing_cerra_downscaling.py actually writes:
time/lon/lat/elevation_m/precip_mm/tmin_c/tmax_c/rh_pct) and runs
compute_and_write end-to-end, checking the output Zarr against the same
values damage_functions.py produces directly.
"""
import numpy as np
import pandas as pd
import pytest
import zarr

from impacts.damage_functions import MARBLE_CONSTANTS, carbonate_recession
from impacts.damage_postprocessing import compute_and_write


def _write_fake_daily_zarr(path, n_days=730, n_points=3):
    # Force ns resolution explicitly: pandas >= 2.2 can default date_range to
    # coarser units (e.g. datetime64[us]), and .asi8 returns ints in whatever
    # unit the index actually holds -- not always nanoseconds. compute_and_write
    # (like the real pipeline's predict.py) assumes "time" is ns-since-epoch.
    dates = pd.date_range("2000-01-01", periods=n_days, freq="D").as_unit("ns")
    rng = np.random.default_rng(0)

    precip_mm = rng.uniform(0.0, 20.0, size=(n_days, n_points)).astype("float32")
    tmin_c    = rng.uniform(-2.0, 10.0, size=(n_days, n_points)).astype("float32")
    tmax_c    = tmin_c + rng.uniform(1.0, 8.0, size=(n_days, n_points)).astype("float32")
    rh_pct    = rng.uniform(40.0, 95.0, size=(n_days, n_points)).astype("float32")

    store = zarr.open(str(path), mode="w")
    store.create_dataset("time", data=dates.asi8, dtype="int64")
    store.create_dataset("lon", data=np.array([25.27, 25.28, 25.29]), dtype="float64")
    store.create_dataset("lat", data=np.array([37.39, 37.40, 37.41]), dtype="float64")
    store.create_dataset("elevation_m", data=np.array([5.0, 50.0, 100.0], dtype="float32"))
    store.create_dataset("precip_mm", data=precip_mm, chunks=(365, n_points))
    store.create_dataset("tmin_c", data=tmin_c, chunks=(365, n_points))
    store.create_dataset("tmax_c", data=tmax_c, chunks=(365, n_points))
    store.create_dataset("rh_pct", data=rh_pct, chunks=(365, n_points))
    return dates, precip_mm, tmin_c, tmax_c, rh_pct


class TestComputeAndWrite:
    def test_output_shapes_and_coords(self, tmp_path):
        daily_path = tmp_path / "fake_daily.zarr"
        out_path = tmp_path / "damage_indices.zarr"
        dates, *_ = _write_fake_daily_zarr(daily_path)

        compute_and_write(daily_path, out_path, marble="naxian")

        out = zarr.open(str(out_path), mode="r")
        n_years = len(np.unique(dates.year))
        assert out["year"].shape == (n_years,)
        assert out["recession_mm_per_year"].shape == (n_years, 3)
        assert out["recession_cumulative_mm"].shape == (n_years, 3)
        assert out["freeze_thaw_cycles_per_year"].shape == (n_years, 3)
        assert out["salt_crystallization_cycles_per_year"].shape == (n_years, 3)
        assert out["lon"].shape == (3,)
        assert out["elevation_m"].shape == (3,)

    def test_values_match_damage_functions_directly(self, tmp_path):
        daily_path = tmp_path / "fake_daily.zarr"
        out_path = tmp_path / "damage_indices.zarr"
        dates, precip_mm, tmin_c, tmax_c, rh_pct = _write_fake_daily_zarr(daily_path)

        compute_and_write(daily_path, out_path, marble="naxian")
        out = zarr.open(str(out_path), mode="r")

        years = dates.year.to_numpy()
        unique_years = np.unique(years)
        expected_recession, expected_cumulative = carbonate_recession(
            precip_mm, years, unique_years
        )

        assert np.allclose(out["recession_mm_per_year"][:], expected_recession, atol=1e-4)
        assert np.allclose(out["recession_cumulative_mm"][:], expected_cumulative, atol=1e-4)
        assert np.array_equal(out["year"][:], unique_years)

    def test_marble_metadata_attached(self, tmp_path):
        daily_path = tmp_path / "fake_daily.zarr"
        out_path = tmp_path / "damage_indices.zarr"
        _write_fake_daily_zarr(daily_path)

        compute_and_write(daily_path, out_path, marble="naxian")
        out = zarr.open(str(out_path), mode="r")

        assert out.attrs["marble"] == "naxian"
        assert out.attrs["marble_constants"] == MARBLE_CONSTANTS["naxian"]
        assert out.attrs["source_zarr"] == str(daily_path)

    def test_missing_required_variable_raises(self, tmp_path):
        daily_path = tmp_path / "incomplete_daily.zarr"
        out_path = tmp_path / "damage_indices.zarr"
        store = zarr.open(str(daily_path), mode="w")
        store.create_dataset("time", data=np.array([0], dtype="int64"))
        # precip_mm/tmin_c/tmax_c/rh_pct/lon/lat intentionally missing

        with pytest.raises(KeyError):
            compute_and_write(daily_path, out_path, marble="naxian")


class TestStoreContract:
    def test_xarray_opens_written_store(self, tmp_path):
        import xarray as xr
        daily_path = tmp_path / "fake_daily.zarr"
        out_path = tmp_path / "damage_indices.zarr"
        dates, *_ = _write_fake_daily_zarr(daily_path)
        compute_and_write(daily_path, out_path, marble="naxian")

        ds = xr.open_zarr(str(out_path), consolidated=False)
        assert ds["recession_mm_per_year"].dims == ("year", "point")
        assert ds["lon"].dims == ("point",) and ds["lat"].dims == ("point",)
        assert list(ds["year"].values) == sorted(set(dates.year))
        ds.close()

    def test_unknown_marble_raises(self, tmp_path):
        daily_path = tmp_path / "fake_daily.zarr"
        _write_fake_daily_zarr(daily_path)
        with pytest.raises(KeyError, match="naxian"):
            compute_and_write(daily_path, tmp_path / "out.zarr", marble="naxain")
        assert not (tmp_path / "out.zarr").exists()

    def test_drizzle_freezing_days_not_counted(self, tmp_path):
        # The production blend never reaches exactly 0 mm; the gate must use the
        # wet-day threshold (config.PRECIP_OCCURRENCE_MM), not "> 0".
        daily_path = tmp_path / "drizzle_daily.zarr"
        out_path = tmp_path / "damage_indices.zarr"
        n_days, n_points = 365, 3
        dates = pd.date_range("2001-01-01", periods=n_days, freq="D").as_unit("ns")
        store = zarr.open(str(daily_path), mode="w")
        store.create_dataset("time", data=dates.asi8, dtype="int64")
        store.create_dataset("lon", data=np.array([25.27, 25.28, 25.29]))
        store.create_dataset("lat", data=np.array([37.39, 37.40, 37.41]))
        store.create_dataset("precip_mm", data=np.full((n_days, n_points), 0.05, "float32"))
        store.create_dataset("tmin_c", data=np.full((n_days, n_points), -1.0, "float32"))
        store.create_dataset("tmax_c", data=np.full((n_days, n_points), 1.0, "float32"))
        store.create_dataset("rh_pct", data=np.full((n_days, n_points), 60.0, "float32"))

        compute_and_write(daily_path, out_path, marble="naxian")
        out = zarr.open(str(out_path), mode="r")
        assert np.all(out["freeze_thaw_cycles_per_year"][:] == 0.0)

    def test_point_product_without_realisations_raises(self, tmp_path):
        # precip_mm of the production daily store is a daily median: too few wet
        # days and no extremes, so it must not drive recession or freeze-thaw.
        daily_path = tmp_path / "fake_daily.zarr"
        _write_fake_daily_zarr(daily_path)
        zarr.open(str(daily_path), mode="r+")["precip_mm"].attrs["definition"] = (
            "precip_point = median of the out-of-fold-calibrated hurdle distribution")
        with pytest.raises(ValueError, match="realisations"):
            compute_and_write(daily_path, tmp_path / "out.zarr", marble="naxian")

    def test_units_follow_index_metadata(self, tmp_path):
        from impacts.damage_functions import INDEX_METADATA
        daily_path = tmp_path / "fake_daily.zarr"
        out_path = tmp_path / "damage_indices.zarr"
        _write_fake_daily_zarr(daily_path)
        compute_and_write(daily_path, out_path, marble="naxian")
        out = zarr.open(str(out_path), mode="r")
        for name, (units, long_name) in INDEX_METADATA.items():
            assert out[name].attrs["units"] == units
            assert out[name].attrs["long_name"] == long_name


def _write_fake_realisations(path, dates, n_points=3, n_members=4):
    rng = np.random.default_rng(1)
    precip = rng.gamma(0.3, 6.0, size=(len(dates), n_points, n_members)).astype("float32")
    store = zarr.open(str(path), mode="w")
    store.create_dataset("time", data=dates.asi8, dtype="int64")
    store.create_dataset("precip", data=precip, chunks=(365, n_points, n_members))
    return precip


class TestRealisations:
    def test_indices_are_member_means_and_members_are_stored(self, tmp_path):
        from impacts.damage_functions import PRECIP_INDICES, compute_damage_indices
        daily_path, real_path = tmp_path / "daily.zarr", tmp_path / "real.zarr"
        out_path = tmp_path / "damage.zarr"
        dates, _, tmin_c, tmax_c, rh_pct = _write_fake_daily_zarr(daily_path)
        precip = _write_fake_realisations(real_path, dates)

        compute_and_write(daily_path, out_path, marble="naxian", realisations_path=real_path)
        out = zarr.open(str(out_path), mode="r")

        years = dates.year.to_numpy()
        per_member = [compute_damage_indices(tmin_c, tmax_c, precip[:, :, m], rh_pct, years,
                                             wet_day_mm=0.1)
                      for m in range(precip.shape[2])]
        for name in PRECIP_INDICES:
            members = np.stack([d[name] for d in per_member], axis=-1)
            assert out[f"{name}_members"].shape == members.shape
            assert np.allclose(out[f"{name}_members"][:], members, atol=1e-4)
            assert np.allclose(out[name][:], members.mean(axis=-1), atol=1e-4)
        assert np.allclose(out["salt_crystallization_cycles_per_year"][:],
                           per_member[0]["salt_crystallization_cycles_per_year"])
        assert out.attrs["precip_source"]["n_members"] == precip.shape[2]

    def test_xarray_opens_member_arrays(self, tmp_path):
        import xarray as xr
        daily_path, real_path = tmp_path / "daily.zarr", tmp_path / "real.zarr"
        dates, *_ = _write_fake_daily_zarr(daily_path)
        _write_fake_realisations(real_path, dates)
        compute_and_write(daily_path, tmp_path / "damage.zarr", marble="naxian",
                          realisations_path=real_path)
        ds = xr.open_zarr(str(tmp_path / "damage.zarr"), consolidated=False)
        assert ds["recession_mm_per_year_members"].dims == ("year", "point", "member")
        ds.close()

    def test_realisations_on_other_days_raise(self, tmp_path):
        daily_path, real_path = tmp_path / "daily.zarr", tmp_path / "real.zarr"
        dates, *_ = _write_fake_daily_zarr(daily_path)
        _write_fake_realisations(real_path, dates + pd.Timedelta(days=1))
        with pytest.raises(ValueError, match="days"):
            compute_and_write(daily_path, tmp_path / "damage.zarr", marble="naxian",
                              realisations_path=real_path)
