"""
Tests for damage_postprocessing_cordex.py

Builds a small synthetic {model}_bc_{scenario}.nc file (same CF-time /
variable-name / units convention cordex_bias_correct.py actually writes:
degC, %, mm/day, "days since 1950-01-01") and runs compute_and_write_one
end-to-end, checking against damage_functions.py directly.
"""
import netCDF4 as nc4
import numpy as np
import pytest

from impacts.damage_functions import carbonate_recession
from impacts.damage_postprocessing_cordex import compute_and_write_one


def _write_fake_cordex_nc(path, n_days=730, n_points=3):
    rng = np.random.default_rng(1)
    precip = rng.uniform(0.0, 20.0, size=(n_days, n_points)).astype("float32")
    tmin   = rng.uniform(-2.0, 10.0, size=(n_days, n_points)).astype("float32")
    tmax   = tmin + rng.uniform(1.0, 8.0, size=(n_days, n_points)).astype("float32")
    rh     = rng.uniform(40.0, 95.0, size=(n_days, n_points)).astype("float32")

    ds = nc4.Dataset(path, mode="w")
    ds.createDimension("time", n_days)
    ds.createDimension("point", n_points)

    time_var = ds.createVariable("time", "f8", ("time",))
    # 2041-01-01 is day 33238 since 1950-01-01 (matches the rcp45/rcp85 file convention)
    time_var[:] = 33238 + np.arange(n_days)
    time_var.units = "days since 1950-01-01"
    time_var.calendar = "proleptic_gregorian"

    for name, data, units in [
        ("tmin", tmin, "degC"), ("tmax", tmax, "degC"),
        ("precip", precip, "mm day-1"), ("rh", rh, "%"),
    ]:
        var = ds.createVariable(name, "f4", ("time", "point"))
        var[:] = data
        var.units = units

    lat_var = ds.createVariable("lat", "f4", ("point",))
    lat_var[:] = np.array([37.39, 37.40, 37.41], dtype="float32")
    lon_var = ds.createVariable("lon", "f4", ("point",))
    lon_var[:] = np.array([25.27, 25.28, 25.29], dtype="float32")
    elev_var = ds.createVariable("elevation_m", "f4", ("point",))
    elev_var[:] = np.array([5.0, 50.0, 100.0], dtype="float32")
    ds.close()
    return precip, tmin, tmax, rh


class TestComputeAndWriteOne:
    def test_output_shapes(self, tmp_path):
        in_path = tmp_path / "FAKE-MODEL_bc_rcp45.nc"
        out_path = tmp_path / "FAKE-MODEL_damage_rcp45.nc"
        _write_fake_cordex_nc(in_path)

        compute_and_write_one(in_path, out_path, marble="naxian")

        in_ds = nc4.Dataset(in_path, mode="r")
        time_var = in_ds.variables["time"]
        dates = nc4.num2date(time_var[:], units=time_var.units, calendar=time_var.calendar)
        in_ds.close()
        expected_n_years = len(np.unique([d.year for d in dates]))

        out = nc4.Dataset(out_path, mode="r")
        try:
            n_years = len(out.dimensions["year"])
            assert n_years == expected_n_years
            assert out.variables["recession_mm_per_year"].shape == (n_years, 3)
            assert out.variables["freeze_thaw_cycles_per_year"].shape == (n_years, 3)
            assert out.variables["salt_crystallization_cycles_per_year"].shape == (n_years, 3)
            assert out.marble == "naxian"
        finally:
            out.close()

    def test_values_match_damage_functions_directly(self, tmp_path):
        in_path = tmp_path / "FAKE-MODEL_bc_rcp45.nc"
        out_path = tmp_path / "FAKE-MODEL_damage_rcp45.nc"
        precip, tmin, tmax, rh = _write_fake_cordex_nc(in_path)

        compute_and_write_one(in_path, out_path, marble="naxian")

        in_ds = nc4.Dataset(in_path, mode="r")
        time_var = in_ds.variables["time"]
        dates = nc4.num2date(time_var[:], units=time_var.units, calendar=time_var.calendar)
        in_ds.close()
        years = np.array([d.year for d in dates])
        unique_years = np.unique(years)
        expected_recession, _ = carbonate_recession(precip, years, unique_years)

        out = nc4.Dataset(out_path, mode="r")
        try:
            assert np.allclose(out.variables["recession_mm_per_year"][:], expected_recession,
                               atol=1e-4)
            assert np.array_equal(out.variables["year"][:], unique_years)
        finally:
            out.close()

    def test_missing_variable_raises(self, tmp_path):
        in_path = tmp_path / "incomplete_bc_rcp45.nc"
        out_path = tmp_path / "incomplete_damage_rcp45.nc"
        ds = nc4.Dataset(in_path, mode="w")
        ds.createDimension("time", 1)
        time_var = ds.createVariable("time", "f8", ("time",))
        time_var[:] = [33238]
        time_var.units = "days since 1950-01-01"
        # tmin/tmax/precip/rh/lat/lon intentionally missing
        ds.close()

        with pytest.raises(KeyError):
            compute_and_write_one(in_path, out_path, marble="naxian")


def _write_360_day_nc(path, n_days, n_points=2, precip_value=2.0):
    ds = nc4.Dataset(path, mode="w")
    ds.createDimension("time", n_days)
    ds.createDimension("point", n_points)
    time_var = ds.createVariable("time", "f8", ("time",))
    # 2097-01-01 in a 360_day calendar, days since 1950-01-01
    time_var[:] = (2097 - 1950) * 360 + np.arange(n_days)
    time_var.units = "days since 1950-01-01"
    time_var.calendar = "360_day"
    for name, value in [("tmin", -1.0), ("tmax", 1.0), ("precip", precip_value), ("rh", 60.0)]:
        var = ds.createVariable(name, "f4", ("time", "point"))
        var[:] = np.full((n_days, n_points), value, dtype="float32")
    for name in ("lat", "lon"):
        var = ds.createVariable(name, "f4", ("point",))
        var[:] = np.arange(n_points, dtype="float32")
    ds.close()


class TestCalendarAndGates:
    def test_partial_360_day_year_is_dropped(self, tmp_path):
        # HadGEM2 rcp45 ends Nov 2099: 330 days of a 360-day year.
        in_path = tmp_path / "HG_bc_rcp45.nc"
        out_path = tmp_path / "HG_damage_rcp45.nc"
        _write_360_day_nc(in_path, n_days=360 * 2 + 330)
        compute_and_write_one(in_path, out_path, marble="naxian")
        out = nc4.Dataset(out_path, mode="r")
        try:
            assert list(out.variables["year"][:]) == [2097, 2098]
            assert np.allclose(out.variables["freeze_thaw_cycles_per_year"][:], 360.0)
        finally:
            out.close()

    def test_drizzle_freezing_days_not_counted(self, tmp_path):
        in_path = tmp_path / "HG_bc_rcp45.nc"
        out_path = tmp_path / "HG_damage_rcp45.nc"
        _write_360_day_nc(in_path, n_days=360, precip_value=0.05)
        compute_and_write_one(in_path, out_path, marble="naxian")
        out = nc4.Dataset(out_path, mode="r")
        try:
            assert np.all(out.variables["freeze_thaw_cycles_per_year"][:] == 0.0)
        finally:
            out.close()

    def test_unknown_marble_raises(self, tmp_path):
        in_path = tmp_path / "HG_bc_rcp45.nc"
        _write_360_day_nc(in_path, n_days=360)
        with pytest.raises(KeyError, match="naxian"):
            compute_and_write_one(in_path, tmp_path / "out.nc", marble="naxain")
        assert not (tmp_path / "out.nc").exists()

    def test_units_follow_index_metadata(self, tmp_path):
        from impacts.damage_functions import INDEX_METADATA
        in_path = tmp_path / "HG_bc_rcp45.nc"
        out_path = tmp_path / "HG_damage_rcp45.nc"
        _write_360_day_nc(in_path, n_days=360)
        compute_and_write_one(in_path, out_path, marble="naxian")
        out = nc4.Dataset(out_path, mode="r")
        try:
            for name, (units, long_name) in INDEX_METADATA.items():
                assert out.variables[name].units == units
                assert out.variables[name].long_name == long_name
        finally:
            out.close()


class TestMainReportsMissingInputs:
    def test_missing_model_exits_non_zero(self, tmp_path, monkeypatch, capsys):
        import impacts.damage_postprocessing_cordex as mod
        bc_dir = tmp_path / "bc"
        bc_dir.mkdir()
        model = mod.CORDEX_ALL_MODELS[0]
        _write_360_day_nc(bc_dir / f"{model}_bc_historical.nc", n_days=360)
        monkeypatch.setattr(mod, "CORDEX_BC_DIR", bc_dir)
        monkeypatch.setattr(mod, "DAMAGE_CORDEX_OUTPUT_DIR", tmp_path / "out")
        monkeypatch.setattr("sys.argv", ["prog", "--model", model])

        with pytest.raises(SystemExit) as exit_info:
            mod.main()
        assert exit_info.value.code not in (0, None)
        printed = capsys.readouterr().out
        assert "rcp45" in printed and "rcp85" in printed
        # the scenario that exists is still processed
        assert (tmp_path / "out" / f"{model}_damage_historical.nc").exists()

    def test_file_without_complete_years_is_a_reported_failure(self, tmp_path, monkeypatch,
                                                              capsys):
        import impacts.damage_postprocessing_cordex as mod
        bc_dir = tmp_path / "bc"
        bc_dir.mkdir()
        model = mod.CORDEX_ALL_MODELS[0]
        _write_360_day_nc(bc_dir / f"{model}_bc_rcp45.nc", n_days=200)   # no complete year
        _write_360_day_nc(bc_dir / f"{model}_bc_rcp85.nc", n_days=360)
        monkeypatch.setattr(mod, "CORDEX_BC_DIR", bc_dir)
        monkeypatch.setattr(mod, "DAMAGE_CORDEX_OUTPUT_DIR", tmp_path / "out")
        monkeypatch.setattr("sys.argv", ["prog", "--model", model, "--scenario", "rcp45"])
        with pytest.raises(SystemExit) as exit_info:
            mod.main()
        assert exit_info.value.code == 1
        assert "no complete year" in capsys.readouterr().out

    def test_no_complete_year_error_names_the_file(self, tmp_path):
        in_path = tmp_path / "HG_bc_rcp45.nc"
        _write_360_day_nc(in_path, n_days=200)
        with pytest.raises(ValueError, match="HG_bc_rcp45.nc"):
            compute_and_write_one(in_path, tmp_path / "out.nc", marble="naxian")

    def test_mixed_bc_reference_warns(self, tmp_path):
        in_path = tmp_path / "HG_bc_rcp45.nc"
        _write_360_day_nc(in_path, n_days=360)
        ds = nc4.Dataset(in_path, mode="r+")
        for name in ("tmin", "tmax", "rh"):
            ds.variables[name].bc_reference = "ref.zarr (modified 2026-10-17T10:00:00Z)"
        ds.variables["precip"].bc_reference = "ref.zarr (modified 2026-06-01T10:00:00Z)"
        ds.close()
        with pytest.warns(UserWarning, match="bc_reference"):
            compute_and_write_one(in_path, tmp_path / "out.nc", marble="naxian")

    def test_all_present_exits_cleanly(self, tmp_path, monkeypatch):
        import impacts.damage_postprocessing_cordex as mod
        bc_dir = tmp_path / "bc"
        bc_dir.mkdir()
        model = mod.CORDEX_ALL_MODELS[0]
        _write_360_day_nc(bc_dir / f"{model}_bc_rcp85.nc", n_days=360)
        monkeypatch.setattr(mod, "CORDEX_BC_DIR", bc_dir)
        monkeypatch.setattr(mod, "DAMAGE_CORDEX_OUTPUT_DIR", tmp_path / "out")
        monkeypatch.setattr("sys.argv", ["prog", "--model", model, "--scenario", "rcp85"])
        mod.main()
        assert (tmp_path / "out" / f"{model}_damage_rcp85.nc").exists()
