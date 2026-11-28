"""Tests for projections/ba_postprocessing.py (Thornthwaite PET, year filter, R99p)."""
import math

import numpy as np
import pytest
import xarray as xr

from conftest import write_cordex_nc

import projections.ba_postprocessing as ba

_LAT = 37.4


def _fao56_daylight(lat_deg, doy):
    """Scalar FAO-56 day length (eqs. 24, 25, 34), written independently."""
    decl = 0.409 * math.sin(2 * math.pi * doy / 365 - 1.39)
    ws = math.acos(-math.tan(math.radians(lat_deg)) * math.tan(decl))
    return 24 / math.pi * ws


class TestDaylightHours:
    def test_equator_is_twelve_hours(self):
        assert np.allclose(ba.daylight_hours(0.0, np.arange(1, 366)), 12.0)

    def test_hemispheres_sum_to_24(self):
        doy = np.arange(1, 366)
        assert np.allclose(ba.daylight_hours(37.4, doy) + ba.daylight_hours(-37.4, doy), 24.0)

    def test_delos_solstices(self):
        # 37.4 N: ~14.6 h at the June solstice, ~9.4 h at the December solstice
        assert ba.daylight_hours(_LAT, 172) == pytest.approx(14.580, abs=1e-3)
        assert ba.daylight_hours(_LAT, 355) == pytest.approx(9.420, abs=1e-3)

    def test_per_point_latitudes(self):
        out = ba.daylight_hours(np.array([0.0, _LAT]), np.array([[172], [172]]))
        assert out.shape == (2, 2)
        assert np.allclose(out[:, 0], 12.0)


class TestThornthwaite:
    def test_july_hand_example(self):
        # T = 20 C in every month: i = 4**1.514 = 8.15678, I = 97.8814,
        # a = 2.140748, uncorrected PET = 16 (200 / I)**a = 73.868 mm.
        # July at 37.4 N: mean day length 14.2836 h over DOY 182-212, 31 days,
        # so PET = 73.868 * (14.2836 / 12) * (31 / 30) = 90.857 mm.
        t_m = np.full((12, 1), 20.0)
        L = np.full((12, 1), 12.0)
        L[6] = 14.283640
        n_days = np.full((12, 1), 30.0)
        n_days[6] = 31.0
        pet = ba.thornthwaite_pet(t_m, L, n_days)
        assert pet[6, 0] == pytest.approx(90.8565, abs=1e-3)
        assert pet[0, 0] == pytest.approx(73.8683, abs=1e-3)   # L = 12 h, N = 30: no correction

    def test_cold_months_have_zero_pet(self):
        t_m = np.array([[-2.0], [0.0]] + [[15.0]] * 10)
        pet = ba.thornthwaite_pet(t_m, np.full((12, 1), 12.0), np.full((12, 1), 30.0))
        assert pet[0, 0] == 0.0 and pet[1, 0] == 0.0 and pet[2, 0] > 0.0

    def test_annual_pet_on_a_gregorian_year(self, tmp_path):
        path = tmp_path / "m_bc_historical.nc"
        write_cordex_nc(path, 2001, 2001, "standard", n_points=1)
        with xr.open_dataset(path, decode_times=ba._TIME_CODER) as ds:
            ds = ds.load()
        ds["tmean"][:] = 20.0
        ds["lat"][:] = _LAT
        pet = ba.compute_annual_pet(ds, [2001])

        starts = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366]
        expected = 0.0
        for m in range(12):
            days = range(starts[m], starts[m + 1])
            L = np.mean([_fao56_daylight(_LAT, j) for j in days])
            expected += 73.868295 * (L / 12) * (len(days) / 30)
        assert pet.shape == (1, 1)
        assert pet[0, 0] == pytest.approx(expected, rel=1e-5)

    def test_360_day_months_use_30_days(self, tmp_path):
        path = tmp_path / "hg_bc_historical.nc"
        write_cordex_nc(path, 2001, 2001, "360_day", n_points=1)
        with xr.open_dataset(path, decode_times=ba._TIME_CODER) as ds:
            ds = ds.load()
        ds["tmean"][:] = 20.0
        ds["lat"][:] = 0.0          # 12 h every day: only N/30 could change PET
        pet = ba.compute_annual_pet(ds, [2001])
        assert pet[0, 0] == pytest.approx(12 * 73.868295, rel=1e-5)

    def test_aridity_index_is_p_over_corrected_pet(self, tmp_path):
        path = tmp_path / "m_bc_historical.nc"
        write_cordex_nc(path, 2001, 2001, "standard", n_points=2)
        with xr.open_dataset(path, decode_times=ba._TIME_CODER) as ds:
            ds = ds.load()
        ai = ba.compute_annual_ai(ds, [2001])
        p = ds["precip"].values.sum(axis=0)
        assert np.allclose(ai[0], p / ba.compute_annual_pet(ds, [2001])[0])


_GREG, _HG = "FAKE-GREG", "MOHC-HadGEM2-ES_SMHI-RCA4"


@pytest.fixture
def members(tmp_path):
    """One Gregorian member and one 360-day member whose rcp45 ends 30 days short."""
    bc = tmp_path / "bc"
    bc.mkdir()
    for name, cal, seed in [(_GREG, "standard", 0), (_HG, "360_day", 10)]:
        last = 2099 if cal == "360_day" else 2100
        write_cordex_nc(bc / f"{name}_bc_historical.nc", 1985, 2005, cal, n_points=2, seed=seed)
        write_cordex_nc(bc / f"{name}_bc_rcp45.nc", 2041, last, cal, n_points=2, seed=seed + 1,
                        drop_last_days=30 if cal == "360_day" else 0)
        write_cordex_nc(bc / f"{name}_bc_rcp85.nc", 2041, last, cal, n_points=2, seed=seed + 2)
    return bc


def _open(bc, member, scen):
    return xr.open_dataset(bc / f"{member}_bc_{scen}.nc", decode_times=ba._TIME_CODER)


class TestPeriodStats:
    def test_r99p_days_uses_each_members_historical_threshold(self, members):
        vcfg = {"varname": "precip", "stat_type": "r99p_days"}
        got = ba._period_stats(vcfg, [_GREG, _HG], str(members))

        thresholds = {}
        for m in (_GREG, _HG):
            with _open(members, m, "historical") as ds:
                thresholds[m] = ba.compute_r99p_threshold(ds, list(range(1985, 2006)))
        expected_years = {(_GREG, "rcp45"): range(2081, 2101), (_HG, "rcp45"): range(2081, 2099),
                          (_GREG, "rcp85"): range(2081, 2101), (_HG, "rcp85"): range(2081, 2100)}
        for scen in ("rcp45", "rcp85"):
            per_member = []
            for m in (_GREG, _HG):
                with _open(members, m, scen) as ds:
                    counts = ba.compute_r99p_days(ds, list(expected_years[(m, scen)]),
                                                  thresholds[m])
                per_member.append(counts.mean(axis=0))
            assert np.allclose(got[f"{scen}_2081_2100"], np.mean(per_member, axis=0)), scen

    def test_annual_mean_is_the_equal_weight_member_mean(self, members):
        vcfg = {"varname": "tmean", "stat_type": "annual_mean"}
        got = ba._period_stats(vcfg, [_GREG, _HG], str(members))
        per_member = []
        for m in (_GREG, _HG):
            with _open(members, m, "historical") as ds:
                per_member.append(ba.compute_annual_stat(ds, vcfg, list(range(1985, 2006)))
                                  .mean(axis=0))
        assert np.allclose(got["historical"], np.mean(per_member, axis=0))
        assert set(got) == {"historical"} | {f"{s}_{a}_{b}" for s in ba.SCENARIOS
                                             for a, b in ba.FUTURE_PERIODS}

    def test_member_without_complete_historical_years_is_named(self, members):
        write_cordex_nc(members / f"{_HG}_bc_historical.nc", 1985, 1985, "360_day",
                        n_points=2, drop_last_days=100)
        vcfg = {"varname": "precip", "stat_type": "r99p_days"}
        with pytest.raises(ValueError, match=_HG):
            ba._period_stats(vcfg, [_GREG, _HG], str(members))


class TestYearsAndNames:
    def test_partial_360_day_year_excluded(self, tmp_path):
        path = tmp_path / "hg_bc_rcp45.nc"
        write_cordex_nc(path, 2097, 2099, "360_day", n_points=1, drop_last_days=30)
        with xr.open_dataset(path, decode_times=ba._TIME_CODER) as ds:
            assert list(ba.complete_years(ds.time.dt.year.values, ds.time.dt.calendar,
                                          2081, 2100)) == [2097, 2098]

    def test_r99p_days_csv_is_written_under_the_day_count_name(self, members, tmp_path,
                                                                monkeypatch):
        out = tmp_path / "csv"
        monkeypatch.setattr("sys.argv", ["prog", "--var", "r99p_days", "--input-dir",
                                         str(members), "--output-dir", str(out)])
        ba.main()
        assert [p.name for p in out.iterdir()] == ["ba_r99p_days.csv"]
        import pandas as pd
        df = pd.read_csv(out / "ba_r99p_days.csv")
        assert list(df.columns[:3]) == ["lon", "lat", "historical"] and len(df) == 2
        assert np.isfinite(df.iloc[:, 2:].to_numpy()).all()

    def test_mixed_bc_reference_warns(self, members):
        import netCDF4 as nc4
        ds = nc4.Dataset(str(members / f"{_GREG}_bc_rcp85.nc"), "r+")
        ds.variables["tmean"].bc_reference = "ref (modified 2026-10-17T10:00:00Z)"
        ds.variables["precip"].bc_reference = "ref (modified 2026-06-01T10:00:00Z)"
        ds.close()
        with pytest.warns(UserWarning, match="bc_reference"):
            ba.open_ds(_GREG, "rcp85", str(members)).close()
