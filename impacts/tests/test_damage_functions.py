"""
Tests for damage_functions.py

Covers:
  - annual_sum: single/multi-year grouping, multi-point shape
  - daily_recession_um / carbonate_recession: Lv constant, cumulative sum,
    plausibility check against the design doc's Delos precip estimate
  - is_freeze_thaw_day / freeze_thaw_cycles: crossing + moisture gate
  - is_salt_crystallization_day / salt_crystallization_cycles: downward-only
    crossing of the halite deliquescence threshold
  - MARBLE_CONSTANTS: Naxian is the default, both entries present
"""
import numpy as np
import pytest

from impacts.damage_functions import (
    DEFAULT_MARBLE,
    HALITE_DRH_PCT,
    LV_UM_PER_M,
    MARBLE_CONSTANTS,
    annual_sum,
    carbonate_recession,
    daily_recession_um,
    freeze_thaw_cycles,
    is_freeze_thaw_day,
    is_salt_crystallization_day,
    salt_crystallization_cycles,
)


# ---------------------------------------------------------------------------
# annual_sum
# ---------------------------------------------------------------------------

class TestAnnualSum:
    def test_single_year(self):
        daily = np.ones((5, 2))
        years = np.array([2000] * 5)
        result = annual_sum(daily, years, np.array([2000]))
        assert result.shape == (1, 2)
        assert np.allclose(result, 5.0)

    def test_two_years_grouped_correctly(self):
        daily = np.array([[1.0], [1.0], [10.0], [10.0], [10.0]])
        years = np.array([2000, 2000, 2001, 2001, 2001])
        result = annual_sum(daily, years, np.array([2000, 2001]))
        assert result.shape == (2, 1)
        assert np.allclose(result[0], 2.0)
        assert np.allclose(result[1], 30.0)

    def test_multi_point_independent(self):
        daily = np.array([[1.0, 5.0], [1.0, 5.0]])
        years = np.array([2000, 2000])
        result = annual_sum(daily, years, np.array([2000]))
        assert np.allclose(result, [[2.0, 10.0]])


# ---------------------------------------------------------------------------
# carbonate_recession
# ---------------------------------------------------------------------------

class TestCarbonateRecession:
    def test_daily_recession_um_uses_lv_constant(self):
        # 1000 mm = 1 m of precip -> recession == Lv exactly (μm)
        precip = np.array([[1000.0]])
        result = daily_recession_um(precip)
        assert np.isclose(result[0, 0], LV_UM_PER_M)

    def test_daily_recession_zero_precip_zero_recession(self):
        precip = np.zeros((3, 2))
        assert np.allclose(daily_recession_um(precip), 0.0)

    def test_annual_mm_matches_plausibility_check(self):
        # Design doc: ~350-400 mm/yr Cycladic precip -> ~6.6-7.5 um/yr -> ~0.0066-0.0075 mm/yr
        n_days = 365
        precip = np.full((n_days, 1), 375.0 / n_days)  # 375 mm spread over the year
        years = np.zeros(n_days, dtype=int)
        annual_mm, _ = carbonate_recession(precip, years, np.array([0]))
        assert 0.0066 <= annual_mm[0, 0] <= 0.0075

    def test_cumulative_is_running_sum_of_annual(self):
        precip = np.full((2, 1), 1000.0)  # 1 m/day -> Lv um/day
        years = np.array([2000, 2001])
        annual_mm, cumulative_mm = carbonate_recession(precip, years, np.array([2000, 2001]))
        assert np.isclose(cumulative_mm[0, 0], annual_mm[0, 0])
        assert np.isclose(cumulative_mm[1, 0], annual_mm[0, 0] + annual_mm[1, 0])

    def test_multi_point_independent(self):
        precip = np.array([[1000.0, 0.0]])
        years = np.array([2000])
        annual_mm, _ = carbonate_recession(precip, years, np.array([2000]))
        assert annual_mm[0, 0] > 0.0
        assert annual_mm[0, 1] == 0.0


# ---------------------------------------------------------------------------
# freeze-thaw
# ---------------------------------------------------------------------------

class TestFreezeThaw:
    def test_crossing_with_moisture_is_freeze_thaw_day(self):
        tmin = np.array([[-1.0]])
        tmax = np.array([[1.0]])
        precip = np.array([[2.0]])
        assert is_freeze_thaw_day(tmin, tmax, precip, wet_day_mm=0.1)[0, 0]

    def test_crossing_without_moisture_is_not_counted(self):
        tmin = np.array([[-1.0]])
        tmax = np.array([[1.0]])
        precip = np.array([[0.0]])
        assert not is_freeze_thaw_day(tmin, tmax, precip, wet_day_mm=0.1)[0, 0]

    def test_no_crossing_not_counted(self):
        tmin = np.array([[1.0], [-5.0]])
        tmax = np.array([[5.0], [-1.0]])   # entirely above / entirely below zero
        precip = np.array([[5.0], [5.0]])
        result = is_freeze_thaw_day(tmin, tmax, precip, wet_day_mm=0.1)
        assert not result[0, 0]
        assert not result[1, 0]

    def test_boundary_tmax_exactly_zero_counts(self):
        tmin = np.array([[-1.0]])
        tmax = np.array([[0.0]])
        precip = np.array([[1.0]])
        assert is_freeze_thaw_day(tmin, tmax, precip, wet_day_mm=0.1)[0, 0]

    def test_annual_cycle_count(self):
        tmin = np.array([[-1.0], [-1.0], [1.0]])
        tmax = np.array([[1.0], [1.0], [5.0]])
        precip = np.array([[1.0], [0.0], [1.0]])  # only day 0 qualifies
        years = np.array([2000, 2000, 2000])
        result = freeze_thaw_cycles(tmin, tmax, precip, years, np.array([2000]), wet_day_mm=0.1)
        assert result[0, 0] == 1.0


# ---------------------------------------------------------------------------
# salt crystallization
# ---------------------------------------------------------------------------

class TestSaltCrystallization:
    def test_downward_crossing_detected(self):
        rh = np.array([[80.0], [70.0]])  # crosses down through 75.5
        result = is_salt_crystallization_day(rh)
        assert not result[0, 0]
        assert result[1, 0]

    def test_upward_crossing_not_detected(self):
        rh = np.array([[70.0], [80.0]])  # crosses up through 75.5 - not a crystallization event
        result = is_salt_crystallization_day(rh)
        assert not result[0, 0]
        assert not result[1, 0]

    def test_first_day_never_flagged(self):
        rh = np.array([[50.0]])
        result = is_salt_crystallization_day(rh)
        assert not result[0, 0]

    def test_staying_below_threshold_only_flags_the_crossing_day(self):
        rh = np.array([[80.0], [70.0], [60.0]])
        result = is_salt_crystallization_day(rh)
        assert not result[0, 0]
        assert result[1, 0]
        assert not result[2, 0]

    def test_exactly_at_threshold_is_not_below(self):
        rh = np.array([[80.0], [75.5]])
        result = is_salt_crystallization_day(rh)
        assert not result[1, 0]

    def test_annual_cycle_count(self):
        rh = np.array([[80.0], [70.0], [80.0], [70.0]])  # two downward crossings
        years = np.array([2000, 2000, 2000, 2000])
        result = salt_crystallization_cycles(rh, years, np.array([2000]))
        assert result[0, 0] == 2.0


# ---------------------------------------------------------------------------
# Marble constants
# ---------------------------------------------------------------------------

class TestMarbleConstants:
    def test_default_is_naxian(self):
        assert DEFAULT_MARBLE == "naxian"

    def test_naxian_and_pentelic_present(self):
        assert "naxian" in MARBLE_CONSTANTS
        assert "pentelic" in MARBLE_CONSTANTS

    def test_naxian_constants_match_design_doc(self):
        naxian = MARBLE_CONSTANTS["naxian"]
        assert naxian["density_g_cm3"] == pytest.approx(2.71, abs=0.01)
        assert naxian["porosity_pct"] == pytest.approx(0.3, abs=0.01)

    def test_halite_threshold_constant(self):
        assert HALITE_DRH_PCT == pytest.approx(75.5)


# ---------------------------------------------------------------------------
# Wet-day gate, NaN handling, the combined entry point and metadata
# ---------------------------------------------------------------------------

from impacts.damage_functions import (  # noqa: E402
    INDEX_METADATA,
    compute_damage_indices,
    marble_constants,
)


class TestWetDayGate:
    def test_drizzle_below_wet_day_threshold_not_counted(self):
        # The reference precipitation blend is never exactly 0: drizzle-only
        # freezing days must not count as "moisture available".
        tmin = np.full((3, 1), -1.0)
        tmax = np.full((3, 1), 1.0)
        precip = np.full((3, 1), 0.05)
        assert not is_freeze_thaw_day(tmin, tmax, precip, wet_day_mm=0.1).any()
        years = np.full(3, 2000)
        result = freeze_thaw_cycles(tmin, tmax, precip, years, np.array([2000]), wet_day_mm=0.1)
        assert result[0, 0] == 0.0

    def test_precip_at_threshold_is_dry(self):
        # "wet" means strictly above the threshold (WMO > 0.1 mm convention)
        assert not is_freeze_thaw_day(np.array([[-1.0]]), np.array([[1.0]]),
                                      np.array([[0.1]]), wet_day_mm=0.1)[0, 0]
        assert is_freeze_thaw_day(np.array([[-1.0]]), np.array([[1.0]]),
                                  np.array([[0.11]]), wet_day_mm=0.1)[0, 0]


def _two_year_inputs(n_points=2):
    years = np.repeat([2000, 2001], 4)
    tmin = np.full((8, n_points), -1.0)
    tmax = np.full((8, n_points), 1.0)
    precip = np.full((8, n_points), 2.0)
    rh = np.tile(np.array([80.0, 70.0, 80.0, 70.0]), 2)[:, None].repeat(n_points, axis=1)
    return tmin, tmax, precip, rh, years


class TestNanHandling:
    def test_freeze_thaw_nan_day_gives_nan_year(self):
        tmin, tmax, precip, _, years = _two_year_inputs()
        tmin[1, 0] = np.nan
        result = freeze_thaw_cycles(tmin, tmax, precip, years, np.array([2000, 2001]),
                                    wet_day_mm=0.1)
        assert np.isnan(result[0, 0])
        assert result[1, 0] == 4.0 and result[0, 1] == 4.0

    def test_salt_nan_day_gives_nan_year(self):
        _, _, _, rh, years = _two_year_inputs()
        rh[2, 0] = np.nan   # would hide the crossing on day 3
        result = salt_crystallization_cycles(rh, years, np.array([2000, 2001]))
        assert np.isnan(result[0, 0])
        assert result[0, 1] == 2.0

    def test_salt_nan_on_last_day_makes_next_year_unknown(self):
        # Day 0 of 2001 is a crossing only if 31 Dec 2000 was above the threshold.
        _, _, _, rh, years = _two_year_inputs()
        rh[3, 0] = np.nan
        result = salt_crystallization_cycles(rh, years, np.array([2000, 2001]))
        assert np.isnan(result[0, 0]) and np.isnan(result[1, 0])
        assert result[1, 1] == 2.0   # 2001 crossings on days 5 and 7

    def test_any_nan_input_day_makes_every_index_nan_for_that_point_year(self):
        tmin, tmax, precip, rh, years = _two_year_inputs()
        rh[1, 0] = np.nan
        out = compute_damage_indices(tmin, tmax, precip, rh, years, wet_day_mm=0.1)
        for name in ("recession_mm_per_year", "freeze_thaw_cycles_per_year",
                     "salt_crystallization_cycles_per_year"):
            assert np.isnan(out[name][0, 0]), name
            assert np.all(np.isfinite(out[name][:, 1])), name
            assert np.isfinite(out[name][1, 0]), name
        # the running total is unknown from the first unknown year on
        assert np.isnan(out["recession_cumulative_mm"][:, 0]).all()
        assert np.all(np.isfinite(out["recession_cumulative_mm"][:, 1]))


class TestComputeDamageIndices:
    def test_matches_individual_functions(self):
        tmin, tmax, precip, rh, years = _two_year_inputs()
        unique_years = np.array([2000, 2001])
        out = compute_damage_indices(tmin, tmax, precip, rh, years, wet_day_mm=0.1)
        annual, cumulative = carbonate_recession(precip, years, unique_years)
        assert np.allclose(out["recession_mm_per_year"], annual)
        assert np.allclose(out["recession_cumulative_mm"], cumulative)
        assert np.array_equal(
            out["freeze_thaw_cycles_per_year"],
            freeze_thaw_cycles(tmin, tmax, precip, years, unique_years, wet_day_mm=0.1))
        assert np.array_equal(
            out["salt_crystallization_cycles_per_year"],
            salt_crystallization_cycles(rh, years, unique_years))

    def test_unique_years_selects_rows(self):
        tmin, tmax, precip, rh, years = _two_year_inputs()
        out = compute_damage_indices(tmin, tmax, precip, rh, years,
                                     unique_years=np.array([2001]), wet_day_mm=0.1)
        assert out["freeze_thaw_cycles_per_year"].shape == (1, 2)

    def test_metadata_covers_every_output(self):
        tmin, tmax, precip, rh, years = _two_year_inputs()
        out = compute_damage_indices(tmin, tmax, precip, rh, years, wet_day_mm=0.1)
        assert set(out) == set(INDEX_METADATA)
        for units, long_name in INDEX_METADATA.values():
            assert units and long_name


class TestMarbleLookup:
    def test_known_marble(self):
        assert marble_constants("naxian") == MARBLE_CONSTANTS["naxian"]

    def test_unknown_marble_raises_with_valid_names(self):
        with pytest.raises(KeyError) as err:
            marble_constants("naxain")
        assert "naxian" in str(err.value) and "pentelic" in str(err.value)
