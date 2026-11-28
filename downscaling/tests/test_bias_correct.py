"""
Tests for downscaling/bias_correct.py

Covers:
  - doy_window_mask: wrapping, boundary, exact-window edges
  - map_360_to_365: known fractional-year mappings, range clipping
  - fit_eqm: identity case, constant-shift case, precipitation wet-day threshold
  - apply_eqm: within-range interpolation, out-of-range delta extrapolation, precip dry-day zeroing
  - fit_eqm_grid / apply_eqm_grid: multi-point equivalents match single-point results
  - Physical constraint: apply_eqm_grid produces non-negative precip
"""
import numpy as np

from downscaling.bias_correct import (
    EQMTransfer,
    apply_eqm,
    apply_eqm_grid,
    doy_window_mask,
    fit_eqm,
    fit_eqm_grid,
    map_360_to_365,
)


# ---------------------------------------------------------------------------
# doy_window_mask
# ---------------------------------------------------------------------------

class TestDoyWindowMask:
    def test_centre_included(self):
        doys = np.array([100])
        assert doy_window_mask(doys, 100, window=15, cal_len=365)[0]

    def test_boundary_included(self):
        doys = np.array([85, 115])
        mask = doy_window_mask(doys, 100, window=15, cal_len=365)
        assert mask[0] and mask[1]

    def test_just_outside_excluded(self):
        doys = np.array([84, 116])
        mask = doy_window_mask(doys, 100, window=15, cal_len=365)
        assert not mask[0] and not mask[1]

    def test_wraps_at_start_of_year(self):
        # target DOY 5, window 15 → should include DOY 355..365 and 1..20
        doys = np.array([360, 365, 1, 5, 20])
        mask = doy_window_mask(doys, 5, window=15, cal_len=365)
        assert all(mask)

    def test_wraps_at_end_of_year(self):
        # target DOY 361, window 15 → wraps into Jan
        doys = np.array([346, 365, 1, 11])
        mask = doy_window_mask(doys, 361, window=15, cal_len=365)
        assert all(mask)

    def test_wrap_excludes_far_days(self):
        doys = np.array([180])
        mask = doy_window_mask(doys, 5, window=15, cal_len=365)
        assert not mask[0]

    def test_360_day_calendar(self):
        doys = np.array([345, 360, 1, 15])
        mask = doy_window_mask(doys, 360, window=15, cal_len=360)
        assert all(mask)
        far = doy_window_mask(np.array([180]), 360, window=15, cal_len=360)
        assert not far[0]


# ---------------------------------------------------------------------------
# map_360_to_365
# ---------------------------------------------------------------------------

class TestMap360To365:
    def test_midyear_maps_near_midyear(self):
        # DOY 180 in 360-day ≈ day 182-183 in 365
        d = map_360_to_365(np.array([180]))
        assert 178 <= d[0] <= 185

    def test_first_day(self):
        d = map_360_to_365(np.array([1]))
        assert d[0] == 1

    def test_last_day_360(self):
        d = map_360_to_365(np.array([360]))
        assert d[0] == 365

    def test_output_range(self):
        doys360 = np.arange(1, 361)
        result = map_360_to_365(doys360)
        assert result.min() >= 1
        assert result.max() <= 365

    def test_monotone(self):
        doys360 = np.arange(1, 361)
        result = map_360_to_365(doys360)
        assert np.all(np.diff(result) >= 0)

    def test_known_quarter_values(self):
        # DOY 90 in 360 ≈ day 91-92 in 365 (end of Q1)
        d = map_360_to_365(np.array([90]))
        assert 88 <= d[0] <= 94


# ---------------------------------------------------------------------------
# fit_eqm  (single grid point)
# ---------------------------------------------------------------------------

class TestFitEqm:
    def test_identity_when_same_distribution(self):
        rng = np.random.default_rng(0)
        data = rng.normal(20.0, 3.0, 500)
        t = fit_eqm(data, data, n_quantiles=50)
        np.testing.assert_allclose(t.obs_quantiles, t.mdl_quantiles, atol=1e-6)

    def test_constant_shift(self):
        rng = np.random.default_rng(1)
        obs = rng.normal(20.0, 2.0, 500)
        mdl = obs + 3.0   # model is 3 degrees too warm
        t = fit_eqm(obs, mdl, n_quantiles=100)
        # obs_quantiles should be ~3 degrees below mdl_quantiles everywhere
        diff = t.mdl_quantiles - t.obs_quantiles
        np.testing.assert_allclose(diff, 3.0, atol=0.5)

    def test_obs_mean_mdl_mean_recorded(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mdl = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
        t = fit_eqm(obs, mdl)
        assert abs(t.obs_mean - 3.0) < 1e-6
        assert abs(t.mdl_mean - 4.0) < 1e-6

    def test_precip_wet_threshold_positive(self):
        rng = np.random.default_rng(2)
        obs = np.concatenate([np.zeros(200), rng.exponential(5.0, 300)])
        mdl = np.concatenate([np.zeros(300), rng.exponential(4.0, 200)])
        t = fit_eqm(obs, mdl, is_precip=True, wet_threshold=0.1)
        assert t.wet_mdl_threshold >= 0.0

    def test_precip_fit_uses_only_wet_days(self):
        # If obs has 50% wet days at threshold 0.1, model threshold should match
        rng = np.random.default_rng(3)
        obs = np.concatenate([np.zeros(250), rng.exponential(5.0, 250)])
        mdl = np.concatenate([np.zeros(100), rng.exponential(4.0, 400)])
        t = fit_eqm(obs, mdl, is_precip=True, wet_threshold=0.1)
        # ~50% of model values should be below the threshold
        frac_below = np.mean(mdl <= t.wet_mdl_threshold)
        assert 0.35 <= frac_below <= 0.65   # roughly matching

    def test_fallback_with_sparse_data(self):
        # Very few data points — should not raise, should return identity-like transfer
        obs = np.array([1.0])
        mdl = np.array([2.0])
        t = fit_eqm(obs, mdl, n_quantiles=10)
        assert len(t.mdl_quantiles) == 10
        assert len(t.obs_quantiles) == 10

    def test_all_nan_returns_identity_like(self):
        obs = np.full(50, np.nan)
        mdl = np.full(50, np.nan)
        t = fit_eqm(obs, mdl, n_quantiles=10)
        assert len(t.mdl_quantiles) == 10


# ---------------------------------------------------------------------------
# apply_eqm  (single grid point)
# ---------------------------------------------------------------------------

class TestApplyEqm:
    def _make_transfer(self, shift: float = 0.0) -> EQMTransfer:
        q = np.linspace(0.0, 40.0, 250)
        return EQMTransfer(
            mdl_quantiles=q,
            obs_quantiles=q - shift,
            obs_mean=20.0 - shift,
            mdl_mean=20.0,
        )

    def test_identity_no_shift(self):
        t = self._make_transfer(0.0)
        vals = np.array([5.0, 15.0, 25.0, 35.0])
        result = apply_eqm(vals, t)
        np.testing.assert_allclose(result, vals, atol=0.1)

    def test_constant_shift_applied(self):
        t = self._make_transfer(3.0)
        vals = np.array([10.0, 20.0, 30.0])
        result = apply_eqm(vals, t)
        np.testing.assert_allclose(result, vals - 3.0, atol=0.2)

    def test_delta_extrapolation_below(self):
        t = self._make_transfer(3.0)   # delta = obs_mean - mdl_mean = -3
        v = np.array([-5.0])   # below mdl_quantiles[0] = 0
        result = apply_eqm(v, t)
        np.testing.assert_allclose(result, v - 3.0, atol=1e-6)

    def test_delta_extrapolation_above(self):
        t = self._make_transfer(3.0)
        v = np.array([50.0])   # above mdl_quantiles[-1] = 40
        result = apply_eqm(v, t)
        np.testing.assert_allclose(result, v - 3.0, atol=1e-6)

    def test_nan_propagated(self):
        t = self._make_transfer()
        v = np.array([np.nan, 20.0, np.nan])
        result = apply_eqm(v, t)
        assert np.isnan(result[0]) and np.isnan(result[2])
        assert not np.isnan(result[1])

    def test_precip_dry_days_zeroed(self):
        t = EQMTransfer(
            mdl_quantiles=np.linspace(0.1, 50.0, 250),
            obs_quantiles=np.linspace(0.1, 45.0, 250),
            obs_mean=10.0,
            mdl_mean=11.0,
            wet_mdl_threshold=2.0,
        )
        v = np.array([0.5, 1.0, 2.0, 3.0, 10.0])
        result = apply_eqm(v, t, is_precip=True)
        assert result[0] == 0.0 and result[1] == 0.0 and result[2] == 0.0
        assert result[3] > 0.0 and result[4] > 0.0

    def test_precip_nonnegative(self):
        rng = np.random.default_rng(42)
        t = EQMTransfer(
            mdl_quantiles=np.linspace(0.0, 100.0, 250),
            obs_quantiles=np.linspace(-5.0, 90.0, 250),  # obs can be lower → delta negative
            obs_mean=20.0,
            mdl_mean=25.0,
            wet_mdl_threshold=5.0,
        )
        v = rng.exponential(10.0, 100)
        result = apply_eqm(v, t, is_precip=True)
        assert np.all(result[np.isfinite(result)] >= 0.0)


# ---------------------------------------------------------------------------
# Round-trip: fit then apply recovers obs distribution
# ---------------------------------------------------------------------------

class TestFitApplyRoundTrip:
    def test_temperature_quantiles_close_after_correction(self):
        rng = np.random.default_rng(7)
        obs = rng.normal(25.0, 4.0, 1000)
        mdl_hist = rng.normal(28.0, 5.0, 1000)   # biased warm + different spread
        mdl_fut  = rng.normal(30.0, 5.0, 500)    # future (warmer)

        t = fit_eqm(obs, mdl_hist, n_quantiles=250)
        corrected = apply_eqm(mdl_fut, t)

        # Corrected mean should be closer to obs distribution than raw
        raw_bias = abs(np.mean(mdl_fut) - np.mean(obs))
        corr_bias = abs(np.mean(corrected) - np.mean(obs))
        assert corr_bias < raw_bias

    def test_precip_wet_day_frequency_corrected(self):
        rng = np.random.default_rng(8)
        obs = np.concatenate([np.zeros(300), rng.exponential(5.0, 200)])
        mdl = np.concatenate([np.zeros(150), rng.exponential(4.0, 350)])  # too many wet days

        t = fit_eqm(obs, mdl, is_precip=True, wet_threshold=0.1)
        corrected = apply_eqm(mdl, t, is_precip=True)

        obs_wet_freq = np.mean(obs > 0.1)
        corr_wet_freq = np.mean(corrected > 0.1)
        assert abs(corr_wet_freq - obs_wet_freq) < abs(np.mean(mdl > 0.1) - obs_wet_freq)


# ---------------------------------------------------------------------------
# fit_eqm_grid / apply_eqm_grid  (multi-point)
# ---------------------------------------------------------------------------

class TestGridFunctions:
    def _make_window(self, rng, n_days: int, n_pts: int, mean: float):
        return rng.normal(mean, 2.0, (n_days, n_pts)).astype(float)

    def test_single_column_matches_fit_eqm(self):
        rng = np.random.default_rng(10)
        obs_w = self._make_window(rng, 300, 1, 20.0)
        mdl_w = self._make_window(rng, 300, 1, 23.0)

        # Single-point fit
        t = fit_eqm(obs_w[:, 0], mdl_w[:, 0], n_quantiles=50)

        # Grid fit (1 point)
        mdl_qs, obs_qs, obs_mean, mdl_mean, wet_thr = fit_eqm_grid(
            obs_w, mdl_w, n_quantiles=50
        )
        np.testing.assert_allclose(obs_qs[:, 0], t.obs_quantiles, atol=1e-6)
        np.testing.assert_allclose(mdl_qs[:, 0], t.mdl_quantiles, atol=1e-6)

    def test_single_column_apply_matches_apply_eqm(self):
        rng = np.random.default_rng(11)
        obs_w = self._make_window(rng, 300, 1, 20.0)
        mdl_w = self._make_window(rng, 300, 1, 23.0)
        fut   = self._make_window(rng, 100, 1, 25.0)

        t = fit_eqm(obs_w[:, 0], mdl_w[:, 0], n_quantiles=50)
        expected = apply_eqm(fut[:, 0], t)

        mdl_qs, obs_qs, obs_mean, mdl_mean, wet_thr = fit_eqm_grid(
            obs_w, mdl_w, n_quantiles=50
        )
        result = apply_eqm_grid(fut, mdl_qs, obs_qs, obs_mean, mdl_mean, wet_thr)

        np.testing.assert_allclose(result[:, 0], expected, atol=1e-5)

    def test_multiple_points_shape(self):
        rng = np.random.default_rng(12)
        n_pts = 20
        obs_w = self._make_window(rng, 300, n_pts, 20.0)
        mdl_w = self._make_window(rng, 300, n_pts, 23.0)
        fut   = self._make_window(rng, 100, n_pts, 25.0)

        mdl_qs, obs_qs, obs_mean, mdl_mean, wet_thr = fit_eqm_grid(
            obs_w, mdl_w, n_quantiles=50
        )
        assert mdl_qs.shape == (50, n_pts)
        assert obs_qs.shape == (50, n_pts)

        result = apply_eqm_grid(fut, mdl_qs, obs_qs, obs_mean, mdl_mean, wet_thr)
        assert result.shape == fut.shape

    def test_precip_multi_point_nonnegative(self):
        rng = np.random.default_rng(13)
        n_pts = 10
        obs_w = np.maximum(0.0, rng.normal(5.0, 8.0, (300, n_pts)))
        mdl_w = np.maximum(0.0, rng.normal(7.0, 10.0, (300, n_pts)))
        fut   = np.maximum(0.0, rng.normal(8.0, 10.0, (100, n_pts)))

        mdl_qs, obs_qs, obs_mean, mdl_mean, wet_thr = fit_eqm_grid(
            obs_w, mdl_w, n_quantiles=50, is_precip=True, wet_threshold=0.1
        )
        result = apply_eqm_grid(
            fut, mdl_qs, obs_qs, obs_mean, mdl_mean, wet_thr, is_precip=True
        )
        finite = result[np.isfinite(result)]
        assert np.all(finite >= 0.0)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_all_zeros_precip(self):
        obs = np.zeros(100)
        mdl = np.zeros(100)
        t = fit_eqm(obs, mdl, is_precip=True)
        result = apply_eqm(np.zeros(10), t, is_precip=True)
        np.testing.assert_array_equal(result, 0.0)

    def test_single_value_array(self):
        obs = np.array([5.0])
        mdl = np.array([8.0])
        t = fit_eqm(obs, mdl, n_quantiles=10)
        result = apply_eqm(np.array([8.0]), t)
        assert np.isfinite(result[0])

    def test_doy_mask_exactly_at_boundary(self):
        # window=15 is inclusive: exactly 15 away is in, 16 away is out
        # target=1: DOY 16 is 15 away (in), DOY 17 is 16 away (out)
        doys = np.array([16, 17])
        mask = doy_window_mask(doys, 1, window=15, cal_len=365)
        assert mask[0]       # 15 away — inside (inclusive boundary)
        assert not mask[1]   # 16 away — outside

    def test_map_360_scalar_array(self):
        result = map_360_to_365(np.array([1, 90, 180, 270, 360]))
        assert len(result) == 5
        assert result[0] == 1
        assert result[-1] == 365


# ---------------------------------------------------------------------------
# complete_years (calendar-aware partial-year filter)
# ---------------------------------------------------------------------------

class TestCompleteYears:
    def test_360_day_partial_final_year_dropped(self):
        # HadGEM2 rcp45 ends Nov 2099: 360-day years, then 330 days in 2099.
        from downscaling.bias_correct import complete_years, min_days_complete_year
        years = np.concatenate([np.full(360, 2097), np.full(360, 2098), np.full(330, 2099)])
        assert min_days_complete_year("360_day") == 340
        assert list(complete_years(years, "360_day")) == [2097, 2098]

    def test_gregorian_threshold_is_the_same_fraction(self):
        # 340/360 of a 365-day year is 344.7 -> 345 days
        from downscaling.bias_correct import complete_years, min_days_complete_year
        for calendar in ("standard", "gregorian", "proleptic_gregorian", "noleap"):
            assert min_days_complete_year(calendar) == 345
        years = np.concatenate([np.full(365, 2000), np.full(344, 2001), np.full(345, 2002)])
        assert list(complete_years(years, "standard")) == [2000, 2002]
        # a 340-day Gregorian year was "complete" under the flat 340-day rule
        assert list(complete_years(np.full(340, 2003), "proleptic_gregorian")) == []

    def test_full_years_kept_in_both_calendars(self):
        from downscaling.bias_correct import complete_years
        assert list(complete_years(np.full(360, 2000), "360_day")) == [2000]
        years = np.concatenate([np.full(365, 2001), np.full(366, 2004)])
        assert list(complete_years(years, "standard")) == [2001, 2004]

    def test_period_bounds_applied(self):
        from downscaling.bias_correct import complete_years
        years = np.repeat(np.arange(2040, 2046), 365)
        assert list(complete_years(years, "standard", first=2041, last=2044)) == \
            [2041, 2042, 2043, 2044]


class TestWetFractionIgnoresNan:
    def test_missing_obs_days_do_not_count_as_dry(self):
        # obs: two missing days, two wet days -> wet fraction 1.0, so the
        # model dry-day threshold is its 0th quantile (no model day is dry)
        obs = np.array([[np.nan], [np.nan], [2.0], [3.0]])
        mdl = np.array([[0.0], [1.0], [2.0], [3.0]])
        *_, wet_thr = fit_eqm_grid(obs, mdl, n_quantiles=5, is_precip=True, wet_threshold=0.1)
        assert wet_thr[0] == 0.0

    def test_without_nan_unchanged(self):
        obs = np.array([[0.0], [0.0], [2.0], [3.0]])
        mdl = np.array([[0.0], [1.0], [2.0], [3.0]])
        *_, wet_thr = fit_eqm_grid(obs, mdl, n_quantiles=5, is_precip=True, wet_threshold=0.1)
        assert wet_thr[0] == np.quantile(mdl[:, 0], 0.5)
