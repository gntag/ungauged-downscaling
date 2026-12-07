"""
The predictive precipitation distribution (downscaling/precip_distribution.py):
a dry mass 1 − p at 0, wet-day quantiles interpolated between the model's
knots and a generalized Pareto tail above p99.

Run:  pytest downscaling/tests/test_precip_distribution.py -q
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from downscaling import precip_distribution as pdist

WET_LEVELS = np.asarray(pdist.WET_LEVELS)


def _rows(n=1, p=0.6, knots=(1.0, 4.0, 12.0, 18.0, 35.0)):
    return np.full(n, p), np.tile(np.asarray(knots, float), (n, 1))


def test_quantile_is_zero_in_the_dry_mass_and_hits_the_wet_knots():
    p, wq = _rows(p=0.6)
    tail = pdist.TailParams(xi=0.1, scale=0.5)
    assert pdist.quantile(p, wq, np.array([0.39]), tail)[0, 0] == 0.0
    # mixed level u maps to wet level (u - (1 - p)) / p
    u = (1 - 0.6) + 0.6 * WET_LEVELS
    np.testing.assert_allclose(pdist.quantile(p, wq, u[None, :], tail)[0], wq[0], rtol=1e-12)


def test_quantile_is_monotone_even_when_the_wet_knots_cross():
    p, wq = _rows(p=0.9, knots=(2.0, 6.0, 5.0, 20.0, 15.0))       # p50 > p90, p95 > p99
    tail = pdist.TailParams(xi=0.1, scale=0.5)
    u = np.linspace(0.001, 0.999, 500)[None, :]
    q = pdist.quantile(p, wq, u, tail)[0]
    assert (np.diff(q) >= 0).all()


def test_cdf_inverts_quantile():
    p, wq = _rows(n=3, p=0.7)
    tail = pdist.TailParams(xi=0.2, scale=0.4)
    u = np.array([0.35, 0.5, 0.8, 0.97, 0.995, 0.9995])
    for level in u:
        y = pdist.quantile(p, wq, np.full((3, 1), level), tail)[:, 0]
        np.testing.assert_allclose(pdist.cdf(p, wq, y, tail), level, atol=1e-9)


def test_hurdle_median_matches_the_median_of_samples():
    rng = np.random.default_rng(0)
    tail = pdist.TailParams(xi=0.1, scale=0.5)
    for p_wet in (0.3, 0.5, 0.55, 0.8, 0.99):
        p, wq = _rows(p=p_wet)
        draws = pdist.quantile(p, wq, rng.uniform(size=(1, 200_001)), tail)[0]
        expected = 0.0 if p_wet <= 0.5 else np.median(draws)
        assert pdist.median(p, wq, tail)[0] == pytest.approx(expected, abs=0.02)


def test_crps_equals_absolute_error_for_a_point_mass():
    # p = 0: certainly dry, a point mass at 0 mm, so CRPS = |y - 0|; this is
    # also how a deterministic series (raw CERRA) is scored: CRPS = MAE.
    p, wq = _rows(n=4, p=0.0)
    tail = pdist.TailParams(xi=0.1, scale=0.5)
    y = np.array([0.0, 0.05, 2.0, 11.0])
    np.testing.assert_allclose(pdist.crps(p, wq, y, tail), y, atol=1e-12)


def test_crps_matches_the_closed_form_of_a_uniform_distribution():
    # p = 1 and knots on U(lo, b), lo = the wet threshold: the quantile function
    # is linear from the threshold through the knots, and a GPD tail with
    # xi = -1 is linear too, so the whole distribution is exactly uniform.
    lo, b = pdist.WET_THRESHOLD_MM, 21.0
    knots = lo + (b - lo) * WET_LEVELS
    p, wq = _rows(n=3, p=1.0, knots=knots)
    tail = pdist.TailParams(xi=-1.0, scale=(b - knots[-1]) / knots[3])
    y = np.array([3.0, 10.0, 25.0])
    width = b - lo
    z = np.clip((y - lo) / width, 0, 1)
    # CRPS of U(lo, b): width * (z^2 - z + 1/3) inside, plus the distance outside
    closed = width * (z**2 - z + 1 / 3) + np.where(y > b, y - b, 0)
    np.testing.assert_allclose(pdist.crps(p, wq, y, tail, n_levels=4000), closed, rtol=2e-3)


def test_pit_is_uniform_for_draws_from_the_predictive_distribution():
    rng = np.random.default_rng(1)
    n = 40_000
    p = rng.uniform(0.2, 0.95, n)
    base = rng.gamma(2.0, 2.0, n)[:, None]
    wq = base * np.array([0.3, 1.0, 2.5, 3.2, 5.0])[None, :] + 0.2
    tail = pdist.TailParams(xi=0.15, scale=0.4)
    y = pdist.quantile(p, wq, rng.uniform(size=(n, 1)), tail)[:, 0]
    u = pdist.pit(p, wq, y, tail, rng=np.random.default_rng(2))
    counts, _ = np.histogram(u, bins=10, range=(0, 1))
    assert stats.chisquare(counts).pvalue > 0.001


def test_fit_tail_recovers_gpd_parameters():
    rng = np.random.default_rng(3)
    n = 200_000
    wq = np.tile([1.0, 4.0, 10.0, 14.0, 30.0], (n, 1))
    p = np.ones(n)
    tail = pdist.TailParams(xi=0.2, scale=0.6)
    y = pdist.quantile(p, wq, rng.uniform(size=(n, 1)), tail)[:, 0]
    fitted = pdist.fit_tail(wq, y)
    assert fitted.xi == pytest.approx(0.2, abs=0.05)
    assert fitted.scale == pytest.approx(0.6, rel=0.08)


def test_realisations_have_the_ar1_lag_correlation_and_share_a_day_across_points():
    n_days, n_points = 4000, 3
    dates = np.tile(np.arange(n_days), n_points)
    groups = np.zeros(n_days * n_points, int)                # one site: points share each day's level
    p, wq = _rows(n=n_days * n_points, p=1.0)
    tail = pdist.TailParams(xi=0.1, scale=0.5)
    real = pdist.sample(p, wq, tail, n_real=20, phi=0.4, day_index=dates, groups=groups, seed=5)
    assert real.shape == (n_days * n_points, 20)
    by_point = real.reshape(n_points, n_days, 20)
    np.testing.assert_array_equal(by_point[0], by_point[2])
    # lag-1 rank correlation of the level series ≈ phi (Gaussian copula, Spearman ≈ (6/π) asin(phi/2))
    rho = np.mean([stats.spearmanr(by_point[0, :-1, r], by_point[0, 1:, r])[0] for r in range(20)])
    assert rho == pytest.approx(6 / np.pi * np.arcsin(0.4 / 2), abs=0.03)


def test_realisations_restart_per_group_and_are_reproducible():
    dates = np.r_[np.arange(100), np.arange(100)]
    groups = np.r_[np.zeros(100, int), np.ones(100, int)]
    p, wq = _rows(n=200, p=0.5)
    tail = pdist.TailParams(xi=0.1, scale=0.5)
    a = pdist.sample(p, wq, tail, n_real=4, phi=0.3, day_index=dates, groups=groups, seed=9)
    b = pdist.sample(p, wq, tail, n_real=4, phi=0.3, day_index=dates, groups=groups, seed=9)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a[:100], a[100:])            # two stations, two chains


def test_fit_phi_matches_the_frequency_of_consecutive_wet_days():
    rng = np.random.default_rng(4)
    n_st, n_days, phi = 40, 600, 0.55
    p = rng.uniform(0.15, 0.7, (n_st, n_days))
    z = np.empty((n_st, n_days))
    z[:, 0] = rng.normal(size=n_st)
    for t in range(1, n_days):
        z[:, t] = phi * z[:, t - 1] + np.sqrt(1 - phi**2) * rng.normal(size=n_st)
    wet = stats.norm.cdf(z) > 1 - p                      # the realisations' occurrence rule
    got = pdist.fit_phi(p.ravel(), wet.ravel(), np.repeat(np.arange(n_st), n_days),
                        np.tile(np.arange(n_days), n_st))
    assert got == pytest.approx(phi, abs=0.05)


def test_level_map_is_near_identity_for_a_calibrated_distribution():
    rng = np.random.default_rng(6)
    n = 60_000
    p = rng.uniform(0.3, 0.95, n)
    wq = rng.gamma(2.0, 2.0, n)[:, None] * np.array([0.3, 1.0, 2.5, 3.2, 5.0])[None, :] + 0.2
    tail = pdist.TailParams(xi=0.15, scale=0.4)
    y = pdist.quantile(p, wq, rng.uniform(size=(n, 1)), tail)[:, 0]
    level_map = pdist.fit_level_map(p, wq, y, tail)
    np.testing.assert_allclose(level_map.corrected, level_map.nominal, atol=0.02)


def test_level_map_recalibrates_overdispersed_wet_quantiles():
    rng = np.random.default_rng(7)
    n = 80_000
    p = rng.uniform(0.3, 0.95, n)
    wq = rng.gamma(2.0, 2.0, n)[:, None] * np.array([0.3, 1.0, 2.5, 3.2, 5.0])[None, :] + 0.2
    tail = pdist.TailParams(xi=0.15, scale=0.4)
    def truth(m):           # wet amounts 40 % smaller than forecast; wet days stay wet
        v = pdist.quantile(p[:m], wq[:m], rng.uniform(size=(m, 1)), tail)[:, 0]
        return np.where(v > 0, np.maximum(0.6 * v, 0.11), 0.0)
    level_map = pdist.fit_level_map(p, wq, truth(n), tail)
    y_new = truth(n)
    u = pdist.pit(p, wq, y_new, tail, rng=np.random.default_rng(8), level_map=level_map)
    counts, _ = np.histogram(u, bins=10, range=(0, 1))
    assert counts.max() / counts.min() < 1.1
    raw = np.histogram(pdist.pit(p, wq, y_new, tail, rng=np.random.default_rng(8)), bins=10, range=(0, 1))[0]
    assert raw.max() / raw.min() > 1.5                       # it was miscalibrated before


def _calibration_rows(n=30_000, seed=11):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.1, 0.9, n)
    wq = rng.gamma(2.0, 2.0, n)[:, None] * np.array([0.3, 1.0, 2.5, 3.2, 5.0])[None, :] + 0.2
    # observations from a sharper occurrence than the raw p says: the map must correct it
    y = pdist.quantile(np.clip(1.3 * p - 0.1, 0, 1), wq, rng.uniform(size=(n, 1)),
                       pdist.TailParams(xi=0.1, scale=0.5))[:, 0]
    groups, days = np.repeat(np.arange(30), n // 30), np.tile(np.arange(n // 30), 30)
    return p, wq, y, groups, days


def test_calibration_occurrence_map_is_the_isotonic_regression():
    from sklearn.isotonic import IsotonicRegression
    p, wq, y, groups, days = _calibration_rows()
    cal = pdist.fit_calibration(p, wq, y, groups, days)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, (y > pdist.WET_THRESHOLD_MM) * 1.0)
    new = np.r_[0.0, np.linspace(0.05, 0.95, 50), 1.0]
    np.testing.assert_allclose(pdist.occurrence(cal, new), iso.predict(new), atol=1e-12)


def test_calibration_round_trips_through_json():
    import json
    p, wq, y, groups, days = _calibration_rows()
    cal = pdist.fit_calibration(p, wq, y, groups, days)
    back = pdist.calibration_from_dict(json.loads(json.dumps(pdist.calibration_to_dict(cal))))
    np.testing.assert_array_equal(pdist.point(back, p, wq), pdist.point(cal, p, wq))
    assert back.phi == cal.phi and back.tail == cal.tail


def test_point_is_the_median_of_the_calibrated_distribution():
    p, wq, y, groups, days = _calibration_rows()
    cal = pdist.fit_calibration(p, wq, y, groups, days)
    expected = pdist.median(pdist.occurrence(cal, p), wq, cal.tail, cal.level_map)
    np.testing.assert_array_equal(pdist.point(cal, p, wq), expected)


def test_realisations_do_not_depend_on_the_row_chunking(monkeypatch):
    dates = np.tile(np.arange(300), 4)
    p, wq = _rows(n=1200, p=0.6)
    tail = pdist.TailParams(xi=0.1, scale=0.5)
    whole = pdist.sample(p, wq, tail, n_real=3, phi=0.4, day_index=dates, groups=np.zeros(1200, int), seed=2)
    monkeypatch.setattr(pdist, "_SAMPLE_CHUNK_ROWS", 7)
    chunked = pdist.sample(p, wq, tail, n_real=3, phi=0.4, day_index=dates, groups=np.zeros(1200, int), seed=2)
    np.testing.assert_array_equal(whole, chunked)


def test_level_map_keeps_quantile_and_cdf_inverse():
    p, wq = _rows(n=3, p=0.7)
    tail = pdist.TailParams(xi=0.2, scale=0.4)
    nominal = np.r_[np.linspace(0, 0.99, 100), 0.995, 0.999, 1.0]
    level_map = pdist.LevelMap(nominal, nominal ** 1.5)
    for level in (0.35, 0.6, 0.9, 0.998):
        y = pdist.quantile(p, wq, np.full((3, 1), level), tail, level_map)[:, 0]
        np.testing.assert_allclose(pdist.cdf(p, wq, y, tail, level_map), level, atol=1e-6)
