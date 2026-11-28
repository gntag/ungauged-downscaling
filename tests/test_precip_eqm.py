"""
test_precip_eqm.py
==================
Unit + property tests for the precipitation EQM correction (PR-next-EQM):

  * downscaling.bias_correct.blended_precip_eqm        — the shipped final estimator
  * downscaling.bias_correct.seasonal_precip_eqm       — interpolation DOY-window QM
  * run_loocv_validation._precip_point_estimate        — metric point estimate

Run:  pytest tests/test_precip_eqm.py -q
"""

import numpy as np
import pandas as pd

from downscaling.bias_correct import (
    blended_precip_eqm,
    seasonal_precip_eqm,
)


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def _synthetic_donor(n_years: int = 20, seed: int = 0):
    """
    Build a donor (obs, doy) series with a realistic wet/dry mix and a
    winter-heavy / summer-light seasonal cycle.
    """
    rng = np.random.default_rng(seed)
    days = np.arange(1, 366)
    doy = np.tile(days, n_years)
    m = len(doy)
    # Seasonal wet-day probability: high in winter (DOY~1/365), low in summer (~183)
    season = 0.5 * (1 + np.cos(2 * np.pi * (doy - 1) / 365))   # 1 at winter, 0 at summer
    p_wet = 0.05 + 0.30 * season
    wet = rng.random(m) < p_wet
    # Wet-day intensity: heavier in winter
    scale = 3.0 + 12.0 * season
    obs = np.where(wet, rng.gamma(shape=1.3, scale=scale, size=m), 0.0)
    return obs, doy


def _synthetic_target(n_days: int = 2000, mean_occ: float = 0.2, seed: int = 1):
    """Target model best-estimate (src), occurrence prob, and DOY."""
    rng = np.random.default_rng(seed)
    doy = rng.integers(1, 366, size=n_days)
    occ = np.clip(rng.beta(2, 6, size=n_days), 0, 1)  # mean ~0.25
    # src correlates with occ but compressed (as the real Gamma model is)
    src = occ * (4.0 + rng.gamma(1.5, 2.0, size=n_days))
    return src, occ, doy


def _synthetic_paired_donor(n_years: int = 20, seed: int = 0):
    """Donor (obs, cerra, doy) where CERRA correlates with obs but is biased low."""
    obs, doy = _synthetic_donor(n_years=n_years, seed=seed)
    rng = np.random.default_rng(seed + 100)
    # CERRA sees ~60% of obs magnitude plus noise, dry when obs dry-ish
    cerra = np.clip(0.6 * obs + rng.normal(0, 2.0, size=len(obs)), 0, None)
    return obs, cerra, doy


# ===========================================================================
# seasonal_precip_eqm (plain EQM)
# ===========================================================================

class TestSeasonalEqm:

    def test_output_non_negative_and_shape(self):
        donor_obs, donor_doy = _synthetic_donor()
        rng = np.random.default_rng(5)
        n = 1000
        doy = rng.integers(1, 366, size=n)
        pred = np.clip(rng.gamma(1.2, 4.0, size=n), 0, None)
        donor_pred = np.clip(rng.gamma(1.2, 4.0, size=len(donor_obs)), 0, None)
        out = seasonal_precip_eqm(pred, doy, donor_obs, donor_pred, donor_doy)
        assert out.shape == pred.shape
        assert np.all(out[np.isfinite(out)] >= 0.0)

    def test_nan_preserved(self):
        donor_obs, donor_doy = _synthetic_donor()
        rng = np.random.default_rng(6)
        n = 300
        doy = rng.integers(1, 366, size=n)
        pred = np.clip(rng.gamma(1.2, 4.0, size=n), 0, None)
        pred[7] = np.nan
        donor_pred = np.clip(rng.gamma(1.2, 4.0, size=len(donor_obs)), 0, None)
        out = seasonal_precip_eqm(pred, doy, donor_obs, donor_pred, donor_doy)
        assert np.isnan(out[7])

    def test_all_dry_donor_gives_non_negative(self):
        """Degenerate donor (no wet days) must not crash and stays >= 0."""
        donor_doy = np.tile(np.arange(1, 366), 5)
        donor_obs = np.zeros_like(donor_doy, dtype=float)
        donor_pred = np.zeros_like(donor_doy, dtype=float)
        rng = np.random.default_rng(7)
        n = 200
        pred = np.clip(rng.gamma(1.2, 4.0, size=n), 0, None)
        doy = rng.integers(1, 366, size=n)
        out = seasonal_precip_eqm(pred, doy, donor_obs, donor_pred, donor_doy)
        assert np.all(out[np.isfinite(out)] >= 0.0)


# ===========================================================================
# run_loocv_validation wiring helpers
# ===========================================================================

class TestWiringHelpers:

    def test_point_estimate_prefers_eqm(self):
        from run_loocv_validation import _precip_point_estimate
        df = pd.DataFrame({
            "precip_best_eqm":  [7.0, 8.0],
            "precip_best":      [1.0, 1.0],
            "precip_occ_prob":  [1.0, 1.0],
            "precip_p50":       [2.0, 2.0],
        })
        np.testing.assert_allclose(_precip_point_estimate(df), [7.0, 8.0])

    def test_point_estimate_falls_back_to_best_then_p50(self):
        from run_loocv_validation import _precip_point_estimate
        df_best = pd.DataFrame({"precip_best": [3.0, 4.0]})
        np.testing.assert_allclose(_precip_point_estimate(df_best), [3.0, 4.0])
        df_p50 = pd.DataFrame({
            "precip_occ_prob": [0.9, 0.1],
            "precip_p50":      [5.0, 5.0],
        })
        np.testing.assert_allclose(_precip_point_estimate(df_p50), [5.0, 0.0])


# ===========================================================================
# End-to-end property: totals restored toward observed (donor climatology)
# ===========================================================================

def test_end_to_end_totals_restored():
    """
    With donors and target from the same climate, the blended estimate should
    restore the target total toward the observed climatology rather than the
    compressed model total.
    """
    donor_obs, donor_cerra, donor_doy = _synthetic_paired_donor(seed=10)
    # Target's own obs (reference) + a CERRA that sees ~60% of it
    tgt_obs, tgt_cerra, tgt_doy = _synthetic_paired_donor(seed=11)
    # Compressed model: occ ~ true wet prob, amount ~ constant (mimics the bug)
    rng = np.random.default_rng(12)
    occ = np.where(tgt_obs > 0.1, 0.9, 0.1) * rng.uniform(0.8, 1.0, size=len(tgt_obs))
    src = occ * 7.0    # near-constant amount

    out = blended_precip_eqm(tgt_cerra, src, tgt_doy,
                             donor_obs, donor_cerra, donor_doy, alpha=0.6)

    src_ratio = src.sum() / tgt_obs.sum()
    blend_ratio = np.nansum(out) / tgt_obs.sum()
    # Blend must be much closer to 1.0 than the compressed source
    assert abs(blend_ratio - 1.0) < abs(src_ratio - 1.0)
    assert 0.6 < blend_ratio < 1.4


# ===========================================================================
# blended_precip_eqm  (the shipped final estimator)
# ===========================================================================

class TestBlendedEqm:

    def test_shape_and_non_negative(self):
        donor_obs, donor_cerra, donor_doy = _synthetic_paired_donor()
        rng = np.random.default_rng(30)
        n = 1500
        doy = rng.integers(1, 366, size=n)
        cerra = np.clip(rng.gamma(1.2, 4.0, size=n), 0, None)
        src = np.clip(rng.gamma(1.2, 3.0, size=n), 0, None)
        out = blended_precip_eqm(cerra, src, doy, donor_obs, donor_cerra, donor_doy)
        assert out.shape == cerra.shape
        assert np.all(out[np.isfinite(out)] >= 0.0)

    def test_alpha_zero_returns_src(self):
        donor_obs, donor_cerra, donor_doy = _synthetic_paired_donor()
        rng = np.random.default_rng(31)
        n = 400
        doy = rng.integers(1, 366, size=n)
        cerra = np.clip(rng.gamma(1.2, 4.0, size=n), 0, None)
        src = np.clip(rng.gamma(1.2, 3.0, size=n), 0, None)
        out = blended_precip_eqm(cerra, src, doy, donor_obs, donor_cerra, donor_doy,
                                 alpha=0.0)
        np.testing.assert_allclose(out, np.clip(src, 0, None), rtol=1e-6)

    def test_alpha_one_equals_qm_of_cerra(self):
        donor_obs, donor_cerra, donor_doy = _synthetic_paired_donor()
        rng = np.random.default_rng(32)
        n = 400
        doy = rng.integers(1, 366, size=n)
        cerra = np.clip(rng.gamma(1.2, 4.0, size=n), 0, None)
        src = np.clip(rng.gamma(1.2, 3.0, size=n), 0, None)
        out = blended_precip_eqm(cerra, src, doy, donor_obs, donor_cerra, donor_doy,
                                 alpha=1.0)
        qm = seasonal_precip_eqm(cerra, doy, donor_obs, donor_cerra, donor_doy)
        np.testing.assert_allclose(out, np.clip(qm, 0, None), rtol=1e-6, equal_nan=True)

    def test_nan_cerra_preserved(self):
        donor_obs, donor_cerra, donor_doy = _synthetic_paired_donor()
        rng = np.random.default_rng(33)
        n = 300
        doy = rng.integers(1, 366, size=n)
        cerra = np.clip(rng.gamma(1.2, 4.0, size=n), 0, None)
        cerra[5] = np.nan
        src = np.clip(rng.gamma(1.2, 3.0, size=n), 0, None)
        out = blended_precip_eqm(cerra, src, doy, donor_obs, donor_cerra, donor_doy,
                                 alpha=0.6)
        assert np.isnan(out[5])

    def test_blend_between_components(self):
        """0<alpha<1 output lies between src and QM(CERRA) on wet days."""
        donor_obs, donor_cerra, donor_doy = _synthetic_paired_donor(seed=3)
        rng = np.random.default_rng(34)
        n = 800
        doy = rng.integers(1, 366, size=n)
        cerra = np.clip(rng.gamma(1.3, 5.0, size=n), 0, None)
        src = np.clip(rng.gamma(1.2, 3.0, size=n), 0, None)
        qm = np.clip(seasonal_precip_eqm(cerra, doy, donor_obs, donor_cerra, donor_doy), 0, None)
        out = blended_precip_eqm(cerra, src, doy, donor_obs, donor_cerra, donor_doy,
                                 alpha=0.6)
        lo = np.minimum(src, qm) - 1e-6
        hi = np.maximum(src, qm) + 1e-6
        assert np.all((out >= lo) & (out <= hi))


# ===========================================================================
# Production gridded path: predict._apply_precip_eqm_delos
# ===========================================================================

class TestDelosGridEqm:

    def _grid(self, n_times=1500, n_points=4, seed=20):
        rng = np.random.default_rng(seed)
        occ = np.clip(rng.beta(2, 6, size=(n_times, n_points)), 0, 1)
        mean = np.full((n_times, n_points), 7.0)
        best = (occ * mean).astype("float32")
        cerra = np.clip(rng.gamma(1.2, 4.0, size=(n_times, n_points)), 0, None).astype("float32")
        dv = {
            "precip_occurrence_prob": occ.astype("float32"),
            "precip_best": best,
        }
        return dv, cerra

    def test_adds_eqm_column_per_point(self):
        from downscaling.predict import _apply_precip_eqm_delos
        donor_obs, donor_cerra, donor_doy = _synthetic_paired_donor(seed=21)
        dv, cerra = self._grid()
        dates = pd.date_range("1990-01-01", periods=dv["precip_best"].shape[0], freq="D")
        _apply_precip_eqm_delos(dv, dates, cerra, donor_obs, donor_cerra, donor_doy)
        assert "precip_best_eqm" in dv
        assert dv["precip_best_eqm"].shape == dv["precip_best"].shape
        assert np.all(dv["precip_best_eqm"] >= 0.0)

    def test_noop_without_donors(self):
        from downscaling.predict import _apply_precip_eqm_delos
        dv, cerra = self._grid()
        dates = pd.date_range("1990-01-01", periods=dv["precip_best"].shape[0], freq="D")
        _apply_precip_eqm_delos(dv, dates, cerra, None, None, None)
        assert "precip_best_eqm" not in dv

    def test_noop_without_target_cerra(self):
        from downscaling.predict import _apply_precip_eqm_delos
        donor_obs, donor_cerra, donor_doy = _synthetic_paired_donor(seed=23)
        dv, _ = self._grid()
        dates = pd.date_range("1990-01-01", periods=dv["precip_best"].shape[0], freq="D")
        _apply_precip_eqm_delos(dv, dates, None, donor_obs, donor_cerra, donor_doy)
        assert "precip_best_eqm" not in dv


# ===========================================================================
# Fitting once, applying many times
# ===========================================================================

def test_precomputed_transfers_match_direct_call():
    from downscaling.bias_correct import fit_seasonal_precip_transfers
    donor_obs, donor_cerra, donor_doy = _synthetic_paired_donor(seed=40)
    rng = np.random.default_rng(41)
    n = 500
    doy = rng.integers(1, 366, size=n)
    cerra = np.clip(rng.gamma(1.2, 4.0, size=n), 0, None)
    src = np.clip(rng.gamma(1.2, 3.0, size=n), 0, None)

    direct = blended_precip_eqm(cerra, src, doy, donor_obs, donor_cerra, donor_doy, alpha=0.6)
    transfers = fit_seasonal_precip_transfers(donor_obs, donor_cerra, donor_doy)
    reused = blended_precip_eqm(cerra, src, doy, None, None, None, alpha=0.6,
                                transfers=transfers)
    np.testing.assert_allclose(reused, direct, equal_nan=True)


def test_in_range_mapping_is_unit_free():
    """Scaling CERRA (target and donors) by 1000 leaves in-range output unchanged."""
    donor_obs, donor_cerra, donor_doy = _synthetic_paired_donor(seed=42)
    rng = np.random.default_rng(43)
    doy = rng.integers(1, 366, size=300)
    # stay inside every DOY window's donor range, where no mean-delta applies
    cerra = rng.uniform(0, np.median(donor_cerra[donor_cerra > 0.1]), size=300)
    mm = seasonal_precip_eqm(cerra, doy, donor_obs, donor_cerra, donor_doy)
    m = seasonal_precip_eqm(cerra / 1000, doy, donor_obs, donor_cerra / 1000, donor_doy)
    np.testing.assert_allclose(m, mm, rtol=1e-9, atol=1e-9)
