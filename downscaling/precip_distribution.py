"""
precip_distribution.py
======================
The predictive distribution of daily precipitation that the hurdle models
already define (AGENTS.md §7), and the two products drawn from it:

  - a point estimate, the predictive median (``median``), which is what daily
    absolute error rewards (Gneiting 2011);
  - calibrated random realisations (``sample``), which keep the wet-day
    frequency, intensity and extremes that a point series cannot. Maraun (2013)
    shows that inflating one series (quantile mapping, or the former
    0.6·QM + 0.4·hurdle blend) costs point skill; noise from the predictive
    distribution, as in Wong et al. (2014), does not.

The distribution of one station-day (or Delos point-day):

  P(Y = 0)        = 1 − p               p = precip_occ_prob
  Y | wet         quantile function Q_wet(τ), τ ∈ (0, 1):
                    linear from the wet threshold at τ = 0 through the wet-day
                    quantile models at τ = 0.1, 0.5, 0.9, 0.95, 0.99 (made
                    non-decreasing), and a generalized Pareto tail above 0.99:
                    Q_wet(τ) = q99 + σ/ξ · [((1 − τ)/0.01)^(−ξ) − 1],
                    σ = scale · q95, with (ξ, scale) one pair for all rows
                    (fit_tail).

The wet-day quantile models are not calibrated quantiles (train.py upweights
extreme days for p90-p99), so a level map recalibrates the wet part: the
corrected Q_wet(τ) is the raw Q_wet(H⁻¹(τ)), H the distribution of the raw wet
PIT of observed wet days on training rows (fit_level_map). The occurrence
probability is recalibrated separately, by the caller.

Scores: ``crps`` (for a deterministic series, such as raw CERRA, CRPS equals
the absolute error, so the two compare directly) and ``pit``.

Realisations draw the mixed level u from a Gaussian AR(1) copula, one chain per
group (a station, or the whole Delos grid, so every point shares each day's
level), after Vandeskog et al. (2026). Its lag-1 correlation phi is chosen so
that consecutive wet days occur as often as observed (fit_phi).

Calibration (fit_calibration) bundles everything fitted on out-of-fold rows:
an isotonic map of the occurrence probability, the tail, the level map and
phi. ``point`` and ``realisations`` apply it to raw model output; this is what
production (predict.predict_delos) and cross-validation (oof.add_precip_point)
both call.

NumPy/SciPy, plus scikit-learn's isotonic regression for the occurrence map;
no pandas, no I/O.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import signal, stats
from sklearn.isotonic import IsotonicRegression

from downscaling.config import EXTRA_QUANTILES, PRECIP_OCCURRENCE_MM, QUANTILES

WET_THRESHOLD_MM = PRECIP_OCCURRENCE_MM
# The wet-day quantile models train.py fits, in this order (precip_p10 … precip_p99).
WET_LEVELS = tuple(sorted(QUANTILES + EXTRA_QUANTILES))
WET_COLUMNS = tuple(f"precip_p{round(q * 100)}" for q in WET_LEVELS)
_KNOT_LEVELS = np.array((0.0,) + WET_LEVELS)
_TAIL_LEVEL = WET_LEVELS[-1]
_TAIL_SCALE_KNOT = WET_LEVELS.index(0.95) + 1      # σ is relative to q95 (index in the knot table)
_MIN_TAIL_EXCEEDANCES = 50
_SAMPLE_CHUNK_ROWS = 200_000


class TailParams(NamedTuple):
    """Generalized Pareto tail above the top wet knot: shape xi, scale as a multiple of q95."""
    xi: float
    scale: float


class LevelMap(NamedTuple):
    """Wet-level recalibration: nominal level τ -> the raw level H⁻¹(τ) to read
    the wet quantile at. Both increasing, from 0 to 1."""
    nominal: np.ndarray
    corrected: np.ndarray


# Nominal levels of the fitted map: dense near 1, where the extremes are.
_MAP_LEVELS = np.r_[np.linspace(0.0, 0.99, 100), 0.995, 0.998, 0.999, 0.9995, 0.9998, 0.9999, 1.0]


def _knots(wet_q: np.ndarray) -> np.ndarray:
    """(n, 1 + len(WET_LEVELS)) knot values: the wet threshold, then the wet
    quantiles raised to the threshold and made non-decreasing (quantile models
    fitted separately can cross)."""
    wet_q = np.maximum(np.asarray(wet_q, dtype=np.float64), WET_THRESHOLD_MM)
    knots = np.concatenate([np.full((len(wet_q), 1), WET_THRESHOLD_MM), wet_q], axis=1)
    return np.maximum.accumulate(knots, axis=1)


def _wet_quantile(knots: np.ndarray, tau: np.ndarray, tail: TailParams) -> np.ndarray:
    """Q_wet at levels tau, shape (n, m), for rows with the given knots."""
    tau = np.clip(tau, 0.0, 1.0 - 1e-12)
    seg = np.clip(np.searchsorted(_KNOT_LEVELS, tau, side="right") - 1, 0, len(WET_LEVELS) - 1)
    v0 = np.take_along_axis(knots, seg, axis=1)
    v1 = np.take_along_axis(knots, seg + 1, axis=1)
    frac = (tau - _KNOT_LEVELS[seg]) / (_KNOT_LEVELS[seg + 1] - _KNOT_LEVELS[seg])
    body = v0 + np.clip(frac, 0.0, 1.0) * (v1 - v0)

    q_top = knots[:, -1:]
    sigma = tail.scale * knots[:, _TAIL_SCALE_KNOT:_TAIL_SCALE_KNOT + 1]
    exceed = (1.0 - tau) / (1.0 - _TAIL_LEVEL)
    with np.errstate(divide="ignore", invalid="ignore"):
        if abs(tail.xi) < 1e-9:
            gpd = q_top - sigma * np.log(exceed)
        else:
            gpd = q_top + sigma / tail.xi * (exceed ** (-tail.xi) - 1.0)
    return np.where(tau > _TAIL_LEVEL, gpd, body)


def quantile(p_wet, wet_q, u, tail: TailParams, level_map: LevelMap | None = None) -> np.ndarray:
    """
    Predictive quantiles at mixed levels u.

    p_wet : (n,) occurrence probability; wet_q : (n, len(WET_LEVELS)) wet-day
    quantiles; u : levels broadcastable to (n, m). Returns (n, m) mm, 0 where
    u falls in the dry mass (u ≤ 1 − p).
    """
    p = np.clip(np.asarray(p_wet, dtype=np.float64), 0.0, 1.0)[:, None]
    u = np.broadcast_to(np.asarray(u, dtype=np.float64), (len(p), np.shape(u)[-1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = np.where(p > 0, (u - (1.0 - p)) / p, 0.0)
    if level_map is not None:
        tau = np.interp(tau, level_map.nominal, level_map.corrected)
    wet = _wet_quantile(_knots(wet_q), tau, tail)
    return np.where(u > 1.0 - p, wet, 0.0)


def median(p_wet, wet_q, tail: TailParams, level_map: LevelMap | None = None) -> np.ndarray:
    """The predictive median: 0 when p ≤ 0.5, else Q_wet(1 − 0.5/p). The point product."""
    return quantile(p_wet, wet_q, np.array([[0.5]]), tail, level_map)[:, 0]


def cdf(p_wet, wet_q, y, tail: TailParams, level_map: LevelMap | None = None) -> np.ndarray:
    """F(y) = 1 − p + p·F_wet(y) for y above the wet threshold; 1 − p at or below it."""
    p = np.clip(np.asarray(p_wet, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y, dtype=np.float64)
    knots = _knots(wet_q)

    # Body: the segment j with knots[j] ≤ y < knots[j+1].
    j = np.clip((knots <= y[:, None]).sum(axis=1) - 1, 0, len(WET_LEVELS) - 1)[:, None]
    v0 = np.take_along_axis(knots, j, axis=1)[:, 0]
    v1 = np.take_along_axis(knots, j + 1, axis=1)[:, 0]
    k0, k1 = _KNOT_LEVELS[j[:, 0]], _KNOT_LEVELS[j[:, 0] + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        body = np.where(v1 > v0, k0 + (y - v0) / (v1 - v0) * (k1 - k0), k1)

    # Tail above the top knot.
    q_top = knots[:, -1]
    sigma = tail.scale * knots[:, _TAIL_SCALE_KNOT]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = (y - q_top) / sigma
        if abs(tail.xi) < 1e-9:
            surv = np.exp(-x)
        else:
            surv = np.maximum(1.0 + tail.xi * x, 0.0) ** (-1.0 / tail.xi)
    tail_cdf = 1.0 - (1.0 - _TAIL_LEVEL) * surv
    f_wet = np.where(y > q_top, tail_cdf, np.clip(body, 0.0, _TAIL_LEVEL))
    if level_map is not None:
        f_wet = np.interp(f_wet, level_map.corrected, level_map.nominal)
    out = np.where(y > WET_THRESHOLD_MM, 1.0 - p + p * f_wet, 1.0 - p)
    return np.where(np.isnan(y), np.nan, out)


def pit(p_wet, wet_q, y, tail: TailParams, rng: np.random.Generator,
        level_map: LevelMap | None = None) -> np.ndarray:
    """Probability integral transform, randomised over the dry mass for dry observations."""
    f = cdf(p_wet, wet_q, y, tail, level_map)
    dry = np.asarray(y) <= WET_THRESHOLD_MM
    p = np.clip(np.asarray(p_wet, dtype=np.float64), 0.0, 1.0)
    return np.where(dry, rng.uniform(size=len(f)) * (1.0 - p), f)


def crps(p_wet, wet_q, y, tail: TailParams, level_map: LevelMap | None = None,
         n_levels: int = 200, chunk: int = 100_000) -> np.ndarray:
    """
    Continuous ranked probability score, 2∫₀¹ QS_τ(Q(τ), y) dτ, on a midpoint
    grid of n_levels levels (the tail beyond 1 − 1/(2·n_levels) is left out).
    A point mass gives |y − x|, so CERRA's absolute error is its CRPS.
    """
    y = np.asarray(y, dtype=np.float64)
    p_wet = np.asarray(p_wet)
    wet_q = np.asarray(wet_q)
    levels = ((np.arange(n_levels) + 0.5) / n_levels)[None, :]
    out = np.empty(len(y))
    for start in range(0, len(y), chunk):
        sl = slice(start, start + chunk)
        q = quantile(p_wet[sl], wet_q[sl], levels, tail, level_map)
        yy = y[sl, None]
        qs = ((yy < q).astype(np.float64) - levels) * (q - yy)
        out[sl] = 2.0 * qs.mean(axis=1)
    return out


def fit_tail(wet_q, y) -> TailParams:
    """
    Fit the generalized Pareto tail on the observed excesses over each row's
    top wet knot, normalised by its q95 (rows: training station-days).
    """
    knots = _knots(wet_q)
    y = np.asarray(y, dtype=np.float64)
    over = y > knots[:, -1]
    excess = (y[over] - knots[over, -1]) / knots[over, _TAIL_SCALE_KNOT]
    if len(excess) < _MIN_TAIL_EXCEEDANCES:
        raise ValueError(f"only {len(excess)} exceedances of the top wet quantile; "
                         f"the tail needs {_MIN_TAIL_EXCEEDANCES}")
    xi, _, scale = stats.genpareto.fit(excess, floc=0.0)
    return TailParams(float(xi), float(scale))


def fit_level_map(p_wet, wet_q, y, tail: TailParams) -> LevelMap:
    """
    Fit the wet-level recalibration on training rows: H is the empirical
    distribution of the raw wet PIT F_wet(y) of the observed wet days, and the
    map reads H⁻¹ at _MAP_LEVELS.
    """
    p = np.clip(np.asarray(p_wet, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y, dtype=np.float64)
    use = (y > WET_THRESHOLD_MM) & (p > 1e-6)
    f = cdf(p[use], np.asarray(wet_q)[use], y[use], tail)
    tau = np.clip((f - (1.0 - p[use])) / p[use], 0.0, 1.0)
    corrected = np.quantile(tau, _MAP_LEVELS)
    corrected[0], corrected[-1] = 0.0, 1.0
    # strictly increasing, so the map inverts in cdf()
    corrected = np.maximum.accumulate(corrected) + np.arange(len(corrected)) * 1e-12
    return LevelMap(_MAP_LEVELS.copy(), np.minimum(corrected, 1.0))


def fit_phi(p_wet, wet, groups, day_index, max_pairs: int = 400_000, seed: int = 0) -> float:
    """
    The AR(1) correlation of the latent Gaussian levels at which the
    realisations' consecutive-day wet pairs (wet when the level exceeds the
    1 − p quantile) are as frequent as the observed ones, on rows of
    consecutive days within each group. Solved by bisection with common random
    numbers on at most ``max_pairs`` pairs.
    """
    p = np.clip(np.asarray(p_wet, dtype=np.float64), 1e-6, 1 - 1e-6)
    wet = np.asarray(wet, dtype=bool)
    groups = np.asarray(groups)
    day_index = np.asarray(day_index)
    order = np.lexsort((day_index, groups))
    p, wet, g, d = p[order], wet[order], groups[order], day_index[order]
    pair = np.flatnonzero((g[1:] == g[:-1]) & (d[1:] - d[:-1] == 1))
    rng = np.random.default_rng(seed)
    if len(pair) > max_pairs:
        pair = rng.choice(pair, max_pairs, replace=False)
    a1, a2 = stats.norm.ppf(1 - p[pair]), stats.norm.ppf(1 - p[pair + 1])
    observed = np.mean(wet[pair] & wet[pair + 1])
    e1, e2 = rng.standard_normal(len(pair)), rng.standard_normal(len(pair))

    def wet_pairs(phi):
        return np.mean((e1 > a1) & (phi * e1 + np.sqrt(1 - phi**2) * e2 > a2))

    lo, hi = -0.5, 0.99
    for _ in range(40):
        mid = (lo + hi) / 2
        if wet_pairs(mid) < observed:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / 2)


def sample(
    p_wet, wet_q, tail: TailParams, n_real: int, phi: float,
    day_index, groups, seed: int, level_map: LevelMap | None = None,
) -> np.ndarray:
    """
    (n, n_real) float32 realisations. Each group (a station, or a whole grid)
    gets its own Gaussian AR(1) chain of levels over its day range, with
    stationary N(0, 1) margins and lag-1 correlation phi; every row of the
    group on the same day takes that day's level. Reproducible for a seed.
    """
    p_wet = np.asarray(p_wet)
    wet_q = np.asarray(wet_q)
    day_index = np.asarray(day_index)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    out = np.empty((len(p_wet), n_real), dtype=np.float32)
    innovation = np.sqrt(1.0 - phi**2)
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        days = day_index[rows]
        d0 = days.min()
        eps = rng.standard_normal((days.max() - d0 + 1, n_real))
        drive = eps * innovation
        drive[0] = eps[0]                      # start the chain at its stationary N(0, 1)
        z = signal.lfilter([1.0], [1.0, -phi], drive, axis=0)
        # In row chunks: a whole grid at once would need several GB of float64 levels.
        for start in range(0, len(rows), _SAMPLE_CHUNK_ROWS):
            sub = rows[start:start + _SAMPLE_CHUNK_ROWS]
            u = stats.norm.cdf(z[day_index[sub] - d0])
            out[sub] = quantile(p_wet[sub], wet_q[sub], u, tail, level_map)
    return out


# ---------------------------------------------------------------------------
# Calibration: fitted once on out-of-fold rows, applied to raw model output
# ---------------------------------------------------------------------------

class Calibration(NamedTuple):
    """The out-of-fold fit that turns raw hurdle output into the calibrated
    distribution: the occurrence map (isotonic, piecewise linear through
    (occ_x, occ_y)), the GPD tail, the wet-level map and the AR(1) phi."""
    occ_x: np.ndarray
    occ_y: np.ndarray
    tail: TailParams
    level_map: LevelMap
    phi: float


def fit_calibration(p_raw, wet_q, y, groups, day_index) -> Calibration:
    """
    Fit the calibration on rows that carry an observation: raw occurrence
    probability p_raw, wet-day quantiles wet_q, observed y (mm), and for phi
    each row's group (station) and day number (consecutive days differ by 1).
    """
    p_raw = np.clip(np.asarray(p_raw, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y, dtype=np.float64)
    wet = y > WET_THRESHOLD_MM
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_raw, wet.astype(float))
    occ_x, occ_y = np.asarray(iso.X_thresholds_, float), np.asarray(iso.y_thresholds_, float)
    p = np.interp(p_raw, occ_x, occ_y)
    tail = fit_tail(wet_q, y)
    return Calibration(occ_x, occ_y, tail, fit_level_map(p, wet_q, y, tail),
                       fit_phi(p, wet, groups, day_index))


def occurrence(cal: Calibration, p_raw) -> np.ndarray:
    """The calibrated occurrence probability of raw model probabilities."""
    return np.interp(np.clip(np.asarray(p_raw, dtype=np.float64), 0.0, 1.0), cal.occ_x, cal.occ_y)


def point(cal: Calibration, p_raw, wet_q) -> np.ndarray:
    """The point product: the predictive median of the calibrated distribution."""
    return median(occurrence(cal, p_raw), wet_q, cal.tail, cal.level_map)


def realisations(cal: Calibration, p_raw, wet_q, n_real: int, day_index, groups, seed: int) -> np.ndarray:
    """``sample`` from the calibrated distribution, with the calibration's phi."""
    return sample(occurrence(cal, p_raw), wet_q, cal.tail, n_real, cal.phi, day_index, groups, seed,
                  cal.level_map)


def calibration_to_dict(cal: Calibration) -> dict:
    """A JSON-ready dict of the calibration (calibration_from_dict inverts it)."""
    return {"occ_x": cal.occ_x.tolist(), "occ_y": cal.occ_y.tolist(),
            "tail_xi": cal.tail.xi, "tail_scale": cal.tail.scale,
            "level_nominal": cal.level_map.nominal.tolist(),
            "level_corrected": cal.level_map.corrected.tolist(), "phi": cal.phi}


def calibration_from_dict(d: dict) -> Calibration:
    return Calibration(np.asarray(d["occ_x"], float), np.asarray(d["occ_y"], float),
                       TailParams(float(d["tail_xi"]), float(d["tail_scale"])),
                       LevelMap(np.asarray(d["level_nominal"], float), np.asarray(d["level_corrected"], float)),
                       float(d["phi"]))
