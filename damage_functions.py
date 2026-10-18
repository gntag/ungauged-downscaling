"""
damage_functions.py
====================
Damage-index computation for the Delos archaeological site — the second
stage of the beta damage-function experiment (AGENTS.md, "Damage functions (beta)").

Consumes the daily climate arrays already produced by
post_processing_cerra_downscaling.py (tmean_c, tmin_c, tmax_c, rh_pct,
precip_mm; shape (n_times, n_points), whole Delos grid) and derives three
independent, whole-island damage indices. No retraining or coupling to the
LightGBM pipeline — these are pure functions of the daily arrays.

INDICES (kept separate; v1 has no blended score)
----------------------------------------------------------------
  carbonate_recession        marble surface loss, mm/year and cumulative mm
  freeze_thaw_cycles         cycles/year where tmin < 0 <= tmax with rain
  salt_crystallization_cycles cycles/year where RH crosses the halite
                              deliquescence point (75.5%) downward

SCOPE (v1, per Design Decision Record)
----------------------------------------
  - Carbonate recession uses the Lipfert (1989) karst/clean-rain term only
    (Lv = 18.8 um recession per metre of precipitation). No SO2/rain-pH
    pollution term, no temperature/CO2 correction — neither has a sourced
    equation, so neither is implemented (avoids inventing one).
  - Naxian marble constants (MARBLE_CONSTANTS["naxian"], the v1 default)
    are recorded as metadata for provenance and for the future Pentelic
    comparison (an open question). They are NOT applied
    as a multiplier in the recession formula: no literature scaling from
    porosity/grain size to a recession-rate multiplier was found.
  - Freeze-thaw is gated on same-day precip_mm > 0 ("available moisture").
  - Salt-crystallization counts downward RH crossings only (the
    crystallization event itself, not the subsequent dissolution).
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

# Lipfert (1989) clean-rain ("karst") recession coefficient: micrometres of
# carbonate-stone recession per metre of precipitation, derived from calcite
# solubility in equilibrium with ~330 ppm atmospheric CO2.
LV_UM_PER_M: float = 18.8

# Deliquescence relative humidity of halite (NaCl) — the RH below which
# dissolved salt crystallizes. Relevant given Delos's sea-salt aerosol
# exposure.
HALITE_DRH_PCT: float = 75.5

# ---------------------------------------------------------------------------
# Marble material constants (metadata only — see module docstring)
# ---------------------------------------------------------------------------
MARBLE_CONSTANTS: dict[str, dict] = {
    "naxian": {
        "density_g_cm3": 2.71,
        "porosity_pct": 0.3,
        "grain_size_mm": 15.0,
        "notes": (
            "coarse-grained (crystals up to 15 mm, among the largest-grained "
            "marbles known); >98% calcite purity; coarse grain boundaries "
            "more susceptible to thermal-cycling disintegration despite low "
            "bulk porosity"
        ),
    },
    "pentelic": {
        "density_g_cm3": 2.72,
        "porosity_pct": 0.4,
        "grain_size_mm": 0.6,
        "notes": (
            "fine-grained; low porosity but documented as vulnerable at high "
            "humidity despite that — fine intercrystalline boundaries "
            "promote hygric micro-cracking"
        ),
    },
}

DEFAULT_MARBLE: str = "naxian"


# ---------------------------------------------------------------------------
# Shared annual aggregation
# ---------------------------------------------------------------------------

def annual_sum(
    daily_values: np.ndarray,
    years: np.ndarray,
    unique_years: np.ndarray,
) -> np.ndarray:
    """
    Sum a (n_times, n_points) daily array into (n_years, n_points) totals,
    one row per entry in unique_years.
    """
    return np.stack(
        [daily_values[years == year].sum(axis=0) for year in unique_years],
        axis=0,
    )


# ---------------------------------------------------------------------------
# Carbonate stone surface recession
# ---------------------------------------------------------------------------

def daily_recession_um(precip_mm: np.ndarray) -> np.ndarray:
    """Per-day karst-term recession (micrometres) from daily precipitation (mm)."""
    precip_m = precip_mm / 1000.0
    return precip_m * LV_UM_PER_M


def carbonate_recession(
    precip_mm: np.ndarray,
    years: np.ndarray,
    unique_years: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Annual and cumulative carbonate-stone recession (mm), from daily
    precipitation (mm). Returns (annual_mm, cumulative_mm), each shape
    (n_years, n_points).
    """
    annual_um = annual_sum(daily_recession_um(precip_mm), years, unique_years)
    annual_mm = annual_um / 1000.0
    cumulative_mm = np.cumsum(annual_mm, axis=0)
    return annual_mm, cumulative_mm


# ---------------------------------------------------------------------------
# Freeze-thaw cycle count
# ---------------------------------------------------------------------------

def is_freeze_thaw_day(
    tmin_c: np.ndarray,
    tmax_c: np.ndarray,
    precip_mm: np.ndarray,
) -> np.ndarray:
    """
    Boolean (n_times, n_points): day crosses 0 C (tmin < 0 <= tmax) with
    same-day precipitation as the moisture-availability gate.
    """
    return (tmin_c < 0.0) & (tmax_c >= 0.0) & (precip_mm > 0.0)


def freeze_thaw_cycles(
    tmin_c: np.ndarray,
    tmax_c: np.ndarray,
    precip_mm: np.ndarray,
    years: np.ndarray,
    unique_years: np.ndarray,
) -> np.ndarray:
    """Annual freeze-thaw cycle count, shape (n_years, n_points)."""
    daily = is_freeze_thaw_day(tmin_c, tmax_c, precip_mm).astype("float32")
    return annual_sum(daily, years, unique_years)


# ---------------------------------------------------------------------------
# Salt crystallization cycle count
# ---------------------------------------------------------------------------

def is_salt_crystallization_day(rh_pct: np.ndarray) -> np.ndarray:
    """
    Boolean (n_times, n_points): RH crosses HALITE_DRH_PCT downward relative
    to the previous day (the crystallization event). Day 0 is always False
    (no previous day to cross from).
    """
    below = rh_pct < HALITE_DRH_PCT
    was_above = np.zeros_like(below, dtype=bool)
    was_above[1:] = rh_pct[:-1] >= HALITE_DRH_PCT
    return below & was_above


def salt_crystallization_cycles(
    rh_pct: np.ndarray,
    years: np.ndarray,
    unique_years: np.ndarray,
) -> np.ndarray:
    """Annual salt-crystallization cycle count, shape (n_years, n_points)."""
    daily = is_salt_crystallization_day(rh_pct).astype("float32")
    return annual_sum(daily, years, unique_years)
