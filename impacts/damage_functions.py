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

SCOPE (v1; AGENTS.md §14)
-------------------------
  - Carbonate recession uses the Lipfert (1989) karst/clean-rain term only
    (Lv = 18.8 um recession per metre of precipitation). No SO2/rain-pH
    pollution term, no temperature/CO2 correction — neither has a sourced
    equation, so neither is implemented (avoids inventing one).
  - Naxian marble constants (MARBLE_CONSTANTS["naxian"], the v1 default)
    are recorded as metadata for provenance and for the future Pentelic
    comparison (an open question). They are NOT applied
    as a multiplier in the recession formula: no literature scaling from
    porosity/grain size to a recession-rate multiplier was found.
  - Freeze-thaw is gated on same-day precipitation above the wet-day
    threshold ("available moisture"). The threshold is a parameter because
    "> 0" would treat the reference blend's drizzle as moisture: that field is
    never exactly 0 mm, while bias-corrected CORDEX dry days are, so "> 0"
    applied two different gates to the two branches.
  - Salt-crystallization counts downward RH crossings only (the
    crystallization event itself, not the subsequent dissolution).
  - A point-year with any missing (NaN) input day is NaN for every index:
    a count that skipped the missing days would be silently low.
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


def marble_constants(marble: str) -> dict:
    """MARBLE_CONSTANTS[marble], or a KeyError naming the valid marbles."""
    try:
        return MARBLE_CONSTANTS[marble]
    except KeyError:
        raise KeyError(
            f"Unknown marble {marble!r}; valid names: {sorted(MARBLE_CONSTANTS)}"
        ) from None


# Output variables written by both damage writers: name -> (units, long_name).
# Units are CF/UDUNITS strings; the cycle counts are dimensionless per year.
INDEX_METADATA: dict[str, tuple[str, str]] = {
    "recession_mm_per_year": (
        "mm year-1", "annual carbonate-stone recession (Lipfert karst term)"),
    "recession_cumulative_mm": (
        "mm", "cumulative carbonate-stone recession"),
    "freeze_thaw_cycles_per_year": (
        "year-1", "freeze-thaw cycles (tmin < 0 <= tmax, same-day precipitation "
                  "above the wet-day threshold)"),
    "salt_crystallization_cycles_per_year": (
        "year-1", "downward crossings of the halite deliquescence RH (75.5 %)"),
}

# The indices that depend on daily precipitation, and so differ between
# precipitation realisations (AGENTS.md §7).
PRECIP_INDICES: tuple[str, ...] = (
    "recession_mm_per_year", "recession_cumulative_mm", "freeze_thaw_cycles_per_year")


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


def _annual_count(
    events: np.ndarray,
    unknown: np.ndarray,
    years: np.ndarray,
    unique_years: np.ndarray,
) -> np.ndarray:
    """Annual event count, NaN for a point-year containing any unknown day."""
    counts = annual_sum(events.astype("float32"), years, unique_years)
    counts[annual_sum(unknown, years, unique_years) > 0] = np.nan
    return counts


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
    *,
    wet_day_mm: float,
) -> np.ndarray:
    """
    Boolean (n_times, n_points): day crosses 0 C (tmin < 0 <= tmax) on a wet
    day (precip_mm > wet_day_mm), the moisture-availability gate.
    """
    return (tmin_c < 0.0) & (tmax_c >= 0.0) & (precip_mm > wet_day_mm)


def freeze_thaw_cycles(
    tmin_c: np.ndarray,
    tmax_c: np.ndarray,
    precip_mm: np.ndarray,
    years: np.ndarray,
    unique_years: np.ndarray,
    *,
    wet_day_mm: float,
) -> np.ndarray:
    """Annual freeze-thaw cycle count, shape (n_years, n_points)."""
    events = is_freeze_thaw_day(tmin_c, tmax_c, precip_mm, wet_day_mm=wet_day_mm)
    unknown = ~(np.isfinite(tmin_c) & np.isfinite(tmax_c) & np.isfinite(precip_mm))
    return _annual_count(events, unknown, years, unique_years)


def _salt_unknown_days(rh_pct: np.ndarray) -> np.ndarray:
    """Days whose crossing status is unknown: missing, or the day after one."""
    unknown = ~np.isfinite(rh_pct)
    unknown[1:] |= unknown[:-1].copy()
    return unknown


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
    # A crossing on day t depends on day t-1 too, so a missing day also makes
    # the following day unknown (possibly in the next year).
    return _annual_count(is_salt_crystallization_day(rh_pct), _salt_unknown_days(rh_pct),
                         years, unique_years)


# ---------------------------------------------------------------------------
# All indices at once (the entry point used by both writers)
# ---------------------------------------------------------------------------

def compute_damage_indices(
    tmin_c: np.ndarray,
    tmax_c: np.ndarray,
    precip_mm: np.ndarray,
    rh_pct: np.ndarray,
    years: np.ndarray,
    unique_years: np.ndarray | None = None,
    *,
    wet_day_mm: float,
) -> dict[str, np.ndarray]:
    """
    Every damage index for the daily (n_times, n_points) arrays, one row per
    entry of unique_years (default: every year present). Keys are the
    INDEX_METADATA names.

    A point-year with any NaN input day is NaN in every index, and the
    cumulative recession is NaN from that year on.
    """
    if unique_years is None:
        unique_years = np.unique(years)
    any_missing = ~(np.isfinite(tmin_c) & np.isfinite(tmax_c)
                    & np.isfinite(precip_mm) & np.isfinite(rh_pct))

    recession_mm = annual_sum(daily_recession_um(precip_mm), years, unique_years) / 1000.0
    freeze_thaw = _annual_count(
        is_freeze_thaw_day(tmin_c, tmax_c, precip_mm, wet_day_mm=wet_day_mm),
        any_missing, years, unique_years)
    salt = _annual_count(is_salt_crystallization_day(rh_pct),
                         any_missing | _salt_unknown_days(rh_pct), years, unique_years)
    recession_mm[annual_sum(any_missing, years, unique_years) > 0] = np.nan

    return {
        "recession_mm_per_year": recession_mm,
        "recession_cumulative_mm": np.cumsum(recession_mm, axis=0),
        "freeze_thaw_cycles_per_year": freeze_thaw,
        "salt_crystallization_cycles_per_year": salt,
    }
