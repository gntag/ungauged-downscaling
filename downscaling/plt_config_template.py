"""
plt_config_template.py
======================
Template for downscaling/plt_config.py — copy to plt_config.py and fill in
the MACHINE-SPECIFIC sections before running the plotting scripts.

HOW TO USE
----------
1. Copy this file:
       cp plt_config_template.py plt_config.py          # Linux / macOS
       copy plt_config_template.py plt_config.py        # Windows

2. Fill in every value marked "EDIT" below.

3. plt_config.py is excluded from version control (.gitignore).
   This template (plt_config_template.py) IS version-controlled and contains
   no personal paths.

The input and data paths of the plotting scripts come from downscaling/config.py
(CORDEX_BC_DIR for the bias-corrected files and the ba_<var>.csv tables written
next to them, S2COAST_DIR for the coastline, DELOS_DEM_TIF for the elevation
raster); this file holds only figure outputs and styling.
"""
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Root — auto-derived, no edit needed
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Paths  ← EDIT THESE FOR YOUR MACHINE
# ---------------------------------------------------------------------------

# Directory where projections/plot_ba_data.py writes ba_<var>.png
# (the ba_<var>.csv tables it reads stay in config.CORDEX_BC_DIR).
OUTPUT_DIR = str(_ROOT / "downscaling" / "output" / "plots")  # <-- EDIT IF NEEDED

# Output path for the sea-level-risk two-panel figure.
SEALEVEL_OUTPUT_PATH = str(_ROOT / "downscaling" / "output" / "plots" / "delos_sealevel_risk.png")

# ---------------------------------------------------------------------------
# Custom colour maps
# ---------------------------------------------------------------------------
PRECIP_CMAP = LinearSegmentedColormap.from_list(
    "blue_to_brown",
    ["#1d6ea5", "#5fa2ce", "#aad3e8", "#f7f2ea", "#b07030", "#6b2010"],
)

# ---------------------------------------------------------------------------
# Figure aesthetics
# ---------------------------------------------------------------------------
PLOT_DPI    = 300
FIG_W       = 9.0
MAP_PADDING = 0.005

# ---------------------------------------------------------------------------
# Font sizes (points)
# ---------------------------------------------------------------------------
FONT_BASE           = 14
FONT_AXES_TITLE     = 15
FONT_AXES_LABEL     = 13
FONT_TICK           = 11
FONT_SUPTITLE       = 28
FONT_PANEL_SUBTITLE = 20
FONT_PANEL_LETTER   = 18
FONT_CBAR_LABEL     = 24
FONT_CBAR_TICK      = 20
FONT_NODATA         = 14

# ---------------------------------------------------------------------------
# Colorbar geometry
# ---------------------------------------------------------------------------
CBAR_SHRINK = 0.35
CBAR_ASPECT = 40

# ---------------------------------------------------------------------------
# Variable plot specifications
# ---------------------------------------------------------------------------
# Each entry controls one figure produced by projections/plot_ba_data.py and
# one ba_<key>.csv written by projections/ba_postprocessing.py.
#
# stat_type options:
#   'annual_mean'    — mean of daily values per complete calendar year
#   'annual_sum'     — sum  of daily values per complete calendar year
#   'count_gt:<N>'   — days/year where variable > N  (N in the variable's units)
#   'count_lt:<N>'   — days/year where variable < N
#   'r99p_days'      — days/year exceeding the member's own pixel-wise 99th
#                      percentile of historical wet days (> 1 mm). A day count,
#                      not ETCCDI R99p (which is the precipitation total on them)
#   'aridity_index'  — UNEP AI = P_annual / PET_annual  (Thornthwaite 1948,
#                      with the day-length correction)
#
# levels      — contour break values shared across all 7 panels of one figure.
#               Adjust after inspecting first-run output if values clip.
# extend      — colorbar extension arrows: 'both' | 'min' | 'max' | 'neither'
# scale       — multiply computed statistic before plotting (e.g. 10.0 converts
#               annual days → decadal days for more intuitive numbers)
# use_config_levels — if True, use 'levels' exactly; if False (default), let
#               auto_levels() choose break values from the data percentiles.

VARIABLES = {
    "tmean": {
        "varname":   "tmean",
        "stat_type": "annual_mean",
        "title":     "Annual Mean Temperature",
        "unit":      "°C",
        "cmap":      "RdYlGn_r",
        "levels":    np.arange(14.0, 27.0, 0.5),
        "extend":    "both",
    },
    "tmin": {
        "varname":   "tmin",
        "stat_type": "annual_mean",
        "title":     r"Annual Mean $T_{\mathrm{min}}$",
        "unit":      "°C",
        "cmap":      "RdYlGn_r",
        "levels":    np.arange(9.0, 22.0, 0.5),
        "extend":    "both",
    },
    "tmax": {
        "varname":   "tmax",
        "stat_type": "annual_mean",
        "title":     r"Annual Mean $T_{\mathrm{max}}$",
        "unit":      "°C",
        "cmap":      "RdYlGn_r",
        "levels":    np.arange(19.0, 33.0, 0.5),
        "extend":    "both",
    },
    "wind": {
        "varname":   "wind",
        "stat_type": "annual_mean",
        "title":     "Annual Mean Wind Speed",
        "unit":      r"m s$^{-1}$",
        "cmap":      "plasma",
        "levels":    np.arange(2.5, 8.75, 0.25),
        "extend":    "both",
    },
    "precip_annual": {
        "varname":           "precip",
        "stat_type":         "annual_sum",
        "title":             "Mean Annual Total Precipitation",
        "unit":              r"mm yr$^{-1}$",
        "cmap":              PRECIP_CMAP,
        "levels":            np.arange(330, 431, 25),
        "extend":            "both",
        "use_config_levels": True,
    },
    "days_tmax35": {
        "varname":   "tmax",
        "stat_type": "count_gt:35",
        "title":     r"Mean Annual Days $T_{\mathrm{max}}$ > 35 °C",
        "unit":      r"days yr$^{-1}$",
        "cmap":      "RdYlGn_r",
        "levels":    np.arange(0, 100, 5),
        "extend":    "max",
    },
    "days_tmax37": {
        "varname":           "tmax",
        "stat_type":         "count_gt:37",
        "title":             r"Mean Annual Days $T_{\mathrm{max}}$ > 37 °C",
        "unit":              r"days yr$^{-1}$",
        "cmap":              "RdYlGn_r",
        "levels":            np.arange(0, 7, 1),
        "extend":            "max",
        "use_config_levels": True,
    },
    "days_tmin0": {
        "varname":           "tmin",
        "stat_type":         "count_lt:0",
        "title":             r"Mean Annual Frost Days ($T_{\mathrm{min}}$ < 0 °C)",
        "unit":              r"days yr$^{-1}$",
        "cmap":              "Blues",
        "levels":            np.arange(0, 0.45, 0.05),
        "extend":            "max",
        "use_config_levels": True,
    },
    "r99p_days": {
        "varname":   "precip",
        "stat_type": "r99p_days",
        "title":     "Mean Decadal Extreme Precipitation Days\n(daily precip > 99th percentile of wet days)",
        "unit":      "days\ndecade$^{-1}$",
        "cmap":      PRECIP_CMAP,
        "levels":    np.arange(4, 16, 1),
        "extend":    "both",
        "scale":     10.0,
    },
    "days_pr20": {
        "varname":   "precip",
        "stat_type": "count_gt:20",
        "title":     "Mean Decadal Days Precipitation > 20 mm",
        "unit":      "days\ndecade$^{-1}$",
        "cmap":      PRECIP_CMAP,
        "levels":    np.arange(0, 630, 30),
        "extend":    "max",
        "scale":     10.0,
    },
    "days_pr50": {
        "varname":   "precip",
        "stat_type": "count_gt:50",
        "title":     "Mean Decadal Days Precipitation > 50 mm",
        "unit":      "days\ndecade$^{-1}$",
        "cmap":      PRECIP_CMAP,
        "levels":    np.arange(0, 260, 10),
        "extend":    "max",
        "scale":     10.0,
    },
    "aridity_index": {
        "varname":   None,
        "stat_type": "aridity_index",
        "title":     r"Aridity Index  ($P\,/\,\mathrm{PET}_{\mathrm{TW}}$)",
        "unit":      "—",
        "cmap":      "RdYlGn",
        "levels":    np.array([
                        0.03, 0.05, 0.10, 0.15,
                        0.20, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35, 0.375, 0.40,
                        0.425, 0.45, 0.475, 0.50,
                        0.55, 0.60, 0.65, 0.70, 0.80,
                     ]),
        "extend":    "both",
    },
}
