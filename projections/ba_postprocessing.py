#!/usr/bin/env python3
"""
ba_postprocessing.py
====================
Compute ensemble-mean climate indicators from bias-corrected CORDEX NetCDF files
and write one CSV per variable next to them (config.CORDEX_BC_DIR by default).

DATA FLOW
---------
  projections.cordex_bias_correct  →  <model>_bc_<scenario>.nc  →  this script  →  ba_<var>.csv
  ba_<var>.csv is then read by projections.plot_ba_data to produce the 7-panel figures.

CSV SCHEMA (one row per Delos grid point)
-----------------------------------------
  lon | lat | historical | rcp45_2041_2060 | rcp45_2061_2080 | rcp45_2081_2100
                         | rcp85_2041_2060 | rcp85_2061_2080 | rcp85_2081_2100

ENSEMBLE HANDLING
-----------------
Each ensemble member contributes the mean of its complete calendar years within
each period (bias_correct.complete_years: 340 of 360 or 345 of 365 days):
HadGEM2 rcp45 ends in November 2099 (330 days), so its 2099 value is excluded.
An equal-weight nanmean is then taken across all members. A file whose
variables carry different bc_reference values gives a warning.

ARIDITY INDEX
-------------
UNEP Aridity Index = P_annual / PET_annual
PET computed via Thornthwaite (1948), with its day-length correction:
    i_m   = max(T_m / 5, 0)^1.514   for each of the 12 months
    I     = Σ i_m                     heat index, computed per year (not from a
                                      multi-year climatology), so it tracks warming
    a     = 6.75e-7·I³ − 7.71e-5·I² + 1.792e-2·I + 0.49239
    PET_m = 16 · (L_m / 12) · (N_m / 30) · (10·T_m / I)^a   if T_m > 0, else 0  [mm month⁻¹]
L_m is the mean day length (hours) of the month's days at the point's latitude
(FAO-56 eqs. 24, 25, 34: δ = 0.409·sin(2πJ/365 − 1.39), ωs = arccos(−tanφ·tanδ),
N = 24/π·ωs); N_m is the number of days in the month (30 in a 360-day calendar,
whose days are placed on the Gregorian year with map_360_to_365). Without the
correction every month counts as 30 days of 12 h, which understates summer PET
at 37 °N.

USAGE (from the repository root)
-----
    python -m projections.ba_postprocessing              # all variables
    python -m projections.ba_postprocessing --var tmean  # single variable
    python -m projections.ba_postprocessing --dry-run    # validate config and members only

REFERENCES
----------
    Thornthwaite, C.W. (1948). Geographical Review, 38(1), 55-94.
    Allen, R.G. et al. (1998). FAO Irrigation and Drainage Paper 56, eqs. 24, 25, 34.
    UNEP (1992). World Atlas of Desertification. Edward Arnold, London.
"""

import os
import glob
import re
import argparse

import numpy as np
import xarray as xr
import pandas as pd

import downscaling.plt_config as cfg
from downscaling.bias_correct import complete_years, map_360_to_365, warn_mixed_bc_references
from downscaling.config import CORDEX_BC_DIR

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
HIST_PERIOD    = (1985, 2005)
FUTURE_PERIODS = [(2041, 2060), (2061, 2080), (2081, 2100)]
SCENARIOS      = ["rcp45", "rcp85"]


# ---------------------------------------------------------------------------
# NetCDF helpers
# ---------------------------------------------------------------------------
# Use the CF-aware time decoder so both standard and 360-day calendars decode
# into cftime datetime objects rather than numpy datetimes.
_TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)


def discover_members(input_dir):
    """
    Scan input_dir for bias-corrected historical NetCDF files and return the
    member names sorted alphabetically.

    Files are expected to be named: <member>_bc_historical.nc
    """
    pattern = os.path.join(input_dir, "*_bc_historical.nc")
    paths   = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern}")
    return [re.sub(r"_bc_historical\.nc$", "", os.path.basename(p)) for p in paths]


def open_ds(member, scenario, input_dir):
    """Open one bias-corrected NetCDF file as an xarray Dataset."""
    path = os.path.join(input_dir, f"{member}_bc_{scenario}.nc")
    ds = xr.open_dataset(path, decode_times=_TIME_CODER)
    warn_mixed_bc_references(path, {name: var.attrs.get("bc_reference")
                                    for name, var in ds.data_vars.items()})
    return ds


def load_latlon(input_dir):
    """
    Return (lons, lats) as float64 arrays from the first available
    bias-corrected historical NetCDF.  All members share the same Delos grid.
    """
    first = sorted(glob.glob(os.path.join(input_dir, "*_bc_historical.nc")))[0]
    with xr.open_dataset(first) as ds:
        return (ds["lon"].values.astype(np.float64),
                ds["lat"].values.astype(np.float64))


# ---------------------------------------------------------------------------
# Annual statistics
# ---------------------------------------------------------------------------

def compute_annual_stat(ds, vcfg, years):
    """
    Compute annual values of one statistic for all Delos points.

    Handles:
      - annual_mean : mean of daily values for each complete year
      - annual_sum  : sum  of daily values for each complete year
      - count_gt:<N>: count of days where variable > N per year
      - count_lt:<N>: count of days where variable < N per year

    Parameters
    ----------
    ds    : xarray.Dataset  (one bias-corrected member, one scenario)
    vcfg  : variable config dict from plt_config.VARIABLES
    years : list of int — complete years to include

    Returns (n_years, n_points) float32 array.
    """
    stat_type = vcfg["stat_type"]
    assert stat_type != "aridity_index", "Use compute_annual_ai for aridity index"

    varname   = vcfg["varname"]
    year_vals = ds.time.dt.year.values
    vals_all  = ds[varname].values  # (n_days, n_points)

    threshold = (float(stat_type.split(":")[1])
                 if stat_type.startswith(("count_gt", "count_lt")) else None)

    rows = []
    for yr in years:
        v = vals_all[year_vals == yr]   # (n_days_in_year, n_points)
        if   stat_type == "annual_mean":
            rows.append(np.nanmean(v, axis=0))
        elif stat_type == "annual_sum":
            rows.append(np.nansum(v, axis=0))
        elif stat_type.startswith("count_gt"):
            rows.append(np.nansum(v > threshold, axis=0).astype(np.float32))
        else:                                   # count_lt:<N>
            rows.append(np.nansum(v < threshold, axis=0).astype(np.float32))

    return np.stack(rows, axis=0)


def daylight_hours(lat_deg, doy):
    """
    Day length (hours) at latitude lat_deg on Gregorian day of year doy
    (FAO-56 eqs. 24, 25, 34). Broadcasts like NumPy: a (n_days, 1) doy against
    an (n_points,) latitude gives (n_days, n_points).
    """
    decl = 0.409 * np.sin(2.0 * np.pi * np.asarray(doy, dtype=float) / 365.0 - 1.39)
    cos_ws = -np.tan(np.radians(np.asarray(lat_deg, dtype=float))) * np.tan(decl)
    # clip keeps polar day/night finite; it never binds at Delos latitudes
    return 24.0 / np.pi * np.arccos(np.clip(cos_ws, -1.0, 1.0))


def thornthwaite_pet(t_monthly, daylight_monthly, days_in_month):
    """
    Monthly Thornthwaite (1948) PET [mm month⁻¹] from (12, n_points) arrays of
    mean temperature (°C), mean day length (h) and days in the month. The heat
    index I is computed from these 12 months, i.e. per year.
    """
    i_m = np.where(t_monthly > 0.0, (np.maximum(t_monthly, 0.0) / 5.0) ** 1.514, 0.0)
    I   = i_m.sum(axis=0)   # (n_points,)

    # Empirical exponent a (polynomial fit to tabulated values)
    a = 6.75e-7 * I**3 - 7.71e-5 * I**2 + 1.792e-2 * I + 0.49239

    safe_I = np.where(I > 0, I, np.nan)
    uncorrected = np.where(
        (t_monthly > 0.0) & (I > 0.0),
        16.0 * (10.0 * np.maximum(t_monthly, 0.0) / safe_I) ** a,
        0.0,
    )
    return uncorrected * (daylight_monthly / 12.0) * (days_in_month / 30.0)


def compute_annual_pet(ds, years):
    """
    Annual Thornthwaite PET [mm yr⁻¹] per year and point, shape (n_years, n_points),
    with the (L/12)(N/30) day-length correction (module docstring).
    """
    year_vals  = ds.time.dt.year.values
    month_vals = ds.time.dt.month.values
    doy        = ds.time.dt.dayofyear.values
    month_len  = ds.time.dt.days_in_month.values
    if ds.time.dt.calendar == "360_day":
        doy = map_360_to_365(doy)
    lats      = ds["lat"].values.astype(float)
    tmean_all = ds["tmean"].values   # (n_days, n_points)
    n_pts     = tmean_all.shape[1]

    rows = []
    for yr in years:
        t_m = np.zeros((12, n_pts))
        l_m = np.full((12, n_pts), 12.0)
        n_m = np.full((12, 1), 30.0)
        for m in range(1, 13):
            sel = (year_vals == yr) & (month_vals == m)
            if not sel.any():
                continue
            t_m[m - 1] = np.nanmean(tmean_all[sel], axis=0)
            l_m[m - 1] = daylight_hours(lats, doy[sel][:, None]).mean(axis=0)
            n_m[m - 1] = month_len[sel][0]
        rows.append(thornthwaite_pet(t_m, l_m, n_m).sum(axis=0))

    return np.stack(rows, axis=0)


def compute_annual_ai(ds, years):
    """
    Compute the UNEP Aridity Index (AI = P / PET_TW) per year for all points.

    PET is estimated by the Thornthwaite (1948) method from monthly mean
    temperature with the day-length correction. AI < 0.5 defines an arid or
    semi-arid climate.

    Returns (n_years, n_points) float array.
    """
    year_vals  = ds.time.dt.year.values
    precip_all = ds["precip"].values  # (n_days, n_points) in mm day⁻¹
    pet = compute_annual_pet(ds, years)

    rows = []
    for yr, pet_annual in zip(years, pet):
        p_annual = np.nansum(precip_all[year_vals == yr], axis=0)   # mm yr⁻¹
        rows.append(np.where(pet_annual > 0, p_annual / pet_annual, np.nan))

    return np.stack(rows, axis=0)


# ---------------------------------------------------------------------------
# Extreme precipitation days (r99p_days)
# ---------------------------------------------------------------------------
# A count of days above the member's own historical wet-day 99th percentile.
# It is named r99p_days because ETCCDI's R99p is the precipitation total on
# those days, not their number.

def compute_r99p_threshold(ds, hist_years):
    """
    Compute the pixel-wise 99th percentile of wet-day (> 1 mm) precipitation
    over the historical calibration years.

    The threshold is later used to count days per scenario period that exceed it.
    """
    year_vals  = ds.time.dt.year.values
    precip_all = ds["precip"].values
    hist_data  = precip_all[np.isin(year_vals, hist_years)].astype(float).copy()
    hist_data[hist_data <= 1.0] = np.nan   # restrict to wet days
    return np.nanpercentile(hist_data, 99, axis=0)   # (n_points,)


def compute_r99p_days(ds, years, threshold):
    """
    Count days per year that exceed the pixel-wise R99p threshold.

    Parameters
    ----------
    threshold : (n_points,) array from compute_r99p_threshold()
    """
    year_vals  = ds.time.dt.year.values
    precip_all = ds["precip"].values
    rows = []
    for yr in years:
        v = precip_all[year_vals == yr]
        rows.append(np.nansum(v > threshold, axis=0).astype(np.float32))
    return np.stack(rows, axis=0)


# ---------------------------------------------------------------------------
# Ensemble mean
# ---------------------------------------------------------------------------

def ensemble_mean(per_member_arrays):
    """
    Equal-weight nanmean across ensemble members.

    Each element of per_member_arrays is a (n_years, n_points) array.
    Returns the (n_points,) period mean, or None if no valid years exist.
    """
    period_means = [np.nanmean(a, axis=0) for a in per_member_arrays if a.shape[0] > 0]
    if not period_means:
        return None
    return np.nanmean(np.stack(period_means, axis=0), axis=0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _period_stats(vcfg, members, input_dir):
    """
    {CSV column: (n_points,) ensemble mean} for one variable, the columns being
    "historical" and "<scen>_<start>_<end>" for each future period.

    Only complete years count (bias_correct.complete_years). r99p_days counts
    future exceedances of each member's own historical threshold, so the
    historical run is processed first and supplies it.
    """
    stat_type = vcfg["stat_type"]
    thresholds = {}

    def annual_values(member, scen, ds, years):
        if stat_type == "r99p_days":
            if scen == "historical":
                thresholds[member] = compute_r99p_threshold(ds, years)
            return compute_r99p_days(ds, years, thresholds[member])
        if stat_type == "aridity_index":
            return compute_annual_ai(ds, years)
        return compute_annual_stat(ds, vcfg, years)

    periods = [("historical", "historical", *HIST_PERIOD)]
    periods += [(f"{scen}_{yr_s}_{yr_e}", scen, yr_s, yr_e)
                for scen in SCENARIOS for yr_s, yr_e in FUTURE_PERIODS]

    results = {}
    for column, scen, yr_s, yr_e in periods:
        arrays = []
        for member in members:
            with open_ds(member, scen, input_dir) as ds:
                years = [int(y) for y in complete_years(
                    ds.time.dt.year.values, ds.time.dt.calendar, yr_s, yr_e)]
                if not years:
                    if scen == "historical" and stat_type == "r99p_days":
                        raise ValueError(
                            f"{member}: no complete historical year in {yr_s}-{yr_e}, "
                            f"so it has no r99p_days threshold")
                    continue
                arrays.append(annual_values(member, scen, ds, years))
                print(f"  {scen} {yr_s}-{yr_e}  {member}  years={len(years)}")
        results[column] = ensemble_mean(arrays)
    return results


def main():
    parser = argparse.ArgumentParser(description="Postprocess bias-adjusted CORDEX NetCDF → CSV")
    parser.add_argument("--var", nargs="+", default=None,
                        help="Variable keys to process (default: all in plt_config.VARIABLES)")
    parser.add_argument("--input-dir", default=str(CORDEX_BC_DIR),
                        help="Directory containing *_bc_*.nc files (default: config.CORDEX_BC_DIR)")
    parser.add_argument("--output-dir", default=None,
                        help="Directory for output ba_*.csv files (default: same as --input-dir)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Discover members and validate config, then exit without writing")
    args = parser.parse_args()

    input_dir  = args.input_dir
    output_dir = args.output_dir if args.output_dir else input_dir

    members = discover_members(input_dir)
    print(f"Found {len(members)} ensemble members:")
    for name in members:
        print(f"  {name}")

    if args.dry_run:
        print("\nDry run complete.")
        return

    lons, lats = load_latlon(input_dir)
    print(f"\nDomain  lon [{lons.min():.4f}, {lons.max():.4f}]  "
          f"lat [{lats.min():.4f}, {lats.max():.4f}]  points: {len(lons)}\n")

    var_keys = args.var if args.var else list(cfg.VARIABLES.keys())

    for var_key in var_keys:
        vcfg = cfg.VARIABLES[var_key]
        print(f"── {var_key}  ({vcfg['stat_type']}) ──")
        # Write CSV — scale factor is NOT applied here; plot_ba_data.py handles it
        row = {"lon": lons, "lat": lats, **_period_stats(vcfg, members, input_dir)}

        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"ba_{var_key}.csv")
        pd.DataFrame(row).to_csv(out_path, index=False)
        print(f"  → saved: {out_path}\n")

    print("Done.")


if __name__ == "__main__":
    main()
