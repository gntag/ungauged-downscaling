"""
damage_postprocessing_cordex.py
================================
Extends the damage indices in damage_functions.py to the CORDEX EUR-11
projection branch (historical / rcp45 / rcp85, 1985-2100), so the
historical-vs-RCP scenario comparison of the beta damage-function experiment
can be run.

INPUT
-----
{model}_bc_{scenario}.nc files produced by cordex_bias_correct.py
(DAMAGE_CORDEX_INPUT_DIR) -- one file per model x scenario, CF-compliant:
  time    (time,)        float64, "days since 1950-01-01", proleptic_gregorian
  tmean/tmin/tmax  (time, point)  degC
  rh               (time, point)  %
  precip           (time, point)  mm/day
  wind             (time, point)  m/s
  lat/lon/elevation_m  (point,)

These units already match what damage_functions.py expects -- no conversion
needed, unlike the CERRA daily-Zarr branch (*_c / *_pct / *_mm suffixes).

OUTPUT
------
One NetCDF file per model x scenario in DAMAGE_CORDEX_OUTPUT_DIR:
  {model}_damage_{scenario}.nc
with year/point-shaped recession_mm_per_year, recession_cumulative_mm,
freeze_thaw_cycles_per_year, salt_crystallization_cycles_per_year -- matching
damage_postprocessing.py's variable names so the two branches are directly
comparable.

USAGE
-----
  python damage_postprocessing_cordex.py
  python damage_postprocessing_cordex.py --model ICHEC-EC-EARTH_DMI-HIRHAM5
  python damage_postprocessing_cordex.py --scenario rcp85
"""
from __future__ import annotations

import argparse
from pathlib import Path

import netCDF4 as nc4
import numpy as np

from damage_functions import (
    MARBLE_CONSTANTS,
    carbonate_recession,
    freeze_thaw_cycles,
    salt_crystallization_cycles,
)
from downscaling.config import (
    CORDEX_ALL_MODELS,
    DAMAGE_CORDEX_INPUT_DIR,
    DAMAGE_CORDEX_OUTPUT_DIR,
    DAMAGE_MARBLE,
)

_SCENARIOS = ["historical", "rcp45", "rcp85"]


def compute_and_write_one(input_path: Path, output_path: Path, marble: str) -> None:
    """Read one {model}_bc_{scenario}.nc file and write its damage indices."""
    ds = nc4.Dataset(input_path, mode="r")
    try:
        for name in ("time", "lat", "lon", "tmin", "tmax", "precip", "rh"):
            if name not in ds.variables:
                raise KeyError(f"Required variable is missing: {name} in {input_path}")

        time_var = ds.variables["time"]
        dates = nc4.num2date(
            time_var[:], units=time_var.units,
            calendar=getattr(time_var, "calendar", "standard"),
        )
        years = np.array([d.year for d in dates])
        unique_years = np.unique(years)

        precip = np.ma.filled(ds.variables["precip"][:], np.nan)
        tmin   = np.ma.filled(ds.variables["tmin"][:], np.nan)
        tmax   = np.ma.filled(ds.variables["tmax"][:], np.nan)
        rh     = np.ma.filled(ds.variables["rh"][:], np.nan)
        lat    = ds.variables["lat"][:]
        lon    = ds.variables["lon"][:]
        elevation_m = ds.variables["elevation_m"][:] if "elevation_m" in ds.variables else None

        recession_mm, recession_cumulative_mm = carbonate_recession(precip, years, unique_years)
        ft_cycles   = freeze_thaw_cycles(tmin, tmax, precip, years, unique_years)
        salt_cycles = salt_crystallization_cycles(rh, years, unique_years)
    finally:
        ds.close()

    _write_nc(
        output_path, years=unique_years, lat=lat, lon=lon, elevation_m=elevation_m,
        recession_mm=recession_mm, recession_cumulative_mm=recession_cumulative_mm,
        ft_cycles=ft_cycles, salt_cycles=salt_cycles,
        marble=marble, source_nc=str(input_path),
    )


def _write_nc(
    output_path: Path,
    years: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    elevation_m: np.ndarray | None,
    recession_mm: np.ndarray,
    recession_cumulative_mm: np.ndarray,
    ft_cycles: np.ndarray,
    salt_cycles: np.ndarray,
    marble: str,
    source_nc: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_years, n_points = recession_mm.shape

    ds = nc4.Dataset(output_path, mode="w")
    try:
        ds.source_nc = source_nc
        ds.marble = marble
        for key, value in MARBLE_CONSTANTS.get(marble, {}).items():
            setattr(ds, f"marble_{key}", value)

        ds.createDimension("year", n_years)
        ds.createDimension("point", n_points)

        year_var = ds.createVariable("year", "i4", ("year",))
        year_var[:] = years

        lat_var = ds.createVariable("lat", "f4", ("point",))
        lat_var[:] = lat
        lon_var = ds.createVariable("lon", "f4", ("point",))
        lon_var[:] = lon
        if elevation_m is not None:
            elev_var = ds.createVariable("elevation_m", "f4", ("point",))
            elev_var[:] = elevation_m

        _variables = {
            "recession_mm_per_year": (recession_mm, "mm year-1",
                                       "annual carbonate-stone recession (Lipfert karst term)"),
            "recession_cumulative_mm": (recession_cumulative_mm, "mm",
                                         "cumulative carbonate-stone recession"),
            "freeze_thaw_cycles_per_year": (ft_cycles, "1 year-1",
                                             "freeze-thaw cycles (tmin<0<=tmax, same-day precip>0)"),
            "salt_crystallization_cycles_per_year": (salt_cycles, "1 year-1",
                                                      "downward crossings of halite deliquescence RH"),
        }
        for name, (data, units, long_name) in _variables.items():
            var = ds.createVariable(name, "f4", ("year", "point"), fill_value=1e20)
            var[:] = data
            var.units = units
            var.long_name = long_name
    finally:
        ds.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute damage indices for CORDEX bias-corrected projections."
    )
    parser.add_argument("--model", choices=CORDEX_ALL_MODELS, default=None,
                        help="Single model to process. Default: all 7.")
    parser.add_argument("--scenario", choices=_SCENARIOS, default=None,
                        help="Single scenario to process. Default: all 3.")
    args = parser.parse_args()

    models = [args.model] if args.model else CORDEX_ALL_MODELS
    scenarios = [args.scenario] if args.scenario else _SCENARIOS

    for model in models:
        for scenario in scenarios:
            input_path = DAMAGE_CORDEX_INPUT_DIR / f"{model}_bc_{scenario}.nc"
            if not input_path.exists():
                print(f"Skipping {model} {scenario}: {input_path} not found")
                continue
            output_path = DAMAGE_CORDEX_OUTPUT_DIR / f"{model}_damage_{scenario}.nc"
            compute_and_write_one(input_path, output_path, DAMAGE_MARBLE)
            print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
