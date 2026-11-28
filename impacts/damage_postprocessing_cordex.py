"""
damage_postprocessing_cordex.py
================================
Extends the damage indices in damage_functions.py to the CORDEX EUR-11
projection branch (historical / rcp45 / rcp85), so the historical-vs-RCP
scenario comparison of the beta damage-function experiment can be run.

INPUT
-----
{model}_bc_{scenario}.nc files produced by projections/cordex_bias_correct.py
(CORDEX_BC_DIR) -- one file per model x scenario, CF-compliant:
  time    (time,)        float64, "days since 1950-01-01", in the model's own
                         calendar (360_day for the HadGEM2 pairs)
  tmean/tmin/tmax  (time, point)  degC
  rh               (time, point)  %
  precip           (time, point)  mm/day
  wind             (time, point)  m/s
  lat/lon/elevation_m  (point,)

These units already match what damage_functions.py expects -- no conversion
needed, unlike the CERRA daily-Zarr branch (*_c / *_pct / *_mm suffixes).

Only complete years (bias_correct.complete_years: 340 of 360 or 345 of 365
days) are written: HadGEM2 rcp45 ends in November 2099, and a sum or count
over its 330 days would look like a drop in the index. A file with no
complete year is an error. A file whose variables carry different
bc_reference values (fitted against different references) gives a warning.

OUTPUT
------
One NetCDF file per model x scenario in DAMAGE_CORDEX_OUTPUT_DIR:
  {model}_damage_{scenario}.nc
with year/point-shaped recession_mm_per_year, recession_cumulative_mm,
freeze_thaw_cycles_per_year, salt_crystallization_cycles_per_year -- the
names, units and long names of damage_functions.INDEX_METADATA, shared with
damage_postprocessing.py so the two branches are directly comparable.

A requested model/scenario whose input file is missing or cannot be
processed is reported, the others are still processed, and the run exits
non-zero.

USAGE (from the repository root)
-----
  python -m impacts.damage_postprocessing_cordex
  python -m impacts.damage_postprocessing_cordex --model ICHEC-EC-EARTH_DMI-HIRHAM5
  python -m impacts.damage_postprocessing_cordex --scenario rcp85
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import netCDF4 as nc4
import numpy as np

from impacts.damage_functions import (
    INDEX_METADATA,
    compute_damage_indices,
    marble_constants,
)
from downscaling.bias_correct import complete_years, warn_mixed_bc_references
from downscaling.config import (
    CORDEX_ALL_MODELS,
    CORDEX_BC_DIR,
    DAMAGE_CORDEX_OUTPUT_DIR,
    DAMAGE_MARBLE,
    PRECIP_OCCURRENCE_MM,
)

_SCENARIOS = ["historical", "rcp45", "rcp85"]


def compute_and_write_one(input_path: Path, output_path: Path, marble: str) -> None:
    """Read one {model}_bc_{scenario}.nc file and write its damage indices."""
    marble_constants(marble)   # fail before reading or writing anything
    ds = nc4.Dataset(input_path, mode="r")
    try:
        for name in ("time", "lat", "lon", "tmin", "tmax", "precip", "rh"):
            if name not in ds.variables:
                raise KeyError(f"Required variable is missing: {name} in {input_path}")

        warn_mixed_bc_references(input_path, {
            name: getattr(ds.variables[name], "bc_reference", None)
            for name in ("tmin", "tmax", "precip", "rh")})

        time_var = ds.variables["time"]
        calendar = getattr(time_var, "calendar", "standard")
        dates = nc4.num2date(time_var[:], units=time_var.units, calendar=calendar)
        years = np.array([d.year for d in dates])
        kept_years = complete_years(years, calendar)
        if len(kept_years) == 0:
            raise ValueError(f"{input_path}: no complete year ({len(years)} days, "
                             f"{calendar} calendar)")

        def read(name):
            return np.ma.filled(ds.variables[name][:], np.nan)

        indices = compute_damage_indices(
            read("tmin"), read("tmax"), read("precip"), read("rh"),
            years, kept_years, wet_day_mm=PRECIP_OCCURRENCE_MM,
        )
        lat = ds.variables["lat"][:]
        lon = ds.variables["lon"][:]
        elevation_m = ds.variables["elevation_m"][:] if "elevation_m" in ds.variables else None
    finally:
        ds.close()

    _write_nc(
        output_path, years=kept_years, lat=lat, lon=lon, elevation_m=elevation_m,
        indices=indices, marble=marble, source_nc=str(input_path),
    )


def _write_nc(
    output_path: Path,
    years: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    elevation_m: np.ndarray | None,
    indices: dict[str, np.ndarray],
    marble: str,
    source_nc: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_years, n_points = indices["recession_mm_per_year"].shape

    ds = nc4.Dataset(output_path, mode="w")
    try:
        ds.source_nc = source_nc
        ds.marble = marble
        ds.wet_day_mm = PRECIP_OCCURRENCE_MM
        for key, value in marble_constants(marble).items():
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

        for name, (units, long_name) in INDEX_METADATA.items():
            var = ds.createVariable(name, "f4", ("year", "point"), fill_value=1e20)
            var[:] = np.ma.masked_invalid(indices[name])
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

    marble_constants(DAMAGE_MARBLE)   # a misspelt DAMAGE_MARBLE fails every run alike
    failed = []
    for model in models:
        for scenario in scenarios:
            input_path = CORDEX_BC_DIR / f"{model}_bc_{scenario}.nc"
            if not input_path.exists():
                print(f"MISSING {model} {scenario}: {input_path} not found")
                failed.append(f"{model} {scenario}: missing {input_path}")
                continue
            output_path = DAMAGE_CORDEX_OUTPUT_DIR / f"{model}_damage_{scenario}.nc"
            try:
                compute_and_write_one(input_path, output_path, DAMAGE_MARBLE)
            except Exception as exc:
                print(f"FAILED {model} {scenario}: {exc}")
                failed.append(f"{model} {scenario}: {exc}")
                continue
            print(f"Wrote {output_path}")

    if failed:
        print(f"\n{len(failed)} of {len(models) * len(scenarios)} requested "
              f"model-scenarios failed:")
        for item in failed:
            print(f"  - {item}")
        sys.exit(1)


if __name__ == "__main__":
    main()
