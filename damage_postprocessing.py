"""
damage_postprocessing.py
=========================
Reads the daily-values Zarr produced by post_processing_cerra_downscaling.py
(POSTPROCESS_DAILY_ZARR) and writes delos_damage_indices.zarr (DAMAGE_INDICES_ZARR)
using the damage functions in damage_functions.py.

This is the writer stage of the beta damage-function experiment. It exists so the pure functions in damage_functions.py can be
run against a real pipeline output, not just synthetic test arrays.

OUTPUT
------
One row per year (in calendar-year order) x one column per Delos grid point,
for the whole island (at ~5 km² no monument or material mask is applied):

  recession_mm_per_year                 carbonate_recession annual term
  recession_cumulative_mm               carbonate_recession running total
  freeze_thaw_cycles_per_year           freeze_thaw_cycles
  salt_crystallization_cycles_per_year  salt_crystallization_cycles

Plus lon/lat/elevation_m coordinate arrays carried over from the source Zarr,
and a "year" coordinate array.

USAGE
-----
  python damage_postprocessing.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from numcodecs import Blosc

from damage_functions import (
    MARBLE_CONSTANTS,
    carbonate_recession,
    freeze_thaw_cycles,
    salt_crystallization_cycles,
)
from downscaling.config import DAMAGE_INDICES_ZARR, DAMAGE_MARBLE, POSTPROCESS_DAILY_ZARR

_COMPRESSOR = Blosc(cname="zstd", clevel=5)


def compute_and_write(daily_zarr_path: Path, output_path: Path, marble: str) -> None:
    """
    Read daily_zarr_path (a delos_downscaled_daily.zarr-shaped store), compute
    the three damage indices over its full time range, and write output_path.
    """
    daily = zarr.open(str(daily_zarr_path), mode="r")

    for name in ("time", "lon", "lat", "precip_mm", "tmin_c", "tmax_c", "rh_pct"):
        if name not in daily:
            raise KeyError(
                f"Required Zarr array is missing: {name}. "
                f"{daily_zarr_path} does not look like a delos_downscaled_daily.zarr store."
            )

    time = pd.to_datetime(daily["time"][:], unit="ns")
    years = time.year.to_numpy()
    unique_years = np.unique(years)

    precip_mm = daily["precip_mm"][:]
    tmin_c    = daily["tmin_c"][:]
    tmax_c    = daily["tmax_c"][:]
    rh_pct    = daily["rh_pct"][:]

    recession_mm, recession_cumulative_mm = carbonate_recession(precip_mm, years, unique_years)
    ft_cycles = freeze_thaw_cycles(tmin_c, tmax_c, precip_mm, years, unique_years)
    salt_cycles = salt_crystallization_cycles(rh_pct, years, unique_years)

    _write_zarr(
        output_path,
        years=unique_years,
        lon=daily["lon"][:],
        lat=daily["lat"][:],
        elevation_m=daily["elevation_m"][:] if "elevation_m" in daily else None,
        recession_mm=recession_mm,
        recession_cumulative_mm=recession_cumulative_mm,
        ft_cycles=ft_cycles,
        salt_cycles=salt_cycles,
        marble=marble,
        source_zarr=str(daily_zarr_path),
    )
    print(f"Wrote damage indices to {output_path}")


def _write_zarr(
    output_path: Path,
    years: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    elevation_m: np.ndarray | None,
    recession_mm: np.ndarray,
    recession_cumulative_mm: np.ndarray,
    ft_cycles: np.ndarray,
    salt_cycles: np.ndarray,
    marble: str,
    source_zarr: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_years, n_points = recession_mm.shape

    store = zarr.open(str(output_path), mode="w")
    store.attrs["source_zarr"] = source_zarr
    store.attrs["marble"] = marble
    store.attrs["marble_constants"] = MARBLE_CONSTANTS.get(marble, {})

    store.create_dataset("year", data=years.astype("int32"), dtype="int32",
                         chunks=(n_years,), compressor=_COMPRESSOR)
    store.create_dataset("lon", data=lon.astype("float64"), dtype="float64")
    store.create_dataset("lat", data=lat.astype("float64"), dtype="float64")
    if elevation_m is not None:
        store.create_dataset("elevation_m", data=elevation_m.astype("float32"), dtype="float32")

    chunks = (n_years, min(n_points, 50))
    _variables = {
        "recession_mm_per_year": (recession_mm, "mm/year",
                                   "annual carbonate-stone recession (Lipfert karst term)"),
        "recession_cumulative_mm": (recession_cumulative_mm, "mm",
                                     "cumulative carbonate-stone recession"),
        "freeze_thaw_cycles_per_year": (ft_cycles, "cycles/year",
                                         "freeze-thaw cycles (tmin<0<=tmax, same-day precip>0)"),
        "salt_crystallization_cycles_per_year": (salt_cycles, "cycles/year",
                                                  "downward crossings of halite deliquescence RH"),
    }
    for name, (data, units, long_name) in _variables.items():
        ds = store.create_dataset(name, data=data.astype("float32"), dtype="float32",
                                  chunks=chunks, compressor=_COMPRESSOR)
        ds.attrs["units"] = units
        ds.attrs["long_name"] = long_name
        ds.attrs["_ARRAY_DIMENSIONS"] = ["year", "point"]


def main() -> None:
    compute_and_write(POSTPROCESS_DAILY_ZARR, DAMAGE_INDICES_ZARR, DAMAGE_MARBLE)


if __name__ == "__main__":
    main()
