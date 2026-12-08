"""
damage_postprocessing.py
=========================
Reads the daily-values Zarr produced by post_processing_cerra_downscaling.py
(POSTPROCESS_DAILY_ZARR) and writes delos_damage_indices.zarr (DAMAGE_INDICES_ZARR)
using the damage functions in impacts/damage_functions.py.

This is the writer stage of the beta damage-function experiment for the
historical reference. It exists so the pure functions in damage_functions.py
can be run against a real pipeline output, not just synthetic test arrays.
The CORDEX branch has its own NetCDF writer (damage_postprocessing_cordex.py);
both take their names, units and long names from damage_functions.INDEX_METADATA.

OUTPUT
------
One row per year (in calendar-year order) x one column per Delos grid point,
for the whole island (at ~5 km² no monument or material mask is applied):

  recession_mm_per_year                 carbonate_recession annual term
  recession_cumulative_mm               carbonate_recession running total
  freeze_thaw_cycles_per_year           freeze_thaw_cycles
  salt_crystallization_cycles_per_year  salt_crystallization_cycles

Precipitation comes from the realisations (config.DELOS_PRECIP_REALISATIONS_PATH,
AGENTS.md §7), not from precip_mm, which is a daily median. The three
precipitation-dependent arrays above are the mean over the members, and each
also has a "<name>_members" array (year × point × member); the salt count
needs no precipitation and has none. The attribute precip_source names the input.

Plus lon/lat/elevation_m coordinate arrays carried over from the source Zarr,
and a "year" coordinate array. Every array carries _ARRAY_DIMENSIONS, so the
store opens with xarray.open_zarr.

USAGE
-----
  python -m impacts.damage_postprocessing      (from the repository root)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from impacts.damage_functions import (
    INDEX_METADATA,
    PRECIP_INDICES,
    compute_damage_indices,
    marble_constants,
)
from downscaling.config import (
    DAMAGE_INDICES_ZARR,
    DAMAGE_MARBLE,
    DELOS_PRECIP_REALISATIONS_PATH,
    POSTPROCESS_DAILY_ZARR,
    PRECIP_OCCURRENCE_MM,
)
from downscaling.predict import ZARR_CHUNKS, ZARR_COMPRESSOR


def compute_and_write(
    daily_zarr_path: Path,
    output_path: Path,
    marble: str,
    realisations_path: Path | None = None,
) -> None:
    """
    Read daily_zarr_path (a delos_downscaled_daily.zarr-shaped store), compute
    the three damage indices over its full time range, and write output_path.

    With realisations_path (a store with "time" and "precip" of shape
    time × point × member, AGENTS.md §7), the precipitation-dependent indices
    (PRECIP_INDICES) are computed once per member: each is written as the
    member mean, and every member's values as "<name>_members". Without it,
    precip_mm of the daily store is used, which is refused when that is the
    daily point product (a median with too few wet days and no extremes).
    """
    marble_constants(marble)   # fail before reading or writing anything
    daily = zarr.open(str(daily_zarr_path), mode="r")

    for name in ("time", "lon", "lat", "precip_mm", "tmin_c", "tmax_c", "rh_pct"):
        if name not in daily:
            raise KeyError(
                f"Required Zarr array is missing: {name}. "
                f"{daily_zarr_path} does not look like a delos_downscaled_daily.zarr store."
            )
    if realisations_path is None and _is_point_product(daily["precip_mm"]):
        raise ValueError(
            f"precip_mm in {daily_zarr_path} is the daily point product (a median); "
            "pass the precipitation realisations (config.DELOS_PRECIP_REALISATIONS_PATH)."
        )

    time_ns = daily["time"][:]
    years = pd.to_datetime(time_ns, unit="ns").year.to_numpy()
    unique_years = np.unique(years)
    tmin_c, tmax_c, rh_pct = daily["tmin_c"][:], daily["tmax_c"][:], daily["rh_pct"][:]

    if realisations_path is None:
        indices = compute_damage_indices(tmin_c, tmax_c, daily["precip_mm"][:], rh_pct,
                                         years, unique_years, wet_day_mm=PRECIP_OCCURRENCE_MM)
        precip_source = {"array": "precip_mm", "zarr": str(daily_zarr_path)}
    else:
        members = _read_realisations(realisations_path, time_ns, tmin_c.shape[1])
        per_member = [compute_damage_indices(tmin_c, tmax_c, members[:, :, m], rh_pct,
                                             years, unique_years, wet_day_mm=PRECIP_OCCURRENCE_MM)
                      for m in range(members.shape[2])]
        indices = dict(per_member[0])
        for name in PRECIP_INDICES:
            stacked = np.stack([d[name] for d in per_member], axis=-1)
            indices[name] = stacked.mean(axis=-1)
            indices[f"{name}_members"] = stacked
        precip_source = {"array": "precip", "zarr": str(realisations_path),
                         "n_members": int(members.shape[2])}

    _write_zarr(
        output_path,
        years=unique_years,
        lon=daily["lon"][:],
        lat=daily["lat"][:],
        elevation_m=daily["elevation_m"][:] if "elevation_m" in daily else None,
        indices=indices,
        marble=marble,
        source_zarr=str(daily_zarr_path),
        precip_source=precip_source,
    )
    print(f"Wrote damage indices to {output_path}")


def _is_point_product(precip_mm) -> bool:
    return str(precip_mm.attrs.get("definition", "")).startswith("precip_point")


def _read_realisations(path: Path, time_ns: np.ndarray, n_points: int) -> np.ndarray:
    """The realisations as (time, point, member), checked against the daily store's days."""
    store = zarr.open(str(path), mode="r")
    if not np.array_equal(store["time"][:], time_ns):
        raise ValueError(f"The realisations in {path} cover other days than the daily store.")
    precip = store["precip"][:]
    if precip.ndim != 3 or precip.shape[1] != n_points:
        raise ValueError(f"The realisations in {path} have shape {precip.shape}; "
                         f"expected (time, {n_points}, member).")
    return precip


def _write_zarr(
    output_path: Path,
    years: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    elevation_m: np.ndarray | None,
    indices: dict[str, np.ndarray],
    marble: str,
    source_zarr: str,
    precip_source: dict,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_years, n_points = indices["recession_mm_per_year"].shape

    store = zarr.open(str(output_path), mode="w")
    store.attrs["source_zarr"] = source_zarr
    store.attrs["precip_source"] = precip_source
    store.attrs["marble"] = marble
    store.attrs["marble_constants"] = marble_constants(marble)
    store.attrs["wet_day_mm"] = PRECIP_OCCURRENCE_MM

    coords = [
        ("year", years.astype("int32"), "year"),
        ("lon", lon.astype("float64"), "point"),
        ("lat", lat.astype("float64"), "point"),
    ]
    if elevation_m is not None:
        coords.append(("elevation_m", elevation_m.astype("float32"), "point"))
    for name, data, dim in coords:
        ds = store.create_dataset(name, data=data, dtype=data.dtype,
                                  chunks=(len(data),), compressor=ZARR_COMPRESSOR)
        ds.attrs["_ARRAY_DIMENSIONS"] = [dim]

    chunks = (n_years, min(n_points, ZARR_CHUNKS[1]))
    for name, (units, long_name) in INDEX_METADATA.items():
        ds = store.create_dataset(name, data=indices[name].astype("float32"), dtype="float32",
                                  chunks=chunks, compressor=ZARR_COMPRESSOR)
        ds.attrs["units"] = units
        ds.attrs["long_name"] = long_name
        ds.attrs["_ARRAY_DIMENSIONS"] = ["year", "point"]

        members = indices.get(f"{name}_members")
        if members is not None:
            ds = store.create_dataset(f"{name}_members", data=members.astype("float32"),
                                      dtype="float32", chunks=(*chunks, members.shape[2]),
                                      compressor=ZARR_COMPRESSOR)
            ds.attrs["units"] = units
            ds.attrs["long_name"] = f"{long_name}, per precipitation realisation"
            ds.attrs["_ARRAY_DIMENSIONS"] = ["year", "point", "member"]


def main() -> None:
    compute_and_write(POSTPROCESS_DAILY_ZARR, DAMAGE_INDICES_ZARR, DAMAGE_MARBLE,
                      realisations_path=DELOS_PRECIP_REALISATIONS_PATH)


if __name__ == "__main__":
    main()
