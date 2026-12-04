"""
cache.py
========
Location-keyed caches for the slow per-location steps: CERRA extraction and
geographic features.

WHY KEYED BY ID
---------------
These caches used to be "load the file if it exists". That silently goes stale
when the set of locations changes: the station archive was regenerated with new
stations, and a cache built for the old set was loaded as is, so the new
stations were dropped later by inner joins without any error. A cache here
holds one block of rows per location id; asking for a set of ids returns
exactly those, computing and appending only the ids the file does not hold.

WHAT ELSE A CACHED ROW MUST MATCH
---------------------------------
An id alone is not enough. A station can move between archive builds, the
Delos ids are row positions in the grid CSV (a new CSV reuses them), and an
extractor can start returning a new column. So every cache file has a record
beside it, ``<stem>_coords.parquet``: per id, the lat/lon it was computed at
and the columns it was computed with. An id is recomputed when the caller's
coordinates differ from the recorded ones by more than _COORD_TOL_DEG, or when
the file holds a column the id was not computed with.

A CERRA cache written before the record existed has no coordinates.
Re-extracting every id would cost hours, so the caller's coordinates are
adopted for those ids with a warning, and recorded: the cache is trusted
once, and every later move is detected. (Geo caches are versioned by file
name, so every geo file in use was written with its record.)

What the record does not cover: the year range and nearest-cell vs
interpolated extraction are part of the file name (see cerra_cache_path), and
geo-feature code changes are covered by GEO_CACHE_VERSION. Elevation is not
used by any cached computation; geo_at overwrites elevation_m from the
caller's current locations after loading.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

# Coordinates closer than this (degrees, ~11 m) are the same location. It is
# far below the 5.5 km CERRA cell, and the only finer feature (the ~4 m DEM)
# exists only on the fixed Delos grid. It absorbs a change in how many
# decimals the archive stores (4 decimals is ±5.5 m), which would otherwise
# cost hours of re-extraction for no change in any station feature.
_COORD_TOL_DEG = 1e-4

# Bump when compute_geo_features or extract_cerra_static change what they
# return for an unchanged location, so caches built by older code are not
# reused. 2: terrain aspect is the facing direction, and cerra_elev_m/aspect
# come from the cells the predictors are interpolated from. 3: CERRA sea cells
# carry no aspect; DEM features use the pixel that contains the point.
GEO_CACHE_VERSION = 3


def cached_by_id(
    path: Path,
    locations: pd.DataFrame,
    compute: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:
    """
    Return the cached rows for every id in ``locations`` (id, lat, lon, ...).

    ``compute`` receives the subset of ``locations`` to (re)compute and must
    return rows carrying an ``id`` column. That subset is the ids the cache
    does not hold, the ids whose recorded coordinates differ from the
    caller's, and the ids lacking a column the extractor returns. New rows
    replace the old ones for those ids and the cache is rewritten. Ids the
    cache holds but ``locations`` does not are kept on disk and left out of
    the result.
    """
    path = Path(path)
    record_path = path.with_name(f"{path.stem}_coords.parquet")
    cached, record, dirty = _load_valid(path, record_path, locations)

    have = set(cached["id"]) if cached is not None else set()
    todo = locations[~locations["id"].isin(have)]
    if len(todo):
        print(f"   cache {path.name}: computing {len(todo)} of {len(locations)} locations")
        fresh, todo = _compute(path, locations, todo, have, cached, compute)
        new_record = _record_rows(todo, fresh.columns)
        if cached is None:
            cached, record = fresh, new_record
        else:
            done = set(todo["id"])
            cached = pd.concat([cached[~cached["id"].isin(done)], fresh],
                               ignore_index=True)[list(fresh.columns)]
            record = pd.concat([record[~record["id"].isin(done)], new_record], ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet_atomic(cached, path)
        dirty = True
    else:
        print(f"   cache {path.name}: all {len(locations)} locations present")

    if dirty:
        write_parquet_atomic(record, record_path)
    return cached[cached["id"].isin(set(locations["id"]))].reset_index(drop=True)


def write_parquet_atomic(df: pd.DataFrame, path: Path, **kwargs) -> None:
    """
    Write ``df`` to ``path`` so that an interrupted write (an outage, a kill)
    never leaves a truncated file: write a sibling ``.part`` file, then rename
    it over the target. A truncated cache would cost hours to rebuild, and a
    truncated per-station file would be skipped on resume as finished.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    try:
        df.to_parquet(tmp, **kwargs)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_valid(
    path: Path, record_path: Path, locations: pd.DataFrame,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, bool]:
    """
    The cache rows and record without the requested ids that moved or lack a
    column, and whether the record gained adopted coordinates.
    """
    if not path.exists():
        return None, None, False
    cached = pd.read_parquet(path)
    record = _read_record(cached, record_path)
    record, adopted = _adopt_unknown_coordinates(record, locations, path)
    stale = _stale_ids(record, locations, cached.columns)
    if stale:
        print(f"   cache {path.name}: {len(stale)} ids changed location or "
              "lack a column; recomputing them")
        cached = cached[~cached["id"].isin(stale)]
        record = record[~record["id"].isin(stale)]
    return cached, record, adopted


def _compute(
    path: Path,
    locations: pd.DataFrame,
    todo: pd.DataFrame,
    have: set,
    cached: pd.DataFrame | None,
    compute: Callable[[pd.DataFrame], pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fresh rows for ``todo``, and the locations they cover. When the extractor
    returns a column the cache lacks, every cached id lacks it, so the
    requested cached ids are recomputed in the same pass.
    """
    fresh = compute(todo.reset_index(drop=True))
    if cached is None or not set(fresh.columns) - set(cached.columns):
        return fresh, todo
    redo = locations[locations["id"].isin(have)]
    if len(redo):
        print(f"   cache {path.name}: new columns; recomputing {len(redo)} cached locations")
        fresh = pd.concat([fresh, compute(redo.reset_index(drop=True))], ignore_index=True)
        todo = pd.concat([todo, redo], ignore_index=True)
    return fresh, todo


def _signature(columns) -> str:
    return "|".join(sorted(map(str, columns)))


def _record_rows(locations: pd.DataFrame, columns) -> pd.DataFrame:
    return pd.DataFrame({
        "id": locations["id"].to_numpy(),
        "lat": locations["lat"].to_numpy(dtype=float),
        "lon": locations["lon"].to_numpy(dtype=float),
        "columns": _signature(columns),
    })


def _read_record(cached: pd.DataFrame, record_path: Path) -> pd.DataFrame:
    """
    The per-id record, or for a cache written before records existed one with
    unknown coordinates and the file's columns.
    """
    if record_path.exists():
        return pd.read_parquet(record_path)
    return pd.DataFrame({
        "id": cached["id"].drop_duplicates().to_numpy(),
        "lat": np.nan,
        "lon": np.nan,
        "columns": _signature(cached.columns),
    })


def _adopt_unknown_coordinates(
    record: pd.DataFrame, locations: pd.DataFrame, path: Path,
) -> tuple[pd.DataFrame, bool]:
    """Record the caller's coordinates for requested ids whose coordinates are unknown."""
    caller = locations.drop_duplicates("id").set_index("id")
    unknown = record["lat"].isna() & record["id"].isin(caller.index)
    if not unknown.any():
        return record, False
    warnings.warn(
        f"{path.name}: {int(unknown.sum())} cached ids have no coordinate record; "
        "assuming they were computed at the current coordinates and recording "
        "those. Delete the cache file to recompute them.",
        stacklevel=3,
    )
    record = record.copy()
    ids = record.loc[unknown, "id"]
    record.loc[unknown, "lat"] = ids.map(caller["lat"]).to_numpy(dtype=float)
    record.loc[unknown, "lon"] = ids.map(caller["lon"]).to_numpy(dtype=float)
    return record, True


def _stale_ids(record: pd.DataFrame, locations: pd.DataFrame, file_columns) -> set:
    """Requested ids whose coordinates moved or that lack a column of the file."""
    both = locations[["id", "lat", "lon"]].merge(record, on="id", suffixes=("", "_rec"))
    moved = ((both["lat"] - both["lat_rec"]).abs() > _COORD_TOL_DEG) | (
        (both["lon"] - both["lon_rec"]).abs() > _COORD_TOL_DEG)
    file_columns = set(map(str, file_columns))
    incomplete = np.array([bool(file_columns - set(s.split("|"))) for s in both["columns"]],
                          dtype=bool)
    return set(both.loc[moved.to_numpy() | incomplete, "id"])


def station_locations(stations: pd.DataFrame) -> pd.DataFrame:
    """
    One location row per station (id, lat, lon, elevation_m) from station-day
    rows (archive_ingest.load_station_observations), as cerra_at and geo_at take.
    """
    return (
        stations[["station_id", "lat", "lon", "elevation_m"]]
        .drop_duplicates("station_id")
        .rename(columns={"station_id": "id"})
        .reset_index(drop=True)
    )


def load_delos_points(csv_path: Path | None = None) -> pd.DataFrame:
    """
    The Delos target grid as locations: id, lat, lon, elevation_m.

    Read from config.DELOS_CSV (columns lon, lat, VALUE = elevation in m)
    unless ``csv_path`` is given. The id is the CSV row position, the order
    predict_delos writes the points in; the cache's coordinate record is what
    stops a different grid CSV from reusing another grid's cached rows.
    """
    if csv_path is None:
        from downscaling.config import DELOS_CSV as csv_path
    grid = pd.read_csv(csv_path)[["lon", "lat", "VALUE"]].rename(columns={"VALUE": "elevation_m"})
    return grid.assign(id=np.arange(len(grid)))[["id", "lat", "lon", "elevation_m"]]


def cerra_at(
    locations: pd.DataFrame,
    kind: str,
    year_start: int | None = None,
    year_end: int | None = None,
    nearest_cell: bool = False,
) -> pd.DataFrame:
    """
    CERRA daily predictors at ``locations`` (id, lat, lon) through the shared
    cache. ``kind`` names the location family ("stations", "delos") and is
    part of the file name, so ids from different families never collide.
    """
    from downscaling.cerra_extract import extract_all
    from downscaling.config import CACHE_DIR, CERRA_DIR, YEAR_END, YEAR_START

    y0 = YEAR_START if year_start is None else year_start
    y1 = YEAR_END if year_end is None else year_end
    path = cerra_cache_path(CACHE_DIR, kind, y0, y1, nearest_cell)
    return cached_by_id(
        path, locations[["id", "lat", "lon"]],
        lambda missing: extract_all(CERRA_DIR, missing, y0, y1, nearest_cell=nearest_cell),
    )


def geo_at(locations: pd.DataFrame, kind: str) -> pd.DataFrame:
    """
    Geographic features plus CERRA-static terrain (cerra_elev_m, northness,
    eastness) at ``locations`` (id, lat, lon, elevation_m) through the shared
    cache. elevation_m in the result is always the caller's current value,
    so reviewed elevation overrides take effect without invalidating the cache.
    """
    from downscaling.cerra_extract import extract_cerra_static
    from downscaling.config import CACHE_DIR, CERRA_DIR
    from downscaling.geo_features import compute_geo_features

    def compute(missing: pd.DataFrame) -> pd.DataFrame:
        return compute_geo_features(missing).merge(
            extract_cerra_static(CERRA_DIR, missing), on="id", how="left"
        )

    path = Path(CACHE_DIR) / f"geo_{kind}_v{GEO_CACHE_VERSION}.parquet"
    geo = cached_by_id(path, locations, compute)
    current = locations.set_index("id")["elevation_m"]
    geo["elevation_m"] = geo["id"].map(current).values
    return geo


def cerra_cache_path(
    cache_dir: Path,
    kind: str,
    year_start: int,
    year_end: int,
    nearest_cell: bool = False,
) -> Path:
    """File for one CERRA extraction setting, e.g. cerra_stations_1985_2005.parquet."""
    method = "_nearest" if nearest_cell else ""
    return Path(cache_dir) / f"cerra_{kind}{method}_{year_start}_{year_end}.parquet"
