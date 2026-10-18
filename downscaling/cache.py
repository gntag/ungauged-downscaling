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

What the key does NOT cover: anything else the rows depend on. Year range and
nearest-cell vs interpolated extraction are part of the file name (see
cerra_cache_path), so a different setting is a different file. Elevation is not
used by any cached computation (geo features and CERRA depend on lat/lon only);
callers overwrite elevation_m from their current locations after loading.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd


def cached_by_id(
    path: Path,
    locations: pd.DataFrame,
    compute: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:
    """
    Return the cached rows for every id in ``locations``.

    ``compute`` receives the subset of ``locations`` missing from the cache and
    must return rows carrying an ``id`` column. New rows are appended and the
    cache rewritten. Ids the cache holds but ``locations`` does not are kept on
    disk and left out of the result.
    """
    path = Path(path)
    cached = pd.read_parquet(path) if path.exists() else None
    have = set(cached["id"]) if cached is not None else set()
    missing = locations[~locations["id"].isin(have)]

    if len(missing):
        print(f"   cache {path.name}: computing {len(missing)} of "
              f"{len(locations)} locations")
        fresh = compute(missing.reset_index(drop=True))
        cached = fresh if cached is None else pd.concat([cached, fresh], ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        cached.to_parquet(path)
    else:
        print(f"   cache {path.name}: all {len(locations)} locations present")

    return cached[cached["id"].isin(set(locations["id"]))].reset_index(drop=True)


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

    geo = cached_by_id(Path(CACHE_DIR) / f"geo_{kind}.parquet", locations, compute)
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
