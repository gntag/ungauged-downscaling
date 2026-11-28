"""
cerra_extract.py
================
Extract daily CERRA reanalysis values at arbitrary target locations using
cubic spatial interpolation.

CERRA GRID
----------
CERRA (Copernicus European Regional ReAnalysis) uses a ~5 km rotated
lat/lon grid covering Europe.  Variables are stored as 2-D (ny, nx) arrays
in NetCDF files.  The native grid is not regular in geographic coordinates,
so spatial interpolation is done via Delaunay triangulation + cubic
(CloughTocher2D) interpolation rather than a simple bilinear scheme.

INTERPOLATION APPROACH
----------------------
For each target location a 4×4 patch of surrounding CERRA grid cells is
assembled ("patch"), a Delaunay triangulation is built over those 16 points,
and the CloughTocher2DInterpolator (cubic, C1-continuous) is used to evaluate
the field at the target coordinates.  This approach:
  • Is more accurate than bilinear interpolation across complex terrain.
  • Handles the non-rectangular CERRA grid naturally.
  • Enables batch evaluation: the triangulation is precomputed once and
    reused across all time steps, months, and years.

LSM-AWARE "ISLAND PATCHING"
----------------------------
Small Aegean islands (e.g. Delos itself, 5 km²) often fall inside a CERRA
sea cell — the 5 km grid is too coarse to resolve them.  Interpolating from
sea cells would inject marine surface values (SST-driven temperatures,
ocean-surface humidity) into the predictors, corrupting the downscaling.

When a target's nearest CERRA cell is classified as sea (LSM < 0.5), the
patch is built from the nearest *land* cells instead of the geometrically
nearest cells.  Practically, this means the interpolated value at Delos
reflects the nearest land surface conditions rather than the surrounding sea.
extract_cerra_static takes cerra_elev_m and the terrain aspect from the same
cells, so delta_elev_m describes the terrain the predictors come from.
Extraction stops when the mask file is missing.

ANALYSIS vs FORECAST VARIABLES
-------------------------------
CERRA distinguishes two stream types, each with a different file layout:

  Analysis stream  — 3-hourly, stored in monthly files per year
    t2m    : 2-m temperature (K)
    r2     : 2-m relative humidity (%)
    si10   : 10-m wind speed (m/s)
    wdir10 : 10-m wind direction (degrees true, FROM which wind blows)
    Each is aggregated to daily mean / min / max before merging.

  Note: u10/v10 are NOT available in reanalysis-cerra-single-levels.
  They are derived here from si10 and wdir10 after daily aggregation:
    cerra_u10 = −cerra_wind × sin(cerra_wdir_rad)   (eastward, m/s)
    cerra_v10 = −cerra_wind × cos(cerra_wdir_rad)   (northward, m/s)
  The sign follows meteorological convention: wdir is the direction FROM
  which the wind blows (0° = from North → southward flow → v10 < 0).

  Forecast stream  — sub-daily accumulations, stored in yearly files
    tp   : total precipitation (kg m-2 = mm) — accumulated to midnight; one value
           per day taken at the 00:00 Z step.
    fg10 : 10-m wind gust (m/s) — daily maximum across all lead times
           within each forecast initialisation day.

CACHING
-------
The CERRA land-sea mask (LSM) is read once from `cerra_lsm.nc` and cached
in `_lsm_cache`.  The same cache persists for the lifetime of the process,
so calling `extract_all()` multiple times (e.g. for stations then for the
Delos grid) only reads the LSM file once.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.spatial import Delaunay, KDTree

from downscaling.config import KELVIN_OFFSET

# Dimensions of the square patch assembled around each target location.
# A 4×4 patch gives 16 points, which is the minimum for C1-cubic interpolation
# with CloughTocher2DInterpolator (needs at least 4 non-collinear points).
_PATCH_SIZE = 4
_N_PATCH    = _PATCH_SIZE * _PATCH_SIZE   # = 16 grid cells per target

# Candidate cells searched for land around a sea target, in both extraction
# modes: ~100 km of 5 km CERRA cells is ~500, scanned 16-fold for coastlines.
_LAND_SEARCH = _N_PATCH * 500

# ---------------------------------------------------------------------------
# CERRA analysis variables
# ---------------------------------------------------------------------------
# Mapping: short_key → (subfolder_name, nc_variable_name, unit_conversion_fn, daily_aggregations)
# - subfolder_name: the directory under cerra_dir that holds monthly NetCDF files
# - nc_variable_name: the variable name inside each NetCDF
# - unit_conversion_fn: applied element-wise to the raw array before aggregation
# - daily_aggregations: which daily statistics to compute ("mean", "min", "max")
_ANALYSIS_VARS = {
    "t2m":  ("2m_temperature",       "t2m",    lambda x: x - KELVIN_OFFSET,  ["mean", "min", "max"]),
    "r2":   ("2m_relative_humidity", "r2",     lambda x: x,                   ["mean"]),
    "si10": ("10m_wind_speed",       "si10",   lambda x: x,                   ["mean"]),
    # wdir10 is downloaded so u10/v10 can be derived; not exposed as an output column.
    "wdir": ("10m_wind_direction",   "wdir10", lambda x: x,                   ["mean"]),
}

# Maps (short_key, aggregation) → output column name in the returned DataFrame
_ANALYSIS_OUT = {
    "t2m":  {"mean": "cerra_tmean", "min": "cerra_tmin", "max": "cerra_tmax"},
    "r2":   {"mean": "cerra_rh"},
    "si10": {"mean": "cerra_wind"},
    "wdir": {"mean": "_cerra_wdir"},   # underscore prefix = internal; dropped after u10/v10 derivation
}

# ---------------------------------------------------------------------------
# CERRA forecast variables
# ---------------------------------------------------------------------------
# Mapping: short_key → (subfolder_name, nc_variable_name)
# tp   : total precipitation accumulated over the forecast period (kg m-2 = mm)
# fg10 : maximum 10-m wind gust since the previous post-processing step (m/s)
_FORECAST_VARS = {
    "tp":   ("total_precipitation",                                   "tp",   "daily_total"),
    "fg10": ("10m_wind_gust_since_previous_post_processing", "fg10",  "daily_max"),
}

# Output column names for forecast variables in the returned DataFrame
_FORECAST_OUT = {
    "tp":   "cerra_precip",
    "fg10": "cerra_gust",
}

# Land-sea masks already read, by path: populated by _load_lsm()
_lsm_cache: dict[Path, np.ndarray] = {}


def _load_lsm(lsm_path: Path) -> np.ndarray:
    """
    Load the CERRA land-sea mask and return a flat boolean array.

    Reads the first time slice of the 'lsm' variable (shape ny × nx) and
    flattens it to (ny*nx,).  Values >= 0.5 are considered land (True).

    Cached per path, so each file is read once per process however many
    times extract_all() or extract_cerra_static() run.
    """
    lsm_path = Path(lsm_path)
    if lsm_path not in _lsm_cache:
        with xr.open_dataset(lsm_path, engine="netcdf4") as ds:
            lsm2d = ds["lsm"].values[0]  # drop the single time dimension → (ny, nx)
        _lsm_cache[lsm_path] = (lsm2d >= 0.5).ravel()   # True = land
    return _lsm_cache[lsm_path]


def _land_mask(shape: tuple[int, int]) -> np.ndarray:
    """
    The flat land mask (config.LSM_PATH) for a CERRA grid of ``shape``.

    Raises when the file is absent: without it, targets in sea cells would get
    sea-surface predictors, and the id-keyed cache would keep them for good.
    """
    from downscaling.config import LSM_PATH
    if not Path(LSM_PATH).exists():
        raise FileNotFoundError(
            f"CERRA land-sea mask not found at {LSM_PATH}; "
            "run land_mask/download_land_masks.py."
        )
    is_land_flat = _load_lsm(LSM_PATH)
    if is_land_flat.size != shape[0] * shape[1]:
        raise ValueError(
            f"Land-sea mask {LSM_PATH} has {is_land_flat.size} cells; "
            f"the CERRA grid has {shape[0]}x{shape[1]}."
        )
    return is_land_flat


def extract_all(
    cerra_dir: Path,
    locations: pd.DataFrame,
    year_start: int,
    year_end: int,
    nearest_cell: bool = False,
) -> pd.DataFrame:
    """
    Extract daily CERRA values at every location for all years in [year_start, year_end].

    Parameters
    ----------
    cerra_dir    : Root CERRA data directory.  Expected layout:
                     <cerra_dir>/<subfolder>/<year>/<month>.nc  (analysis)
                     <cerra_dir>/<subfolder>/<var>_<year>.nc    (forecast)
    locations    : DataFrame with columns: id, lat, lon.
    year_start   : First year to extract (inclusive).
    year_end     : Last year to extract (inclusive).
    nearest_cell : If True, use nearest-grid-cell lookup instead of cubic
                   CloughTocher2D patch interpolation.  Same LSM-aware island
                   patching and precipitation date-shift logic as the default
                   interpolation path; only the spatial extraction differs.
                   Use this for a nearest-cell CERRA baseline (no smoothing).

    Returns
    -------
    Long-format DataFrame with columns:
      id, date, cerra_tmean, cerra_tmin, cerra_tmax, cerra_rh, cerra_wind,
      cerra_u10, cerra_v10, cerra_precip, cerra_gust
    One row per (location id, calendar day).
    cerra_u10/v10 are derived from cerra_wind × wdir10 (see module docstring).
    Raises FileNotFoundError when a variable's year folder or yearly file is
    missing, rather than returning a table without that year.

    IMPLEMENTATION NOTES
    --------------------
    Interpolation (nearest_cell=False) is performed in four stages:
      1. Load the CERRA grid lat/lon arrays from one sample NetCDF.
      2. Precompute per-target patches and Delaunay triangulations once.
      3. Compute the global sub-region bounding box to minimise array reads.
      4. For each year, extract analysis and forecast streams and merge them.
    """
    # --- Stage 1: read CERRA grid coordinates from a representative file ----
    # We only need one file to get the lat/lon grid — all CERRA files share
    # the same grid topology.
    sample = next((Path(cerra_dir) / "2m_temperature" / str(year_start)).glob("*.nc"), None)
    if sample is None:
        raise FileNotFoundError(f"CERRA t2m: no files for {year_start} under {cerra_dir}")
    lat2d, lon2d = _load_grid(sample)
    ny, nx = lat2d.shape

    # --- Stage 2: precompute per-target spatial lookup ----------------------
    target_ll = locations[["lat", "lon"]].values   # (N_locs, 2)

    is_land_flat = _land_mask(lat2d.shape)

    loc_ids = locations["id"].values

    if nearest_cell:
        # Nearest-cell mode: single-cell lookup per location, tri=None signals
        # _interpolate_subregion to use direct array indexing (no CloughTocher2D).
        nn_rows, nn_cols = _find_nearest_cells(lat2d, lon2d, target_ll, is_land_flat)
        y_min = int(nn_rows.min())
        y_max = int(nn_rows.max()) + 1
        x_min = int(nn_cols.min())
        x_max = int(nn_cols.max()) + 1
        rel_info = [
            (np.array([r - y_min]), np.array([c - x_min]), None, np.array([lat, lon]))
            for (r, c), (lat, lon) in zip(zip(nn_rows, nn_cols), target_ll)
        ]
    else:
        # patch_info: list of (row_indices, col_indices, Delaunay, target) per location
        patch_info = _precompute_patches(lat2d, lon2d, target_ll, is_land_flat)

        # --- Stage 3: compute the minimal bounding sub-region ---------------
        # Reading only the rows y_min:y_max and columns x_min:x_max from each
        # NetCDF file (instead of the entire ~5k×5k grid) reduces I/O by ~99 %.
        y_min, y_max, x_min, x_max = _patch_bbox(patch_info, ny, nx)

        # Convert absolute grid indices to relative indices within the sub-region
        # so _interpolate_subregion() can index directly into the sub-array.
        rel_info = [(rows - y_min, cols - x_min, tri, tgt) for rows, cols, tri, tgt in patch_info]

    # --- Stage 4: extract year by year and concatenate ----------------------
    yearly = []
    for year in range(year_start, year_end + 1):
        ana = _extract_analysis_year(cerra_dir, year, rel_info, y_min, y_max, x_min, x_max, loc_ids)
        fct = _extract_forecast_year(cerra_dir, year, rel_info, y_min, y_max, x_min, x_max, loc_ids)
        # Outer join: keeps all dates even if forecast or analysis data is missing
        merged = ana.merge(fct, on=["id", "date"], how="outer") if not fct.empty else ana
        yearly.append(merged)

    # Each year's files cover exactly that year's days (monthly analysis files
    # end at 21 Z on the month's last day; the yearly forecast file runs from
    # 1 January 01 Z to the next 1 January 00 Z, which closes 31 December), so
    # a repeated (id, date) means overlapping input files, not a boundary.
    result = pd.concat(yearly, ignore_index=True)
    if result.duplicated(subset=["id", "date"]).any():
        raise ValueError("CERRA extraction produced repeated (id, date) rows: "
                         "the input files overlap in time")
    return result.sort_values(["id", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Grid and patch helpers
# ---------------------------------------------------------------------------

def _load_grid(sample_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Read the 2-D latitude and longitude arrays from a CERRA NetCDF file.

    CERRA uses a rotated lat/lon projection stored as 2-D 'latitude' and
    'longitude' variables of shape (ny, nx).  These are geographic coordinates
    (not rotated), so they can be used directly for distance calculations.
    """
    with xr.open_dataset(sample_path, engine="netcdf4") as ds:
        lat2d = ds["latitude"].values    # shape (ny, nx), degrees north
        lon2d = ds["longitude"].values   # shape (ny, nx), degrees east
    return lat2d, lon2d


def _precompute_patches(
    lat2d: np.ndarray,
    lon2d: np.ndarray,
    target_latlons: np.ndarray,
    is_land_flat: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray, Delaunay, np.ndarray]]:
    """
    For each target location, select the interpolation patch cells and build
    a Delaunay triangulation over them.

    Parameters
    ----------
    lat2d, lon2d   : 2-D geographic coordinates of the CERRA grid (degrees).
    target_latlons : (N_targets, 2) array of (lat, lon) pairs.
    is_land_flat   : Optional flat boolean array (ny*nx,) where True = land
                     (LSM >= 0.5).  When provided, sea-falling targets use
                     the nearest land cells instead of geometrically nearest.

    Returns
    -------
    List of (rows, cols, tri, target) per target location:
      rows  : 1-D array of grid row indices for the patch cells
      cols  : 1-D array of grid column indices for the patch cells
      tri   : Delaunay triangulation over patch (lat, lon) coordinates
      target: (lat, lon) of the target point

    LONGITUDE SCALING
    -----------------
    The KDTree is built in a [lat, lon*cos(mean_lat)] space so that one
    unit in lat and lon correspond to approximately equal arc-length at the
    centre of the domain.  Without this scaling, longitude differences are
    underweighted at high latitudes, leading to incorrect nearest-neighbour
    selection.
    """
    flat_lats, flat_lons = lat2d.ravel(), lon2d.ravel()
    tree, cos_lat = _grid_tree(lat2d, lon2d)
    results = []

    for lat, lon in target_latlons:
        chosen = _patch_cells(tree, cos_lat, lat, lon, lat2d.shape, is_land_flat)
        rows, cols = np.unravel_index(chosen, lat2d.shape)
        # Build Delaunay triangulation once; re-used for every time step.
        tri = Delaunay(np.column_stack([flat_lats[chosen], flat_lons[chosen]]))
        results.append((rows, cols, tri, np.array([lat, lon])))

    return results


def _grid_tree(lat2d: np.ndarray, lon2d: np.ndarray) -> tuple[KDTree, float]:
    """KDTree over the grid in (lat, lon·cos(mean lat)) space, and that cosine."""
    cos_lat = np.cos(np.radians(float(np.mean(lat2d))))
    return KDTree(np.column_stack([lat2d.ravel(), lon2d.ravel() * cos_lat])), cos_lat


def _patch_cells(
    tree: KDTree,
    cos_lat: float,
    lat: float,
    lon: float,
    shape: tuple[int, int],
    is_land_flat: np.ndarray | None,
) -> np.ndarray:
    """
    Flat indices of the cells a target's predictors come from: the 4×4 block
    around the nearest cell, or the _N_PATCH nearest land cells when that
    nearest cell is sea (island patching). extract_cerra_static takes the
    terrain from the same cells, so cerra_elev_m describes the predictors.
    """
    ny, nx = shape
    _, nearest = tree.query([lat, lon * cos_lat])
    if is_land_flat is not None and not bool(is_land_flat[nearest]):
        # CloughTocher2D needs at least 4 non-collinear points.
        return _nearest_land_cells(tree, cos_lat, lat, lon, is_land_flat, _N_PATCH, min_found=4)

    y0, x0 = np.unravel_index(nearest, shape)
    half = _PATCH_SIZE // 2
    y_start, x_start = max(0, y0 - half), max(0, x0 - half)
    ys = np.arange(y_start, min(ny, y_start + _PATCH_SIZE))
    xs = np.arange(x_start, min(nx, x_start + _PATCH_SIZE))
    rows_2d, cols_2d = np.meshgrid(ys, xs, indexing="ij")
    return np.ravel_multi_index((rows_2d.ravel(), cols_2d.ravel()), shape)


def _nearest_land_cells(
    tree: KDTree,
    cos_lat: float,
    lat: float,
    lon: float,
    is_land_flat: np.ndarray,
    n: int,
    min_found: int,
) -> np.ndarray:
    """
    The n nearest land cells to (lat, lon) among the _LAND_SEARCH nearest cells.
    Raises when fewer than min_found are land: a sea value standing in for
    land is the corruption island patching exists to prevent.
    """
    k_cand = min(_LAND_SEARCH, len(is_land_flat))
    _, flat_idxs = tree.query([lat, lon * cos_lat], k=k_cand)
    chosen = flat_idxs[is_land_flat[flat_idxs]][:n]
    if len(chosen) < min_found:
        raise RuntimeError(
            f"Too few land cells ({len(chosen)}) found near target "
            f"({lat:.4f}, {lon:.4f}) within {k_cand} candidates. "
            "Check that the land mask covers this location."
        )
    return chosen


def _patch_bbox(
    patch_info: list[tuple[np.ndarray, np.ndarray, Delaunay, np.ndarray]],
    ny: int,
    nx: int,
) -> tuple[int, int, int, int]:
    """
    Compute the minimal grid sub-region that contains all patches.

    Returns (y_min, y_max, x_min, x_max) as integer slice bounds such that
    data[:, y_min:y_max, x_min:x_max] contains every patch cell from
    every target location.  Clamped to valid grid bounds [0, ny) × [0, nx).
    """
    y_min = min(int(rows.min()) for rows, _, _, _ in patch_info)
    y_max = max(int(rows.max()) + 1 for rows, _, _, _ in patch_info)
    x_min = min(int(cols.min()) for _, cols, _, _ in patch_info)
    x_max = max(int(cols.max()) + 1 for _, cols, _, _ in patch_info)
    return max(0, y_min), min(ny, y_max), max(0, x_min), min(nx, x_max)


def _find_nearest_cells(
    lat2d: np.ndarray,
    lon2d: np.ndarray,
    target_latlons: np.ndarray,
    is_land_flat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the nearest CERRA grid cell for each target location.

    When is_land_flat is provided and the nearest cell is a sea cell, the
    nearest land cell is used instead (LSM-aware island patching, same logic as
    _precompute_patches).

    Returns (nn_rows, nn_cols) integer arrays of shape (N_targets,).
    """
    tree, cos_lat = _grid_tree(lat2d, lon2d)
    nn_rows = np.empty(len(target_latlons), dtype=int)
    nn_cols = np.empty(len(target_latlons), dtype=int)

    for i, (lat, lon) in enumerate(target_latlons):
        _, idx = tree.query([lat, lon * cos_lat])
        if is_land_flat is not None and not bool(is_land_flat[idx]):
            idx = _nearest_land_cells(tree, cos_lat, lat, lon, is_land_flat, 1, min_found=1)[0]
        nn_rows[i], nn_cols[i] = np.unravel_index(int(idx), lat2d.shape)

    return nn_rows, nn_cols


def _interpolate_subregion(
    data: np.ndarray,
    rel_rows: np.ndarray,
    rel_cols: np.ndarray,
    tri: Delaunay | None,
    target: np.ndarray,
) -> np.ndarray:
    """
    Evaluate a spatially varying field at one target location.

    When tri is None (nearest-cell mode), returns data[:, rel_rows[0], rel_cols[0]]
    directly.  Otherwise evaluates using cubic CloughTocher2D interpolation over
    a precomputed Delaunay triangulation.

    Parameters
    ----------
    data     : Sub-region array of shape (T, H, W), where T is the number
               of time steps and H×W is the spatial extent of the sub-region.
    rel_rows : 1-D index array into the H dimension of data.
    rel_cols : 1-D index array into the W dimension of data.
    tri      : Precomputed Delaunay triangulation over the patch's (lat, lon)
               coordinates (geographic, not grid indices).
    target   : (lat, lon) of the target location.

    Returns
    -------
    1-D array of shape (T,) — interpolated value at target for each time step.

    FALLBACK FOR NaN
    ----------------
    CloughTocher2DInterpolator returns NaN for points that lie outside the
    convex hull of the triangulation (i.e. the target is outside the patch).
    In this edge case we fall back to the nearest patch cell (constant
    extrapolation).  The cosine scaling applied to the longitude axis
    ensures the distance metric is approximately equidistant.
    """
    if tri is None:
        # Nearest-cell mode: single cell index, no interpolation needed.
        return data[:, int(rel_rows[0]), int(rel_cols[0])].copy()

    # Extract patch values for all T time steps: (T, N_patch_cells)
    patch_flat = data[:, rel_rows, rel_cols]

    # CloughTocher2D expects (N_points, N_values) — hence the transpose.
    # The interpolator takes the Delaunay as its first argument (node locations)
    # and the value matrix as its second argument (values at nodes).
    interp = CloughTocher2DInterpolator(tri, patch_flat.T)

    # Evaluate at the single target point; result is (T,) after squeezing.
    result = interp(target.reshape(1, -1))[0]

    # Fill any NaN (outside convex hull) with nearest-neighbour fallback.
    nan_mask = np.isnan(result)
    if np.any(nan_mask):
        # Use cosine-scaled distance so latitude and longitude have equal weight.
        scale   = np.array([1.0, np.cos(np.radians(target[0]))])
        nearest = np.argmin(np.linalg.norm((tri.points - target) * scale, axis=1))
        result[nan_mask] = patch_flat[nan_mask, nearest]

    return result


# ---------------------------------------------------------------------------
# Analysis variable extraction (monthly NetCDF files, 3-hourly)
# ---------------------------------------------------------------------------

def _extract_analysis_year(
    cerra_dir: Path,
    year: int,
    rel_info: list,
    y_min: int, y_max: int, x_min: int, x_max: int,
    loc_ids: np.ndarray,
) -> pd.DataFrame:
    """
    Extract and aggregate all analysis-stream variables for one calendar year.

    For each variable in _ANALYSIS_VARS:
      1. Read all monthly NetCDF files for the given year.
      2. Apply the unit conversion function.
      3. Interpolate to each target location.
      4. Aggregate 3-hourly values to daily (mean / min / max as configured).

    Returns a wide-then-stacked DataFrame with columns: id, date, <cerra_vars>.
    Multiple variable chunks are combined by concatenating on axis=1 over the
    shared (id, date) multi-index.
    """
    chunks: list[pd.DataFrame] = []

    for nc_key, (folder, var_name, conv_fn, agg_methods) in _ANALYSIS_VARS.items():
        times, values = _read_analysis_variable(
            Path(cerra_dir) / folder, year, var_name, conv_fn,
            rel_info, y_min, y_max, x_min, x_max,
        )
        # Normalise timestamps to midnight so groupby-date aggregation is clean.
        dates  = pd.DatetimeIndex(times).normalize()
        # df_wide: rows = sub-daily times, columns = location ids
        df_wide = pd.DataFrame(values, index=dates, columns=loc_ids)

        for agg in agg_methods:
            col     = _ANALYSIS_OUT[nc_key][agg]
            grouped = df_wide.groupby(df_wide.index)
            if nc_key == "wdir" and agg == "mean":
                # Circular mean: average sin/cos components then reconstruct.
                # Arithmetic mean of raw degrees is wrong for northerly winds
                # (e.g. 350° and 10° → mean 180° instead of 0°).
                rad       = np.radians(df_wide.values)
                sin_df    = pd.DataFrame(np.sin(rad), index=dates, columns=loc_ids)
                cos_df    = pd.DataFrame(np.cos(rad), index=dates, columns=loc_ids)
                sin_daily = sin_df.groupby(sin_df.index).mean()
                cos_daily = cos_df.groupby(cos_df.index).mean()
                daily     = pd.DataFrame(
                    np.degrees(np.arctan2(sin_daily.values, cos_daily.values)),
                    index=sin_daily.index,
                    columns=sin_daily.columns,
                )
            elif agg == "mean":
                daily = grouped.mean()
            elif agg == "min":
                daily = grouped.min()
            else:
                daily = grouped.max()

            daily.index.name = "date"
            # Stack wide → long: (date, id) → value
            long = daily.stack().reset_index()
            long.columns = ["date", "id", col]
            chunks.append(long.set_index(["id", "date"]))

    if not chunks:
        return pd.DataFrame(columns=["id", "date"])

    # Combine all variables on the shared (id, date) index.
    result = pd.concat(chunks, axis=1).reset_index()

    # Derive u10/v10 from wind speed and direction.
    # Meteorological convention: wdir is the direction FROM which wind blows,
    # measured clockwise from north → u = −si10·sin(wdir), v = −si10·cos(wdir).
    if "cerra_wind" in result.columns and "_cerra_wdir" in result.columns:
        wdir_rad = np.radians(result["_cerra_wdir"])
        result["cerra_u10"] = -result["cerra_wind"] * np.sin(wdir_rad)
        result["cerra_v10"] = -result["cerra_wind"] * np.cos(wdir_rad)
        result = result.drop(columns=["_cerra_wdir"])

    return result


def _read_analysis_variable(
    var_dir: Path,
    year: int,
    var_name: str,
    conv_fn,
    rel_info: list,
    y_min: int, y_max: int, x_min: int, x_max: int,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """
    Read all monthly NetCDF files for one analysis variable in one year.

    Files are expected under var_dir/<year>/*.nc (one file per month).
    The spatial sub-region slice y_min:y_max, x_min:x_max is extracted from
    each file to avoid loading the full grid.

    Returns (all_times, values) where:
      all_times : DatetimeIndex of length T (all sub-daily timestamps for the year)
      values    : (T, N_locations) float array after unit conversion and interpolation
    """
    # A missing year would vanish from the outer merge and then from every
    # inner join downstream, so it stops the extraction instead.
    files = sorted((var_dir / str(year)).glob("*.nc"))
    if not files:
        raise FileNotFoundError(
            f"CERRA {var_name}: no files for {year} under {var_dir / str(year)}"
        )

    times_chunks, val_chunks = [], []
    for fpath in files:
        with xr.open_dataset(fpath, engine="netcdf4") as ds:
            # Read only the spatial sub-region to minimise memory usage.
            sub = (
                ds[var_name]
                .isel(y=slice(y_min, y_max), x=slice(x_min, x_max))
                .values.astype(float)   # (T_chunk, H_sub, W_sub)
            )
            chunk_times = pd.DatetimeIndex(ds.valid_time.values)

        # Apply unit conversion (e.g. K → °C for temperature).
        sub = conv_fn(sub)

        # Interpolate each location; stack results into (T_chunk, N_locs).
        loc_vals = np.column_stack(
            [_interpolate_subregion(sub, rows, cols, tri, tgt) for rows, cols, tri, tgt in rel_info]
        )
        times_chunks.append(chunk_times)
        val_chunks.append(loc_vals)

    all_times = pd.DatetimeIndex(
        np.concatenate([np.asarray(t, dtype="datetime64[ns]") for t in times_chunks])
    )
    _require_full_year(all_times, var_name, year)
    return all_times, np.concatenate(val_chunks, axis=0)


def _require_full_year(times: pd.DatetimeIndex, var_name: str, year: int) -> None:
    """
    Raise unless ``times`` reach every month of ``year``: a missing monthly
    file would otherwise become NaN rows for that one variable, which the
    other variables' rows hide from any per-month check downstream.
    """
    missing = sorted(set(range(1, 13)) - set(times[times.year == year].month))
    if missing:
        raise FileNotFoundError(f"CERRA {var_name}: {year} has no data for months {missing}")


# ---------------------------------------------------------------------------
# Forecast variable extraction (yearly NetCDF files, multiple lead times)
# ---------------------------------------------------------------------------

def _extract_forecast_year(
    cerra_dir: Path,
    year: int,
    rel_info: list,
    y_min: int, y_max: int, x_min: int, x_max: int,
    loc_ids: np.ndarray,
) -> pd.DataFrame:
    """
    Extract forecast-stream variables (precipitation, wind gust) for one year.

    Forecast files are stored as single yearly NetCDF files:
      <cerra_dir>/<subfolder>/<subfolder>_<year>.nc

    Precipitation (tp):
      CERRA total precipitation is an accumulation over the forecast period.
      The 00:00 Z step contains the complete 24-hour daily total.
      Other steps are skipped.  The valid_time at 00:00 Z is shifted back
      by one day to align with the calendar day the accumulation covers.

    Wind gust (fg10):
      The maximum gust since the previous post-processing step.
      Daily maximum is taken across all forecast lead times within each
      forecast initialisation day (see _daily_max_from_forecast).

    Returns a DataFrame with columns: id, date, cerra_precip, cerra_gust.
    """
    chunks: list[pd.DataFrame] = []

    for nc_key, (folder, var_name, agg) in _FORECAST_VARS.items():
        fpath = Path(cerra_dir) / folder / f"{folder}_{year}.nc"
        if not fpath.exists():
            raise FileNotFoundError(f"CERRA {var_name}: no file for {year} ({fpath})")

        with xr.open_dataset(fpath, engine="netcdf4") as ds:
            # Slice to the minimal sub-region to reduce memory.
            sub = (
                ds[var_name]
                .isel(y=slice(y_min, y_max), x=slice(x_min, x_max))
                .values.astype(float)   # (T_all, H_sub, W_sub)
            )
            valid_times = pd.DatetimeIndex(ds.valid_time.values)
        _require_full_year(valid_times, var_name, year)

        # Interpolate all locations: (T_all, N_locs)
        values = np.column_stack(
            [_interpolate_subregion(sub, rows, cols, tri, tgt) for rows, cols, tri, tgt in rel_info]
        )

        col = _FORECAST_OUT[nc_key]
        if agg == "daily_total":
            # Keep only the 00:00 Z step; shift date back by one day.
            mask    = valid_times.hour == 0
            dates   = (valid_times[mask] - pd.Timedelta(days=1)).normalize()
            df_wide = pd.DataFrame(values[mask], index=dates, columns=loc_ids)
        else:  # daily_max
            dates, vals2d = _daily_max_from_forecast(valid_times, values)
            df_wide = pd.DataFrame(vals2d, index=dates, columns=loc_ids)

        df_wide.index.name = "date"
        long = df_wide.stack().reset_index()
        long.columns = ["date", "id", col]
        chunks.append(long.set_index(["id", "date"]))

    if not chunks:
        return pd.DataFrame(columns=["id", "date"])

    # Join on shared (id, date) multi-index (not stack) to avoid row duplication.
    # axis=0 would concatenate rows, creating duplicate (id, date) entries for
    # dates that have both tp and fg10 data.
    return pd.concat(chunks, axis=1).reset_index()


def _daily_max_from_forecast(
    valid_times: pd.DatetimeIndex,
    values: np.ndarray,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """
    Aggregate sub-daily forecast values to daily maximum.

    The CERRA forecast is initialised twice daily (00 Z, 12 Z), producing
    multiple valid_times per calendar day.  We assign each time step to its
    initialisation day (floor to midnight, or previous midnight for the
    00:00 Z step which belongs to the day that ended), then take the maximum
    over all steps assigned to the same init day.

    Parameters
    ----------
    valid_times : DatetimeIndex of all forecast valid times.
    values      : Array of shape (T,) or (T, N_locations).

    Returns
    -------
    (dates, daily_max):
      dates     : DatetimeIndex of unique initialisation days
      daily_max : Array of shape (N_days,) or (N_days, N_locations)
    """
    # Time steps at 00:00 Z are the "end" of the previous day's forecast;
    # assign them to the previous calendar day.
    init_dates = np.where(
        valid_times.hour != 0,
        valid_times.floor("D").values,
        (valid_times - pd.Timedelta(days=1)).floor("D").values,
    )
    idx = pd.DatetimeIndex(init_dates)

    if values.ndim == 1:
        daily = pd.Series(values, index=idx).groupby(level=0).max()
        return pd.DatetimeIndex(daily.index), daily.values

    # 2-D case: (T, N_locs) → (N_days, N_locs)
    daily = pd.DataFrame(values, index=idx).groupby(level=0).max()
    return pd.DatetimeIndex(daily.index), daily.values


# ---------------------------------------------------------------------------
# Static CERRA terrain features (orography-derived, time-invariant)
# ---------------------------------------------------------------------------

def extract_cerra_static(
    cerra_dir: Path,
    locations: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute per-location static features derived from the CERRA model orography.

    Features returned
    -----------------
    cerra_elev_m    : CERRA terrain elevation (m) at each location: the mean
                      over the cells extract_all interpolates the predictors
                      from (the 4×4 block, or the 16 nearest land cells when
                      the nearest cell is sea).  Used to compute
                      delta_elev_m = target_elevation - cerra_elev_m.

    cerra_northness : northward component of the direction the CERRA terrain
                      faces (downslope), from the orography gradient
                      (geo_features.aspect_components, the same convention as
                      dem_northness).  +1 = north-facing, −1 = south-facing,
                      0 = flat.  Encodes differential solar radiation and
                      Meltemi exposure.

    cerra_eastness  : eastward component of the facing direction.
                      +1 = east-facing slope, −1 = west-facing slope.

    Parameters
    ----------
    cerra_dir : Root CERRA data directory; must contain
                orography/cerra_orography.nc downloaded by cerra_data.py.
    locations : DataFrame with columns: id, lat, lon.

    Returns
    -------
    DataFrame with columns: id, cerra_elev_m, cerra_northness, cerra_eastness.
    Raises FileNotFoundError when the orography or the land-sea mask is
    absent: zeroed or sea-contaminated features would be cached for good.
    """
    orog_path = Path(cerra_dir) / "orography" / "cerra_orography.nc"

    if not orog_path.exists():
        # Zeroed static features would be cached for good, so this stops.
        raise FileNotFoundError(
            f"CERRA orography not found at {orog_path}; run cerra_data.py to download it."
        )

    with xr.open_dataset(orog_path, engine="netcdf4") as ds:
        # CERRA stores orography as 'orog' in metres (time-invariant; drop time dim)
        orog_var = next(v for v in ("orog", "z", "orography") if v in ds)
        orog2d   = ds[orog_var].values
        # Handle a leading time dimension if present (take first slice)
        if orog2d.ndim == 3:
            orog2d = orog2d[0]
        orog2d   = orog2d.astype(np.float32)
        if _is_geopotential(ds[orog_var].attrs.get("units"), orog2d):
            orog2d /= 9.80665
        lat2d = ds["latitude"].values
        lon2d = ds["longitude"].values

    tree, cos_lat = _grid_tree(lat2d, lon2d)
    is_land_flat = _land_mask(lat2d.shape)
    northness_2d, eastness_2d = _orography_aspect(orog2d, lat2d, lon2d)
    elev, north, east = orog2d.ravel(), northness_2d.ravel(), eastness_2d.ravel()
    # CERRA sea orography is metres of noise (1st-99th percentile -6 to +10 m)
    # whose gradient still yields full unit vectors. The sea is flat, so its
    # cells count as aspect 0: a block that is partly sea gets a
    # proportionally weaker aspect, rather than the full aspect of its few
    # land cells.
    north = np.where(is_land_flat, north, 0.0)
    east = np.where(is_land_flat, east, 0.0)

    records = []
    for loc_id, lat, lon in zip(locations["id"].values, locations["lat"], locations["lon"]):
        cells = _patch_cells(tree, cos_lat, lat, lon, lat2d.shape, is_land_flat)
        records.append({
            "id":              loc_id,
            "cerra_elev_m":    float(np.nanmean(elev[cells])),
            "cerra_northness": float(np.nanmean(north[cells])),
            "cerra_eastness":  float(np.nanmean(east[cells])),
        })

    return pd.DataFrame(records)


# Units of a geopotential field (m² s⁻², i.e. J/kg) rather than a height in m.
_GEOPOTENTIAL_UNITS = {"m**2 s**-2", "m2 s-2", "m^2 s^-2", "m2/s2", "J kg**-1", "J kg-1", "J/kg"}


def _is_geopotential(units: str | None, orog2d: np.ndarray) -> bool:
    """
    True when the orography holds geopotential, to be divided by g. The units
    attribute decides (the CERRA file says "m"); without one, no terrain on
    the domain is above 10 km, so a larger value can only be geopotential.
    """
    if units is not None:
        return units.strip() in _GEOPOTENTIAL_UNITS
    return float(np.nanmax(orog2d)) > 10_000


def _orography_aspect(
    orog2d: np.ndarray,
    lat2d: np.ndarray,
    lon2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-cell (northness, eastness) of the direction the CERRA terrain faces.

    The CERRA grid is a Lambert projection whose rows run north and whose
    longitudes wrap 360 -> 0 inside the domain, so neither the row order nor
    a mean grid spacing can be assumed. Each cell's metric basis comes from
    its own neighbours' lat/lon: J maps (row, col) steps to (east, north)
    metres, and the elevation gradient in (east, north) solves
    (dz/drow, dz/dcol) = J^T (dz/dE, dz/dN).
    """
    from downscaling.geo_features import aspect_components

    m_per_deg = 111_320.0
    # Longitudes relative to the domain centre are continuous across the wrap.
    centre_lon = lon2d[lon2d.shape[0] // 2, lon2d.shape[1] // 2]
    lon_rel = ((lon2d - centre_lon + 180.0) % 360.0) - 180.0

    dlat_drow, dlat_dcol = np.gradient(lat2d)
    dlon_drow, dlon_dcol = np.gradient(lon_rel)
    dz_drow, dz_dcol = np.gradient(orog2d.astype(float))

    cos_lat = np.cos(np.radians(lat2d))
    de_drow, de_dcol = dlon_drow * m_per_deg * cos_lat, dlon_dcol * m_per_deg * cos_lat
    dn_drow, dn_dcol = dlat_drow * m_per_deg, dlat_dcol * m_per_deg

    det = de_drow * dn_dcol - dn_drow * de_dcol
    dz_dx_east = (dn_dcol * dz_drow - dn_drow * dz_dcol) / det
    dz_dy_north = (de_drow * dz_dcol - de_dcol * dz_drow) / det

    northness, eastness = aspect_components(dz_dx_east, dz_dy_north)
    return northness.astype(np.float32), eastness.astype(np.float32)
