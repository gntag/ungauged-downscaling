"""
maps.py
=======
Shared pieces of the Delos map figures: the coastline overlay, the step from
the 516 scattered grid points to a pcolormesh grid, and the matplotlib style.

Used by projections/plot_ba_data.py, impacts/plot_delos_sealevel.py and
post_processing_cerra_downscaling.py; raster/delos_mapzen_s2coast.py reads the
S2Coast shoreline through read_s2coast_lines.

COASTLINE
---------
The S2Coast-2023 dissolved shoreline (config.S2COAST_DIR, the same file
geo_features.py uses) is read with geopandas, keeping the records whose extent
meets the requested box and splitting every record into its parts. When the
shapefile is missing or yields nothing, the overlay falls back to the Natural
Earth 10 m coastline bundled with cartopy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

S2COAST_LINE_FILE = "S2Coast-2023_Polyline_diss.shp"

# Segments starting just outside the map extent still cross into it.
COAST_PAD_DEG = 0.01


def s2coast_line_path() -> Path:
    """The S2Coast dissolved-shoreline shapefile under config.S2COAST_DIR."""
    from downscaling.config import S2COAST_DIR
    return Path(S2COAST_DIR) / S2COAST_LINE_FILE


# ---------------------------------------------------------------------------
# Coastline
# ---------------------------------------------------------------------------

def _parts(geom) -> list:
    """The line parts of one geometry (polygon rings count as lines)."""
    if geom is None or geom.is_empty:
        return []
    kind = geom.geom_type
    if kind.startswith("Multi") or kind == "GeometryCollection":
        return [part for g in geom.geoms for part in _parts(g)]
    if kind == "Polygon":
        return [geom.exterior, *geom.interiors]
    return [geom]


def read_s2coast_lines(lon0, lon1, lat0, lat1, shp_path=None) -> list:
    """
    Shapely line parts of every shoreline record whose extent intersects the
    box [lon0, lon1] × [lat0, lat1]. Whole records are kept (not clipped), as
    the shapefile stores them; parts with fewer than two points are dropped.
    """
    import geopandas as gpd

    path = Path(shp_path) if shp_path is not None else s2coast_line_path()
    gdf = gpd.read_file(path, bbox=(lon0, lat0, lon1, lat1))
    return [part for geom in gdf.geometry for part in _parts(geom)
            if len(part.coords) >= 2]


def _natural_earth_segments(b0, b1, b2, b3) -> list[tuple[np.ndarray, np.ndarray]]:
    import cartopy.io.shapereader as shpreader

    shpfile = shpreader.natural_earth(resolution="10m", category="physical", name="coastline")
    segs = []
    for geom in shpreader.Reader(shpfile).geometries():
        for part in _parts(geom):
            xy = np.array(part.coords)
            lx, ly = xy[:, 0], xy[:, 1]
            if lx.max() < b0 or lx.min() > b1 or ly.max() < b2 or ly.min() > b3:
                continue
            segs.append((lx, ly))
    return segs


def coastline_segments(extent, shp_path=None, pad=COAST_PAD_DEG):
    """
    (lons, lats) coastline segments for extent = [lon_min, lon_max, lat_min, lat_max]:
    S2Coast when available, else Natural Earth 10 m.
    """
    lon0, lon1, lat0, lat1 = extent
    b0, b1, b2, b3 = lon0 - pad, lon1 + pad, lat0 - pad, lat1 + pad
    path = Path(shp_path) if shp_path is not None else s2coast_line_path()

    if path.exists():
        print("  Loading S2Coast shoreline ...", flush=True)
        try:
            lines = read_s2coast_lines(b0, b1, b2, b3, shp_path=path)
            print(f"  S2Coast: {len(lines)} line segment(s) in extent.", flush=True)
            if lines:
                return [(np.asarray(line.xy[0]), np.asarray(line.xy[1])) for line in lines]
            print("  S2Coast returned 0 segments - falling back to Natural Earth.", flush=True)
        except Exception as exc:
            print(f"  S2Coast read error ({exc}) - falling back to Natural Earth.", flush=True)

    print("  Using Natural Earth 10m coastline.", flush=True)
    return _natural_earth_segments(b0, b1, b2, b3)


def draw_coast(ax, coast_lines) -> None:
    """Overlay coastline segments on a map axes."""
    for lx, ly in coast_lines:
        ax.plot(lx, ly, color="#222222", linewidth=0.8, zorder=4)


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------

def values_to_grid(lon, lat, values):
    """
    Map scattered (lon, lat, value) points onto the regular grid they sample.

    The Delos points sit on a regular 3-arc-second lattice, so the unique
    coordinates (rounded to 9 decimals against float noise) are the cell
    centres. Returns (lon_centers, lat_centers, grid) with grid shaped
    (n_lats, n_lons) and NaN where no point exists.
    """
    lon_c = np.unique(np.round(lon, 9))
    lat_c = np.unique(np.round(lat, 9))
    grid = np.full((len(lat_c), len(lon_c)), np.nan, dtype=float)
    lon_idx = {v: i for i, v in enumerate(lon_c)}
    lat_idx = {v: i for i, v in enumerate(lat_c)}
    for x, y, v in zip(np.round(lon, 9), np.round(lat, 9), values):
        grid[lat_idx[y], lon_idx[x]] = v
    return lon_c, lat_c, grid


def edges_from_centers(centers):
    """
    Cell edges for pcolormesh from cell centres: midpoints inside, half a
    spacing beyond the first and last centre (n centres -> n + 1 edges).
    """
    c = np.asarray(centers, dtype=float)
    if len(c) == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    e = np.empty(len(c) + 1, dtype=float)
    e[1:-1] = (c[:-1] + c[1:]) / 2.0
    e[0] = c[0] - (c[1] - c[0]) / 2.0
    e[-1] = c[-1] + (c[-1] - c[-2]) / 2.0
    return e


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

def apply_map_style(font_size, title_size, label_size, tick_size, dpi) -> None:
    """Set the shared rcParams of the map figures (sizes in points)."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family":        "sans-serif",
        "font.sans-serif":    ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size":          font_size,
        "axes.titlesize":     title_size,
        "axes.labelsize":     label_size,
        "xtick.labelsize":    tick_size,
        "ytick.labelsize":    tick_size,
        "axes.linewidth":     0.6,
        "xtick.major.width":  0.6,
        "ytick.major.width":  0.6,
        "xtick.major.size":   3,
        "ytick.major.size":   3,
        "xtick.direction":    "out",
        "ytick.direction":    "out",
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "figure.dpi":         dpi,
        "savefig.dpi":        dpi,
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype":       42,   # TrueType fonts embedded in PDF/PS, as journals require
        "ps.fonttype":        42,
    })
