"""
Delos island DEM pipeline
--------------------------
1. Determine island extent from the S2Coast 2023 shoreline shapefile.
2. Download Mapzen Global Terrain tiles (zoom 15, ~4 m resolution) for that extent.
3. Decode Terrarium RGB encoding to metres.
4. Clip the assembled mosaic to the S2Coast island polygon.
5. Save GeoTIFF + elevation PNG and print an ASCII terrain map.

Outputs (written to the same directory as this script):
  delos_mapzen_s2coast.tif   (config.DELOS_DEM_TIF reads it from here)
  delos_mapzen_s2coast.png

Run from the repository root, since it imports downscaling.config:
  python -m raster.delos_mapzen_s2coast
"""

import io
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from rasterio.mask import mask as rio_mask
from rasterio.transform import from_bounds
from shapely.geometry import mapping
from shapely.ops import linemerge, polygonize, unary_union

from downscaling.maps import read_s2coast_lines, s2coast_line_path

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE         = os.path.dirname(os.path.abspath(__file__))
S2COAST_SHP  = s2coast_line_path()   # under config.S2COAST_DIR
OUT_TIF      = os.path.join(HERE, "delos_mapzen_s2coast.tif")
OUT_PNG      = os.path.join(HERE, "delos_mapzen_s2coast.png")

# ── Mapzen settings ───────────────────────────────────────────────────────────
ZOOM     = 15
TILE_PX  = 256
TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"

# Tight bbox around Delos only (excludes Rinia to the west)
LON0, LON1 = 25.260, 25.285
LAT0, LAT1 = 37.370, 37.420


# ── Tile helpers ──────────────────────────────────────────────────────────────
def _lon_lat_to_tile(lon, lat, z):
    n   = 2 ** z
    x   = int((lon + 180.0) / 360.0 * n)
    lr  = math.radians(lat)
    y   = int((1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n)
    return x, y


def _tile_top_left(x, y, z):
    n   = 2 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


def _terrarium_decode(arr):
    R = arr[:, :, 0].astype(np.float32)
    G = arr[:, :, 1].astype(np.float32)
    B = arr[:, :, 2].astype(np.float32)
    return R * 256.0 + G + B / 256.0 - 32768.0


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — S2Coast island polygon
# ══════════════════════════════════════════════════════════════════════════════
print("Step 1: Loading S2Coast shoreline ...", flush=True)
# Whole shoreline records meeting the box come back; keep only their parts
# that reach it, so polygonize sees the Delos coast and not the whole record.
lines = []
for line in read_s2coast_lines(LON0, LON1, LAT0, LAT1, shp_path=S2COAST_SHP):
    x0, y0, x1, y1 = line.bounds
    if not (x1 < LON0 or x0 > LON1 or y1 < LAT0 or y0 > LAT1):
        lines.append(line)
print(f"  Segments in bbox : {len(lines)}")

merged = linemerge(unary_union(lines))
polys  = list(polygonize(merged))
if polys:
    island_poly = max(polys, key=lambda p: p.area)
    print(f"  Island polygon   : {island_poly.bounds}")
else:
    print("  No closed polygon — falling back to buffered lines.")
    island_poly = unary_union(lines).buffer(0.0003)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Download Mapzen tiles
# ══════════════════════════════════════════════════════════════════════════════
print("\nStep 2: Downloading Mapzen tiles (zoom 15) ...", flush=True)

# Expand slightly so the island is fully covered
buf = 0.002
tx_min, ty_max = _lon_lat_to_tile(LON0 - buf, LAT0 - buf, ZOOM)
tx_max, ty_min = _lon_lat_to_tile(LON1 + buf, LAT1 + buf, ZOOM)

n_cols = tx_max - tx_min + 1
n_rows = ty_max - ty_min + 1
print(f"  Tile grid        : {n_cols} x {n_rows} = {n_cols * n_rows} tiles")

mosaic = np.full((n_rows * TILE_PX, n_cols * TILE_PX), np.nan, dtype=np.float32)
headers = {"User-Agent": "python-requests/mapzen-delos-dem"}

for row_i, ty in enumerate(range(ty_min, ty_max + 1)):
    for col_i, tx in enumerate(range(tx_min, tx_max + 1)):
        url = TILE_URL.format(z=ZOOM, x=tx, y=ty)
        r   = requests.get(url, headers=headers, timeout=30)
        if r.status_code != 200:
            print(f"  WARNING: {tx}/{ty} -> HTTP {r.status_code}")
            continue
        img  = Image.open(io.BytesIO(r.content)).convert("RGB")
        elev = _terrarium_decode(np.array(img))
        r0, r1 = row_i * TILE_PX, (row_i + 1) * TILE_PX
        c0, c1 = col_i * TILE_PX, (col_i + 1) * TILE_PX
        mosaic[r0:r1, c0:c1] = elev
        print(f"  tile {tx}/{ty}  [{elev.min():.1f}, {elev.max():.1f}] m", flush=True)

# Georeferenced extent of the assembled mosaic
left,  top    = _tile_top_left(tx_min,     ty_min,     ZOOM)
right, bottom = _tile_top_left(tx_max + 1, ty_max + 1, ZOOM)
h_px, w_px    = mosaic.shape
transform_mosaic = from_bounds(left, bottom, right, top, w_px, h_px)

res_x   = (right - left)   / w_px
res_y   = (top   - bottom) / h_px
lat_c   = (LAT0 + LAT1) / 2
res_m_x = res_x * 111320 * math.cos(math.radians(lat_c))
res_m_y = res_y * 110540
print(f"  Resolution       : ~{res_m_x:.2f} m x {res_m_y:.2f} m  "
      f"({res_x:.7f} deg x {res_y:.7f} deg)")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Clip mosaic to S2Coast polygon and save
# ══════════════════════════════════════════════════════════════════════════════
print("\nStep 3: Clipping to S2Coast island polygon ...", flush=True)

crs = CRS.from_epsg(4326)
mosaic_meta = {
    "driver": "GTiff", "dtype": "float32",
    "count": 1, "crs": crs,
    "height": h_px, "width": w_px,
    "transform": transform_mosaic, "nodata": float("nan"),
}

with MemoryFile() as memfile:
    with memfile.open(**mosaic_meta) as mem:
        mem.write(mosaic[np.newaxis, :, :])
    with memfile.open() as mem:
        out_img, out_transform = rio_mask(
            mem, [mapping(island_poly)], crop=True, nodata=np.nan
        )
        out_meta = mem.meta.copy()
        out_meta.update({
            "height"   : out_img.shape[1],
            "width"    : out_img.shape[2],
            "transform": out_transform,
        })

# The S2Coast 2023 shoreline traces the instantaneous waterline, so the clip
# boundary sits right at sea level. Mapzen Terrarium pixels that straddle the
# shoreline can therefore decode to slightly negative values (artefact of
# bilinear interpolation near the coast, not true below-sea elevations).
# Clamp only those negative pixels to 0 — do NOT shift the whole raster.
abs_min = float(np.nanmin(out_img))
if abs_min < 0:
    n_neg = int(np.sum((out_img < 0) & ~np.isnan(out_img)))
    out_img = np.where(np.isnan(out_img), np.nan,
                       np.maximum(out_img, 0.0)).astype(np.float32)
    print(f"  Clamped {n_neg} negative coastal pixels to 0 m  (min was {abs_min:.4f} m)")

os.makedirs(HERE, exist_ok=True)
with rasterio.open(OUT_TIF, "w", **out_meta) as dst:
    dst.write(out_img)
print(f"  Saved: {OUT_TIF}  ({out_img.shape[2]} cols x {out_img.shape[1]} rows)")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Elevation stats + ASCII map + PNG
# ══════════════════════════════════════════════════════════════════════════════
elev  = out_img[0]
valid = elev[~np.isnan(elev)]
e_min, e_max, e_mean = float(valid.min()), float(valid.max()), float(valid.mean())

print("\nElevation stats:")
print(f"  Min  : {e_min:.2f} m")
print(f"  Max  : {e_max:.2f} m")
print(f"  Mean : {e_mean:.2f} m")
print(f"  Res  : ~{res_m_x:.2f} m x {res_m_y:.2f} m")

# ASCII map
W, H   = 80, 30
re, ce = elev.shape
rs     = max(1, re // H)
cs     = max(1, ce // W)
block  = elev[::rs, ::cs][:H, :W]
SHADES = " .,-~:;=!*#$@"

print("\n+" + "-" * W + "+")
for row in range(block.shape[0]):
    line = "|"
    for col in range(block.shape[1]):
        v = block[row, col]
        if np.isnan(v):
            line += " "
        else:
            idx   = int((v - e_min) / (e_max - e_min + 1e-9) * (len(SHADES) - 1))
            line += SHADES[idx]
    line += "|"
    print(line)
print("+" + "-" * W + "+")
print(f"  {e_min:.0f} m {'.'*34} {e_max:.0f} m  (low -> high)")

# PNG
fig, ax = plt.subplots(figsize=(6, 10))
im = ax.imshow(elev, cmap="terrain", vmin=e_min, vmax=e_max)
plt.colorbar(im, ax=ax, label="Elevation (m)")
ax.set_title(f"Delos - Mapzen DEM  (~{res_m_x:.1f} m)  |  S2Coast 2023 boundary")
ax.axis("off")
fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nElevation map  : {OUT_PNG}")
print("Done.")
