"""
Terrain aspect convention shared by the CERRA and DEM features.

northness/eastness describe the direction a slope FACES (its downslope
direction): +1 northness is a north-facing slope, +1 eastness an east-facing
one, and flat terrain is (0, 0). Station cerra_* and Delos dem_* features meet
in the same zone memberships, so both must follow this one convention.
"""
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from rasterio.transform import Affine

from downscaling.cerra_extract import extract_cerra_static
from downscaling import geo_features
from downscaling.geo_features import _dem_features_at


# ---------------------------------------------------------------------------
# aspect_components
# ---------------------------------------------------------------------------

def test_aspect_components_north_facing():
    # Elevation falls towards the north: dz/dy_north < 0.
    n, e = geo_features.aspect_components(0.0, -0.1)
    assert n == pytest.approx(1.0)
    assert e == pytest.approx(0.0)


def test_aspect_components_east_facing():
    n, e = geo_features.aspect_components(-0.1, 0.0)
    assert n == pytest.approx(0.0)
    assert e == pytest.approx(1.0)


def test_aspect_components_flat_is_zero():
    n, e = geo_features.aspect_components(np.array([0.0, -0.0, 1e-12]), np.array([-0.0, 0.0, -1e-12]))
    np.testing.assert_array_equal(n, 0.0)
    np.testing.assert_array_equal(e, 0.0)


# ---------------------------------------------------------------------------
# DEM features (geo_features._dem_features_at)
# ---------------------------------------------------------------------------

_DEM_PIX = 0.0001   # degrees


def _dem(elev, rows_run_north=False):
    """dem dict as geo_features._load_dem builds it, for a synthetic raster."""
    n_rows, n_cols = elev.shape
    if rows_run_north:
        tf = Affine(_DEM_PIX, 0.0, 25.0, 0.0, _DEM_PIX, 37.39)
    else:
        tf = Affine(_DEM_PIX, 0.0, 25.0, 0.0, -_DEM_PIX, 37.39 + n_rows * _DEM_PIX)
    cos_lat = np.cos(np.radians(37.39))
    return {
        "elev": elev.astype(np.float32), "tf": tf, "n_rows": n_rows, "n_cols": n_cols,
        "py_m": _DEM_PIX * 111_320.0, "px_m": _DEM_PIX * 111_320.0 * cos_lat,
    }


def _centre_latlon(dem):
    r, c = dem["n_rows"] // 2, dem["n_cols"] // 2
    lon, lat = dem["tf"] * (c + 0.5, r + 0.5)
    return lat, lon


def test_dem_north_facing_slope():
    rows = np.arange(21)[:, None] * np.ones((1, 21))
    dem = _dem(50.0 + rows)                 # higher to the south (row grows southward)
    feats = _dem_features_at(*_centre_latlon(dem), dem)
    assert feats["dem_northness"] == pytest.approx(1.0, abs=1e-6)
    assert feats["dem_eastness"] == pytest.approx(0.0, abs=1e-6)


def test_dem_east_facing_slope():
    cols = np.ones((21, 1)) * np.arange(21)[None, :]
    dem = _dem(50.0 - cols)                 # lower to the east
    feats = _dem_features_at(*_centre_latlon(dem), dem)
    assert feats["dem_eastness"] == pytest.approx(1.0, abs=1e-6)
    assert feats["dem_northness"] == pytest.approx(0.0, abs=1e-6)


def test_dem_flat_terrain_is_neutral():
    dem = _dem(np.full((21, 21), 30.0))
    feats = _dem_features_at(*_centre_latlon(dem), dem)
    assert feats["dem_northness"] == 0.0
    assert feats["dem_eastness"] == 0.0


def test_dem_rows_running_north():
    rows = np.arange(21)[:, None] * np.ones((1, 21))
    dem = _dem(50.0 - rows, rows_run_north=True)   # lower to the north
    feats = _dem_features_at(*_centre_latlon(dem), dem)
    assert feats["dem_northness"] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# CERRA orography features (cerra_extract.extract_cerra_static)
# ---------------------------------------------------------------------------

def _write_cerra_static(tmp_path, lat2d, lon2d, orog, monkeypatch, land=None):
    """Orography file under <tmp>/orography and an LSM the extractor will use."""
    (tmp_path / "orography").mkdir(exist_ok=True)
    coords = {"latitude": (["y", "x"], lat2d), "longitude": (["y", "x"], lon2d)}
    xr.Dataset({"orog": (["y", "x"], orog.astype(np.float32))}, coords=coords).to_netcdf(
        tmp_path / "orography" / "cerra_orography.nc"
    )
    lsm = np.ones_like(orog) if land is None else land.astype(float)
    lsm_path = tmp_path / "cerra_lsm.nc"
    xr.Dataset({"lsm": (["time", "y", "x"], lsm[None].astype(np.float32))},
               coords=coords).to_netcdf(lsm_path)
    monkeypatch.setattr("downscaling.config.LSM_PATH", lsm_path)
    return tmp_path


def _grid(lat_desc=False, lon0=24.0, ny=12, nx=12, step=0.05):
    lats = 36.0 + np.arange(ny) * step     # CERRA rows run north
    if lat_desc:
        lats = lats[::-1]
    lons = (lon0 + np.arange(nx) * step) % 360.0
    lon2d, lat2d = np.meshgrid(lons, lats)
    return lat2d, lon2d


def _static_at(cerra_dir, lat, lon):
    locs = pd.DataFrame({"id": ["p"], "lat": [lat], "lon": [lon]})
    return extract_cerra_static(cerra_dir, locs).iloc[0]


@pytest.mark.parametrize("lat_desc", [False, True])
def test_cerra_north_facing_slope(tmp_path, monkeypatch, lat_desc):
    lat2d, lon2d = _grid(lat_desc)
    orog = 1000.0 - 2000.0 * (lat2d - 36.0)       # falls towards the north
    d = _write_cerra_static(tmp_path, lat2d, lon2d, orog, monkeypatch)
    row = _static_at(d, 36.27, 24.27)
    assert row["cerra_northness"] == pytest.approx(1.0, abs=1e-3)
    assert row["cerra_eastness"] == pytest.approx(0.0, abs=1e-3)


def test_cerra_east_facing_slope(tmp_path, monkeypatch):
    lat2d, lon2d = _grid()
    orog = 1000.0 - 2000.0 * (lon2d - 24.0)       # falls towards the east
    d = _write_cerra_static(tmp_path, lat2d, lon2d, orog, monkeypatch)
    row = _static_at(d, 36.27, 24.27)
    assert row["cerra_eastness"] == pytest.approx(1.0, abs=1e-3)
    assert row["cerra_northness"] == pytest.approx(0.0, abs=1e-3)


def test_cerra_east_facing_across_longitude_wrap(tmp_path, monkeypatch):
    lat2d, lon2d = _grid(lon0=359.8)              # columns cross 360 -> 0
    unwrapped = ((lon2d + 180.0) % 360.0) - 180.0
    orog = 1000.0 - 2000.0 * (unwrapped + 0.2)
    d = _write_cerra_static(tmp_path, lat2d, lon2d, orog, monkeypatch)
    row = _static_at(d, 36.27, 0.07)
    assert row["cerra_eastness"] == pytest.approx(1.0, abs=1e-3)
    assert row["cerra_northness"] == pytest.approx(0.0, abs=1e-3)


def test_cerra_flat_terrain_is_neutral(tmp_path, monkeypatch):
    lat2d, lon2d = _grid()
    d = _write_cerra_static(tmp_path, lat2d, lon2d, np.zeros_like(lat2d), monkeypatch)
    row = _static_at(d, 36.27, 24.27)
    assert row["cerra_northness"] == 0.0
    assert row["cerra_eastness"] == 0.0


def test_cerra_static_uses_the_land_cells_the_predictors_use(tmp_path, monkeypatch):
    """A sea target's cerra_elev_m comes from exactly the cells its predictors
    are interpolated from (the nearest land cells), not the sea block."""
    from downscaling.cerra_extract import _precompute_patches
    lat2d, lon2d = _grid()
    land = lon2d >= 24.0 + 7 * 0.05 - 1e-9
    orog = np.where(land, 100.0 + np.arange(lat2d.size).reshape(lat2d.shape), 0.0)
    d = _write_cerra_static(tmp_path, lat2d, lon2d, orog, monkeypatch, land=land)
    target = np.array([[lat2d[5, 3], lon2d[5, 3]]])
    rows, cols, _, _ = _precompute_patches(lat2d, lon2d, target, land.ravel())[0]
    assert land[rows, cols].all() and len(rows) == 16
    row = _static_at(d, *target[0])
    assert row["cerra_elev_m"] == pytest.approx(orog[rows, cols].mean(), rel=1e-6)


def test_cerra_sea_cells_add_no_aspect(tmp_path, monkeypatch):
    """CERRA sea orography is a few metres of noise, not terrain: sea cells in
    the block count as flat, so they dilute the land aspect but never steer it."""
    lat2d, lon2d = _grid()
    land = lon2d >= 24.0 + 5 * 0.05 - 1e-9          # columns 5+ are land
    rng = np.random.default_rng(0)
    orog = np.where(land, 1000.0 - 2000.0 * (lat2d - 36.0), rng.uniform(-6, 10, lat2d.shape))
    d = _write_cerra_static(tmp_path, lat2d, lon2d, orog, monkeypatch, land=land)
    row = _static_at(d, lat2d[5, 6], lon2d[5, 6])    # block columns 4-7: one sea column

    from downscaling.cerra_extract import _orography_aspect, _precompute_patches
    rows, cols, _, _ = _precompute_patches(lat2d, lon2d, np.array([[lat2d[5, 6], lon2d[5, 6]]]),
                                           land.ravel())[0]
    north, east = (a.astype(float) for a in _orography_aspect(orog, lat2d, lon2d))
    on_land = land[rows, cols]
    assert (~on_land).sum() == 4
    assert row["cerra_northness"] == pytest.approx(np.where(on_land, north[rows, cols], 0).mean(), abs=1e-6)
    assert row["cerra_eastness"] == pytest.approx(np.where(on_land, east[rows, cols], 0).mean(), abs=1e-6)


def test_dem_features_use_the_pixel_that_contains_the_point():
    """rowcol(op=float) gives 0.9 for a point 0.9 of the way across pixel 0."""
    elev = np.zeros((21, 21))
    elev[0, 0] = 100.0
    dem = _dem(elev)
    lon, lat = dem["tf"] * (0.9, 0.9)
    assert _dem_features_at(lat, lon, dem)["tpi_500m"] > 50.0


def test_cerra_orography_in_geopotential_units_is_converted(tmp_path, monkeypatch):
    """Low terrain stored as geopotential stays below the 10 000 heuristic."""
    lat2d, lon2d = _grid()
    d = _write_cerra_static(tmp_path, lat2d, lon2d, np.full(lat2d.shape, 300.0), monkeypatch)
    path = d / "orography" / "cerra_orography.nc"
    ds = xr.load_dataset(path)
    ds["orog"] = ds["orog"] * 9.80665
    ds["orog"].attrs["units"] = "m**2 s**-2"
    ds.to_netcdf(path)
    assert _static_at(d, 36.27, 24.27)["cerra_elev_m"] == pytest.approx(300.0, rel=1e-5)
