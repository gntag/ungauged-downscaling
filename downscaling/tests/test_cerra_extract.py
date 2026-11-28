import numpy as np
import pandas as pd
import pytest

from downscaling.cerra_extract import (
    _precompute_patches,
    _patch_bbox,
    _interpolate_subregion,
    _daily_max_from_forecast,
    _ANALYSIS_VARS,
    _FORECAST_VARS,
)
from scipy.spatial import Delaunay


def _make_grid(ny=20, nx=20, lat0=36.0, lon0=22.0, dlat=0.05, dlon=0.05):
    """Synthetic regular lat/lon grid stored as 2D arrays (curvilinear-style)."""
    lats = lat0 + np.arange(ny) * dlat
    lons = lon0 + np.arange(nx) * dlon
    lon2d, lat2d = np.meshgrid(lons, lats)
    return lat2d, lon2d


def test_precompute_patches_covers_nearest_cell():
    lat2d, lon2d = _make_grid()
    target_lat = lat2d[10, 10]
    target_lon = lon2d[10, 10]

    patches = _precompute_patches(lat2d, lon2d, np.array([[target_lat, target_lon]]))
    rows, cols, tri, target = patches[0]

    assert 10 in rows
    assert 10 in cols
    assert isinstance(tri, Delaunay)


def test_cubic_interpolation_exact_on_linear_field():
    """Cubic interpolation must be exact for a linear function of lat/lon."""
    lat2d, lon2d = _make_grid()
    target_lat = lat2d[10, 10] + 0.01
    target_lon = lon2d[10, 10] + 0.01

    patches = _precompute_patches(lat2d, lon2d, np.array([[target_lat, target_lon]]))
    rows, cols, tri, target = patches[0]

    # Linear field: value = lat at every point
    data = np.broadcast_to(lat2d[None], (3,) + lat2d.shape).copy()
    y_min, x_min = int(rows.min()), int(cols.min())
    y_max, x_max = int(rows.max()) + 1, int(cols.max()) + 1
    result = _interpolate_subregion(
        data[:, y_min:y_max, x_min:x_max],
        rows - y_min, cols - x_min, tri, target,
    )
    np.testing.assert_allclose(result, target_lat, atol=1e-4)


def test_interpolate_subregion_constant_field():
    """Interpolation of a constant field must return that constant."""
    lat2d, lon2d = _make_grid()
    target_lat = lat2d[10, 10] + 0.01
    target_lon = lon2d[10, 10] + 0.01

    patches = _precompute_patches(lat2d, lon2d, np.array([[target_lat, target_lon]]))
    rows, cols, tri, target = patches[0]

    data = np.full((10,) + lat2d.shape, 5.0)
    y_min, x_min = int(rows.min()), int(cols.min())
    y_max, x_max = int(rows.max()) + 1, int(cols.max()) + 1
    result = _interpolate_subregion(
        data[:, y_min:y_max, x_min:x_max],
        rows - y_min, cols - x_min, tri, target,
    )
    assert result.shape == (10,)
    np.testing.assert_allclose(result, 5.0, atol=1e-5)


def _write_forecast_year(cerra_dir, year=1990, ny=4, nx=4):
    """Yearly tp and fg10 files laid out as CERRA's: valid times year-01-01T06
    to (year+1)-01-01T00. tp at each 00 Z step holds the day-of-year of the
    day it closes; fg10 holds the step's hour, 24 at 00 Z."""
    import xarray as xr
    times = pd.date_range(f"{year}-01-01T06", f"{year + 1}-01-01T00", freq="6h")
    closes = (times - pd.Timedelta(days=1)).dayofyear
    tp = np.where(times.hour == 0, closes, -1.0)
    fg = np.where(times.hour == 0, 24.0, times.hour)
    lat2d, lon2d = _make_grid(ny, nx)
    coords = {"valid_time": times, "latitude": (["y", "x"], lat2d), "longitude": (["y", "x"], lon2d)}
    for key, series in (("tp", tp), ("fg10", fg)):
        folder, var, _ = _FORECAST_VARS[key]
        data = np.broadcast_to(series[:, None, None], (len(times), ny, nx)).astype(np.float32)
        (cerra_dir / folder).mkdir(parents=True, exist_ok=True)
        xr.Dataset({var: (["valid_time", "y", "x"], data)}, coords=coords).to_netcdf(
            cerra_dir / folder / f"{folder}_{year}.nc")


def test_forecast_daily_precip_date_logic(tmp_path):
    """The 00 Z accumulation is the previous day's total; gust maxima include it."""
    from downscaling.cerra_extract import _extract_forecast_year
    _write_forecast_year(tmp_path)
    out = _extract_forecast_year(tmp_path, 1990, _one_cell_rel_info(), 0, 2, 0, 2, np.array(["p"]))
    out = out.set_index("date").sort_index()
    assert out.index.min() == pd.Timestamp("1990-01-01")
    assert out.index.max() == pd.Timestamp("1990-12-31")
    assert len(out) == 365
    np.testing.assert_allclose(out["cerra_precip"], np.arange(1, 366))
    np.testing.assert_allclose(out["cerra_gust"], 24.0)


def test_forecast_gust_daily_max():
    """Daily max gust = max over all lead times per forecast day."""
    base = pd.Timestamp("1985-01-01")
    times = pd.DatetimeIndex([
        base + pd.Timedelta(hours=1),   # day 1 lead 1
        base + pd.Timedelta(hours=6),   # day 1 lead 6
        base + pd.Timedelta(hours=24),  # day 1 lead 24 (hour=0 next day)
        base + pd.Timedelta(hours=25),  # day 2 lead 1
        base + pd.Timedelta(hours=48),  # day 2 lead 24
    ])
    values = np.array([2.0, 5.0, 3.0, 8.0, 4.0])

    dates, daily = _daily_max_from_forecast(times, values)

    assert len(dates) == 2
    assert dates[0] == pd.Timestamp("1985-01-01")
    assert dates[1] == pd.Timestamp("1985-01-02")
    np.testing.assert_allclose(daily, [5.0, 8.0])


def test_extract_analysis_kelvin_to_celsius():
    """Verify that t2m values (Kelvin) are converted to Celsius."""
    to_celsius = _ANALYSIS_VARS["t2m"][2]
    assert to_celsius(273.15) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Tests for changes: u10/v10 are not in CERRA single-levels; derived from wdir10
# ---------------------------------------------------------------------------

def test_analysis_vars_no_wind_components():
    """u10/v10 must not appear in _ANALYSIS_VARS; they are derived, not downloaded."""
    assert "u10" not in _ANALYSIS_VARS
    assert "v10" not in _ANALYSIS_VARS


def test_analysis_vars_has_wind_direction():
    """Wind direction must be present so u10/v10 can be derived."""
    assert "wdir" in _ANALYSIS_VARS


def test_forecast_vars_no_wind_components():
    """u10/v10 are not in reanalysis-cerra-single-levels; must not be in _FORECAST_VARS."""
    assert "u10" not in _FORECAST_VARS
    assert "v10" not in _FORECAST_VARS


def test_forecast_vars_all_three_tuple():
    """Every entry in _FORECAST_VARS must be a 3-tuple (folder, nc_var, agg)."""
    for key, val in _FORECAST_VARS.items():
        assert len(val) == 3, f"_FORECAST_VARS['{key}'] is not a 3-tuple"


def test_forecast_vars_known_aggs():
    """Aggregation strings must be one of the recognised values."""
    valid = {"daily_total", "daily_max"}
    for key, (_, _, agg) in _FORECAST_VARS.items():
        assert agg in valid, f"Unknown agg '{agg}' for key '{key}'"


def test_cerra_data_wind_direction_in_analysis():
    """10m_wind_direction must be in ANALYSIS_VARIABLES; u10/v10 must not be anywhere."""
    from cerra_data.cerra_data import FORECAST_VARIABLES, ANALYSIS_VARIABLES
    assert "10m_wind_direction" in ANALYSIS_VARIABLES
    assert "10m_u_component_of_wind" not in FORECAST_VARIABLES
    assert "10m_v_component_of_wind" not in FORECAST_VARIABLES
    assert "10m_u_component_of_wind" not in ANALYSIS_VARIABLES
    assert "10m_v_component_of_wind" not in ANALYSIS_VARIABLES


def test_build_forecast_request_structure():
    """build_forecast_request returns a dict with the required CDS keys."""
    from cerra_data.cerra_data import build_forecast_request, LEADTIME_HOURS
    req = build_forecast_request("total_precipitation", 1990)
    assert req["product_type"] == "forecast"
    assert req["leadtime_hour"] == LEADTIME_HOURS
    assert req["year"] == ["1990"]


@pytest.mark.parametrize("wdir,expected_u,expected_v", [
    (0.0, 0.0, -10.0),     # from the north: blows south
    (90.0, -10.0, 0.0),    # from the east: blows west
    (180.0, 0.0, 10.0),    # from the south
    (270.0, 10.0, 0.0),    # from the west
])
def test_wind_component_derivation(tmp_path, wdir, expected_u, expected_v):
    """_extract_analysis_year derives u10/v10 from si10 and the FROM direction."""
    from downscaling.cerra_extract import _ANALYSIS_VARS, _extract_analysis_year
    values = {"t2m": 280.0, "r2": 70.0, "si10": 10.0, "wdir10": wdir}
    for folder, var, _, _ in _ANALYSIS_VARS.values():
        for month in range(1, 13):
            _write_month(tmp_path / folder, 1990, month, var=var, value=values[var])
    out = _extract_analysis_year(tmp_path, 1990, _one_cell_rel_info(), 0, 2, 0, 2, np.array(["p"]))
    np.testing.assert_allclose(out["cerra_u10"], expected_u, atol=1e-4)
    np.testing.assert_allclose(out["cerra_v10"], expected_v, atol=1e-4)


def test_patch_bbox_covers_all_patches():
    lat2d, lon2d = _make_grid(ny=50, nx=50)
    targets = np.array([[lat2d[5, 5], lon2d[5, 5]], [lat2d[40, 40], lon2d[40, 40]]])
    patches = _precompute_patches(lat2d, lon2d, targets)
    y_min, y_max, x_min, x_max = _patch_bbox(patches, 50, 50)

    for rows, cols, _, _ in patches:
        assert rows.min() >= y_min
        assert rows.max() < y_max
        assert cols.min() >= x_min
        assert cols.max() < x_max


def test_nearest_cell_mode_searches_as_far_as_patch_mode():
    """A sea target finds its nearest land cell beyond the first 500 candidates."""
    from downscaling.cerra_extract import _find_nearest_cells
    lat2d, lon2d = _make_grid(ny=100, nx=100)
    land = np.zeros((100, 100), dtype=bool)
    land[60, 5] = True
    rows, cols = _find_nearest_cells(lat2d, lon2d, np.array([[lat2d[5, 5], lon2d[5, 5]]]),
                                     land.ravel())
    assert (rows[0], cols[0]) == (60, 5)


def test_nearest_cell_mode_raises_without_land():
    from downscaling.cerra_extract import _find_nearest_cells
    lat2d, lon2d = _make_grid()
    with pytest.raises(RuntimeError, match="land cells"):
        _find_nearest_cells(lat2d, lon2d, np.array([[lat2d[5, 5], lon2d[5, 5]]]),
                            np.zeros(lat2d.size, dtype=bool))


def test_missing_analysis_year_raises(tmp_path):
    from downscaling.cerra_extract import _read_analysis_variable
    (tmp_path / "2m_temperature").mkdir()
    with pytest.raises(FileNotFoundError, match=r"t2m.*1990"):
        _read_analysis_variable(tmp_path / "2m_temperature", 1990, "t2m", lambda x: x,
                                [], 0, 1, 0, 1)


def test_empty_analysis_year_folder_raises(tmp_path):
    from downscaling.cerra_extract import _read_analysis_variable
    (tmp_path / "2m_temperature" / "1990").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match=r"t2m.*1990"):
        _read_analysis_variable(tmp_path / "2m_temperature", 1990, "t2m", lambda x: x,
                                [], 0, 1, 0, 1)


def test_missing_forecast_year_file_raises(tmp_path):
    from downscaling.cerra_extract import _extract_forecast_year
    with pytest.raises(FileNotFoundError, match=r"1990"):
        _extract_forecast_year(tmp_path, 1990, [], 0, 1, 0, 1, np.array([]))


def test_missing_land_mask_raises(tmp_path, monkeypatch):
    """Without it, sea-cell targets would get sea-surface predictors, cached for good."""
    from downscaling.cerra_extract import _land_mask
    monkeypatch.setattr("downscaling.config.LSM_PATH", tmp_path / "absent.nc")
    with pytest.raises(FileNotFoundError, match="land-sea mask"):
        _land_mask((3, 3))


def test_missing_orography_raises(tmp_path):
    """Zeroed static features would be cached for good."""
    from downscaling.cerra_extract import extract_cerra_static
    locs = pd.DataFrame({"id": ["a"], "lat": [37.0], "lon": [25.0]})
    with pytest.raises(FileNotFoundError, match="orography"):
        extract_cerra_static(tmp_path, locs)


def _write_month(var_dir, year, month, var="t2m", value=280.0, ny=4, nx=4):
    import xarray as xr
    times = pd.date_range(f"{year}-{month:02d}-01", periods=8, freq="3h")
    lat2d, lon2d = _make_grid(ny, nx)
    ds = xr.Dataset(
        {var: (["valid_time", "y", "x"], np.full((8, ny, nx), value, dtype=np.float32))},
        coords={"valid_time": times, "latitude": (["y", "x"], lat2d),
                "longitude": (["y", "x"], lon2d)},
    )
    (var_dir / str(year)).mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(var_dir / str(year) / f"{var}_{year}_{month:02d}.nc")


def _one_cell_rel_info():
    tri = Delaunay(np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]))
    return [(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), tri, np.array([0.5, 0.5]))]


def test_missing_monthly_file_raises(tmp_path):
    """One absent month would become NaN rows for that variable only."""
    from downscaling.cerra_extract import _read_analysis_variable
    var_dir = tmp_path / "2m_temperature"
    for m in range(1, 13):
        if m != 7:
            _write_month(var_dir, 1990, m)
    with pytest.raises(FileNotFoundError, match=r"t2m.*1990.*\[7\]"):
        _read_analysis_variable(var_dir, 1990, "t2m", lambda x: x, _one_cell_rel_info(), 0, 2, 0, 2)


def test_complete_year_reads(tmp_path):
    from downscaling.cerra_extract import _read_analysis_variable
    var_dir = tmp_path / "2m_temperature"
    for m in range(1, 13):
        _write_month(var_dir, 1990, m)
    times, values = _read_analysis_variable(var_dir, 1990, "t2m", lambda x: x,
                                            _one_cell_rel_info(), 0, 2, 0, 2)
    assert set(times.month) == set(range(1, 13))
    np.testing.assert_allclose(values, 280.0)
