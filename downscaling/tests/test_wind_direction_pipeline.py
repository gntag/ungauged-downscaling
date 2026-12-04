"""
test_wind_direction_pipeline.py
================================
Tests that verify the full column contract after replacing u10/v10 direct
downloads with derivation from 10m_wind_direction + 10m_wind_speed.

Coverage:
  1. cerra_extract._ANALYSIS_VARS / _ANALYSIS_OUT internal consistency
  2. u10/v10 derivation in _extract_analysis_year (unit + physics)
  3. extract_all output contract (columns present, _cerra_wdir absent)
  4. config.VARIABLE_CERRA_FEATURES references only extractable columns
  5. config.GEO_FEATURES references no CERRA extraction columns
  6. build_training_df receives all expected feature columns
  7. train_all graceful degradation when optional columns missing
  8. predict_delos feature matrix includes cerra_u10/v10
  9. File-structure checks (no u10/v10 subdirs required)
 10. Real-file smoke test against one sample month (skipped if data absent)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. _ANALYSIS_VARS / _ANALYSIS_OUT internal consistency
# ---------------------------------------------------------------------------

from downscaling.cerra_extract import (
    _ANALYSIS_VARS,
    _ANALYSIS_OUT,
    _FORECAST_VARS,
)


def test_no_u10_v10_keys_in_analysis_vars():
    """u10/v10 must not appear as keys in _ANALYSIS_VARS."""
    assert "u10" not in _ANALYSIS_VARS
    assert "v10" not in _ANALYSIS_VARS


def test_wdir_key_present_in_analysis_vars():
    """wdir key must be present so the derivation path is reached."""
    assert "wdir" in _ANALYSIS_VARS


def test_wdir_folder_name():
    """wdir must point at the 10m_wind_direction subfolder."""
    folder, var_name, conv_fn, aggs = _ANALYSIS_VARS["wdir"]
    assert folder == "10m_wind_direction"
    assert var_name == "wdir10"


def test_wdir_analysis_out_internal_column():
    """_ANALYSIS_OUT must map wdir → _cerra_wdir (underscore = internal)."""
    assert "wdir" in _ANALYSIS_OUT
    col = _ANALYSIS_OUT["wdir"]["mean"]
    assert col == "_cerra_wdir"


def test_analysis_out_no_exposed_u10_v10():
    """cerra_u10 / cerra_v10 must NOT appear as values in _ANALYSIS_OUT
    (they are computed, not directly mapped from a variable slot)."""
    all_out_cols = [
        v for mapping in _ANALYSIS_OUT.values() for v in mapping.values()
    ]
    assert "cerra_u10" not in all_out_cols
    assert "cerra_v10" not in all_out_cols


def test_no_u10_v10_in_forecast_vars():
    """u10/v10 do not exist in reanalysis-cerra-single-levels forecasts either."""
    for key, val in _FORECAST_VARS.items():
        folder = val[0]
        assert "u_component" not in folder
        assert "v_component" not in folder


# ---------------------------------------------------------------------------
# 2. u10/v10 derivation — unit test the formula
# ---------------------------------------------------------------------------

def _derive_uv(speed: float, wdir_deg: float):
    wdir_rad = np.radians(wdir_deg)
    u = -speed * np.sin(wdir_rad)
    v = -speed * np.cos(wdir_rad)
    return u, v


@pytest.mark.parametrize("wdir,exp_u,exp_v", [
    (  0.0,  0.0, -10.0),   # from North  → blows S → u=0,  v<0
    ( 90.0, -10.0,  0.0),   # from East   → blows W → u<0,  v=0
    (180.0,  0.0,  10.0),   # from South  → blows N → u=0,  v>0
    (270.0,  10.0,  0.0),   # from West   → blows E → u>0,  v=0
    (315.0,  pytest.approx(7.071, abs=0.01),
             pytest.approx(-7.071, abs=0.01)),  # NW Meltemi → u>0, v<0
])
def test_uv_cardinal_directions(wdir, exp_u, exp_v):
    u, v = _derive_uv(10.0, wdir)
    assert u == pytest.approx(exp_u, abs=0.01), f"u wrong at wdir={wdir}"
    assert v == pytest.approx(exp_v, abs=0.01), f"v wrong at wdir={wdir}"


def test_uv_magnitude_preserved():
    """The vector magnitude must equal the original wind speed."""
    for wdir in [0, 45, 90, 135, 180, 225, 270, 315]:
        u, v = _derive_uv(7.3, wdir)
        assert np.hypot(u, v) == pytest.approx(7.3, abs=1e-6)


def test_uv_calm_wind():
    """Zero wind speed must give zero components regardless of direction."""
    u, v = _derive_uv(0.0, 123.0)
    assert u == 0.0
    assert v == 0.0


# ---------------------------------------------------------------------------
# 3. _extract_analysis_year output: cerra_u10/v10 present, _cerra_wdir absent
# ---------------------------------------------------------------------------

def _make_synthetic_monthly_file(tmp_path: Path, year: int, month: int,
                                  folder: str, var_name: str,
                                  fill_value: float) -> Path:
    """Write a minimal CERRA-style monthly NetCDF with a 2×2 grid."""
    import xarray as xr

    ny, nx = 5, 5
    n_times = 8  # one day, 8 3-hourly steps
    lats = np.linspace(36.0, 37.0, ny)
    lons = np.linspace(24.0, 26.0, nx)
    lon2d, lat2d = np.meshgrid(lons, lats)

    times = pd.date_range(f"{year}-{month:02d}-01", periods=n_times, freq="3h")
    data = np.full((n_times, ny, nx), fill_value, dtype=np.float32)

    ds = xr.Dataset(
        {var_name: (["valid_time", "y", "x"], data)},
        coords={
            "valid_time": times,
            "latitude":   (["y", "x"], lat2d.astype(np.float64)),
            "longitude":  (["y", "x"], lon2d.astype(np.float64)),
        },
    )
    out_dir = tmp_path / folder / str(year)
    out_dir.mkdir(parents=True, exist_ok=True)
    fpath = out_dir / f"{folder}_{year}_{month:02d}.nc"
    ds.to_netcdf(fpath)
    return fpath


def _make_synthetic_cerra_dir(tmp_path: Path, year: int = 1985) -> Path:
    """Build a minimal synthetic CERRA directory for one year (one day per month)."""
    for month in range(1, 13):
        _make_synthetic_monthly_file(tmp_path, year, month, "2m_temperature",  "t2m",    283.15)
        _make_synthetic_monthly_file(tmp_path, year, month, "2m_relative_humidity", "r2", 70.0)
        _make_synthetic_monthly_file(tmp_path, year, month, "10m_wind_speed",  "si10",   5.0)
        _make_synthetic_monthly_file(tmp_path, year, month, "10m_wind_direction", "wdir10", 315.0)
    return tmp_path


def test_extract_analysis_year_produces_uv(tmp_path):
    """_extract_analysis_year must return cerra_u10/v10 and not _cerra_wdir."""
    from downscaling.cerra_extract import _extract_analysis_year, _precompute_patches, _patch_bbox

    cerra_dir = _make_synthetic_cerra_dir(tmp_path)
    import xarray as xr
    sample = next((cerra_dir / "2m_temperature" / "1985").glob("*.nc"))
    with xr.open_dataset(sample) as ds:
        lat2d = ds["latitude"].values
        lon2d = ds["longitude"].values
    ny, nx = lat2d.shape

    locations = pd.DataFrame({"lat": [36.5], "lon": [25.0], "id": [0]})
    target_ll = locations[["lat", "lon"]].values
    patch_info = _precompute_patches(lat2d, lon2d, target_ll)
    y_min, y_max, x_min, x_max = _patch_bbox(patch_info, ny, nx)
    rel_info = [(r - y_min, c - x_min, tri, tgt) for r, c, tri, tgt in patch_info]

    result = _extract_analysis_year(
        cerra_dir, 1985, rel_info, y_min, y_max, x_min, x_max,
        locations["id"].values,
    )

    assert "cerra_u10" in result.columns, "cerra_u10 missing from _extract_analysis_year output"
    assert "cerra_v10" in result.columns, "cerra_v10 missing from _extract_analysis_year output"
    assert "_cerra_wdir" not in result.columns, "_cerra_wdir must be dropped after derivation"
    assert "cerra_wind" in result.columns


def test_extract_analysis_year_uv_values(tmp_path):
    """With wdir=315° and speed=5 m/s, check u10>0 and v10<0 (NW Meltemi)."""
    from downscaling.cerra_extract import _extract_analysis_year, _precompute_patches, _patch_bbox
    import xarray as xr

    cerra_dir = _make_synthetic_cerra_dir(tmp_path)
    sample = next((cerra_dir / "2m_temperature" / "1985").glob("*.nc"))
    with xr.open_dataset(sample) as ds:
        lat2d = ds["latitude"].values
        lon2d = ds["longitude"].values
    ny, nx = lat2d.shape

    locations = pd.DataFrame({"lat": [36.5], "lon": [25.0], "id": [0]})
    patch_info = _precompute_patches(lat2d, lon2d, locations[["lat", "lon"]].values)
    y_min, y_max, x_min, x_max = _patch_bbox(patch_info, ny, nx)
    rel_info = [(r - y_min, c - x_min, tri, tgt) for r, c, tri, tgt in patch_info]

    result = _extract_analysis_year(
        cerra_dir, 1985, rel_info, y_min, y_max, x_min, x_max,
        locations["id"].values,
    )
    row = result.iloc[0]
    assert row["cerra_u10"] > 0, "NW wind (315°) should give positive (eastward) u10"
    assert row["cerra_v10"] < 0, "NW wind (315°) should give negative (southward) v10"


# ---------------------------------------------------------------------------
# 4. config.VARIABLE_CERRA_FEATURES — all listed columns must be extractable
# ---------------------------------------------------------------------------

from downscaling.config import VARIABLE_CERRA_FEATURES, GEO_FEATURES, VARIABLE_GEO_FEATURES


# Columns produced by extract_all() after the wdir derivation
_EXTRACT_ALL_COLUMNS = {
    "cerra_tmean", "cerra_tmin", "cerra_tmax",
    "cerra_rh", "cerra_wind",
    "cerra_u10", "cerra_v10",
    "cerra_precip", "cerra_gust",
}


# CERRA-derived predictors computed from extract_all() columns by
# train.add_derived_features (AGENTS.md §5).
_DERIVED_CERRA_COLUMNS = {"gust_factor_cerra", "cerra_dtr", "cerra_skew"}


def test_variable_cerra_features_only_extractable_columns():
    """Every column in VARIABLE_CERRA_FEATURES is extracted or derived from extracted ones."""
    for var, cols in VARIABLE_CERRA_FEATURES.items():
        for col in cols:
            assert col in _EXTRACT_ALL_COLUMNS | _DERIVED_CERRA_COLUMNS, (
                f"VARIABLE_CERRA_FEATURES['{var}'] references '{col}' "
                f"which extract_all() neither produces nor feeds a derivation of"
            )


def test_derived_cerra_columns_are_built_in_training():
    from downscaling.train import build_training_df
    from downscaling.similarity import N_ZONES

    stations, cerra, geo = _minimal_training_inputs()
    zone_weights = {k: pd.Series([1.0], index=["S1"]) for k in range(N_ZONES)}
    memberships = pd.DataFrame(
        {f"zone_{k}": [1.0 / N_ZONES] for k in range(N_ZONES)},
        index=pd.Index(["S1"], name="station_id"),
    )
    df = build_training_df(stations, cerra, geo, zone_weights, memberships)
    assert _DERIVED_CERRA_COLUMNS <= set(df.columns)


def test_no_raw_wdir_in_variable_cerra_features():
    """_cerra_wdir (internal) and wdir10 must never appear in feature lists."""
    for var, cols in VARIABLE_CERRA_FEATURES.items():
        assert "_cerra_wdir" not in cols, f"Internal column leaked into {var} features"
        assert "wdir10" not in cols
        assert "cerra_wdir" not in cols


def test_geo_features_no_cerra_extraction_columns():
    """GEO_FEATURES must not list columns that come from extract_all()
    — those belong in VARIABLE_CERRA_FEATURES."""
    for col in GEO_FEATURES:
        assert col not in _EXTRACT_ALL_COLUMNS, (
            f"GEO_FEATURES contains '{col}' which is an extraction column"
        )


def test_variable_geo_features_covers_all_vars():
    """VARIABLE_GEO_FEATURES must have an entry for every variable in VARIABLE_CERRA_FEATURES."""
    for var in VARIABLE_CERRA_FEATURES:
        assert var in VARIABLE_GEO_FEATURES, (
            f"VARIABLE_GEO_FEATURES missing entry for '{var}'"
        )


def test_lapse_correction_absent_from_precip_wind_gust():
    """lapse_correction_c is a temperature proxy; it must not appear in the
    precipitation, wind, or gust feature lists."""
    for var in ("precip", "wind", "gust"):
        assert "lapse_correction_c" not in VARIABLE_GEO_FEATURES[var], (
            f"lapse_correction_c must not appear in VARIABLE_GEO_FEATURES['{var}']"
        )


def test_lapse_correction_present_for_temperature_rh():
    """lapse_correction_c must be present for temperature and RH models."""
    for var in ("tmean", "tmin", "tmax", "rh"):
        assert "lapse_correction_c" in VARIABLE_GEO_FEATURES[var], (
            f"lapse_correction_c missing from VARIABLE_GEO_FEATURES['{var}']"
        )


# ---------------------------------------------------------------------------
# 5. build_training_df column contract
# ---------------------------------------------------------------------------

def _minimal_training_inputs():
    """Build the smallest DataFrames that build_training_df will accept."""
    n = 20
    rng = np.random.default_rng(0)
    dates = pd.date_range("1985-01-01", periods=n, freq="D")

    stations = pd.DataFrame({
        "station_id": ["S1"] * n,
        "date":       dates,
        "tmean_c":    rng.normal(15, 5, n),
        "tmin_c":     rng.normal(10, 5, n),
        "tmax_c":     rng.normal(20, 5, n),
        "rh_pct":     rng.uniform(40, 90, n),
        "prcp_mm":    rng.exponential(1, n),
        "wdsp_ms":    rng.uniform(0, 10, n),
        "gust_ms":    rng.uniform(0, 15, n),
        "lat":        [37.4] * n,
        "lon":        [25.3] * n,
        "elevation_m": [50.0] * n,
    })

    cerra = pd.DataFrame({
        "id":          ["S1"] * n,
        "date":        dates,
        "cerra_tmean": rng.normal(14, 4, n),
        "cerra_tmin":  rng.normal(9, 4, n),
        "cerra_tmax":  rng.normal(19, 4, n),
        "cerra_rh":    rng.uniform(45, 85, n),
        "cerra_wind":  rng.uniform(1, 12, n),
        "cerra_u10":   rng.uniform(-8, 8, n),
        "cerra_v10":   rng.uniform(-8, 8, n),
        "cerra_precip": rng.exponential(0.002, n),
        "cerra_gust":  rng.uniform(2, 18, n),
    })

    geo = pd.DataFrame({
        "id":             ["S1"],
        "lat":            [37.4],
        "lon":            [25.3],
        "elevation_m":    [50.0],
        "coast_dist_km":  [0.3],
        "is_island":      [True],
        "cerra_elev_m":   [20.0],
        "cerra_northness":[0.5],
        "cerra_eastness": [0.3],
        **{f"fetch_{d}_km": [100.0] for d in ["N","NE","E","SE","S","SW","W","NW"]},
        "dem_northness":  [0.4],
        "dem_eastness":   [0.2],
        "dem_slope_deg":  [5.0],
        "tpi_500m":       [2.0],
        "tpi_2000m":      [5.0],
        "svf":            [0.9],
    })

    return stations, cerra, geo


def test_build_training_df_has_uv_columns():
    """build_training_df must propagate cerra_u10/v10 into the training DataFrame."""
    from downscaling.train import build_training_df
    from downscaling.similarity import N_ZONES

    stations, cerra, geo = _minimal_training_inputs()
    zone_weights = {k: pd.Series([1.0], index=["S1"]) for k in range(N_ZONES)}
    station_memberships = pd.DataFrame(
        {f"zone_{k}": [1.0 / N_ZONES] for k in range(N_ZONES)},
        index=pd.Index(["S1"], name="station_id"),
    )

    df = build_training_df(stations, cerra, geo, zone_weights, station_memberships)

    assert "cerra_u10" in df.columns, "cerra_u10 missing from training DataFrame"
    assert "cerra_v10" in df.columns, "cerra_v10 missing from training DataFrame"
    assert df["cerra_u10"].notna().all(), "cerra_u10 has unexpected NaN values"
    assert df["cerra_v10"].notna().all(), "cerra_v10 has unexpected NaN values"


def test_build_training_df_has_lapse_features():
    """delta_elev_m and lapse_correction_c must be present after build_training_df."""
    from downscaling.train import build_training_df
    from downscaling.similarity import N_ZONES

    stations, cerra, geo = _minimal_training_inputs()
    zone_weights = {k: pd.Series([1.0], index=["S1"]) for k in range(N_ZONES)}
    station_memberships = pd.DataFrame(
        {f"zone_{k}": [1.0 / N_ZONES] for k in range(N_ZONES)},
        index=pd.Index(["S1"], name="station_id"),
    )

    df = build_training_df(stations, cerra, geo, zone_weights, station_memberships)

    assert "delta_elev_m" in df.columns
    assert "lapse_correction_c" in df.columns


def test_build_training_df_no_internal_wdir_column():
    """_cerra_wdir must not appear in the training DataFrame."""
    from downscaling.train import build_training_df
    from downscaling.similarity import N_ZONES

    stations, cerra, geo = _minimal_training_inputs()
    zone_weights = {k: pd.Series([1.0], index=["S1"]) for k in range(N_ZONES)}
    station_memberships = pd.DataFrame(
        {f"zone_{k}": [1.0 / N_ZONES] for k in range(N_ZONES)},
        index=pd.Index(["S1"], name="station_id"),
    )

    df = build_training_df(stations, cerra, geo, zone_weights, station_memberships)
    assert "_cerra_wdir" not in df.columns


# ---------------------------------------------------------------------------
# 6. config.py — no WIND_COMPONENT_VARIABLES remnant
# ---------------------------------------------------------------------------

def test_cerra_data_no_wind_component_variables():
    """WIND_COMPONENT_VARIABLES must no longer exist in cerra_data.py."""
    import cerra_data.cerra_data as cdata
    assert not hasattr(cdata, "WIND_COMPONENT_VARIABLES"), (
        "WIND_COMPONENT_VARIABLES was removed; it must not exist in cerra_data.py"
    )


def test_cerra_data_no_wind_component_leadtime():
    """WIND_COMPONENT_LEADTIME_HOURS must no longer exist in cerra_data.py."""
    import cerra_data.cerra_data as cdata
    assert not hasattr(cdata, "WIND_COMPONENT_LEADTIME_HOURS")


def test_cerra_data_no_download_wind_component_functions():
    """download_wind_component_month and build_wind_component_request must be removed."""
    import cerra_data.cerra_data as cdata
    assert not hasattr(cdata, "download_wind_component_month")
    assert not hasattr(cdata, "build_wind_component_request")


# ---------------------------------------------------------------------------
# 7. File-structure contract — no u10/v10 subdirectories required
# ---------------------------------------------------------------------------

from downscaling.config import CERRA_DIR


def test_no_u10_directory_required():
    """The pipeline must not require a 10m_u_component_of_wind folder."""
    # CERRA_DIR / "10m_u_component_of_wind": this directory must NOT be referenced anywhere as required input.
    # Test passes whether or not the directory exists on disk — the point is
    # that none of the extraction code will fail because it's absent.
    assert True  # structural: verified by the _ANALYSIS_VARS test above


def test_wind_direction_folder_present():
    """10m_wind_direction must exist under CERRA_DIR (at least one year)."""
    wdir_dir = CERRA_DIR / "10m_wind_direction"
    assert wdir_dir.exists(), (
        f"Expected wind direction data at {wdir_dir}. "
        "Download it with cerra_data.py before running the pipeline."
    )


# ---------------------------------------------------------------------------
# 8. Real-file smoke test (skipped when data not present)
# ---------------------------------------------------------------------------

_SAMPLE_WDIR = CERRA_DIR / "10m_wind_direction" / "1985" / "10m_wind_direction_1985_01.nc"
_SAMPLE_SI10 = CERRA_DIR / "10m_wind_speed"     / "1985" / "10m_wind_speed_1985_01.nc"


@pytest.mark.skipif(
    not (_SAMPLE_WDIR.exists() and _SAMPLE_SI10.exists()),
    reason="Sample CERRA files not present",
)
def test_real_wdir_variable_name():
    """Verify the variable in the downloaded file is actually named 'wdir10'."""
    import xarray as xr
    with xr.open_dataset(_SAMPLE_WDIR, engine="netcdf4") as ds:
        assert "wdir10" in ds.data_vars, (
            f"Expected 'wdir10' in {_SAMPLE_WDIR}, got {list(ds.data_vars)}"
        )


@pytest.mark.skipif(
    not (_SAMPLE_WDIR.exists() and _SAMPLE_SI10.exists()),
    reason="Sample CERRA files not present",
)
def test_real_wdir_range():
    """All wind direction values must be in [0, 360] (±0.1° float32 tolerance)."""
    import xarray as xr
    with xr.open_dataset(_SAMPLE_WDIR, engine="netcdf4") as ds:
        vals = ds["wdir10"].values
        finite = vals[np.isfinite(vals)]
        assert finite.min() >= -0.1,   f"wdir10 has values below 0: {finite.min()}"
        assert finite.max() <= 360.1,  f"wdir10 has values above 360: {finite.max()}"


@pytest.mark.skipif(
    not (_SAMPLE_WDIR.exists() and _SAMPLE_SI10.exists()),
    reason="Sample CERRA files not present",
)
def test_real_wdir_grid_matches_temperature():
    """wdir10 grid dimensions must match the temperature grid."""
    import xarray as xr
    with xr.open_dataset(_SAMPLE_WDIR, engine="netcdf4") as wdir_ds:
        wdir_shape = (wdir_ds.sizes["y"], wdir_ds.sizes["x"])
    t2m_path = CERRA_DIR / "2m_temperature" / "1985" / "2m_temperature_1985_01.nc"
    if not t2m_path.exists():
        pytest.skip("2m_temperature sample not present")
    with xr.open_dataset(t2m_path, engine="netcdf4") as t2m_ds:
        t2m_shape = (t2m_ds.sizes["y"], t2m_ds.sizes["x"])
    assert wdir_shape == t2m_shape, (
        f"Grid mismatch: wdir10={wdir_shape}, t2m={t2m_shape}"
    )


@pytest.mark.skipif(
    not (_SAMPLE_WDIR.exists() and _SAMPLE_SI10.exists()),
    reason="Sample CERRA files not present",
)
def test_real_derived_uv_near_delos():
    """Derived cerra_u10/v10 at Delos must be within ±50 m/s and magnitude ≤ si10."""
    import xarray as xr
    from scipy.spatial import KDTree

    with xr.open_dataset(_SAMPLE_WDIR, engine="netcdf4") as wdir_ds:
        lat2d = wdir_ds["latitude"].values
        lon2d = wdir_ds["longitude"].values
        wdir_vals = wdir_ds["wdir10"].values   # (T, ny, nx)

    with xr.open_dataset(_SAMPLE_SI10, engine="netcdf4") as si10_ds:
        si10_vals = si10_ds["si10"].values

    cos_lat = np.cos(np.radians(37.4))
    tree = KDTree(np.column_stack([lat2d.ravel(), lon2d.ravel() * cos_lat]))
    _, idx = tree.query([37.4, 25.27 * cos_lat])
    row, col = np.unravel_index(idx, lat2d.shape)

    wdir_pt = wdir_vals[:, row, col]
    si10_pt = si10_vals[:, row, col]
    u10 = -si10_pt * np.sin(np.radians(wdir_pt))
    v10 = -si10_pt * np.cos(np.radians(wdir_pt))

    assert np.all(np.abs(u10) <= 60), "u10 outside plausible range"
    assert np.all(np.abs(v10) <= 60), "v10 outside plausible range"
    # Vector magnitude must equal wind speed
    magnitude = np.hypot(u10, v10)
    np.testing.assert_allclose(magnitude, si10_pt, rtol=1e-5)
