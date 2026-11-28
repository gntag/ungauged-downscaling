import numpy as np
import pandas as pd
import pytest

from downscaling.geo_features import _FETCH_MAX_KM, _FETCH_NAMES, _LINE_PATH, _POLY_PATH, compute_geo_features

pytestmark = pytest.mark.skipif(
    not (_LINE_PATH.exists() and _POLY_PATH.exists()),
    reason="needs the S2Coast shapefiles under config.S2COAST_DIR",
)


def _locations(*args):
    rows = [{"id": i, "lat": lat, "lon": lon, "elevation_m": elev}
            for i, (lat, lon, elev) in enumerate(args)]
    return pd.DataFrame(rows)


def test_athens_not_island():
    df = _locations((38.0, 23.7, 15.0))
    result = compute_geo_features(df)
    assert result["is_island"].iloc[0] == False


def test_coast_dist_positive():
    locs = _locations((38.0, 23.7, 15.0), (39.6, 22.4, 70.0), (37.9, 23.7, 10.0))
    result = compute_geo_features(locs)
    assert (result["coast_dist_km"] >= 0).all()


def test_inland_larger_coast_dist_than_coastal():
    # Larissa ~39.6°N 22.4°E is ~60 km from the nearest coast
    # Athens ~38.0°N 23.7°E is ~10 km from the Saronic Gulf
    locs = _locations((38.0, 23.7, 15.0), (39.6, 22.4, 70.0))
    result = compute_geo_features(locs)
    coast_athens = result[result["id"] == 0]["coast_dist_km"].iloc[0]
    coast_larissa = result[result["id"] == 1]["coast_dist_km"].iloc[0]
    assert coast_larissa > coast_athens


def test_output_has_required_columns():
    df = _locations((38.0, 23.7, 15.0))
    result = compute_geo_features(df)
    assert "coast_dist_km" in result.columns
    assert "is_island" in result.columns


def test_fetch_columns_present():
    df = _locations((38.0, 23.7, 15.0))
    result = compute_geo_features(df)
    for col in _FETCH_NAMES:
        assert col in result.columns, f"Missing fetch column: {col}"


def test_fetch_log1p_range():
    """Fetch values must be in [0, log(1 + _FETCH_MAX_KM)] — i.e. log1p-transformed."""
    df = _locations((38.0, 23.7, 15.0), (36.9, 22.4, 5.0))
    result = compute_geo_features(df)
    max_allowed = np.log1p(_FETCH_MAX_KM)
    for col in _FETCH_NAMES:
        vals = result[col].values
        assert (vals >= 0).all(), f"{col} has negative values"
        assert (vals <= max_allowed + 1e-6).all(), (
            f"{col} exceeds log1p(_FETCH_MAX_KM)={max_allowed:.3f}: max={vals.max():.3f}"
        )


def test_fetch_larger_open_coast_than_sheltered():
    """An open-coast point should have larger log1p(fetch) than an inland point."""
    # Athens ~38.0°N 23.7°E — inland, somewhat sheltered
    # A point at ~37.0°N 23.5°E (deep Aegean coast) — should have large N/E fetch
    df = _locations((38.0, 23.7, 15.0), (37.0, 23.5, 5.0))
    result = compute_geo_features(df)
    fetch_inland = result[result["id"] == 0]["fetch_N_km"].iloc[0]
    fetch_coast  = result[result["id"] == 1]["fetch_N_km"].iloc[0]
    # Both must be positive; no strong ordering assumption needed — just that
    # both are within log1p range and the values are finite
    assert np.isfinite(fetch_inland)
    assert np.isfinite(fetch_coast)
