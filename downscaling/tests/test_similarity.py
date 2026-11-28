import numpy as np
import pandas as pd
import pytest

from downscaling.similarity import compute_similarity


def _make_stations(n=5, is_island=None):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        row = {
            "station_id": f"s{i:03d}",
            "elevation_m": rng.uniform(0, 200),
            "coast_dist_km": rng.uniform(0, 50),
            "is_island": (is_island[i] if is_island else False),
        }
        for m in range(1, 13):
            row[f"cerra_tmean_m{m:02d}"] = rng.uniform(10, 25)
        rows.append(row)
    return pd.DataFrame(rows)


def _delos_ref():
    row = {
        "station_id": "delos",
        "elevation_m": 5.0,
        "coast_dist_km": 0.5,
        "is_island": True,
    }
    for m in range(1, 13):
        row[f"cerra_tmean_m{m:02d}"] = 15.0 + m * 0.5
    return pd.DataFrame([row])


def test_weights_normalised_to_mean_one():
    stations = _make_stations(10)
    weights = compute_similarity(stations, _delos_ref())
    assert abs(weights.mean() - 1.0) < 0.05


def test_island_station_gets_higher_weight():
    islands = [False, False, True, False, False]
    stations = _make_stations(5, is_island=islands)
    # Make all stations identical except island flag
    for col in ["elevation_m", "coast_dist_km"] + [f"cerra_tmean_m{m:02d}" for m in range(1, 13)]:
        stations[col] = 5.0
    weights = compute_similarity(stations, _delos_ref())
    island_weight = weights.iloc[2]
    non_island_weights = weights.drop(index=weights.index[2])
    assert island_weight > non_island_weights.mean()


def test_identical_station_gets_highest_weight():
    stations = _make_stations(5)
    delos = _delos_ref()
    # Replace first station with Delos values
    stations.loc[0, "elevation_m"] = delos["elevation_m"].iloc[0]
    stations.loc[0, "coast_dist_km"] = delos["coast_dist_km"].iloc[0]
    stations.loc[0, "is_island"] = delos["is_island"].iloc[0]
    for m in range(1, 13):
        col = f"cerra_tmean_m{m:02d}"
        stations.loc[0, col] = delos[col].iloc[0]

    weights = compute_similarity(stations, delos)
    assert weights.iloc[0] == weights.max()


def test_zone_similarity_aligns_memberships_by_id():
    """Delos memberships in a different row order must give the same weights."""
    from downscaling.similarity import compute_zone_memberships, compute_zone_similarity
    stations = _make_stations(6)
    rng = np.random.default_rng(3)
    delos = pd.DataFrame({
        "id": [f"d{i}" for i in range(5)],
        "elevation_m": rng.uniform(0, 110, 5),
        "coast_dist_km": rng.uniform(0, 1, 5),
        "is_island": True,
        "dem_northness": rng.uniform(-1, 1, 5),
        **{f"cerra_tmean_m{m:02d}": rng.uniform(10, 25, 5) for m in range(1, 13)},
    })
    memberships = compute_zone_memberships(delos)
    a = compute_zone_similarity(stations, delos, memberships)
    b = compute_zone_similarity(stations, delos, memberships.iloc[::-1])
    for k in a:
        pd.testing.assert_series_equal(a[k], b[k])


def test_zone_similarity_rejects_missing_memberships():
    from downscaling.similarity import compute_zone_memberships, compute_zone_similarity
    stations = _make_stations(4)
    delos = _delos_ref().rename(columns={"station_id": "id"}).assign(dem_northness=0.0)
    with pytest.raises(ValueError, match="membership"):
        compute_zone_similarity(stations, delos, compute_zone_memberships(delos).iloc[:0])
