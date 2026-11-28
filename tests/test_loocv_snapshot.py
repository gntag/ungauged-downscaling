"""
The LOOCV Phase 1 observation snapshot (station_obs.parquet) is reused only
while it matches the archive: same station ids, and the same coordinates and
elevation. A snapshot that kept a moved station's old coordinate would hand
cerra_at a location the shared cache no longer records, and the cache would
re-extract it back and forth between scripts.

Run:  pytest tests/test_loocv_snapshot.py -q
"""

import pandas as pd
import pytest

import run_loocv_validation as rl


def _obs(lat=37.0):
    return pd.DataFrame({
        "station_id": ["ecad:000001", "ecad:000001", "ecad:000002"],
        "date": pd.to_datetime(["1990-01-01", "1990-01-02", "1990-01-01"]),
        "lat": [lat, lat, 38.0], "lon": [25.0, 25.0, 24.0], "elevation_m": [10.0, 10.0, 50.0],
        "tmean_c": [10.0, 11.0, 12.0],
    })


def _meta(lat=37.0):
    return pd.DataFrame({
        "canonical_station_id": ["ecad:000001", "ecad:000002"],
        "lat": [lat, 38.0], "lon": [25.0, 24.0], "elevation_m": [10.0, 50.0],
    })


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    path = tmp_path / "station_obs.parquet"
    monkeypatch.setattr(rl, "_F_STATION_OBS", path)
    monkeypatch.setattr(rl, "CACHE_OVERWRITE", False)
    _obs().to_parquet(path)
    loads = []

    def load(*args, **kwargs):
        loads.append(1)
        return _obs(lat=36.5)

    monkeypatch.setattr(rl, "load_station_observations", load)
    return loads


def test_matching_snapshot_is_reused(snapshot, monkeypatch):
    monkeypatch.setattr(rl, "_canonical_meta", lambda: _meta())
    out = rl._load_station_obs()
    assert snapshot == [] and out["lat"].iloc[0] == 37.0


def test_snapshot_with_a_moved_station_is_rebuilt(snapshot, monkeypatch):
    monkeypatch.setattr(rl, "_canonical_meta", lambda: _meta(lat=36.5))
    out = rl._load_station_obs()
    assert snapshot == [1] and out["lat"].iloc[0] == 36.5


def test_snapshot_with_an_unknown_station_is_rebuilt(snapshot, monkeypatch):
    monkeypatch.setattr(rl, "_canonical_meta", lambda: _meta().iloc[:1])
    rl._load_station_obs()
    assert snapshot == [1]
