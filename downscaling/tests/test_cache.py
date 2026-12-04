import pytest
import pandas as pd

from downscaling.cache import cached_by_id, cerra_cache_path


def _locs(ids):
    return pd.DataFrame({"id": ids, "lat": 37.0, "lon": 25.0, "elevation_m": 10.0})


def _recording_compute(calls):
    def compute(missing):
        calls.append(list(missing["id"]))
        return pd.DataFrame({"id": missing["id"], "value": [f"v_{i}" for i in missing["id"]]})
    return compute


def test_first_call_computes_everything_and_writes(tmp_path):
    calls = []
    out = cached_by_id(tmp_path / "c.parquet", _locs(["a", "b"]), _recording_compute(calls))
    assert calls == [["a", "b"]]
    assert set(out["id"]) == {"a", "b"}
    assert (tmp_path / "c.parquet").exists()


def test_only_missing_ids_are_computed(tmp_path):
    path = tmp_path / "c.parquet"
    cached_by_id(path, _locs(["a", "b"]), _recording_compute([]))
    calls = []
    out = cached_by_id(path, _locs(["b", "c"]), _recording_compute(calls))
    assert calls == [["c"]]                 # "b" came from the cache
    assert set(out["id"]) == {"b", "c"}     # "a" kept on disk, not returned


def test_cache_keeps_ids_not_requested(tmp_path):
    path = tmp_path / "c.parquet"
    cached_by_id(path, _locs(["a", "b"]), _recording_compute([]))
    cached_by_id(path, _locs(["c"]), _recording_compute([]))
    assert set(pd.read_parquet(path)["id"]) == {"a", "b", "c"}


def test_nothing_computed_when_all_present(tmp_path):
    path = tmp_path / "c.parquet"
    cached_by_id(path, _locs(["a"]), _recording_compute([]))
    calls = []
    cached_by_id(path, _locs(["a"]), _recording_compute(calls))
    assert calls == []


def test_cerra_cache_path_separates_settings(tmp_path):
    a = cerra_cache_path(tmp_path, "stations", 1985, 2005)
    b = cerra_cache_path(tmp_path, "stations", 1985, 2005, nearest_cell=True)
    c = cerra_cache_path(tmp_path, "stations", 1990, 2005)
    d = cerra_cache_path(tmp_path, "delos", 1985, 2005)
    assert len({a, b, c, d}) == 4


# ---------------------------------------------------------------------------
# Rows are keyed by id, but must also match the location and the schema
# ---------------------------------------------------------------------------

def _at(ids, lat=37.0, lon=25.0):
    return pd.DataFrame({"id": ids, "lat": lat, "lon": lon})


def _cerra_like(calls, tag="v"):
    """Like extract_all: rows carry no coordinates."""
    def compute(missing):
        calls.append(list(missing["id"]))
        return pd.DataFrame({"id": missing["id"], "value": [f"{tag}_{i}" for i in missing["id"]]})
    return compute


def test_moved_location_is_recomputed(tmp_path):
    path = tmp_path / "c.parquet"
    cached_by_id(path, _at(["a", "b"]), _cerra_like([], "old"))
    calls = []
    moved = pd.concat([_at(["a"], lat=38.0), _at(["b"])], ignore_index=True)
    out = cached_by_id(path, moved, _cerra_like(calls, "new"))
    assert calls == [["a"]]
    assert out.set_index("id").loc["a", "value"] == "new_a"
    assert out.set_index("id").loc["b", "value"] == "old_b"
    assert len(out) == 2


def test_reused_ids_on_a_different_grid_are_recomputed(tmp_path):
    """Delos ids are CSV row positions: a new grid CSV reuses them."""
    path = tmp_path / "c.parquet"
    cached_by_id(path, _at([0, 1]), _cerra_like([]))
    calls = []
    cached_by_id(path, _at([0, 1], lon=25.5), _cerra_like(calls))
    assert calls == [[0, 1]]


def test_coordinate_rounding_is_not_a_move(tmp_path):
    """Rounding the archive's coordinates to 4 decimals (< 6 m) must not cost a re-extraction."""
    path = tmp_path / "c.parquet"
    cached_by_id(path, _at(["a"], lat=37.12345, lon=25.12345), _cerra_like([]))
    calls = []
    cached_by_id(path, _at(["a"], lat=37.1235, lon=25.1234), _cerra_like(calls))
    assert calls == []


def test_new_extractor_column_recomputes_requested_cached_ids(tmp_path):
    path = tmp_path / "c.parquet"
    cached_by_id(path, _at(["a", "b"]), _cerra_like([]))

    calls = []
    def with_extra(missing):
        calls.append(list(missing["id"]))
        return pd.DataFrame({"id": missing["id"], "value": "v", "extra": 1.0})

    out = cached_by_id(path, _at(["a", "c"]), with_extra)
    assert sorted(sum(calls, [])) == ["a", "c"]
    assert out["extra"].notna().all()
    # "b" was not requested: kept on disk, and recomputed once it is asked for.
    calls.clear()
    out = cached_by_id(path, _at(["b"]), with_extra)
    assert calls == [["b"]]
    assert out["extra"].notna().all()


def test_cache_without_coordinate_record_is_adopted_not_recomputed(tmp_path):
    """An existing cache from before coordinates were recorded must not trigger
    a full re-extraction: the caller's coordinates are recorded, with a warning."""
    path = tmp_path / "c.parquet"
    pd.DataFrame({"id": ["a", "b"], "value": ["v_a", "v_b"]}).to_parquet(path)
    calls = []
    with pytest.warns(UserWarning, match="coordinate"):
        out = cached_by_id(path, _at(["a", "b"]), _cerra_like(calls))
    assert calls == []
    assert len(out) == 2
    # Recorded now: a later move is detected.
    cached_by_id(path, _at(["a", "b"], lat=36.0), _cerra_like(calls))
    assert calls == [["a", "b"]]


def test_load_delos_points_ids_are_row_positions(tmp_path):
    from downscaling.cache import load_delos_points
    csv = tmp_path / "grid.csv"
    pd.DataFrame({"lon": [25.27, 25.28], "lat": [37.40, 37.41], "VALUE": [3.0, 40.0]}).to_csv(csv, index=False)
    pts = load_delos_points(csv)
    assert list(pts.columns) == ["id", "lat", "lon", "elevation_m"]
    assert pts["id"].tolist() == [0, 1]
    assert pts["elevation_m"].tolist() == [3.0, 40.0]


def test_atomic_parquet_write_keeps_the_old_file_when_interrupted(tmp_path, monkeypatch):
    from downscaling.cache import write_parquet_atomic

    target = tmp_path / "cache.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(target)

    def interrupted(self, path, *args, **kwargs):
        with open(path, "wb") as fh:
            fh.write(b"PAR1 truncated")
        raise OSError("power lost mid-write")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted)
    with pytest.raises(OSError):
        write_parquet_atomic(pd.DataFrame({"a": [2]}), target)
    monkeypatch.undo()

    assert pd.read_parquet(target)["a"].tolist() == [1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache.parquet"]


def test_atomic_parquet_write_replaces_the_file(tmp_path):
    from downscaling.cache import write_parquet_atomic

    target = tmp_path / "cache.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(target)
    write_parquet_atomic(pd.DataFrame({"a": [2, 3]}), target, index=False)
    assert pd.read_parquet(target)["a"].tolist() == [2, 3]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache.parquet"]
