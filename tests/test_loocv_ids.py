"""
Station-id handling in the LOOCV script after the archive migration:
canonical ids contain ':' and must survive a round trip through a file name,
and the environment groups must name stations the archive actually has.

Run:  pytest tests/test_loocv_ids.py -q
"""

import pandas as pd
import pytest

from downscaling.config import STATION_ARCHIVE_DIR  # noqa: E402
from downscaling.validation_config import ENVIRONMENT_GROUPS  # noqa: E402
from run_loocv_validation import _station_file, _station_id  # noqa: E402

_CANONICAL = STATION_ARCHIVE_DIR / "canonical" / "canonical_stations.csv"


@pytest.mark.parametrize("sid", ["ecad:000842", "c3s_land:GR000016716", "gsod:16749099999"])
def test_station_file_round_trip(tmp_path, sid):
    path = _station_file(tmp_path, sid)
    assert ":" not in path.name
    assert _station_id(path) == sid


def test_station_file_is_a_real_file_on_disk(tmp_path):
    """On NTFS a ':' would create an alternate data stream, not this file."""
    path = _station_file(tmp_path, "ecad:000842")
    pd.DataFrame({"x": [1]}).to_parquet(path)
    assert path.name in {p.name for p in tmp_path.iterdir()}


def test_environment_groups_use_canonical_ids():
    for group in ENVIRONMENT_GROUPS.values():
        for sid in group["stations"]:
            assert ":" in sid, f"{sid} looks like a pre-archive GSOD id"


@pytest.mark.skipif(not _CANONICAL.exists(), reason="station archive not present")
def test_environment_group_stations_exist_in_archive():
    canonical = set(pd.read_csv(_CANONICAL, usecols=["canonical_station_id"])["canonical_station_id"])
    missing = [s for g in ENVIRONMENT_GROUPS.values() for s in g["stations"] if s not in canonical]
    assert not missing, missing
