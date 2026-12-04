"""
One fold of the legacy LOOCV script (run_loocv_validation._run_fold) on
synthetic stations: it scores the production estimator (constrained
predict_rows output) and stores the nearest-cell CERRA baseline beside the
cubic CERRA precipitation the EQM blend reads.

Run:  pytest tests/test_loocv_fold.py -q
"""

import numpy as np
import pytest

import run_loocv_validation as rl
from downscaling.tests.test_oof import _delos_zone_inputs, _make_station_set

_IDS = [f"ecad:00000{i}" for i in range(6)]


@pytest.fixture(scope="module")
def data():
    obs, cerra, geo = _make_station_set(_IDS, n_days=400)
    nearest = cerra.copy()
    cols = [c for c in nearest.columns if c.startswith("cerra_")]
    nearest[cols] = nearest[cols] * 1.1 + 0.5      # a different grid cell
    return obs, cerra, geo, nearest


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(rl, "LOOCV_FAST_MODE", True)


@pytest.mark.parametrize("zone_target", [None, _delos_zone_inputs()], ids=["self", "delos"])
def test_fold_scores_the_constrained_production_estimator(data, zone_target):
    obs, cerra, geo, nearest = data
    s = _IDS[0]
    out = rl._run_fold(s, obs, cerra, geo, nearest, zone_target=zone_target)

    held_out = obs[obs["station_id"] == s]
    assert len(out) == len(held_out) and set(out["station_id"]) == {s}
    for col in ["obs_tmean_c", "obs_prcp_mm", "tmean_p50", "precip_best", "precip_occ_prob"]:
        assert col in out.columns
    # The production constraints hold (predict.apply_constraints).
    for q in ("p10", "p50", "p90"):
        assert (out[f"tmin_{q}"] <= out[f"tmean_{q}"]).all()
        assert (out[f"tmean_{q}"] <= out[f"tmax_{q}"]).all()
    assert (out["rh_p10"] <= out["rh_p50"]).all() and (out["rh_p50"] <= out["rh_p90"]).all()
    assert out[["rh_p10", "rh_p90"]].stack().between(0, 100).all()
    assert (out[["wind_p10", "gust_p10", "precip_best"]] >= 0).all().all()

    by_date = out.set_index("date")
    s_near = nearest[nearest["id"] == s].set_index("date")
    s_cubic = cerra[cerra["id"] == s].set_index("date")
    np.testing.assert_allclose(by_date["cerra_precip"], s_near.loc[by_date.index, "cerra_precip"])
    np.testing.assert_allclose(by_date["cerra_tmean"], s_near.loc[by_date.index, "cerra_tmean"])
    np.testing.assert_allclose(by_date[rl._CUBIC_PRECIP], s_cubic.loc[by_date.index, "cerra_precip"])


def test_fold_skips_a_station_without_enough_donors(data):
    obs, cerra, geo, nearest = data
    few = obs[obs["station_id"].isin(_IDS[:3])]
    assert rl._run_fold(_IDS[0], few, cerra, geo, nearest) is None


def test_fold_skips_a_station_without_cerra(data):
    obs, cerra, geo, nearest = data
    assert rl._run_fold(_IDS[0], obs, cerra[cerra["id"] != _IDS[0]], geo, nearest) is None


def test_fold_keeps_the_held_out_stations_duplicate_partners_out_of_training(data, monkeypatch):
    """A suspected duplicate of the held-out station is the same physical
    station: training on it would leak the answer, as the fold manifest's
    pinning prevents in the spatial CV."""
    obs, cerra, geo, nearest = data
    seen = []
    real = rl.build_training_df

    def spy(stations, *args):
        seen.append(set(stations["station_id"]))
        return real(stations, *args)

    monkeypatch.setattr(rl, "build_training_df", spy)
    monkeypatch.setattr(rl, "_MIN_TRAIN_STATIONS", 3)
    rl._run_fold(_IDS[0], obs, cerra, geo, nearest, partners={_IDS[1]})
    assert _IDS[0] not in seen[0] and _IDS[1] not in seen[0]
    assert seen[0] == set(_IDS[2:])


def test_duplicate_partners_are_the_pinned_groups():
    import pandas as pd
    pairs = pd.DataFrame({"a": ["x", "y", "p"], "b": ["y", "z", "q"]})
    groups = rl._duplicate_partners(pairs)
    assert groups["x"] == {"y", "z"} and groups["z"] == {"x", "y"}
    assert groups["p"] == {"q"}
    assert "w" not in groups


def test_an_interrupted_fold_write_leaves_no_file_to_skip(tmp_path, monkeypatch):
    """A restart skips stations whose file exists, so a cut mid-write must leave none."""
    import pandas as pd

    monkeypatch.setattr(rl, "load_pinnable_duplicate_pairs", lambda _dir: None)
    monkeypatch.setattr(rl, "_duplicate_partners", lambda _pairs: {})
    fold = pd.DataFrame({"station_id": ["ecad:1"], "date": pd.to_datetime(["1990-01-01"])})
    monkeypatch.setattr(rl, "_run_fold", lambda *a, **k: fold)

    def interrupted(self, path, *args, **kwargs):
        with open(path, "wb") as fh:
            fh.write(b"PAR1 truncated")
        raise OSError("power lost mid-write")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted)
    with pytest.raises(OSError):
        rl._loocv_over(["ecad:1"], tmp_path, False, (None, None, None, None), None)
    assert list(tmp_path.iterdir()) == []
