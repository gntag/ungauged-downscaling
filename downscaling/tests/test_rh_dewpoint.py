"""
RH from GSOD dew point (the archive's derived `hurs_dewpoint`) as extra
humidity truth: read as rh_dp_pct, trained beside ECA&D rh_pct with an
rh_definition feature (0 = ECA&D daily mean RH, 1 = RH of the daily means),
and predicted with rh_definition = 0. No constant is applied to any
observation (AGENTS.md §9, invariant 1); the model learns the offset.

Run:  pytest downscaling/tests/test_rh_dewpoint.py -q
"""

import numpy as np
import pandas as pd
import pytest

from downscaling import archive_ingest, train
from downscaling.predict import predict_rows
from downscaling.train import add_derived_features, train_all


def test_archive_variable_is_read_as_its_own_column():
    assert archive_ingest._VARIABLE_TO_COLUMN["hurs_dewpoint"] == "rh_dp_pct"
    assert archive_ingest._VARIABLE_TO_COLUMN["hurs"] == "rh_pct"


def test_prediction_rows_carry_the_ecad_definition():
    df = pd.DataFrame({"date": pd.to_datetime(["1990-01-01"]), "elevation_m": [5.0]})
    add_derived_features(df)
    assert df["rh_definition"].tolist() == [0.0]
    assert "rh_definition" in train.VARIABLE_GEO_FEATURES["rh"]


def _rows(seed=0, n=500):
    """Folds 0-1: ECA&D RH = CERRA + 2; folds 2-3: dew-point RH = CERRA - 3."""
    rng = np.random.default_rng(seed)
    frames = []
    for f in range(4):
        cerra_rh = rng.uniform(30, 90, n)
        ecad = f < 2
        frames.append(pd.DataFrame({
            "station_id": f"s{f}", "date": pd.date_range("1990-01-01", periods=n), "spatial_fold": f,
            "lat": 38.0, "lon": 24.0, "elevation_m": 20.0, "coast_dist_km": 1.0, "is_island": True,
            "cerra_rh": cerra_rh, "cerra_tmean": 20.0, "cerra_u10": 1.0, "cerra_v10": 1.0,
            "rh_pct": cerra_rh + 2.0 if ecad else np.nan,
            "rh_dp_pct": np.nan if ecad else cerra_rh - 3.0,
        }))
    df = pd.concat(frames, ignore_index=True)
    add_derived_features(df)
    for k in range(train.N_ZONES):
        df[f"zone_weight_{k}"] = 1.0
    return df


def test_dew_point_rows_train_with_their_definition_and_prediction_uses_ecad(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RH_FROM_DEWPOINT", True)
    df = _rows()
    # full-length boosting: the definition offset is learnt, not approached
    models = train_all(df, tmp_path, vars=["rh"])
    preds = predict_rows(df.head(20), None, models)            # rh_definition = 0 from the features
    np.testing.assert_allclose(preds["rh_p50"], df.head(20)["cerra_rh"] + 2.0, atol=0.3)
    # the same rows read in the dew-point definition: the learnt offset (5 %
    # here); per row it is blurred by trees that do not see rh_definition
    # (colsample_bytree), so it is checked on average
    as_dewpoint = predict_rows(df.head(20).assign(rh_definition=1.0), None, models)
    assert 3.0 < (preds["rh_p50"] - as_dewpoint["rh_p50"]).mean() < 6.0


def test_switching_dew_point_truth_off_trains_on_ecad_rows_only(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RH_FROM_DEWPOINT", False)
    df = _rows()
    seen = []
    real_boost = train._boost

    def spy(params, X, y, w, n_boost, valid=None, **kwargs):
        seen.append(len(y))
        return real_boost(params, X, y, w, n_boost, valid, **kwargs)

    monkeypatch.setattr(train, "_boost", spy)
    train_all(df, tmp_path, vars=["rh"], fast=True)
    assert set(seen) == {int(df["rh_pct"].notna().sum())}


def test_the_switch_is_part_of_the_feature_stamp(monkeypatch):
    monkeypatch.setattr(train, "RH_FROM_DEWPOINT", True)
    on = train.feature_stamp()
    monkeypatch.setattr(train, "RH_FROM_DEWPOINT", False)
    assert train.feature_stamp() != on
