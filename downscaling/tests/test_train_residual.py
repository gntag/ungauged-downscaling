"""
Residual learning and spatially grouped early stopping (AGENTS.md §6):
models learn obs − CERRA baseline for the variables in RESIDUAL_BASELINE,
and the number of boosting rounds is chosen on held-out training folds, so a
correction that does not generalise shrinks back towards CERRA.

Run:  pytest downscaling/tests/test_train_residual.py -q
"""

import numpy as np
import pandas as pd
import pytest

from downscaling import train
from downscaling.predict import predict_rows
from downscaling.train import RESIDUAL_BASELINE, inner_validation_splits, train_all


def _rows(n=1200, seed=0, n_folds=4):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1990-01-01", periods=n // n_folds, freq="D")
    frames = []
    for f in range(n_folds):
        m = len(dates)
        cerra_t = rng.uniform(5, 30, m)
        cerra_rh = rng.uniform(30, 90, m)
        frames.append(pd.DataFrame({
            "station_id": f"s{f}", "date": dates, "spatial_fold": f,
            "lat": 38.0 + f, "lon": 24.0, "elevation_m": 50.0, "coast_dist_km": 5.0, "is_island": False,
            "cerra_tmean": cerra_t, "cerra_rh": cerra_rh,
            "cerra_wind": rng.uniform(1, 10, m), "cerra_u10": rng.uniform(-5, 5, m),
            "cerra_v10": rng.uniform(-5, 5, m),
            "tmean_c": cerra_t + 1.0, "rh_pct": cerra_rh - 4.0,
        }))
    df = pd.concat(frames, ignore_index=True)
    train.add_derived_features(df)
    for k in range(train.N_ZONES):
        df[f"zone_weight_{k}"] = 1.0
    return df


def test_residual_variables_use_their_cerra_baseline():
    assert RESIDUAL_BASELINE["tmean"] == "cerra_tmean"
    assert RESIDUAL_BASELINE["rh"] == "cerra_rh"
    assert "precip" not in RESIDUAL_BASELINE           # the hurdle model is not a residual


def test_residual_prediction_follows_cerra_outside_the_training_range(tmp_path):
    df = _rows()
    models = train_all(df, tmp_path, vars=["tmean", "rh"], fast=True)
    new = df.head(3).copy()
    new["cerra_tmean"] = [40.0, 45.0, -5.0]           # far outside the 5-30 °C seen in training
    new["cerra_rh"] = [95.0, 20.0, 60.0]
    preds = predict_rows(new, None, models)
    np.testing.assert_allclose(preds["tmean_p50"], new["cerra_tmean"] + 1.0, atol=1e-4)
    np.testing.assert_allclose(preds["rh_p50"], new["cerra_rh"] - 4.0, atol=1e-4)


def test_prediction_without_the_baseline_column_raises(tmp_path):
    df = _rows()
    models = train_all(df, tmp_path, vars=["tmean"], fast=True)
    with pytest.raises(ValueError, match="cerra_tmean"):
        predict_rows(df.drop(columns=["cerra_tmean"]).head(5), None, models)


def test_feature_stamp_changes_with_the_residual_baselines(monkeypatch):
    before = train.feature_stamp()
    monkeypatch.setattr(train, "RESIDUAL_BASELINE", {k: v for k, v in RESIDUAL_BASELINE.items() if k != "rh"})
    assert train.feature_stamp() != before


def test_inner_validation_splits_hold_out_disjoint_whole_training_folds():
    folds = pd.Series(np.repeat(np.arange(10), [100, 300, 50, 400, 150, 200, 80, 120, 60, 240]).astype(float))
    splits = inner_validation_splits(folds, fraction=0.2, n_splits=3, seed=0)
    assert len(splits) == 3
    every = set(folds.unique())
    for held in splits:
        assert held and held < every
        assert folds.isin(held).mean() >= 0.2
    assert not (splits[0] & splits[1] or splits[0] & splits[2] or splits[1] & splits[2])
    assert inner_validation_splits(folds, fraction=0.2, n_splits=3, seed=0) == splits   # deterministic


def test_inner_validation_splits_with_few_folds_never_hold_out_everything():
    folds = pd.Series(np.repeat([0.0, 1.0], [100, 100]))
    splits = inner_validation_splits(folds, fraction=0.2, n_splits=3, seed=0)
    assert splits == [{0.0}, {1.0}] or splits == [{1.0}, {0.0}]


def test_inner_validation_needs_two_folds():
    with pytest.raises(ValueError, match="fold"):
        inner_validation_splits(pd.Series([3.0] * 10 + [np.nan] * 5), fraction=0.2, seed=0)


def test_stations_outside_the_manifest_always_train():
    folds = pd.Series([0.0] * 50 + [1.0] * 50 + [np.nan] * 50)
    for held in inner_validation_splits(folds, fraction=0.2, seed=0):
        assert np.nan not in held


def test_boost_refits_with_the_median_of_the_splits_best_rounds(monkeypatch):
    best = iter([40, 7, 210])
    final_rounds = []

    class _Fake:
        def __init__(self, best_iteration):
            self.best_iteration = best_iteration

    def fake_train(params, data, num_boost_round, valid_sets=None, callbacks=None):
        if valid_sets is not None:
            return _Fake(next(best))
        final_rounds.append(num_boost_round)
        return _Fake(0)

    monkeypatch.setattr(train.lgb, "train", fake_train)
    n = 30
    masks = [np.arange(n) % 3 == k for k in range(3)]
    params = {**train._LGB_BASE, "objective": "regression"}
    train._boost(params, np.zeros((n, 2)), np.zeros(n), np.ones(n), None, valid=masks)
    assert final_rounds == [40]


def test_only_residual_variables_are_early_stopped(tmp_path, monkeypatch):
    calls = []
    real_boost = train._boost

    def spy(params, X, y, w, n_boost, valid=None, **kw):
        calls.append(valid is not None)
        return real_boost(params, X, y, w, n_boost, valid, **kw)

    monkeypatch.setattr(train, "_boost", spy)
    df = _rows()
    df["prcp_mm"] = np.where(np.random.default_rng(3).random(len(df)) < 0.4,
                             np.random.default_rng(4).gamma(1.0, 5.0, len(df)), 0.0)
    df["cerra_precip"] = df["prcp_mm"] * 0.8
    train_all(df, tmp_path, vars=["precip"], fast=True, early_stopping=True)
    assert calls and not any(calls)
    calls.clear()
    train_all(df, tmp_path, vars=["tmean"], fast=True, early_stopping=True)
    assert calls and all(calls)


def test_early_stopping_stops_early_on_noise_and_runs_long_on_signal():
    rng = np.random.default_rng(1)
    n = 6000
    X = rng.normal(size=(n, 3))
    valid = [np.arange(n) >= 4800]
    w = np.ones(n)
    params = {**train._LGB_BASE, "objective": "regression", "n_estimators": 300}
    noise = train._boost(params, X, rng.normal(size=n), w, None, valid=valid, patience=20)
    signal = train._boost(params, X, 3 * X[:, 0] + 0.1 * rng.normal(size=n), w, None, valid=valid,
                          patience=20)
    assert noise.num_trees() < 60
    assert signal.num_trees() > 100


def test_train_all_with_early_stopping_needs_spatial_folds(tmp_path):
    df = _rows().drop(columns=["spatial_fold"])
    with pytest.raises(ValueError, match="spatial_fold"):
        train_all(df, tmp_path, vars=["tmean"], fast=True, early_stopping=True)


def test_train_all_with_early_stopping_trains_and_predicts(tmp_path):
    df = _rows()
    models = train_all(df, tmp_path, vars=["tmean", "rh"], fast=True, early_stopping=True)
    preds = predict_rows(df.head(10), None, models)
    np.testing.assert_allclose(preds["tmean_p50"], df.head(10)["cerra_tmean"] + 1.0, atol=1e-3)
