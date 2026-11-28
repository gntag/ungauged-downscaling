"""
LightGBM training is reproducible: the same data and parameters give the
same boosters, so a rerun (a resumed CV fold, a regenerated reference)
reproduces its predictions exactly.

Run:  pytest tests/test_train_determinism.py -q
"""

import pandas as pd

from downscaling.oof import monthly_climatology
from downscaling.predict import predict_rows
from downscaling.similarity import compute_zone_memberships, compute_zone_similarity
from downscaling.tests.test_oof import _delos_zone_inputs, _make_station_set
from downscaling.train import build_training_df, train_all


def _training_df():
    obs, cerra, geo = _make_station_set([f"s{i}" for i in range(6)], n_days=400)
    feats = geo.rename(columns={"id": "station_id"}).merge(
        monthly_climatology(cerra, "id").rename(columns={"id": "station_id"}), on="station_id"
    )
    delos_feats, delos_memberships = _delos_zone_inputs()
    memberships = compute_zone_memberships(feats, northness_col="cerra_northness")
    df = build_training_df(
        obs, cerra, geo,
        compute_zone_similarity(feats, delos_feats, delos_memberships),
        memberships,
    )
    return df, memberships


def test_training_twice_gives_identical_predictions(tmp_path):
    df, memberships = _training_df()
    preds = [
        predict_rows(df, memberships, train_all(df, tmp_path / f"run{i}", fast=True))
        for i in range(3)
    ]
    assert preds[0].shape[1] > 20          # every variable's boosters are covered
    for other in preds[1:]:
        pd.testing.assert_frame_equal(other, preds[0], check_exact=True)


def test_every_booster_is_trained_with_the_reproducible_settings(tmp_path):
    """At this size LightGBM happens to be deterministic anyway, so also check
    that the settings reach every booster lgb.train builds."""
    df, _ = _training_df()
    models = train_all(df, tmp_path, fast=True)
    for name, booster in models.items():
        text = booster.model_to_string()
        for setting in ("[deterministic: 1]", "[force_row_wise: 1]", "[seed: 0]"):
            assert setting in text, f"{name} lacks {setting}"
