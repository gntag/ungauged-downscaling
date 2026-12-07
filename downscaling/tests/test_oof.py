from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from downscaling.oof import monthly_climatology, predict_oof, run_grouped_cv
from downscaling.similarity import N_ZONES, compute_zone_memberships, compute_zone_similarity
from downscaling.train import build_training_df, train_all


def _make_station_set(station_ids, n_days=400, seed=0):
    """Synthetic multi-station obs + cerra + geo, mirroring test_train.py's
    _synthetic_training_df but across several stations so folds can differ."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1990-01-01", periods=n_days, freq="D")

    obs_frames, cerra_frames, geo_rows = [], [], []
    for i, sid in enumerate(station_ids):
        lat = 36.0 + i * 2.0
        lon = 22.0 + i * 2.0
        obs_frames.append(pd.DataFrame({
            "station_id": sid, "date": dates, "lat": lat, "lon": lon,
            "elevation_m": 50.0 + i * 10, "name": sid,
            "tmean_c": rng.uniform(5, 30, n_days),
            "tmin_c":  rng.uniform(0, 20, n_days),
            "tmax_c":  rng.uniform(15, 38, n_days),
            "rh_pct":  rng.uniform(30, 90, n_days),
            "prcp_mm": np.where(rng.random(n_days) > 0.7, rng.exponential(5, n_days), 0.0),
            "wdsp_ms": rng.uniform(0, 15, n_days),
            "gust_ms": rng.uniform(0, 25, n_days),
        }))
        cerra_frames.append(pd.DataFrame({
            "id": sid, "date": dates,
            "cerra_tmean":  rng.uniform(5, 30, n_days),
            "cerra_tmin":   rng.uniform(0, 20, n_days),
            "cerra_tmax":   rng.uniform(15, 38, n_days),
            "cerra_rh":     rng.uniform(30, 90, n_days),
            "cerra_precip": np.where(rng.random(n_days) > 0.7, rng.exponential(5, n_days), 0.0),
            "cerra_wind":   rng.uniform(0, 15, n_days),
            "cerra_u10":    rng.uniform(-5, 5, n_days),
            "cerra_v10":    rng.uniform(-5, 5, n_days),
            "cerra_gust":   rng.uniform(0, 25, n_days),
        }))
        geo_rows.append({
            "id": sid, "lat": lat, "lon": lon, "elevation_m": 50.0 + i * 10,
            "coast_dist_km": 5.0 + i, "is_island": False,
            "cerra_northness": 0.1, "cerra_eastness": 0.1,
        })

    return (
        pd.concat(obs_frames, ignore_index=True),
        pd.concat(cerra_frames, ignore_index=True),
        pd.DataFrame(geo_rows),
    )


def _delos_zone_inputs():
    """Two synthetic Delos points, just enough for compute_zone_memberships /
    compute_zone_similarity to run."""
    delos_geo = pd.DataFrame({
        "id": ["d0", "d1"], "lat": [37.0, 39.0], "lon": [23.0, 25.0],
        "elevation_m": [60.0, 80.0], "coast_dist_km": [1.0, 2.0], "is_island": [True, True],
        "cerra_northness": [0.2, -0.2], "cerra_eastness": [0.1, -0.1],
    })
    monthly = pd.DataFrame({
        "station_id": ["d0", "d1"],
        **{f"cerra_tmean_m{m:02d}": [20.0, 18.0] for m in range(1, 13)},
    })
    delos_feats = delos_geo.rename(columns={"id": "station_id"}).merge(monthly, on="station_id")
    delos_memberships = compute_zone_memberships(delos_feats, northness_col="cerra_northness")
    return delos_feats, delos_memberships


def test_monthly_climatology_shape():
    dates = pd.date_range("1990-01-01", periods=400, freq="D")
    df = pd.DataFrame({"id": "s001", "date": dates, "cerra_tmean": np.linspace(0, 30, 400)})
    clim = monthly_climatology(df, "id")
    assert clim.shape[0] == 1
    assert {f"cerra_tmean_m{m:02d}" for m in range(1, 13)}.issubset(clim.columns)


def test_predict_oof_returns_expected_columns(tmp_path):
    station_ids = ["s0", "s1"]
    obs, cerra, geo = _make_station_set(station_ids, n_days=1500)
    delos_feats, delos_memberships = _delos_zone_inputs()

    train_memberships = compute_zone_memberships(
        geo.rename(columns={"id": "station_id"}).assign(cerra_northness=geo["cerra_northness"].values),
        northness_col="cerra_northness",
    )
    zone_weights = compute_zone_similarity(
        geo.rename(columns={"id": "station_id"}).merge(
            monthly_climatology(cerra, "id").rename(columns={"id": "station_id"}), on="station_id"
        ),
        delos_feats, delos_memberships,
    )

    training_df = build_training_df(obs, cerra, geo, zone_weights, train_memberships)
    models = train_all(training_df, tmp_path, fast=True)

    feat_df = training_df  # reuse the same merged feature frame as "prediction rows"
    preds = predict_oof(feat_df, train_memberships, models)

    assert "station_id" in preds.columns and "date" in preds.columns
    assert "tmean_p50" in preds.columns
    assert len(preds) == len(feat_df)


def test_run_grouped_cv_scores_every_station_exactly_once(tmp_path):
    station_ids = [f"s{i}" for i in range(4)]
    obs, cerra, geo = _make_station_set(station_ids, n_days=1500)
    delos_feats, delos_memberships = _delos_zone_inputs()

    fold_manifest = pd.DataFrame({
        "canonical_station_id": station_ids,
        "lat": [36.0, 38.0, 40.0, 42.0],
        "lon": [22.0, 24.0, 26.0, 28.0],
        "elevation_m": [50.0, 60.0, 70.0, 80.0],
        "spatial_fold": [0, 0, 1, 1],
        "included": [True, True, True, True],
        "exclusion_reason": ["", "", "", ""],
    })

    oof = run_grouped_cv(
        stations=obs, cerra=cerra, geo=geo, fold_manifest=fold_manifest,
        delos_feats_for_zones=delos_feats, delos_memberships=delos_memberships,
        model_name="lightgbm_expanded", model_dir=tmp_path, fast=True, early_stopping=False,
    )

    assert set(oof["station_id"].unique()) == set(station_ids)
    # each station_id x date scored exactly once
    assert not oof.duplicated(subset=["station_id", "date"]).any()
    assert (oof["model_name"] == "lightgbm_expanded").all()
    merged = oof.merge(fold_manifest, left_on="station_id", right_on="canonical_station_id")
    assert (merged["spatial_fold_x"] == merged["spatial_fold_y"]).all()


def test_run_grouped_cv_excludes_stations_not_included(tmp_path):
    station_ids = [f"s{i}" for i in range(4)]
    obs, cerra, geo = _make_station_set(station_ids, n_days=1500)
    delos_feats, delos_memberships = _delos_zone_inputs()

    fold_manifest = pd.DataFrame({
        "canonical_station_id": station_ids,
        "lat": [36.0, 38.0, 40.0, 42.0],
        "lon": [22.0, 24.0, 26.0, 28.0],
        "elevation_m": [50.0, 60.0, 70.0, 80.0],
        "spatial_fold": [0, 0, 1, np.nan],
        "included": [True, True, True, False],
        "exclusion_reason": ["", "", "", "no_1985_2005_coverage"],
    })

    oof = run_grouped_cv(
        stations=obs, cerra=cerra, geo=geo, fold_manifest=fold_manifest,
        delos_feats_for_zones=delos_feats, delos_memberships=delos_memberships,
        model_name="lightgbm_expanded", model_dir=tmp_path, fast=True, early_stopping=False,
    )
    assert "s3" not in set(oof["station_id"].unique())


def test_add_precip_eqm_uses_training_donors_only():
    """precip_best_eqm is added, and changing held-out obs does not change it."""
    from downscaling.oof import add_precip_eqm

    obs, cerra, _ = _make_station_set(["train0", "train1", "test0"], n_days=800)
    train_obs = obs[obs["station_id"] != "test0"]
    train_cerra = cerra[cerra["id"] != "test0"]
    test_cerra = cerra[cerra["id"] == "test0"]
    rows = obs[obs["station_id"] == "test0"][["station_id", "date", "prcp_mm"]].copy()
    rows["precip_best"] = 1.0

    out = add_precip_eqm(rows, train_obs, train_cerra, test_cerra)
    assert "precip_best_eqm" in out.columns
    assert len(out) == len(rows)
    assert (out["precip_best_eqm"].dropna() >= 0).all()

    rows_changed = rows.assign(prcp_mm=rows["prcp_mm"] * 10)
    again = add_precip_eqm(rows_changed, train_obs, train_cerra, test_cerra)
    np.testing.assert_allclose(again["precip_best_eqm"], out["precip_best_eqm"])


def test_run_grouped_cv_emits_precip_best_eqm(tmp_path):
    station_ids = [f"s{i}" for i in range(4)]
    obs, cerra, geo = _make_station_set(station_ids, n_days=1500)
    delos_feats, delos_memberships = _delos_zone_inputs()
    fold_manifest = pd.DataFrame({
        "canonical_station_id": station_ids,
        "lat": [36.0, 38.0, 40.0, 42.0], "lon": [22.0, 24.0, 26.0, 28.0],
        "elevation_m": [50.0, 60.0, 70.0, 80.0],
        "spatial_fold": [0, 0, 1, 1], "included": [True] * 4, "exclusion_reason": [""] * 4,
    })
    oof = run_grouped_cv(
        stations=obs, cerra=cerra, geo=geo, fold_manifest=fold_manifest,
        delos_feats_for_zones=delos_feats, delos_memberships=delos_memberships,
        model_name="m", model_dir=tmp_path, fast=True, early_stopping=False,
    )
    assert "precip_best_eqm" in oof.columns
    assert oof["precip_best_eqm"].notna().any()


def _two_fold_run(tmp_path):
    station_ids = [f"s{i}" for i in range(4)]
    obs, cerra, geo = _make_station_set(station_ids, n_days=1500)
    delos_feats, delos_memberships = _delos_zone_inputs()
    fold_manifest = pd.DataFrame({
        "canonical_station_id": station_ids,
        "lat": [36.0, 38.0, 40.0, 42.0], "lon": [22.0, 24.0, 26.0, 28.0],
        "elevation_m": [50.0, 60.0, 70.0, 80.0],
        "spatial_fold": [0, 0, 1, 1], "included": [True] * 4, "exclusion_reason": [""] * 4,
    })
    return run_grouped_cv(
        stations=obs, cerra=cerra, geo=geo, fold_manifest=fold_manifest,
        delos_feats_for_zones=delos_feats, delos_memberships=delos_memberships,
        model_name="m", model_dir=tmp_path, fast=True, early_stopping=False,
    )


def _no_training(*args, **kwargs):
    raise AssertionError("a checkpointed fold was retrained")


def _three_fold_inputs():
    station_ids = [f"s{i}" for i in range(6)]
    obs, cerra, geo = _make_station_set(station_ids, n_days=1500)
    delos_feats, delos_memberships = _delos_zone_inputs()
    fold_manifest = pd.DataFrame({
        "canonical_station_id": station_ids,
        "lat": [36.0, 37.0, 38.0, 39.0, 40.0, 41.0], "lon": [22.0, 23.0, 24.0, 25.0, 26.0, 27.0],
        "elevation_m": [50.0, 55.0, 60.0, 65.0, 70.0, 75.0],
        "spatial_fold": [0, 0, 1, 1, 2, 2], "included": [True] * 6, "exclusion_reason": [""] * 6,
    })
    return dict(stations=obs, cerra=cerra, geo=geo, fold_manifest=fold_manifest,
                delos_feats_for_zones=delos_feats, delos_memberships=delos_memberships,
                model_name="m", fast=True)


def test_run_grouped_cv_folds_scores_only_those_folds_but_trains_on_all_others(tmp_path, monkeypatch):
    import downscaling.oof as oof_mod
    trained_on = []
    real_train_all = oof_mod.train_all

    def spy(training_df, model_dir, **kwargs):
        trained_on.append(set(training_df["station_id"]))
        return real_train_all(training_df, model_dir, **kwargs)

    monkeypatch.setattr(oof_mod, "train_all", spy)
    oof = run_grouped_cv(model_dir=tmp_path, folds=[1], **_three_fold_inputs())

    assert set(oof["station_id"]) == {"s2", "s3"}
    assert (oof["spatial_fold"] == 1).all()
    assert trained_on == [{"s0", "s1", "s4", "s5"}]
    assert not (tmp_path / "fold_0").exists() and not (tmp_path / "fold_2").exists()


def test_a_full_run_reuses_the_folds_a_subset_run_finished(tmp_path, monkeypatch):
    inputs = _three_fold_inputs()
    inputs["fold_manifest"] = inputs["fold_manifest"].assign(
        spatial_fold=inputs["fold_manifest"]["spatial_fold"].astype(float))   # as the manifest stores it
    run_grouped_cv(model_dir=tmp_path, folds=[1], **inputs)
    import downscaling.oof as oof_mod
    trained = []
    real_train_all = oof_mod.train_all

    def spy(training_df, model_dir, **kwargs):
        trained.append(Path(model_dir).name)
        return real_train_all(training_df, model_dir, **kwargs)

    monkeypatch.setattr(oof_mod, "train_all", spy)
    oof = run_grouped_cv(model_dir=tmp_path, **inputs)
    assert sorted(trained) == ["fold_0.0", "fold_2.0"]
    assert set(oof["spatial_fold"]) == {0.0, 1.0, 2.0}


def test_run_grouped_cv_refuses_an_unknown_fold(tmp_path):
    with pytest.raises(ValueError, match="7"):
        run_grouped_cv(model_dir=tmp_path, folds=[1, 7], **_three_fold_inputs())


def test_run_grouped_cv_vars_trains_and_predicts_only_those_variables(tmp_path):
    oof = run_grouped_cv(model_dir=tmp_path, folds=[0], vars=["tmean", "rh"], **_three_fold_inputs())
    assert {"tmean_p50", "rh_p50"} <= set(oof.columns)
    assert not any(c.startswith(("precip_", "wind_", "gust_", "tmin_", "tmax_")) for c in oof.columns)
    assert {p.stem.split("_")[0] for p in (tmp_path / "fold_0").glob("*.txt")} == {"tmean", "rh"}


def test_run_grouped_cv_early_stopping_needs_two_training_folds(tmp_path):
    inputs = _three_fold_inputs()
    inputs["fold_manifest"] = inputs["fold_manifest"].assign(spatial_fold=[0, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError, match="two training folds"):
        run_grouped_cv(model_dir=tmp_path, folds=[0], vars=["tmean"], early_stopping=True, **inputs)


def test_run_grouped_cv_refuses_a_checkpoint_trained_for_other_variables(tmp_path):
    inputs = _three_fold_inputs()
    run_grouped_cv(model_dir=tmp_path, folds=[0], vars=["tmean"], **inputs)
    (tmp_path / "fold_0" / "oof.parquet").unlink()      # interrupted after training
    with pytest.raises(ValueError, match="fold 0.*tmean"):
        run_grouped_cv(model_dir=tmp_path, folds=[0], vars=["rh"], **inputs)


def test_run_grouped_cv_resumes_from_saved_fold_oof(tmp_path, monkeypatch):
    first = _two_fold_run(tmp_path)
    monkeypatch.setattr("downscaling.oof.train_all", _no_training)
    again = _two_fold_run(tmp_path)
    pd.testing.assert_frame_equal(again, first)


def test_run_grouped_cv_reloads_trained_fold_models(tmp_path, monkeypatch):
    """A fold interrupted after training but before scoring reloads its boosters."""
    first = _two_fold_run(tmp_path)
    for oof_file in tmp_path.glob("fold_*/oof.parquet"):
        oof_file.unlink()
    monkeypatch.setattr("downscaling.oof.train_all", _no_training)
    again = _two_fold_run(tmp_path)
    pd.testing.assert_frame_equal(again, first)


def test_run_grouped_cv_refuses_a_fold_without_rows(tmp_path):
    """An included fold whose stations have no rows would be scored zero times."""
    station_ids = [f"s{i}" for i in range(4)]
    obs, cerra, geo = _make_station_set(station_ids, n_days=1500)
    delos_feats, delos_memberships = _delos_zone_inputs()
    fold_manifest = pd.DataFrame({
        "canonical_station_id": station_ids,
        "lat": [36.0, 38.0, 40.0, 42.0], "lon": [22.0, 24.0, 26.0, 28.0],
        "elevation_m": [50.0, 60.0, 70.0, 80.0],
        "spatial_fold": [0, 0, 1, 2], "included": [True] * 4, "exclusion_reason": [""] * 4,
    })
    obs = obs[obs["station_id"] != "s3"]
    with pytest.raises(ValueError, match="fold 2"):
        run_grouped_cv(
            stations=obs, cerra=cerra, geo=geo, fold_manifest=fold_manifest,
            delos_feats_for_zones=delos_feats, delos_memberships=delos_memberships,
            model_name="m", model_dir=tmp_path, fast=True, early_stopping=False,
        )


class _Const:
    """Stands in for a booster that predicts one value everywhere."""
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)


def test_predict_oof_applies_the_production_constraints():
    """CV must score the estimator production writes: bounded, ordered."""
    feat = pd.DataFrame({
        "station_id": ["a", "a", "b"], "date": pd.date_range("1990-01-01", periods=3),
        **{c: 1.0 for c in ["cerra_tmean", "cerra_tmin", "cerra_tmax", "cerra_rh",
                            "cerra_precip", "cerra_wind", "cerra_gust"]},
    })
    models = {}
    for k in range(N_ZONES):
        for q in ["p10", "p50", "p90"]:
            models[f"tmean_{q}_zone{k}"] = _Const(20.0)
            models[f"tmin_{q}_zone{k}"] = _Const(25.0)      # above tmean
            models[f"tmax_{q}_zone{k}"] = _Const(15.0)      # below tmean
        models[f"rh_p10_zone{k}"] = _Const(110.0)
        models[f"rh_p50_zone{k}"] = _Const(-5.0)
        models[f"rh_p90_zone{k}"] = _Const(50.0)
    for var in ["wind", "gust"]:
        models.update({f"{var}_p10": _Const(-1.0), f"{var}_p50": _Const(3.0),
                       f"{var}_p90": _Const(2.0), f"{var}_mean": _Const(-2.0)})
    models.update({"precip_occ": _Const(1.4), "precip_mean": _Const(-1.0),
                   "precip_p10": _Const(4.0), "precip_p50": _Const(-1.0),
                   "precip_p90": _Const(2.0)})
    memberships = pd.DataFrame({f"zone_{k}": [1.0 / N_ZONES] * 2 for k in range(N_ZONES)},
                               index=pd.Index(["a", "b"], name="station_id"))

    out = predict_oof(feat, memberships, models)

    for q in ["p10", "p50", "p90"]:
        assert (out[f"tmin_{q}"] <= out[f"tmean_{q}"]).all()
        assert (out[f"tmax_{q}"] >= out[f"tmean_{q}"]).all()
    assert out[["rh_p10", "rh_p50", "rh_p90"]].stack().between(0, 100).all()
    for var in ["rh", "wind", "gust", "precip"]:
        assert (out[f"{var}_p10"] <= out[f"{var}_p50"]).all()
        assert (out[f"{var}_p50"] <= out[f"{var}_p90"]).all()
    for col in ["wind_p10", "wind_mean", "gust_mean", "precip_mean", "precip_best"]:
        assert (out[col] >= 0).all()
    assert out["precip_occ_prob"].between(0, 1).all()
    assert list(out["station_id"]) == ["a", "a", "b"]


@pytest.mark.parametrize("checkpoint", ["oof", "trained"])
def test_run_grouped_cv_refuses_checkpoints_from_other_features(tmp_path, checkpoint):
    from downscaling.train import FEATURE_STAMP_FILE
    _two_fold_run(tmp_path)
    if checkpoint == "trained":
        for oof_file in tmp_path.glob("fold_*/oof.parquet"):
            oof_file.unlink()
    for stamp in tmp_path.glob(f"fold_*/{FEATURE_STAMP_FILE}"):
        stamp.write_text("geo-v1 features-00000000")
    with pytest.raises(RuntimeError, match="move the old output directory aside"):
        _two_fold_run(tmp_path)


def test_predict_rows_rejects_rows_without_a_membership():
    """An int/str id mismatch must not silently become equal zone weights."""
    from downscaling.predict import predict_rows
    feat = pd.DataFrame({"id": [0, 1], "date": pd.date_range("1990-01-01", periods=2),
                         "cerra_tmean": 1.0})
    models = {f"tmean_p50_zone{k}": _Const(20.0) for k in range(N_ZONES)}
    memberships = pd.DataFrame({f"zone_{k}": [1.0 / N_ZONES] * 2 for k in range(N_ZONES)},
                               index=pd.Index(["0", "1"], name="id"))
    with pytest.raises(ValueError, match="membership"):
        predict_rows(feat, memberships, models)


# ---------------------------------------------------------------------------
# precip_point: the calibration of each held-out fold comes from the other folds
# ---------------------------------------------------------------------------

def _precip_oof(folds=(0.0, 1.0, 2.0), stations_per_fold=4, n_days=2000, seed=0):
    from downscaling import precip_distribution as pdist
    rng = np.random.default_rng(seed)
    frames = []
    for f in folds:
        for s in range(stations_per_fold):
            p = rng.uniform(0.1, 0.9, n_days)
            wq = rng.gamma(2.0, 2.0, n_days)[:, None] * np.array([0.3, 1.0, 2.5, 3.2, 5.0]) + 0.2
            y = pdist.quantile(p, wq, rng.uniform(size=(n_days, 1)), pdist.TailParams(0.1, 0.5))[:, 0]
            frame = pd.DataFrame(wq, columns=list(pdist.WET_COLUMNS))
            frame.insert(0, "station_id", f"f{f:g}s{s}")
            frame.insert(1, "date", pd.date_range("1985-01-01", periods=n_days))
            frame["spatial_fold"], frame["obs_prcp_mm"], frame["precip_occ_prob"] = f, y, p
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_add_precip_point_scores_each_fold_with_a_calibration_from_the_other_folds():
    from downscaling import precip_distribution as pdist
    from downscaling.oof import add_precip_point, fit_precip_calibration
    oof = _precip_oof()
    out = add_precip_point(oof)
    held = oof["spatial_fold"] == 1.0
    cal = fit_precip_calibration(oof[~held])
    np.testing.assert_allclose(
        out.loc[held, "precip_point"],
        pdist.point(cal, oof.loc[held, "precip_occ_prob"], oof.loc[held, list(pdist.WET_COLUMNS)].to_numpy()),
        rtol=1e-6)


def test_add_precip_point_never_uses_the_held_out_observations():
    from downscaling.oof import add_precip_point
    oof = _precip_oof()
    changed = oof.copy()
    held = changed["spatial_fold"] == 0.0
    changed.loc[held, "obs_prcp_mm"] *= 2.0                   # fold 0's own observations
    before, after = add_precip_point(oof), add_precip_point(changed)
    np.testing.assert_array_equal(before.loc[held, "precip_point"], after.loc[held, "precip_point"])
    assert not np.array_equal(before.loc[~held, "precip_point"], after.loc[~held, "precip_point"])


def test_add_precip_point_needs_two_folds():
    from downscaling.oof import add_precip_point
    oof = _precip_oof(folds=(3.0,))
    assert "precip_point" not in add_precip_point(oof).columns
