"""Tests for projections/cordex_bias_correct.py on synthetic inputs in tmp_path."""
import os
import time

import netCDF4 as nc4
import numpy as np
import pytest
import zarr

import projections.cordex_bias_correct as bc
from conftest import write_realisations
from downscaling.config import CORDEX_ALL_MODELS, PRECIP_OCCURRENCE_MM

_ALL_VARS = {"tmean", "tmin", "tmax", "rh", "precip", "wind"}


def _attrs(path):
    ds = nc4.Dataset(str(path))
    try:
        return {v: ds.variables[v].getncattr("bc_reference")
                for v in _ALL_VARS if v in ds.variables}, ds.wet_day_threshold_mm
    finally:
        ds.close()


def _realisations_for(obs_zarr, tmp_path, **kwargs):
    """A realisations store on the reference's days."""
    path = tmp_path / "realisations.zarr"
    time_ns = zarr.open(str(obs_zarr), mode="r")["time"][:]
    write_realisations(path, time_ns, **kwargs)
    return path


def _touch_tree(path, when):
    for root, _, files in os.walk(path):
        for name in files:
            os.utime(os.path.join(root, name), (when, when))


def test_wet_threshold_is_the_shared_config_value():
    assert bc._WET_THRESHOLD == PRECIP_OCCURRENCE_MM


class TestVarOption:
    def test_var_on_a_fresh_output_dir_is_refused(self, cordex_inputs, tmp_path):
        model, input_dir, obs_zarr = cordex_inputs
        out = tmp_path / "bc"
        out.mkdir()
        with pytest.raises(FileNotFoundError, match="without --var"):
            bc._run_model(model, input_dir, obs_zarr, out, dry_run=False, vars=["precip"])
        assert list(out.iterdir()) == []

    def test_full_run_then_var_updates_only_the_named_variable(self, cordex_inputs, tmp_path):
        model, input_dir, obs_zarr = cordex_inputs
        out = tmp_path / "bc"
        out.mkdir()
        bc._run_model(model, input_dir, obs_zarr, out, dry_run=False)

        for sc in ("historical", "rcp45", "rcp85"):
            stamps, wet = _attrs(out / f"{model}_bc_{sc}.nc")
            assert set(stamps) == _ALL_VARS
            assert wet == PRECIP_OCCURRENCE_MM
            assert all(str(obs_zarr) in s for s in stamps.values())
        first, _ = _attrs(out / f"{model}_bc_rcp45.nc")

        # a regenerated reference has a newer modification time
        _touch_tree(obs_zarr, time.time() + 3600)
        bc._run_model(model, input_dir, obs_zarr, out, dry_run=False, vars=["precip"])
        second, _ = _attrs(out / f"{model}_bc_rcp45.nc")
        assert second["precip"] != first["precip"]
        assert {v: second[v] for v in _ALL_VARS - {"precip"}} == \
               {v: first[v] for v in _ALL_VARS - {"precip"}}

    def test_help_no_longer_claims_copying(self, monkeypatch, capsys):
        monkeypatch.setattr("sys.argv", ["prog", "--help"])
        with pytest.raises(SystemExit):
            bc.main()
        help_text = " ".join(capsys.readouterr().out.split())
        assert "copied unchanged" not in help_text
        assert "without --var" in help_text


class TestFailures:
    def test_missing_models_are_reported_and_exit_non_zero(self, cordex_inputs, tmp_path, capsys,
                                                           monkeypatch):
        model, input_dir, obs_zarr = cordex_inputs
        out, logs = tmp_path / "bc", tmp_path / "logs"
        monkeypatch.setattr("sys.argv", [
            "prog", "--input-dir", str(input_dir), "--obs-zarr", str(obs_zarr),
            "--realisations", str(_realisations_for(obs_zarr, tmp_path)),
            "--output-dir", str(out), "--log-dir", str(logs)])
        with pytest.raises(SystemExit) as exit_info:
            bc.main()
        assert exit_info.value.code == 1
        printed = capsys.readouterr().out
        others = [m for m in CORDEX_ALL_MODELS if m != model]
        assert all(m in printed for m in others)
        assert f"{len(others)} of {len(CORDEX_ALL_MODELS)}" in printed
        # the model with inputs was still corrected
        assert (out / f"{model}_bc_rcp85.nc").exists()
        assert "DONE" in (logs / f"{model}_bc.log").read_text(encoding="utf-8")

    def test_dry_run_reports_missing_inputs(self, cordex_inputs, tmp_path, monkeypatch):
        model, input_dir, obs_zarr = cordex_inputs
        (input_dir / f"{model}_rcp85.nc").unlink()
        monkeypatch.setattr("sys.argv", [
            "prog", "--model", model, "--input-dir", str(input_dir),
            "--obs-zarr", str(obs_zarr),
            "--realisations", str(_realisations_for(obs_zarr, tmp_path)),
            "--output-dir", str(tmp_path / "bc"), "--dry-run"])
        with pytest.raises(SystemExit) as exit_info:
            bc.main()
        assert exit_info.value.code == 1
        assert not (tmp_path / "bc").exists()


def _read(path, names):
    ds = nc4.Dataset(str(path))
    try:
        return {n: np.ma.filled(ds.variables[n][:].astype(float), np.nan) for n in names}
    finally:
        ds.close()


class TestPartialTemperatureTriple:
    @pytest.mark.parametrize("var, shift", [("tmin", 3.0), ("tmax", -3.0), ("tmean", 5.0)])
    def test_var_rerun_keeps_tmin_le_tmean_le_tmax(self, cordex_inputs, tmp_path, var, shift):
        model, input_dir, obs_zarr = cordex_inputs
        out = tmp_path / "bc"
        out.mkdir()
        bc._run_model(model, input_dir, obs_zarr, out, dry_run=False)

        # the regenerated reference moves one member of the triple
        store = zarr.open(str(obs_zarr), mode="r+")
        name = {"tmin": "tmin_c", "tmax": "tmax_c", "tmean": "tmean_c"}[var]
        store[name][:] = store[name][:] + shift
        bc._run_model(model, input_dir, obs_zarr, out, dry_run=False, vars=[var])

        for sc in ("historical", "rcp45", "rcp85"):
            t = _read(out / f"{model}_bc_{sc}.nc", ["tmin", "tmean", "tmax"])
            assert np.all(t["tmin"] <= t["tmean"]), sc
            assert np.all(t["tmax"] >= t["tmean"]), sc

    def test_var_naming_an_absent_variable_raises(self, cordex_inputs, tmp_path):
        model, input_dir, obs_zarr = cordex_inputs
        store = zarr.open(str(obs_zarr), mode="r+")
        del store["wind_ms"]                     # the reference has no wind
        out = tmp_path / "bc"
        out.mkdir()
        bc._run_model(model, input_dir, obs_zarr, out, dry_run=False)
        with pytest.raises(ValueError, match="wind"):
            bc._run_model(model, input_dir, obs_zarr, out, dry_run=False, vars=["wind"])


class TestReferenceStamp:
    def test_rewritten_chunk_changes_the_stamp(self, cordex_inputs):
        _, _, obs_zarr = cordex_inputs
        before = bc._reference_stamp(obs_zarr)
        chunk = next(p for p in (obs_zarr / "precip_mm").iterdir() if not p.name.startswith("."))
        later = time.time() + 7200
        os.utime(chunk, (later, later))
        assert bc._reference_stamp(obs_zarr) != before


class TestHadGEM:
    def test_360_day_model_is_corrected_in_its_own_calendar(self, hadgem_inputs, tmp_path):
        model, input_dir, obs_zarr = hadgem_inputs
        out = tmp_path / "bc"
        out.mkdir()
        bc._run_model(model, input_dir, obs_zarr, out, dry_run=False)

        ds = nc4.Dataset(str(out / f"{model}_bc_rcp45.nc"))
        try:
            assert ds.variables["time"].calendar == "360_day"
            assert len(ds.dimensions["time"]) == 360 + 330
        finally:
            ds.close()
        t = _read(out / f"{model}_bc_rcp45.nc", ["tmin", "tmean", "tmax", "precip", "rh"])
        assert all(np.isfinite(v).all() for v in t.values())   # every 360-day DOY corrected
        assert np.all(t["tmin"] <= t["tmean"]) and np.all(t["tmean"] <= t["tmax"])
        assert t["precip"].min() >= 0.0 and t["rh"].max() <= 100.0

        # the reference's mean seasonal cycle is followed (DOY mapped 360 -> 365)
        ref = zarr.open(str(obs_zarr), mode="r")["tmean_c"][:]
        assert abs(np.nanmean(t["tmean"]) - ref.mean()) < 1.5


def _make_point_product(obs_zarr, wet_fraction=0.05, seed=11):
    """Turn the reference's precip_mm into a sparse daily median, labelled as such."""
    store = zarr.open(str(obs_zarr), mode="r+")
    rng = np.random.default_rng(seed)
    shape = store["precip_mm"].shape
    store["precip_mm"][:] = np.where(rng.random(shape) < wet_fraction, 2.0, 0.0).astype("float32")
    store["precip_mm"].attrs["definition"] = "precip_point: predictive median"


class TestRealisations:
    def test_precip_takes_the_pooled_realisations_as_its_truth(self, cordex_inputs, tmp_path):
        model, input_dir, obs_zarr = cordex_inputs
        _make_point_product(obs_zarr)
        realisations = _realisations_for(obs_zarr, tmp_path, wet_fraction=0.3)
        out = tmp_path / "bc"
        out.mkdir()
        bc._run_model(model, input_dir, obs_zarr, out, dry_run=False, realisations=realisations)

        precip = _read(out / f"{model}_bc_historical.nc", ["precip"])["precip"]
        # the wet-day frequency of the realisations (0.3), not of the point product (0.05)
        assert abs(np.mean(precip > PRECIP_OCCURRENCE_MM) - 0.3) < 0.05

        stamps, _ = _attrs(out / f"{model}_bc_historical.nc")
        assert str(realisations) in stamps["precip"] and "4 members pooled" in stamps["precip"]
        assert all(str(obs_zarr) in stamps[v] for v in _ALL_VARS - {"precip"})

    def test_point_product_without_realisations_is_refused(self, cordex_inputs, tmp_path):
        model, input_dir, obs_zarr = cordex_inputs
        _make_point_product(obs_zarr)
        out = tmp_path / "bc"
        out.mkdir()
        with pytest.raises(ValueError, match="point product"):
            bc._run_model(model, input_dir, obs_zarr, out, dry_run=False)
        assert list(out.iterdir()) == []

    def test_realisations_on_other_days_are_refused(self, cordex_inputs, tmp_path):
        model, input_dir, obs_zarr = cordex_inputs
        time_ns = zarr.open(str(obs_zarr), mode="r")["time"][:]
        realisations = tmp_path / "shifted.zarr"
        write_realisations(realisations, time_ns + 86_400 * 10**9)
        out = tmp_path / "bc"
        out.mkdir()
        with pytest.raises(ValueError, match="other days"):
            bc._run_model(model, input_dir, obs_zarr, out, dry_run=False,
                          realisations=realisations)

    def test_pooling_keeps_each_point_in_its_column(self):
        window = np.arange(2 * 3 * 4).reshape(2, 3, 4)          # days × points × members
        pooled = bc._pool_members(window)
        assert pooled.shape == (8, 3)
        for p in range(3):
            assert sorted(pooled[:, p]) == sorted(window[:, p, :].ravel())
