"""Tests for projections/cordex_extract.py failure reporting (no CORDEX data needed)."""
import pytest

import projections.cordex_extract as ce


def test_missing_model_directory_fails_the_run(tmp_path, monkeypatch, capsys):
    model = ce.CORDEX_ALL_MODELS[0]
    monkeypatch.setattr("sys.argv", [
        "prog", "--model", model, "--scenario", "historical",
        "--cordex-dir", str(tmp_path / "archive"), "--output-dir", str(tmp_path / "out"),
        "--log-dir", str(tmp_path / "logs")])
    with pytest.raises(SystemExit) as exit_info:
        ce.main()
    assert exit_info.value.code == 1
    printed = capsys.readouterr().out
    assert f"FAILED {model} historical" in printed
    assert "DONE" not in printed
    assert "model directory not found" in (tmp_path / "logs" / f"{model}_historical.log").read_text(encoding="utf-8")


def test_missing_land_mask_is_a_failure_not_an_exit(tmp_path):
    with pytest.raises(FileNotFoundError, match="land mask"):
        ce._load_model_lsm("NO-SUCH-MODEL", tmp_path)


def test_no_tas_files_is_a_failure_not_an_exit(tmp_path):
    with pytest.raises(FileNotFoundError, match="tas"):
        ce._load_model_grid(tmp_path)
