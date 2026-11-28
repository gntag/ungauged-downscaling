"""Tests for projections/run_log.py (shared run loop of the CORDEX scripts)."""
import sys

import pytest

from projections.run_log import MissingInput, Tee, exit_on_failures, run_batch


def _ok():
    print("working")


def _boom():
    raise ValueError("bad input")


def _missing():
    raise MissingInput("MISSING /data/x.nc — skipping model")


class TestRunBatch:
    def test_failures_are_collected_and_later_jobs_still_run(self, tmp_path, capsys):
        ran = []
        jobs = [
            ("A", "a.log", _boom),
            ("B", "b.log", lambda: ran.append("B")),
            ("C", "c.log", _missing),
        ]
        failures = run_batch(jobs, tmp_path)
        assert ran == ["B"]
        assert [label for label, _ in failures] == ["A", "C"]
        assert "ValueError: bad input" in failures[0][1]
        assert "MISSING" in failures[1][1]
        out = capsys.readouterr().out
        assert "DONE   B" in out and "FAILED A" in out

    def test_traceback_reaches_the_log_file(self, tmp_path):
        run_batch([("A", "a.log", _boom)], tmp_path)
        text = (tmp_path / "a.log").read_text(encoding="utf-8")
        assert "Traceback" in text and "bad input" in text

    def test_stdout_restored_and_log_written(self, tmp_path):
        before = sys.stdout
        run_batch([("A", "a.log", _ok)], tmp_path)
        assert sys.stdout is before
        assert "working" in (tmp_path / "a.log").read_text(encoding="utf-8")

    def test_without_log_dir_nothing_is_written(self, tmp_path):
        assert run_batch([("A", None, _ok)], None) == []
        assert list(tmp_path.iterdir()) == []


class TestExit:
    def test_exit_non_zero_with_summary(self, capsys):
        with pytest.raises(SystemExit) as exit_info:
            exit_on_failures([("A", "ValueError: bad input")], n_runs=3)
        assert exit_info.value.code == 1
        out = capsys.readouterr().out
        assert "1 of 3" in out and "A" in out and "bad input" in out

    def test_no_failures_returns(self):
        exit_on_failures([], n_runs=3)


class TestBatchStops:
    def test_disk_stop_prints_the_summary_so_far(self, tmp_path, capsys):
        ran = []

        def low_disk():
            sys.exit("ERROR: only 1.0 GB free — aborting")

        jobs = [("A", "a.log", _boom), ("B", "b.log", low_disk),
                ("C", "c.log", lambda: ran.append("C"))]
        with pytest.raises(SystemExit) as exit_info:
            run_batch(jobs, tmp_path)
        assert exit_info.value.code not in (0, None)
        assert ran == []
        out = capsys.readouterr().out
        assert "2 of 3" in out and "A: ValueError: bad input" in out and "only 1.0 GB" in out


def test_log_file_is_utf8_whatever_the_locale(tmp_path):
    # run under plain `python` (no -X utf8) on a cp1252 Windows locale as well
    failures = run_batch([("A", "a.log", lambda: print("written → out.nc"))], tmp_path)
    assert failures == []
    assert "written → out.nc" in (tmp_path / "a.log").read_text(encoding="utf-8")


def test_tee_writes_to_every_stream(tmp_path):
    a = (tmp_path / "a.txt").open("w")
    b = (tmp_path / "b.txt").open("w")
    Tee(a, b).write("x")
    a.close()
    b.close()
    assert (tmp_path / "a.txt").read_text() == "x" == (tmp_path / "b.txt").read_text()
