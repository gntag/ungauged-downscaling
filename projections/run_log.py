"""
run_log.py
==========
Logging and the per-model run loop shared by the two CORDEX server scripts
(projections/cordex_extract.py and projections/cordex_bias_correct.py).

A batch over 7 models × 3 scenarios runs for hours on the server. One model's
failure must not stop the others, and it must not be hidden either: every
failure (an exception, or a missing input raised as MissingInput) is
collected with its traceback in the console and the per-run log, and the
batch then exits non-zero with a summary of what failed. A job that stops the
batch on purpose (SystemExit, e.g. check_disk) still gets the summary of the
failures collected so far.
"""
from __future__ import annotations

import datetime
import shutil
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable

# Per-run log files go next to the scripts unless --log-dir says otherwise.
DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs"


class MissingInput(FileNotFoundError):
    """A required input is absent; the run is skipped and counted as failed."""


class Tee:
    """Mirror writes to several file-like objects (console + log file)."""

    def __init__(self, *files):
        self._files = files

    def write(self, data):
        for f in self._files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self._files:
            f.flush()


def ts() -> str:
    """Wall-clock time as HH:MM:SS, the prefix of every log line."""
    return datetime.datetime.now().strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"{ts()} {msg}", flush=True)


def check_disk(path: Path, min_free_gb: float) -> None:
    """
    Stop the whole batch (SystemExit) when less than min_free_gb is free at
    path: every later model would fail the same way, leaving partial files on
    the server.
    """
    free_gb = shutil.disk_usage(str(path)).free / 1e9
    log(f"Disk free at {path}: {free_gb:.1f} GB")
    if free_gb < min_free_gb:
        sys.exit(f"ERROR: only {free_gb:.1f} GB free — aborting")


@contextmanager
def _stdout_to(logfile: Path | None):
    if logfile is None:
        yield
        return
    logfile.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 whatever the locale: log lines carry "→", which cp1252 cannot encode
    with open(str(logfile), "w", encoding="utf-8") as lf:
        orig = sys.stdout
        sys.stdout = Tee(orig, lf)
        try:
            yield
        finally:
            sys.stdout = orig


def run_batch(
    jobs: Iterable[tuple[str, str | None, Callable[[], None]]],
    log_dir: Path | None,
) -> list[tuple[str, str]]:
    """
    Run each (label, log_name, fn) job, teeing its output into
    log_dir / log_name (no log file when log_dir or log_name is None).

    A job that raises is logged as FAILED with its traceback and the batch
    goes on. Returns [(label, "ExcType: message"), ...] for the failed jobs.
    A SystemExit from a job stops the batch after printing that summary.
    """
    jobs = list(jobs)
    failures = []
    for label, log_name, fn in jobs:
        logfile = log_dir / log_name if log_dir is not None and log_name else None
        with _stdout_to(logfile):
            log(f"START  {label}")
            try:
                fn()
            except SystemExit as stop:
                log(f"STOPPED {label}: {stop.code}")
                failures.append((label, f"stopped the batch: {stop.code}"))
                _print_summary(failures, len(jobs))
                raise
            except Exception as exc:
                log(f"FAILED {label}: {exc}")
                traceback.print_exc(file=sys.stdout)
                failures.append((label, f"{type(exc).__name__}: {exc}"))
            else:
                log(f"DONE   {label}")
    return failures


def exit_on_failures(failures: list[tuple[str, str]], n_runs: int) -> None:
    """Print a summary and exit 1 when any run failed; return otherwise."""
    if not failures:
        log(f"All {n_runs} run(s) succeeded")
        return
    _print_summary(failures, n_runs)
    sys.exit(1)


def _print_summary(failures: list[tuple[str, str]], n_runs: int) -> None:
    print(f"\n{len(failures)} of {n_runs} run(s) failed:", flush=True)
    for label, message in failures:
        print(f"  - {label}: {message}", flush=True)
