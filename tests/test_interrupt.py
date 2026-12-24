"""Stopping a run: Ctrl-C and stop files (``docs/source/running.md``, "Interruption and
restart").

The commands run in processes of their own that get a real ``SIGINT``, with the engine of
``slow_engine`` (a harmonic chain whose calculations take a moment and write a line each), so
that the tests see when the run stopped and what it had calculated:

- Ctrl-C stops a command at its next safe point, with exit code 3, and ``--restart`` goes on
  without calculating again what the journal has;
- inside a Hessian by differences (many calculations in one iteration) it stops between two
  of them, not after all;
- a stop file written into the directory the command was started in does the same, and a
  command started after the file was written does not look at it;
- a function of the package that runs a command raises ``KeyboardInterrupt`` after the run
  has stopped.

MultiOptPy: no counterpart (Ctrl-C raises ``KeyboardInterrupt`` wherever its Python is).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
SLOW = "engine:slow_engine:Slow"
EXIT_INTERRUPTED = 3

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="a real SIGINT is sent to a child process"
)

# Four atoms far from the minimum of the chain: an optimization of many iterations.
CHAIN = "4\n0 1\nAr 0.0 0.0 0.0\nAr 2.1 0.3 0.0\nAr 3.9 -0.4 0.5\nAr 6.3 0.2 -0.3\n"


def start(directory: Path, code: str, *arguments: str) -> subprocess.Popen[str]:
    """A Python process in ``directory`` that runs ``code`` with ``arguments``."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(TESTS), *filter(None, [environment.get("PYTHONPATH")])]
    )
    return subprocess.Popen(
        [sys.executable, "-c", code, *arguments],
        cwd=directory,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def command(directory: Path, name: str, *arguments: str) -> subprocess.Popen[str]:
    """The command ``name`` of the package, as its console script runs it."""
    return start(directory, f"from mopt_rs import cli; cli.{name}()", *arguments)


def calls(log: Path) -> int:
    files = log.parent.glob(f"{log.name}.*")
    return sum(len(file.read_text(encoding="utf-8").splitlines()) for file in files)


def wait_for_calls(log: Path, count: int, process: subprocess.Popen[str]) -> None:
    """Until the engine has calculated ``count`` times (the run is under way)."""
    deadline = time.time() + 60.0
    while calls(log) < count:
        assert process.poll() is None, process.communicate()
        assert time.time() < deadline, "the run did not start"
        time.sleep(0.02)


def slow(log: Path, delay: float) -> list[str]:
    return ["-os", SLOW, "-calc_opt", f"delay={delay}", f"log={log}"]


def run_directory(directory: Path) -> Path:
    """The one run directory under ``directory`` (``<date>/<name>_<time>``)."""
    found = [p.parent for p in directory.rglob("mopt.log")]
    assert len(found) == 1, found
    return found[0]


def test_ctrl_c_stops_a_command_and_restart_goes_on(tmp_path: Path) -> None:
    (tmp_path / "chain.xyz").write_text(CHAIN, encoding="utf-8")
    log = tmp_path / "calls.txt"
    process = command(tmp_path, "optmain", "chain.xyz", *slow(log, 0.1), "-ns", "40")
    wait_for_calls(log, 3, process)
    sent = time.time()
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=60)
    took = time.time() - sent
    assert process.returncode == EXIT_INTERRUPTED, (out, err)
    assert "Interrupt received" in err, err
    assert "Traceback" not in err, err
    assert "interrupted" in out, out
    # At its next safe point: within a few calculations, not at the end of the run.
    assert took < 5.0, took
    before = calls(log)
    assert 3 <= before < 40, before
    run = run_directory(tmp_path)
    text = (run / "mopt.log").read_text(encoding="utf-8")
    assert "The run is interrupted: Ctrl-C" in text, text[-600:]
    # The run goes on from the journal: what was calculated is not calculated again.
    again = command(tmp_path, "optmain", "--restart", str(run), "-ns", "8")
    out, err = again.communicate(timeout=120)
    assert again.returncode == 0, (out, err)
    assert calls(log) - before <= 8, (before, calls(log))


def test_ctrl_c_stops_between_the_calculations_of_a_hessian(tmp_path: Path) -> None:
    (tmp_path / "chain.xyz").write_text(CHAIN, encoding="utf-8")
    log = tmp_path / "calls.txt"
    # The first Hessian by differences: 24 calculations of 0.25 s in one evaluation.
    process = command(tmp_path, "optmain", "chain.xyz", *slow(log, 0.25), "-fc", "1", "-ns", "3")
    wait_for_calls(log, 4, process)
    sent = time.time()
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=60)
    took = time.time() - sent
    assert process.returncode == EXIT_INTERRUPTED, (out, err)
    assert took < 3.0, took
    assert calls(log) < 20, calls(log)
    assert "Calculator error" not in out + err, (out, err)


def test_a_stop_file_where_the_command_was_started(tmp_path: Path) -> None:
    (tmp_path / "chain.xyz").write_text(CHAIN, encoding="utf-8")
    log = tmp_path / "calls.txt"
    process = command(tmp_path, "optmain", "chain.xyz", *slow(log, 0.1), "-ns", "40")
    wait_for_calls(log, 3, process)
    (tmp_path / "stop.txt").write_text("", encoding="utf-8")
    out, err = process.communicate(timeout=60)
    assert process.returncode == EXIT_INTERRUPTED, (out, err)
    assert 3 <= calls(log) < 40, calls(log)
    run = run_directory(tmp_path)
    text = (run / "mopt.log").read_text(encoding="utf-8")
    assert "stop.txt was written into the directory the command was started in" in text
    # The file is left; a command started later does not look at it.
    assert (tmp_path / "stop.txt").is_file()
    time.sleep(1.1)
    later = command(tmp_path, "optmain", "--restart", str(run), "-ns", "6")
    out, err = later.communicate(timeout=120)
    assert later.returncode == 0, (out, err)


def test_a_function_of_the_package_raises_keyboard_interrupt(tmp_path: Path) -> None:
    (tmp_path / "chain.xyz").write_text(CHAIN, encoding="utf-8")
    log = tmp_path / "calls.txt"
    code = (
        "import sys\n"
        "from mopt_rs import _core\n"
        "try:\n"
        "    _core.run_optmain(sys.argv[1:], console=False)\n"
        "except KeyboardInterrupt:\n"
        "    print('stopped: KeyboardInterrupt', _core.stop_requested())\n"
        "    sys.exit(7)\n"
        "sys.exit(0)\n"
    )
    process = start(tmp_path, code, "chain.xyz", *slow(log, 0.1), "-ns", "40")
    wait_for_calls(log, 3, process)
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=60)
    assert process.returncode == 7, (out, err)
    # The request is forgotten once the run has stopped: the next run is not stopped by it.
    assert "stopped: KeyboardInterrupt False" in out, out
    assert calls(log) < 40, calls(log)
