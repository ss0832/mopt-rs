"""The commands of the package: every script of ``pyproject.toml`` runs the command of its name.

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import importlib
import sys
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("mopt_rs._core", reason="the compiled package mopt_rs is not importable")

from mopt_rs import cli

PROJECT = Path(__file__).parent.parent / "pyproject.toml"
SCRIPTS: dict[str, str] = (
    tomllib.loads(PROJECT.read_text(encoding="utf-8"))["project"]["scripts"]
    if PROJECT.is_file()
    else {}
)


@pytest.mark.skipif(not SCRIPTS, reason="no pyproject.toml beside the tests")
def test_every_script_runs_the_command_of_its_name(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[tuple[str, list[str]]] = []

    def run_cli(command: str, args: list[str]) -> int:
        called.append((command, list(args)))
        return 4

    monkeypatch.setattr(cli._core, "run_cli", run_cli)
    monkeypatch.setattr(sys, "argv", ["script", "a.xyz", "-os", "lj"])
    for script, target in SCRIPTS.items():
        if not target.startswith("mopt_rs.cli:") or script == "mopt-py":
            continue
        module, function = target.split(":")
        with pytest.raises(SystemExit) as stop:
            getattr(importlib.import_module(module), function)()
        # The exit code of the command is that of the script.
        assert stop.value.code == 4, script
        assert called.pop() == (script.replace("-", "_"), ["a.xyz", "-os", "lj"]), script


def test_an_interrupted_command_has_its_own_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*_: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli._core, "run_cli", interrupted)
    monkeypatch.setattr(cli._core, "main_from_argv", interrupted)
    for function in (cli.optmain, cli.main):
        with pytest.raises(SystemExit) as stop:
            function()
        assert stop.value.code == cli.EXIT_INTERRUPTED


def test_the_program_with_the_name_of_a_command(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    for args, code in [(["optmain", "-h"], 0), (["none"], 2)]:
        monkeypatch.setattr(sys, "argv", ["mopt-py", *args])
        with pytest.raises(SystemExit) as stop:
            cli.main()
        assert stop.value.code == code, args
    assert "optmain" in capfd.readouterr().out
