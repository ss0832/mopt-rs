"""What the Psi4 engine asks of Psi4, with a stand-in for the program (Psi4 itself is not needed): the
molecule, the reference, the grid, the options, and where its answers go.

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mopt_rs._core", reason="the compiled package mopt_rs is not importable")

from mopt_rs.calculators.base import ElectronicState, Structure
from mopt_rs.calculators.psi4 import Psi4Engine


class Calls:
    """What the engine asked for."""

    def __init__(self) -> None:
        self.options: list[dict[str, Any]] = []
        self.geometry = ""
        self.methods: list[tuple[str, str]] = []
        self.threads: int | None = None
        self.memory: str | None = None


@pytest.fixture
def psi4(monkeypatch: pytest.MonkeyPatch) -> Calls:
    calls = Calls()

    class Wavefunction:
        def energy(self) -> float:
            return -76.4

    def geometry(text: str) -> str:
        calls.geometry = text
        return "molecule"

    def gradient(method: str, molecule: str, return_wfn: bool) -> tuple[Any, Wavefunction]:
        assert molecule == "molecule" and return_wfn
        calls.methods.append(("gradient", method))
        return np.arange(9.0).reshape(3, 3), Wavefunction()

    def hessian(method: str, molecule: str, ref_gradient: Any) -> Any:
        assert np.asarray(ref_gradient).shape == (3, 3)
        calls.methods.append(("hessian", method))
        return np.eye(9)

    module = types.ModuleType("psi4")
    core = types.SimpleNamespace(be_quiet=lambda: None, clean=lambda: None)
    for name, value in {
        "core": core,
        "geometry": geometry,
        "gradient": gradient,
        "hessian": hessian,
        "set_options": lambda o: calls.options.append(dict(o)),
        "set_num_threads": lambda n: setattr(calls, "threads", n),
        "set_memory": lambda m: setattr(calls, "memory", m),
    }.items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, "psi4", module)
    return calls


def _water(charge: int = 0, multiplicity: int = 1) -> Structure:
    return Structure(
        symbols=("O", "H", "H"),
        numbers=np.array([8, 1, 1]),
        positions_bohr=np.array([[0.0, 0.0, 0.2], [0.0, 1.4, -0.9], [0.0, -1.4, -0.9]]),
        state=ElectronicState(charge, multiplicity),
    )


def test_a_closed_shell_with_a_grid_and_options(psi4: Calls) -> None:
    engine = Psi4Engine(
        "b3lyp", "def2-svp", grid_level=3, threads=2, memory="1 GB", options={"e_convergence": 9}
    )
    r = engine.compute(_water(), hessian=True)
    assert r.energy == -76.4
    assert np.asarray(r.gradient).shape == (3, 3) and np.asarray(r.hessian).shape == (9, 9)
    lines = psi4.geometry.splitlines()
    assert lines[0] == "0 1" and lines[1].split()[0] == "O"
    # Neither moved nor turned, in Bohr: the gradient belongs to the atoms as they are.
    assert {"units bohr", "no_com", "no_reorient", "symmetry c1"} <= set(lines)
    o = psi4.options[-1]
    assert (o["basis"], o["reference"], o["e_convergence"]) == ("def2-svp", "rks", 9)
    assert (o["dft_radial_points"], o["dft_spherical_points"]) == (99, 590)
    assert psi4.threads == 2 and psi4.memory == "1 GB"
    assert psi4.methods == [("gradient", "b3lyp"), ("hessian", "b3lyp")]


def test_the_reference_follows_the_state(psi4: Calls) -> None:
    for method, multiplicity, unrestricted, expected in [
        ("hf", 1, False, "rhf"),
        ("hf", 3, False, "uhf"),
        ("hf", 1, True, "uhf"),
        ("pbe", 1, False, "rks"),
        ("pbe", 2, False, "uks"),
    ]:
        engine = Psi4Engine(method, unrestricted=unrestricted)
        charge = 1 if multiplicity == 2 else 0
        r = engine.compute(_water(charge, multiplicity), hessian=False)
        assert r.hessian is None
        assert psi4.options[-1]["reference"] == expected, (method, multiplicity)
        assert psi4.geometry.startswith(f"{charge} {multiplicity}\n")
        assert "stability_analysis" not in psi4.options[-1]


def test_the_stability_test_is_that_of_the_next_evaluation(psi4: Calls) -> None:
    for unrestricted, expected in [(True, "follow"), (False, "check")]:
        engine = Psi4Engine("hf", unrestricted=unrestricted)
        report = engine.check_stability(_water(), "auto")
        assert report is not None
        engine.compute(_water(), hessian=False)
        assert psi4.options[-1]["stability_analysis"] == expected
        engine.compute(_water(), hessian=False)
        assert "stability_analysis" not in psi4.options[-1]


def test_a_grid_level_without_a_meaning_is_refused() -> None:
    with pytest.raises(ValueError, match="grid"):
        Psi4Engine("pbe", grid_level=7)
