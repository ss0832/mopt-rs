"""The routes to dxtb and to the calculators of an installed MultiOptPy, with stand-ins for the two
packages, and profiles added by the user.

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import importlib.util
import sys
import types
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mopt_rs._core", reason="the compiled package mopt_rs is not importable")

from mopt_rs.calculators import CalculatorOptions, Structure, create, register_profile
from mopt_rs.calculators.base import BOHR_TO_ANGSTROM, HARTREE_TO_EV, CalculatorError
from mopt_rs.calculators.profiles import PROFILES, AseProfile

needs_ase = pytest.mark.skipif(importlib.util.find_spec("ase") is None, reason="ASE is missing")
K = 0.7


def dimer(charge: int = 0, multiplicity: int = 1) -> Structure:
    return Structure.build(
        ["Ar", "Ar"], [[0.0, 0.0, 0.0], [0.5, 0.0, 7.0]], charge=charge, multiplicity=multiplicity
    )


@needs_ase
def test_the_calculators_of_an_installed_multioptpy(monkeypatch: pytest.MonkeyPatch) -> None:
    from ase.calculators.lj import LennardJones

    asked: list[dict[str, Any]] = []

    class Wrapper:
        def __init__(self, atoms: Any) -> None:
            self.atom_obj = atoms

        def run(self) -> Any:
            self.atom_obj.calc = LennardJones(sigma=3.4, epsilon=0.01, rc=50.0)
            return self.atom_obj

    def setup_calculator(atoms: Any, software: str, state: list[int], **rest: Any) -> Wrapper:
        asked.append({"software": software, "state": state, **rest})
        return Wrapper(atoms)

    tools = types.ModuleType("multioptpy.Calculator.ase_calculation_tools")
    tools.setup_calculator = setup_calculator  # type: ignore[attr-defined]
    for name in ("multioptpy", "multioptpy.Calculator"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, tools.__name__, tools)
    calc = create("multioptpy:orca", CalculatorOptions(method="pbe", basis="def2-svp"))
    structure = dimer(1, 2)
    found = calc.evaluate_structure(structure, need_hessian=True)
    assert asked[0]["software"] == "orca" and asked[0]["state"] == [1, 2]
    assert asked[0]["functional"] == "pbe" and asked[0]["basis_set"] == "def2-svp"
    # Lennard-Jones by hand, shifted to zero at the cutoff.
    r = float(np.linalg.norm(structure.positions_bohr[1])) * BOHR_TO_ANGSTROM

    def lj(x: float) -> float:
        return 0.04 * ((3.4 / x) ** 12 - (3.4 / x) ** 6)

    assert found.energy == pytest.approx((lj(r) - lj(50.0)) / HARTREE_TO_EV, abs=1e-10)
    # Without a Hessian of its own the calculator is differentiated: symmetric, no translation.
    assert found.hessian is not None
    assert np.allclose(found.hessian, found.hessian.T, atol=1e-8)
    assert np.allclose(found.hessian[:, :3] + found.hessian[:, 3:], 0.0, atol=1e-6)


def test_multioptpy_that_is_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "multioptpy", None)
    with pytest.raises(ImportError, match="needs MultiOptPy installed"):
        create("multioptpy:orca")


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is missing")
def test_dxtb_is_differentiated_by_pytorch(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[dict[str, Any]] = []

    class GFN2Calculator:
        def __init__(self, numbers: Any, opts: dict[str, Any], dtype: Any) -> None:
            assert numbers.tolist() == [18, 18]
            self.opts = opts

        def get_energy(self, positions: Any, **state: int) -> Any:
            asked.append(state)
            d = positions[1] - positions[0]
            return 0.5 * K * (d.norm() - 3.0) ** 2

        def reset(self) -> None:
            asked.append({"reset": 1})

    module = types.ModuleType("dxtb")
    module.calculators = types.SimpleNamespace(GFN2Calculator=GFN2Calculator)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dxtb", module)
    calc = create("dxtb:GFN2-xTB")
    structure = dimer(-1, 2)
    found = calc.evaluate_structure(structure, need_hessian=True)
    assert asked == [{"chrg": -1, "spin": 1}, {"reset": 1}]
    d = structure.positions_bohr[1] - structure.positions_bohr[0]
    r = float(np.linalg.norm(d))
    u = d / r
    assert found.energy == pytest.approx(0.5 * K * (r - 3.0) ** 2)
    assert np.allclose(found.gradient[1], K * (r - 3.0) * u)
    block = K * np.outer(u, u) + K * (r - 3.0) / r * (np.eye(3) - np.outer(u, u))
    assert found.hessian is not None
    assert np.allclose(found.hessian, np.block([[block, -block], [-block, block]]))
    with pytest.raises(ValueError, match="not 'GFN0-xTB'"):
        create("dxtb:GFN0-xTB")


@needs_ase
def test_a_profile_of_the_user() -> None:
    profile = AseProfile("ase.calculators.lj:LennardJones", kwargs={"sigma": 3.4}, electrons=False)
    try:
        register_profile("My_LJ", profile)
        with pytest.raises(KeyError, match="exists"):
            register_profile("my_lj", profile)
        register_profile("my_lj", profile, replace=True)
        options = CalculatorOptions(extra={"epsilon": 0.02})
        found = create("my_lj", options).evaluate_structure(dimer())
        half = create("my_lj", CalculatorOptions(extra={"epsilon": 0.01}))
        assert found.energy == pytest.approx(2.0 * half.evaluate_structure(dimer()).energy)
    finally:
        PROFILES.pop("my_lj", None)
    with pytest.raises((KeyError, CalculatorError, ValueError)):
        create("my_lj")
