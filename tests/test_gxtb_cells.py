"""Periodic cells with g-xTB through the package ``gxtb-rs-python`` (``-os gxtb_rs``): energy,
forces, stress, Hessian, k-points, excited states of the Gamma point, and a variable-cell run.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import contextlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mopt_rs import _core
from mopt_rs.calculators import CalculatorOptions, Structure, create
from mopt_rs.calculators.base import BOHR_TO_ANGSTROM, CalculatorError
from mopt_rs.calculators.gxtb_states import amplitudes_of, k_grid

needs_wheel = pytest.mark.skipif(
    importlib.util.find_spec("gxtb_rs") is None, reason="the package gxtb-rs-python is missing"
)

HYDROGEN = (["H", "H"], [[0.1, 0.0, 0.0], [0.15, 0.05, 0.78]], np.diag([3.0, 3.2, 3.6]))
"""A hydrogen molecule in a small cell (Angstrom)."""


def build(
    cell: tuple[list[str], Any, Any] = HYDROGEN,
    state: int = 0,
    pbc: tuple[bool, bool, bool] = (True, True, True),
    multiplicity: int = 1,
) -> Structure:
    symbols, x, lattice = cell
    return Structure.build(
        symbols,
        (np.asarray(x) / BOHR_TO_ANGSTROM).ravel(),
        cell_bohr=np.asarray(lattice) / BOHR_TO_ANGSTROM,
        pbc=pbc,
        excited_state=state,
        multiplicity=multiplicity,
    )


def calculator(**options: Any) -> Any:
    return create("gxtb_rs", CalculatorOptions(extra=options))


def moved(s: Structure, shift: Any, strain: Any = None) -> Structure:
    f = np.eye(3) if strain is None else np.eye(3) + strain
    return Structure.build(
        list(s.symbols),
        ((s.positions_bohr + shift) @ f.T).ravel(),
        cell_bohr=np.asarray(s.cell_bohr) @ f.T,
        pbc=s.pbc,
        excited_state=s.excited_state,
        multiplicity=s.state.multiplicity,
    )


def check_derivatives(calc: Any, s: Structure, stress: bool, tolerance: float = 2e-6) -> None:
    """The gradient (and the stress) against central differences of the energy."""
    found = calc.evaluate_structure(s, need_stress=stress)
    rng = np.random.default_rng(1)
    v = rng.standard_normal(s.positions_bohr.shape)
    v /= np.linalg.norm(v)
    e = [
        calc.evaluate_structure(moved(s, sign * 1e-3 * v), need_gradient=False).energy
        for sign in (1.0, -1.0)
    ]
    assert abs((e[0] - e[1]) / 2e-3 - float(np.sum(found.gradient * v))) < tolerance
    if not stress:
        return
    assert found.stress is not None
    eps = rng.standard_normal((3, 3))
    eps = 0.5 * (eps + eps.T)
    e = [
        calc.evaluate_structure(moved(s, 0.0, sign * 1e-4 * eps), need_gradient=False).energy
        for sign in (1.0, -1.0)
    ]
    volume = abs(np.linalg.det(np.asarray(s.cell_bohr)))
    assert abs((e[0] - e[1]) / 2e-4 / volume - float(np.sum(found.stress * eps))) < 1e-6


@needs_wheel
def test_forces_and_stress_of_a_cell_are_those_of_its_energy() -> None:
    check_derivatives(calculator(), build(), stress=True)
    # A triplet, and a grid of k-points as the command line gives it.
    triplet = (["O", "O"], [[0.0, 0.0, 0.0], [0.0, 0.1, 1.25]], np.diag([5.0, 5.0, 6.0]))
    check_derivatives(calculator(), build(triplet, multiplicity=3), stress=True)
    check_derivatives(calculator(kpts="2,1,1"), build(), stress=True)


@needs_wheel
def test_a_grid_of_k_points_changes_the_energy_of_a_cell_only() -> None:
    gamma = calculator().evaluate_structure(build()).energy
    grid = calculator(kpts=(2, 2, 2)).evaluate_structure(build()).energy
    assert abs(grid - gamma) > 1e-5
    molecule = Structure.build(["H", "H"], [0.0, 0.0, 0.0, 0.0, 0.0, 1.4])
    a = calculator().evaluate_structure(molecule).energy
    assert abs(calculator(kpts="2x2x2").evaluate_structure(molecule).energy - a) < 1e-12
    assert k_grid("2,2,2") == k_grid((2, 2, 2)) == k_grid("2x2x2") == k_grid(2) == (2, 2, 2)
    assert k_grid(None) is None
    for wrong in ("2,2", "0,1,1", "many", (1, 2, 3, 4)):
        with pytest.raises(ValueError, match="kpts"):
            k_grid(wrong)


@needs_wheel
def test_the_hessian_of_a_cell() -> None:
    s = build()
    rng = np.random.default_rng(3)
    v = rng.standard_normal(6)
    v /= np.linalg.norm(v)
    for options, analytic in (({}, True), ({"kpts": (2, 1, 1)}, False)):
        calc = calculator(**options)
        found = calc.evaluate_structure(s, need_hessian=True)
        assert found.hessian is not None
        h = np.asarray(found.hessian).reshape(6, 6)
        g = [
            np.asarray(
                calc.evaluate_structure(moved(s, sign * 1e-3 * v.reshape(2, 3))).gradient
            ).ravel()
            for sign in (1.0, -1.0)
        ]
        assert np.max(np.abs((g[0] - g[1]) / 2e-3 - h @ v)) < 1e-5
        said = any("k-point" in line for line in found.notes)
        assert said is not analytic, found.notes
    # The route of the molecule is not lost by a cell with k-points.
    assert calc.engine.capabilities.analytic_hessian


@needs_wheel
def test_excited_states_of_a_cell_are_those_of_the_gamma_point() -> None:
    from gxtb_rs import gxtb_native

    s = build()
    calc = calculator()
    ground = calc.evaluate_structure(s).energy
    told = calc.excitation_energies(s)
    td = gxtb_native.excitations(
        np.array([1, 1]), s.positions_bohr, n_states=3, cell=np.asarray(s.cell_bohr)
    )["energies"]
    assert told is not None and abs(told[0] - td[0]) < 1e-8
    excited = build(state=1)
    assert abs(calc.evaluate_structure(excited).energy - ground - td[0]) < 1e-7
    check_derivatives(calc, excited, stress=False, tolerance=1e-5)
    found = calculator().evaluate_structure(excited)
    assert any("central differences" in line for line in found.notes)
    for options, pbc in (
        ({"kpts": (2, 2, 2)}, (True, True, True)),
        ({}, (True, True, False)),
    ):
        with pytest.raises(CalculatorError, match="Gamma point"):
            calculator(**options).evaluate_structure(build(state=1, pbc=pbc))
    # The package refuses the spin-flip states of a cell itself, with its own reason.
    with pytest.raises(CalculatorError, match="molecular"):
        calculator(td_method="mrsf").evaluate_structure(build(state=1))


@needs_wheel
def test_a_package_that_can_do_more_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    from gxtb_rs.gxtb_ase import GxTB

    # Gradients of the states of a cell, as a later package might give them.
    s = build(state=1)

    def get_excitations(self: Any, atoms: Any, **options: Any) -> dict[str, Any]:
        out: dict[str, Any] = {
            "energies": np.array([0.4, 0.5, 0.6]),
            "converged": True,
            "warnings": [],
        }
        if options["gradient_state"] is not None:
            out["excited_gradient"] = {"total_gradient": np.full((2, 3), 0.25)}
        if options["hessian_state"] is not None:
            out["excited_hessian"] = {"total_hessian": np.full((6, 6), 0.5)}
        return out

    monkeypatch.setattr(GxTB, "get_excitations", get_excitations)
    calc = calculator()
    ground = calc.evaluate_structure(build()).energy
    found = calc.evaluate_structure(s, need_hessian=True)
    assert abs(found.energy - ground - 0.4) < 1e-7
    assert np.allclose(found.gradient, 0.25) and np.allclose(found.hessian, 0.5)
    assert not any("central differences" in line for line in found.notes), found.notes
    # A Hessian with k-points.
    monkeypatch.setattr(GxTB, "get_hessian", lambda self, atoms=None: np.eye(6))
    grid = calculator(kpts=(2, 1, 1))
    found = grid.evaluate_structure(build(), need_hessian=True)
    assert found.hessian is not None and not any("k-point grid" in n for n in found.notes)


def test_the_complete_amplitudes_of_a_package() -> None:
    report: dict[str, Any] = {
        "dominant": [[{"from": 1, "to": 2, "amplitude": 0.8}]],
        "amplitudes": np.array([[0.6, 0.0, 0.0, 0.8]]),
    }
    vector, part = amplitudes_of(report, 0, 2, 2)
    assert part == 1.0 and np.allclose(vector, [0.6, 0.0, 0.0, 0.8])
    del report["amplitudes"]
    vector, part = amplitudes_of(report, 0, 2, 2)
    assert abs(part - 0.64) < 1e-12 and np.allclose(vector, [0.0, 0.0, 1.0, 0.0])


@needs_wheel
def test_the_transitions_of_a_complete_state() -> None:
    # Hydrogen has one occupied and one empty orbital: the leading excitation is the state.
    calc = calculator(td_states=1)
    molecule = Structure.build(["H", "H"], [0.0, 0.0, 0.0, 0.0, 0.0, 1.4])
    found = calc.transitions(molecule, 1)
    assert found is not None and len(found) == 1
    one = found[0]
    assert one["excitation"] > 0.0 and np.allclose(one["population_change"], 0.0, atol=1e-9)
    assert abs(one["transition_dipole"][2]) > 0.1
    # Larger molecules hand out leading excitations only: no couplings of an electron transfer.
    water = Structure.build(["O", "H", "H"], [0.0, 0.0, 0.22, 0.0, 1.43, -0.89, 0.0, -1.43, -0.89])
    calc = calculator()
    assert calc.transitions(water, 3) is None


@needs_wheel
def test_a_variable_cell_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    # A cell of 4.6 Angstrom: with the Gamma point alone a smaller one falls together.
    symbols, x, lattice = HYDROGEN[0], HYDROGEN[1], np.diag([4.6, 4.8, 5.0])
    rows = [f"{s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for s, p in zip(symbols, x, strict=True)]
    vectors = " ".join(f"{v:.6f}" for v in np.asarray(lattice).ravel())
    (tmp_path / "cell.xyz").write_text(
        f'2\nLattice="{vectors}" pbc="T T T" Properties=species:S:1:pos:R:3\n'
        + "\n".join(rows)
        + "\n",
        encoding="utf-8",
    )
    code = _core.run_cli("optmain", ["cell.xyz", "-os", "gxtb_rs", "-vc", "-ns", "5"])
    assert code in (0, 2), code
    profile = sorted(tmp_path.rglob("energy_profile.csv"))
    assert profile, sorted(str(p) for p in tmp_path.rglob("*"))
    energies = []
    for line in profile[-1].read_text(encoding="utf-8").splitlines():
        with contextlib.suppress(ValueError, IndexError):
            energies.append(float(line.split(",")[-1]))
    assert len(energies) >= 3 and energies[-1] < energies[0], energies
