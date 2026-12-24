"""Excited states of g-xTB through the package ``gxtb-rs-python`` (``-os gxtb_rs -es N``):
energies, gradients and Hessians of the states, following one state, and runs on a state.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mopt_rs import _core
from mopt_rs.calculators import Structure, create
from mopt_rs.calculators.base import BOHR_TO_ANGSTROM, HARTREE_TO_EV, CalculatorError
from mopt_rs.calculators.gxtb_states import read_molden_orbitals
from mopt_rs.calculators.profiles import profile_engine

needs_wheel = pytest.mark.skipif(
    importlib.util.find_spec("gxtb_rs") is None, reason="the package gxtb-rs-python is missing"
)

FORMALDEHYDE = (
    ["C", "O", "H", "H"],
    np.array([[0.02, 0.0, 0.0], [0.0, 0.01, 1.25], [0.0, 0.95, -0.58], [0.06, -0.93, -0.6]]),
)
"""Formaldehyde without symmetry (Angstrom)."""


def structure(
    molecule: tuple[list[str], Any] = FORMALDEHYDE,
    state: int = 0,
    charge: int = 0,
    multiplicity: int = 1,
) -> Structure:
    symbols, x = molecule
    return Structure.build(
        symbols,
        (np.asarray(x) / BOHR_TO_ANGSTROM).ravel(),
        charge=charge,
        multiplicity=multiplicity,
        excited_state=state,
    )


def calculator(**options: Any) -> Any:
    from mopt_rs.calculators import CalculatorOptions

    return create("gxtb_rs", CalculatorOptions(extra=options))


def largest_error(calc: Any, s: Structure, step: float = 1e-3) -> float:
    """The largest deviation of the gradient of ``s`` from central differences of the
    energy along three random directions (Hartree/Bohr)."""
    g = np.asarray(calc.evaluate_structure(s).gradient).ravel()
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(3):
        v = rng.standard_normal(g.size)
        v /= np.linalg.norm(v)
        e = []
        for sign in (1.0, -1.0):
            x = s.positions_bohr + sign * step * v.reshape(-1, 3)
            moved = Structure.build(
                list(s.symbols),
                x.ravel(),
                charge=s.state.charge,
                multiplicity=s.state.multiplicity,
                excited_state=s.excited_state,
            )
            e.append(calc.evaluate_structure(moved, need_gradient=False).energy)
        worst = max(worst, abs((e[0] - e[1]) / (2.0 * step) - float(g @ v)))
    return worst


@needs_wheel
@pytest.mark.parametrize(
    ("options", "state", "charge", "multiplicity"),
    [
        ({}, 1, 0, 1),
        ({}, 2, 0, 1),
        ({"td_method": "rpa"}, 1, 0, 1),
        ({"td_spin": "triplet"}, 1, 0, 1),
        ({}, 1, 1, 2),
        ({"td_method": "mrsf"}, 0, 0, 1),
        ({"td_method": "mrsf"}, 1, 0, 1),
        ({"td_method": "mrsf"}, 1, 0, 3),
    ],
)
def test_the_gradient_of_a_state_is_that_of_its_energy(
    options: dict[str, Any], state: int, charge: int, multiplicity: int
) -> None:
    calc = calculator(**options)
    s = structure(state=state, charge=charge, multiplicity=multiplicity)
    assert largest_error(calc, s) < 2e-5


@needs_wheel
def test_the_energies_of_the_states_are_those_of_the_wheel() -> None:
    from gxtb_rs import gxtb_native

    numbers = np.array([6, 8, 1, 1])
    x = FORMALDEHYDE[1] / BOHR_TO_ANGSTROM
    ground = gxtb_native.single_point(numbers, x)["energy"]
    td = gxtb_native.excitations(numbers, x, n_states=4)["energies"]
    calc = calculator()
    here = calc.evaluate_structure(structure()).energy
    # The wheel and mopt-rs convert Hartree to eV by constants that differ in the ninth digit.
    assert abs(here - ground) < 2e-6
    for k in (1, 2):
        assert abs(calc.evaluate_structure(structure(state=k)).energy - here - td[k - 1]) < 1e-7
    told = calc.excitation_energies(structure())
    assert told is not None and len(told) >= 4
    assert np.allclose(told[:4], td, atol=1e-6)
    triplet = gxtb_native.excitations(numbers, x, n_states=4, triplets=True)["energies"]
    e = calculator(td_spin="triplet").evaluate_structure(structure(state=1)).energy
    assert abs(e - here - triplet[0]) < 1e-7

    # S0 of MRSF is not the ground state of g-xTB; both channels have one reference.
    spin_flip = gxtb_native.mrsf(numbers, x, n_states=3, gradient_state="S0")
    calc = calculator(td_method="mrsf")
    s0 = calc.evaluate_structure(structure()).energy
    assert abs(s0 - spin_flip["gradient"]["energy"]) < 2e-6
    assert abs(s0 - ground) > 1e-4
    omega = {
        (c, r): w
        for c, r, w in zip(spin_flip["channel"], spin_flip["root"], spin_flip["omega"], strict=True)
    }
    s1 = calc.evaluate_structure(structure(state=1)).energy
    assert abs((s1 - s0) - (omega["singlet", 1] - omega["singlet", 0])) < 1e-7
    t0 = calc.evaluate_structure(structure(multiplicity=3)).energy
    assert abs((t0 - s0) - (omega["triplet", 0] - omega["singlet", 0])) < 1e-7


@needs_wheel
def test_the_hessian_of_a_state_is_analytic_where_the_wheel_has_it() -> None:
    calc = calculator()
    s = structure(state=1)
    found = calc.evaluate_structure(s, need_hessian=True)
    assert found.hessian is not None
    h = np.asarray(found.hessian).reshape(12, 12)
    assert np.allclose(h, h.T, atol=1e-10)
    rng = np.random.default_rng(2)
    v = rng.standard_normal(12)
    v /= np.linalg.norm(v)
    g = []
    for sign in (1.0, -1.0):
        moved = Structure.build(
            list(s.symbols),
            (s.positions_bohr + sign * 1e-3 * v.reshape(-1, 3)).ravel(),
            excited_state=1,
        )
        g.append(np.asarray(calc.evaluate_structure(moved).gradient).ravel())
    assert np.max(np.abs((g[0] - g[1]) / 2e-3 - h @ v)) < 1e-4
    # A higher triplet of a closed shell has none: differences, and the run log says so.
    calc = calculator(td_spin="triplet")
    found = calc.evaluate_structure(structure(state=2), need_hessian=True)
    assert found.hessian is not None
    assert any("differences" in line for line in found.notes), found.notes


@needs_wheel
def test_what_is_not_there_is_refused() -> None:
    with pytest.raises(ValueError, match="td_method"):
        profile_engine("gxtb_rs", options={"td_method": "tddft"})
    with pytest.raises(ValueError, match="-es N"):
        profile_engine("gxtb_rs", options={"excited_state": 1})
    with pytest.raises(ValueError, match="td_method=mrsf"):
        profile_engine("gxtb_rs", options={"mrsf_kernel": "exchange"})
    with pytest.raises(ValueError, match="multiplicity of the molecule"):
        profile_engine("gxtb_rs", options={"td_method": "mrsf", "td_spin": "triplet"})
    with pytest.raises(CalculatorError, match="multiplicity 2"):
        calculator(td_method="mrsf").evaluate_structure(structure(charge=1, multiplicity=2))
    with pytest.raises(CalculatorError, match="closed shells"):
        calculator(td_spin="triplet").evaluate_structure(
            structure(state=1, charge=1, multiplicity=2)
        )
    with pytest.raises(CalculatorError, match="state 89 not converged|excited states of this kind"):
        calculator().evaluate_structure(
            structure((["H", "H"], [[0, 0, 0], [0, 0, 0.75]]), state=90)
        )


@needs_wheel
def test_a_state_is_recognized_at_a_neighbouring_structure() -> None:
    calc = calculator()
    here = calc.state_characters(structure(), 4)
    assert here is not None
    c = here["orbitals"]
    assert np.allclose(c.T @ c, np.eye(c.shape[0]), atol=1e-9)
    assert np.allclose(np.linalg.norm(here["amplitudes"], axis=0), 1.0)
    moved = (FORMALDEHYDE[0], FORMALDEHYDE[1] + 0.01 * np.eye(4, 3))
    there = calc.state_characters(structure(moved), 4)
    n, occupied = c.shape[0], here["occupied"]
    overlap = c.T @ there["orbitals"]
    x = there["amplitudes"].T.reshape(-1, occupied, n - occupied)
    carried = np.einsum(
        "ij,kjb,ab->kia", overlap[:occupied, :occupied], x, overlap[occupied:, occupied:]
    )
    products = here["amplitudes"].T @ carried.reshape(carried.shape[0], -1).T
    assert np.all(np.diag(products) ** 2 > 0.9), products
    # Nothing to compare: said, not guessed.
    assert calculator(td_method="mrsf").state_characters(structure(), 2) is None


def run(arguments: list[str]) -> int:
    code: int = _core.run_cli(arguments[0], arguments[1:])
    return code


def results_of(where: Path, pattern: str) -> Path:
    found = sorted(where.rglob(pattern))
    assert found, sorted(str(p) for p in where.rglob("*"))
    return found[-1]


def write_xyz(path: Path, molecule: tuple[list[str], Any]) -> Path:
    rows = [f"{s} {x[0]:.8f} {x[1]:.8f} {x[2]:.8f}" for s, x in zip(*molecule, strict=True)]
    path.write_text(f"{len(rows)}\n\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


@needs_wheel
def test_an_optimization_on_an_excited_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    start = write_xyz(tmp_path / "h2co.xyz", FORMALDEHYDE)
    assert run(["optmain", str(start), "-os", "gxtb_rs", "-es", "1", "-es_follow"]) == 0
    table = results_of(tmp_path, "excitations.txt").read_text(encoding="utf-8")
    assert len(table.splitlines()) >= 6
    log = results_of(tmp_path, "*.log").read_text(encoding="utf-8")
    assert "Electronic state: 1" in log
    end = results_of(tmp_path, "*_optimized.xyz")
    rows = [line.split() for line in end.read_text(encoding="utf-8").splitlines()[2:6]]
    x = np.array([[float(v) for v in row[1:4]] for row in rows])
    # The n to pi* state has the longer C-O bond (1.21 Angstrom in the ground state).
    assert np.linalg.norm(x[1] - x[0]) > 1.25
    g = calculator().evaluate_structure(structure(([row[0] for row in rows], x), state=1)).gradient
    assert np.max(np.abs(np.asarray(g))) < 1e-3


def test_the_orbitals_of_a_molden_file() -> None:
    text = (
        "[Molden Format]\n[MO]\n Sym= A\n Ene= -0.5\n Spin= Alpha\n Occup= 2.0\n"
        "    1   0.5\n    2   0.25\n Sym= A\n Ene= 0.1D+00\n Spin= Alpha\n Occup= 0.0\n"
        "    1   -1.0\n"
    ).replace("0.1D+00", "0.1")
    c, energies, occupations = read_molden_orbitals(text)
    assert c.tolist() == [[0.5, -1.0], [0.25, 0.0]]
    assert energies.tolist() == [-0.5, 0.1] and occupations.tolist() == [2.0, 0.0]
    with pytest.raises(ValueError, match="alpha and beta"):
        read_molden_orbitals(text.replace("Spin= Alpha", "Spin= Beta"))
    with pytest.raises(ValueError, match="no orbitals"):
        read_molden_orbitals("[Molden Format]\n")
    assert HARTREE_TO_EV > 27.2


@needs_wheel
def test_a_solvent_is_in_the_energy_and_in_its_gradient() -> None:
    """``-cpcm`` with a name and with a dielectric constant, and ``-alpb``."""
    from mopt_rs.calculators import CalculatorOptions

    ion = structure(charge=1, multiplicity=2)
    gas = calculator().evaluate_structure(ion).energy
    energy = {}
    for kind, solvent in (
        ("cpcm", "water"),
        ("cpcm", "78.355"),
        ("cpcm", "dichloromethane"),
        ("alpb", "water"),
    ):
        calc = create("gxtb_rs", CalculatorOptions(solvation=(kind, solvent)))
        assert "solvent: " in calc.engine.describe(), (kind, solvent)
        energy[kind, solvent] = calc.evaluate_structure(ion).energy
        assert (gas - energy[kind, solvent]) * HARTREE_TO_EV > 1.0, (kind, solvent)
        assert largest_error(calc, ion) < 5e-5, (kind, solvent)
    # The name and the constant are one solvent; a less polar one holds the ion less.
    named, constant = energy["cpcm", "water"], energy["cpcm", "78.355"]
    assert abs(named - constant) * HARTREE_TO_EV < 0.01
    assert named < energy["cpcm", "dichloromethane"]


@pytest.mark.parametrize("name", ["gxtb", "gfn1xtb", "ase:ase.calculators.lj:LennardJones"])
def test_a_solvent_is_not_ignored(name: str) -> None:
    from mopt_rs.calculators import CalculatorOptions

    with pytest.raises(Exception, match="gxtb_rs"):
        create(name, CalculatorOptions(solvation=("cpcm", "water")))


@needs_wheel
def test_an_unconverged_field_says_what_to_try() -> None:
    with pytest.raises(CalculatorError, match="mixer=gdm"):
        calculator(scf_max_cycles=1).evaluate_structure(structure())
    # Not to somebody who has chosen the mixer.
    with pytest.raises(CalculatorError) as e:
        calculator(scf_max_cycles=1, mixer="cdiis").evaluate_structure(structure())
    assert "mixer=gdm" not in str(e.value)


@needs_wheel
def test_third_derivatives_are_the_slopes_of_the_hessian() -> None:
    """The third derivatives of the package along displacements ``u``, ``v``, ``w`` against
    differences of its Hessian, in the units of mopt-rs."""
    calc = calculator()
    symbols = ["O", "H", "H"]
    s = Structure.build(symbols, [[0.0, 0.0, 0.22], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]])
    rng = np.random.default_rng(3)
    patterns = rng.normal(size=(2, 3, 3))
    triples = [(0, 0, 0), (0, 0, 1), (0, 1, 1)]
    found = calc.cubic_contractions(s, patterns, triples)
    if found is None:
        pytest.skip("this version of the package has no third derivatives")
    h = 5e-3
    for (a, b, c), value in zip(triples, found, strict=True):
        ends = []
        for sign in (1.0, -1.0):
            moved = Structure.build(symbols, s.positions_bohr + sign * h * patterns[c])
            hessian = calc.evaluate_structure(moved, need_hessian=True).hessian
            ends.append(patterns[a].ravel() @ hessian @ patterns[b].ravel())
        numeric = (ends[0] - ends[1]) / (2.0 * h)
        assert value == pytest.approx(numeric, rel=2e-2, abs=2e-3), (a, b, c)
    with pytest.raises(CalculatorError, match="not there"):
        calc.cubic_contractions(s, patterns, [(0, 0, 5)])
