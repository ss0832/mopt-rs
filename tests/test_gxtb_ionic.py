"""The ionic-core models of excited states of g-xTB through ``gxtb-rs-python`` (``-os gxtb_rs``,
``td_method=extended-tda|extended-rpa|ionic``).

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pytest

from mopt_rs.calculators import CalculatorOptions, Structure, create
from mopt_rs.calculators.profiles import profile_engine

needs_wheel = pytest.mark.skipif(
    importlib.util.find_spec("gxtb_rs") is None, reason="the package gxtb-rs-python is missing"
)

HYDROGEN = [0.0, 0.0, -0.7, 0.0, 0.0, 0.7]


def structure(state: int = 0, x: list[float] | None = None) -> Structure:
    return Structure.build(["H", "H"], x or HYDROGEN, excited_state=state)


def calculator(**options: Any) -> Any:
    return create("gxtb_rs", CalculatorOptions(extra=options))


@needs_wheel
@pytest.mark.parametrize("method", ["extended-tda", "extended-rpa"])
def test_the_extended_states_are_those_of_the_package(method: str) -> None:
    from gxtb_rs import gxtb_native

    x = np.array(HYDROGEN).reshape(2, 3)
    options = {"shells": 1, "largest_exponent": 0.12, "max_l": 1}
    kind = method.removeprefix("extended-")
    want = gxtb_native.extended_excitations([1, 1], x, n_states=4, method=kind, **options)
    calc = calculator(td_method=method)
    ground = calc.evaluate_structure(structure()).energy
    assert abs(ground - want["ground_energy_hartree"]) < 1e-6
    first = calc.evaluate_structure(structure(state=1))
    assert abs(first.energy - ground - want["excitation_energies_hartree"][0]) < 1e-5
    # The gradient of the ground and the first state against differences of the energy.
    for state in (0, 1):
        g = np.asarray(calc.evaluate_structure(structure(state=state)).gradient).ravel()
        step = 1e-3
        for dof in (2, 5):
            e = []
            for sign in (1.0, -1.0):
                moved = list(HYDROGEN)
                moved[dof] += sign * step
                e.append(
                    calc.evaluate_structure(structure(state, moved), need_gradient=False).energy
                )
            assert abs((e[0] - e[1]) / (2 * step) - g[dof]) < 2e-5, (state, dof)
    told = calc.excitation_energies(structure())
    assert told is not None and abs(told[0] - want["excitation_energies_hartree"][0]) < 1e-7


@needs_wheel
def test_the_attachments_of_the_ionic_core() -> None:
    from gxtb_rs import gxtb_native

    options = {"shells": 2, "largest_exponent": 0.12, "max_l": 1}
    x = np.array(HYDROGEN).reshape(2, 3)
    want = gxtb_native.ionic_parent_excitations([1, 1], x, n_states=4, **options)
    calc = calculator(td_method="ionic", ionic_shells=2)
    ground = calc.evaluate_structure(structure()).energy
    first = calc.evaluate_structure(structure(state=1))
    assert abs(first.energy - ground - want["excitation_energies_hartree"][0]) < 1e-5
    g = np.asarray(first.gradient).ravel()
    for dof in (2, 5):
        e = []
        for sign in (1.0, -1.0):
            moved = list(HYDROGEN)
            moved[dof] += sign * 1e-3
            e.append(calc.evaluate_structure(structure(1, moved), need_gradient=False).energy)
        assert abs((e[0] - e[1]) / 2e-3 - g[dof]) < 5e-4, dof
    told = calc.excitation_energies(structure())
    assert told is not None and abs(told[0] - want["excitation_energies_hartree"][0]) < 1e-7


@needs_wheel
def test_what_the_ionic_methods_refuse() -> None:
    with pytest.raises(ValueError, match="td_spin"):
        profile_engine("gxtb_rs", options={"td_method": "ionic", "td_spin": "triplet"})
    with pytest.raises(ValueError, match="ionic_multiplicity"):
        profile_engine("gxtb_rs", options={"ionic_multiplicity": 2})
    assert calculator(td_method="extended-tda").state_characters(structure(), 2) is None


@needs_wheel
def test_the_settings_of_the_diffuse_shells_reach_the_package() -> None:
    one = calculator(td_method="extended-tda", ionic_shells=1)
    more = calculator(td_method="extended-tda", ionic_shells=2, ionic_exponent=0.2)
    energies = [
        c.evaluate_structure(structure(state=1), need_gradient=False).energy for c in (one, more)
    ]
    assert abs(energies[0] - energies[1]) > 1e-6
