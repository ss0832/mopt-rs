"""The functions of :mod:`mopt_rs.kinetics` on networks whose answers are known in closed form.

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mopt_rs._core", reason="the compiled package mopt_rs is not importable")

from mopt_rs import kinetics

HARTREE_J = 4.3597447222071e-18
BOLTZMANN_J = 1.380649e-23
HBAR = 1.054571817e-34
# One fast intermediate between two states (columns sum to zero; detailed balance).
RATES = np.array([[-1.0, 50.0, 0.0], [1.0, -60.0, 2.0], [0.0, 10.0, -2.0]])


def _network(folder: Path, energies: list[float], saddles: list[tuple[int, int, float]]) -> str:
    path = folder / "network.json"
    doc = {
        "nodes": [{"node_id": k, "energy_hartree": e} for k, e in enumerate(energies)],
        "edges": [
            {"edge_id": k, "node_id_1": a, "node_id_2": b, "ts_energy_hartree": e}
            for k, (a, b, e) in enumerate(saddles)
        ],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def _wavenumber_over_kt(wavenumber: float, temperature: float) -> float:
    return 1.438776877 * wavenumber / temperature


def test_a_contraction_keeps_the_sum_and_the_slow_rates() -> None:
    c = kinetics.contract(RATES, [1])
    p = [0.2, 0.3, 0.5]
    # The eliminated state is shared by the rates with which it goes on: 50 to 10.
    assert c.lump(p) == pytest.approx([0.2 + 0.3 * 50 / 60, 0.5 + 0.3 * 10 / 60])
    g = c.generator()
    assert g.sum(axis=0) == pytest.approx([0.0, 0.0], abs=1e-14)
    # The slow eigenvalue of the whole matrix, to first order in the ratio of the rates.
    slow = sorted(np.linalg.eigvals(RATES).real)[1]
    assert np.trace(g) == pytest.approx(slow, rel=2.0 / 60.0)
    order = kinetics.greedy_order(RATES)
    assert order[0][0] == 1 and order[0][1] == pytest.approx(60.0)


def test_scores_of_the_states() -> None:
    p0 = [1.0, 0.0, 0.0]
    values, vectors = np.linalg.eig(RATES)
    start = np.linalg.solve(vectors, p0)
    exact = (vectors @ (np.exp(values) * start)).real
    assert kinetics.scores(RATES, p0, 1.0) == pytest.approx(exact, rel=1e-6)
    # The time spent in every state until t = 1 s: together one second.
    spent = kinetics.scores(RATES, p0, 1.0, score="residence")
    assert spent.sum() == pytest.approx(1.0, rel=1e-3)
    assert spent[0] > exact[0]
    with pytest.raises(ValueError, match="score"):
        kinetics.scores(RATES, p0, 1.0, score="other")
    with pytest.raises(ValueError, match="square"):
        kinetics.scores([[1.0, 2.0]], p0, 1.0)


def test_derivatives_of_the_yields_of_two_states(tmp_path: Path) -> None:
    network = _network(tmp_path, [0.0, 0.001], [(0, 1, 0.03)])
    r = kinetics.derivatives(network, [1e-3, 1e4], temperature=300.0)
    kt = r.kt_hartree
    assert kt == pytest.approx(BOLTZMANN_J * 300.0 / HARTREE_J, rel=1e-6)
    p1 = 1.0 / (1.0 + math.exp(0.001 / kt))
    assert r.final_populations == pytest.approx([1.0 - p1, p1])
    index = {(kind, label): m for m, (kind, label, _, _) in enumerate(r.parameters)}
    slope = p1 * (1.0 - p1) / kt
    assert r.d_final[index["state_energy", "EQ1"]] == pytest.approx([slope, -slope])
    assert r.d_final[index["ln_k", "TS0"]] == pytest.approx([0.0, 0.0], abs=1e-12)
    # Long before the equilibrium the yield is proportional to the rate constant.
    assert r.rate_control("EQ1", 0) == {"TS0": pytest.approx(1.0, abs=1e-3)}
    assert r.rate_control("EQ1") == {"TS0": pytest.approx(0.0, abs=1e-6)}
    assert r.apparent_orders("EQ1") == {}


def test_a_bimolecular_step_has_the_order_one_and_its_binding_equilibrium(tmp_path: Path) -> None:
    network = _network(tmp_path, [0.0, -0.005], [(0, 1, 0.01)])
    notes = tmp_path / "annotations.json"
    doc = {
        "species": {"B": {"energy_hartree": 0.0}},
        "edges": {"TS0": {"partner": "B", "partner_free_state": "EQ0"}},
    }
    notes.write_text(json.dumps(doc), encoding="utf-8")
    given = {"B": 1e-3}
    r = kinetics.derivatives(
        network, [1e-9], annotations=str(notes), concentrations=given, temperature=300.0
    )
    assert r.apparent_orders("EQ1") == {"B": pytest.approx(1.0, abs=2e-2)}
    solutions = [
        kinetics.mass_action(
            network,
            [1.0],
            total_concentration=2e-3,
            concentrations=given,
            annotations=str(notes),
            temperature=300.0,
            solver=solver,
        )
        for solver in ("rosenbrock", "contract")
    ]
    for s in solutions:
        last = dict(zip(s.labels, s.concentrations[-1], strict=True))
        free_b = last["B"]
        # Both totals are kept, and the complex is in equilibrium with its parts.
        assert last["EQ0"] + last["EQ1"] == pytest.approx(2e-3)
        assert last["B"] + last["EQ1"] == pytest.approx(1e-3)
        constant = math.exp(0.005 * HARTREE_J / (BOLTZMANN_J * 300.0))
        assert last["EQ1"] / (last["EQ0"] * free_b) == pytest.approx(constant, rel=1e-3)
        yields = s.final_yields()
        assert yields["EQ0"] + yields["EQ1"] == pytest.approx(1.0)
        assert yields["B"] == pytest.approx(free_b / 1e-3)


def test_the_standard_state_and_the_corrections_for_tunnelling() -> None:
    assert kinetics.standard_state_shift() == pytest.approx(1.8943, abs=1e-4)
    at_one_atm = 101325.0 / (8.31446261815324 * 298.15) / 1000.0
    none = kinetics.standard_state_shift(standard_concentration=at_one_atm)
    assert none == pytest.approx(0.0, abs=1e-9)
    u = _wavenumber_over_kt(800.0, 400.0)

    def factor(name: str, wavenumber: float, temperature: float) -> float:
        out = kinetics.tunnelling(name, wavenumber, (0.03, 0.02), temperature)
        assert out is not None
        return out[0]

    assert factor("wigner", 800.0, 400.0) == pytest.approx(1.0 + u * u / 24.0, rel=1e-6)
    assert factor("bell", 800.0, 400.0) == pytest.approx(0.5 * u / math.sin(0.5 * u), rel=1e-6)
    # High barriers and a small quantum: every correction is that of Wigner.
    for name in ("bell", "eckart", "skodje_truhlar"):
        assert factor(name, 100.0, 400.0) == pytest.approx(factor("wigner", 100.0, 400.0), rel=1e-3)
    sides = [
        kinetics.tunnelling("bell", 1500.0, (0.03, 0.02), 200.0, bell_barrier=side)
        for side in ("forward", "reverse", "higher")
    ]
    kappas = [s[0] for s in sides if s is not None]
    assert len(kappas) == 3 and kappas[0] > kappas[1] == kappas[2]
    with pytest.raises(ValueError, match="unknown rate correction"):
        kinetics.tunnelling("other", 1500.0, (0.03, 0.02), 300.0)


def test_rate_constants_of_an_electron_transfer() -> None:
    lam, v, dg, t = 0.03, 2e-4, -0.005, 298.15
    kt = BOLTZMANN_J * t / HARTREE_J
    forward, backward, top = kinetics.transfer_rate("nonadiabatic", lam, v, dg, t)
    marcus = (lam + dg) ** 2 / (4.0 * lam)
    assert top == pytest.approx(marcus)
    expected = 2.0 * math.pi / (HBAR / HARTREE_J) * v * v / math.sqrt(4.0 * math.pi * lam * kt)
    assert forward == pytest.approx(expected * math.exp(-marcus / kt), rel=1e-6)
    for form in ("nonadiabatic", "adiabatic", "zhu_nakamura"):
        f, b, _ = kinetics.transfer_rate(form, lam, v, dg, t, 1500.0)
        assert b / f == pytest.approx(math.exp(dg / kt), rel=1e-6), form
    # Coupled ten times stronger: the top of the lower surface lies about the coupling below.
    _, _, lower = kinetics.transfer_rate("adiabatic", lam, 10.0 * v, dg, t)
    assert marcus - lower == pytest.approx(10.0 * v, rel=0.05)


def test_the_variational_factor_of_a_path() -> None:
    s = np.linspace(-1.0, 1.0, 41)
    energies = -0.01 * s * s
    same = kinetics.cvt_factor(s, energies, [[1000.0, 2000.0]] * 41)
    assert same == pytest.approx((1.0, 0.0, 0.0), abs=1e-9)
    # A mode that stiffens along the path moves the bottleneck towards it.
    f, at, shift = kinetics.cvt_factor(s, energies, [[1000.0 + 300.0 * x, 2000.0] for x in s])
    assert 0.0 < f < 1.0 and 0.0 < at < 0.2 and shift > 0.0
    kt = BOLTZMANN_J * 298.15 / HARTREE_J
    assert f == pytest.approx(math.exp(-shift / kt), rel=1e-9)


def test_the_command_writes_its_files(tmp_path: Path) -> None:
    network = _network(tmp_path, [0.0, 0.001], [(0, 1, 0.03)])
    out = tmp_path / "out"
    assert kinetics.run_kinetics(network, "--times", "1e-3", "--output-dir", str(out)) == 0
    assert (out / "populations.csv").is_file() and (out / "rates.csv").is_file()
    names = kinetics.part_names()
    assert "eyring" in names["theories"] and "bell" in names["corrections"]
    assert "propagate" in names["solvers"] and "mass_action" in names["models"]
