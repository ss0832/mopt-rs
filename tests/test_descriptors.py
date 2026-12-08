"""``run_descriptors`` with a Python engine: PySCF through the bridge of the package.

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

from mopt_rs import _core


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.skipif(importlib.util.find_spec("pyscf") is None, reason="PySCF not installed")
def test_descriptors_of_water_with_pyscf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """HF/STO-3G water: Mulliken and Loewdin charges that sum to zero with a negative oxygen,
    Fukui functions that sum to one electron, two O-H bonds near one, a positive IP and
    hardness from the single points of the cation and the anion (UHF), and no EEQ-BC charges
    (g-xTB's own), with the reason."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "h2o.xyz").write_text(
        "3\nwater\nO 0.0 0.0 0.117\nH 0.0 0.757 -0.469\nH 0.0 -0.757 -0.469\n",
        encoding="utf-8",
    )
    assert _core.run_cli("run_descriptors", ["h2o.xyz", "-func", "hf", "-bs", "sto-3g"]) == 0
    runs = list(tmp_path.glob("**/h2o_DESC_*"))
    assert len(runs) == 1
    run = runs[0]
    atoms = _rows(run / "descriptors_atoms.csv")
    assert [a["element"] for a in atoms] == ["O", "H", "H"]
    for column in ("mulliken", "lowdin"):
        q = [float(a[column]) for a in atoms]
        assert abs(sum(q)) < 1e-6, (column, q)
        assert q[0] < -0.1 and q[1] > 0.05, (column, q)
    for column in ("f_plus", "f_minus"):
        assert abs(sum(float(a[column]) for a in atoms) - 1.0) < 1e-6
    assert all(a["eeqbc"] == "" for a in atoms)
    found = {r["quantity"]: float(r["hartree"]) for r in _rows(run / "descriptors_global.csv")}
    assert found["ionization_potential"] > 0.2 and found["hardness"] > 0.0, found
    assert found["homo"] < found["lumo"]
    bonds = _rows(run / "descriptors_bonds.csv")
    oh = [b for b in bonds if {b["element_a"], b["element_b"]} == {"O", "H"}]
    assert len(oh) == 2
    assert all(0.7 < float(b["mayer"]) < 1.2 for b in oh), oh
    missing = (run / "descriptors_missing.txt").read_text(encoding="utf-8")
    assert missing.startswith("EEQ-BC charges") and len(missing.splitlines()) == 1


@pytest.mark.skipif(importlib.util.find_spec("pyscf") is None, reason="PySCF not installed")
def test_descriptors_of_the_molecule_from_the_orbitals_of_pyscf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The electronic descriptors of the molecule as a whole (2.4.0) with HF/STO-3G of PySCF,
    as with the built-in engines: the autocorrelation of lag 0 of the Loewdin charges is the
    sum of their squares, the charges of both signs sum to zero, the Koopmans IP is -HOMO,
    the softness 1/(IP - EA), both partial surface areas of formaldehyde are positive, and the
    MoRSE codes, BCUT and local softness of the Fukui functions are there."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ch2o.xyz").write_text(
        "4\n0 1\nC 0.0 0.0 -0.5280\nO 0.0 0.0 0.6770\nH 0.0 0.9370 -1.1150\nH 0.0 -0.9370 -1.1150\n",
        encoding="utf-8",
    )
    classes = [
        "electronic-autocorrelation",
        "electronic-bcut",
        "electronic-morse",
        "cpsa",
        "charge-statistics",
        "reactivity",
    ]
    args = ["ch2o.xyz", "-func", "hf", "-bs", "sto-3g", "-desc", *classes]
    assert _core.run_cli("run_descriptors", args) == 0
    runs = list(tmp_path.glob("**/ch2o_DESC_*"))
    assert len(runs) == 1
    run = runs[0]
    with (run / "descriptors_extended.csv").open(encoding="utf-8") as f:
        rows = [line.rstrip("\n").split(",") for line in f.readlines()[1:]]

    def value(name: str, component: str) -> float:
        for r in rows:
            if r[0] == name and r[2] == component:
                return float(r[3])
        raise AssertionError(f"{name} {component} missing")

    lowdin = [float(a["lowdin"]) for a in _rows(run / "descriptors_atoms.csv")]
    assert abs(value("ats_loewdin", "0") - sum(q * q for q in lowdin)) < 1e-8
    positive = value("charge_stats_loewdin", "positive")
    negative = value("charge_stats_loewdin", "negative")
    assert abs(positive + negative) < 1e-6, (positive, negative)
    found = {r["quantity"]: float(r["hartree"]) for r in _rows(run / "descriptors_global.csv")}
    ev = 27.211386245988
    assert abs(value("koopmans_ip", "") + found["homo"] * ev) < 1e-6
    ip, ea = found["ionization_potential"], found["electron_affinity"]
    assert abs(value("softness", "") - 1.0 / ((ip - ea) * ev)) < 1e-6
    assert value("ppsa1", "") > 0.0 and value("pnsa1", "") > 0.0
    assert sum(1 for r in rows if r[0] == "morse_loewdin") == 32
    assert sum(1 for r in rows if r[0] == "local_softness_plus") == 4
    for name in ("rpcg", "bcut_fukui_plus", "ats_fukui_minus"):
        assert any(r[0] == name for r in rows), name
