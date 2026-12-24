"""The functions of 2.4.0 for Python: ``mopt_rs.chem`` (the chemistry layer through
``_core.chem_call``), ``mopt_rs.bde`` and ``mopt_rs.descriptors`` (the commands, their tables as
objects), with the built-in engines only.

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from mopt_rs import chem
from mopt_rs.bde import bond_dissociation_energies
from mopt_rs.descriptors import descriptors


def _hydroxyl_hydrogen(s: chem.Structure) -> int:
    o = s.elements.index("O")
    hydrogens = [i for i, e in enumerate(s.elements) if e == "H"]
    return min(hydrogens, key=lambda i: math.dist(s.coords[i], s.coords[o]))


def test_ethanol_from_smiles_is_edited_relaxed_and_described() -> None:
    """Ethanol from its SMILES (9 atoms, UFF energy), back to the same SMILES from the
    structure and from the perceived geometry, its hydroxyl hydrogen replaced by a methyl group
    (methoxyethane, 12 atoms), relaxed with UFF, and described."""
    ethanol = chem.from_smiles("CCO")
    assert sorted(ethanol.elements) == sorted(["C", "C", "O"] + ["H"] * 6)
    assert ethanol.energy is not None and ethanol.charge == 0
    smiles = chem.to_smiles(ethanol)
    assert chem.to_smiles(chem.perceive(ethanol.elements, ethanol.coords)) == smiles
    ether = chem.edit(ethanol, "replace", target=[_hydroxyl_hydrogen(ethanol)], fragment="methyl")
    assert len(ether.coords) == 12
    assert chem.to_smiles(ether) == chem.to_smiles(chem.from_smiles("CCOC"))
    relaxed = chem.relax(ether)
    assert relaxed.extra["converged"] and relaxed.energy is not None
    assert "methyl" in chem.fragments()
    graph = chem.graph_descriptors("CCO")
    assert graph["formula"] == "C2H6O" and graph["hbond_donors"] == 1
    assert -1.0 < graph["logp"] < 1.0
    assert chem.graph_descriptors(ethanol)["formula"] == "C2H6O"
    geometry = chem.geometry_descriptors(ethanol)
    assert isinstance(geometry, dict) and len(geometry) > 3
    assert ethanol.xyz().startswith("9\n")


def test_chem_refuses_with_the_reason_and_draws_a_spectrum(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="embed"):
        chem.from_smiles("C1CC")
    s = chem.spectrum([1000.0, 1700.0], [1.0, 2.0], width=10.0, points=500)
    assert len(s["x"]) == len(s["y"]) == 500
    assert max(s["y"]) > 0.0 and "svg" in s and "csv" in s
    path = chem.from_smiles("O").write(tmp_path / "water.xyz")
    assert path.read_text(encoding="utf-8").splitlines()[1] == "0 1"


def test_bond_dissociation_energy_of_hydrogen(tmp_path: Path) -> None:
    """``run_bde`` of H2 with g-xTB as objects: one bond, two hydrogen atoms (doublets), dH
    near 102 kcal/mol (104.2 measured)."""
    h2 = tmp_path / "h2.xyz"
    h2.write_text("2\n0 1\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
    r = bond_dissociation_energies(h2, "gxtb", directory=tmp_path / "bde")
    assert len(r.bonds) == 1
    line = r.bonds[0]
    assert line.bond == (0, 1) and line.cleavage == "homolytic"
    assert all(f.formula == "H" and f.multiplicity == 2 for f in line.fragments)
    assert 98.0 < line.dh_kcal_mol < 106.0, line
    assert r.species[0].label == "AB" and (r.directory / "bde_report.html").exists()


def test_descriptors_of_water_with_gxtb(tmp_path: Path) -> None:
    """``run_descriptors`` of water with g-xTB as objects: HOMO below LUMO, three atoms with
    charges that sum to zero, and the Koopmans IP of ``-desc reactivity`` equal to -HOMO."""
    water = tmp_path / "water.xyz"
    water.write_text(
        "3\n0 1\nO 0.0 0.0 0.117\nH 0.0 0.757 -0.469\nH 0.0 -0.757 -0.469\n", encoding="utf-8"
    )
    d = descriptors(water, "gxtb", desc=["reactivity"], directory=tmp_path / "desc")
    assert d.global_values["homo"] < d.global_values["lumo"]
    assert [a["element"] for a in d.atoms] == ["O", "H", "H"]
    assert abs(sum(a["mulliken"] for a in d.atoms)) < 1e-6
    ev = 27.211386245988
    assert abs(d.value("koopmans_ip") + d.global_values["homo"] * ev) < 1e-6
    assert d.directory.name.startswith("water_DESC_")


def test_a_second_run_into_the_same_directory_gives_its_own_notes(tmp_path: Path) -> None:
    """O2 with g-xTB twice into one directory: the log is appended to, and each result has the
    one note of its own run (the O atoms taken as triplets), with structure files that exist."""
    o2 = tmp_path / "o2.xyz"
    o2.write_text("2\n0 3\nO 0 0 0\nO 0 0 1.21\n", encoding="utf-8")
    for _ in range(2):
        r = bond_dissociation_energies(o2, "gxtb", directory=tmp_path / "bde")
        assert len(r.bonds) == 1 and r.bonds[0].fragments[0].multiplicity == 3
        assert len(r.notes) == 1 and "multiplicity 3" in r.notes[0], r.notes
        assert all(s.file.exists() for s in r.species)


def test_the_uff_energy_and_single_descriptors_of_benzene() -> None:
    benzene = chem.from_smiles("c1ccccc1")
    parts = chem.uff_energy(benzene)
    assert parts["energy"] == pytest.approx(sum(parts["components"].values()))
    # A stretched bond costs energy.
    stretched = [list(p) for p in benzene.coords]
    stretched[0] = [x * 1.1 for x in stretched[0]]
    moved = chem.Structure(molecule=benzene.molecule, coords=stretched)
    assert chem.uff_energy(moved)["energy"] > parts["energy"] + 1.0
    ring = [i for i, e in enumerate(benzene.elements) if e == "C"]
    assert len(ring) == 6
    flat = chem.descriptor("ring_planarity", benzene, groups=[ring])
    assert flat == pytest.approx([0.0], abs=1e-3)
    bent = [list(p) for p in benzene.coords]
    bent[ring[0]][2] += 0.3
    given = chem.descriptor("ring_planarity", elements=benzene.elements, coords=bent, groups=[ring])
    assert given[0] > 0.05
    with pytest.raises(ValueError, match="give a structure"):
        chem.descriptor("ring_planarity", groups=[ring])


H2_MOLDEN = """[Molden Format]
[Atoms] AU
H 1 1 0.0 0.0 0.0
H 2 1 0.0 0.0 1.4
[GTO]
1 0
 s 3 1.0
 3.42525091 0.15432897
 0.62391373 0.53532814
 0.16885540 0.44463454

2 0
 s 3 1.0
 3.42525091 0.15432897
 0.62391373 0.53532814
 0.16885540 0.44463454

[MO]
 Ene= -0.58
 Spin= Alpha
 Occup= 2.0
 1 0.548934
 2 0.548934
 Ene= 0.67
 Spin= Alpha
 Occup= 0.0
 1 1.211464
 2 -1.211464
"""


def test_files_of_other_programs(tmp_path: Path) -> None:
    molden = tmp_path / "h2.molden"
    molden.write_text(H2_MOLDEN, encoding="utf-8")
    frame = chem.read_wavefunction(molden)["frames"][0]
    assert frame["elements"] == ["H", "H"] and frame["n_ao"] == 2
    # One electron pair shared by the two atoms: a single bond, no charges, no dipole.
    found = frame["properties"]
    assert found["mayer"][0][2] == pytest.approx(1.0, abs=1e-3)
    assert found["mulliken"] == pytest.approx([0.0, 0.0], abs=1e-3)
    assert found["dipole_debye"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-3)
    assert "properties" not in chem.read_wavefunction(molden, properties=False)["frames"][0]
    assert chem.read_file(molden)["kind"] == "wavefunction"
    # The stretch of H2 with a force constant of 0.36 Hartree/Bohr^2.
    k = 0.36
    rows = [[0.0] * 6 for _ in range(6)]
    rows[2][2] = rows[5][5] = k
    rows[2][5] = rows[5][2] = -k
    text = "\n".join(" ".join(f"{v:.10f}" for v in row) for row in rows)
    hessian = tmp_path / "hessian"
    hessian.write_text(f"$hessian\n{text}\n", encoding="utf-8")
    modes = chem.modes_from_hessian(hessian, ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    reduced_mass = 0.5 * 1.008 * 1822.888486
    assert modes["wavenumbers"] == pytest.approx(
        [math.sqrt(k / reduced_mass) * 219474.6314], rel=1e-3
    )
    cell = tmp_path / "POSCAR"
    cell.write_text(
        "salt\n1.0\n5.64 0 0\n0 5.64 0\n0 0 5.64\nNa Cl\n1 1\nDirect\n0 0 0\n0.5 0.5 0.5\n",
        encoding="utf-8",
    )
    crystal = chem.read_file(cell)
    assert crystal["cell"][0] == [5.64, 0, 0]
    assert crystal["frames"][0]["coords"][1] == pytest.approx([2.82, 2.82, 2.82])
