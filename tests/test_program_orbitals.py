"""The orbitals of a program run through ASE, read after every calculation
(``-calc_opt orbital_reader=...``, :mod:`mopt_rs.calculators.program_orbitals`).

The model program is PySCF behind an ASE calculator that writes a Molden file into its
directory after every calculation, as a program would. ``run_descriptors`` with the reader gives
the Mulliken and Loewdin charges of PySCF itself, the Fukui functions from the ions, and with
``-desc_gradients`` the central differences of the dipole (each displaced structure read again).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mopt_rs import _core
from mopt_rs.calculators import program_orbitals

HAVE = importlib.util.find_spec("pyscf") is not None and importlib.util.find_spec("ase") is not None
needs = pytest.mark.skipif(not HAVE, reason="PySCF and ASE are needed")

WATER = "3\nwater\nO 0.0 0.0 0.117\nH 0.0 0.757 -0.469\nH 0.0 -0.757 -0.469\n"

if HAVE:
    from ase.calculators.calculator import Calculator, all_changes
    from ase.units import Bohr, Hartree

    class PySCFMolden(Calculator):  # type: ignore[misc]
        """HF/STO-3G by PySCF, energy and forces, and a Molden file of the orbitals."""

        implemented_properties = ["energy", "forces"]

        def __init__(self, charge: int = 0, multiplicity: int = 1, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.charge = charge
            self.multiplicity = multiplicity

        def calculate(
            self,
            atoms: Any = None,
            properties: Any = ("energy",),
            system_changes: Any = all_changes,
        ) -> None:
            super().calculate(atoms, properties, system_changes)
            from pyscf import gto, scf
            from pyscf.tools import molden

            symbols = self.atoms.get_chemical_symbols()
            positions = self.atoms.get_positions()
            mol = gto.M(
                atom=[(s, tuple(p)) for s, p in zip(symbols, positions, strict=True)],
                unit="Angstrom",
                basis="sto-3g",
                charge=self.charge,
                spin=self.multiplicity - 1,
                verbose=0,
            )
            mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
            mf.conv_tol = 1e-11
            energy = mf.kernel()
            gradient = mf.nuc_grad_method().kernel()
            directory = Path(self.directory)
            directory.mkdir(parents=True, exist_ok=True)
            molden.from_scf(mf, str(directory / "orbitals.molden"))
            self.results = {
                "energy": energy * Hartree,
                "forces": -np.asarray(gradient) * Hartree / Bohr,
            }


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_the_readers_resolve(tmp_path: Path) -> None:
    reader = program_orbitals.resolve("molden:*.molden")
    assert isinstance(reader, program_orbitals.FileReader)
    with pytest.raises(ValueError, match="pattern"):
        program_orbitals.resolve("fchk:")

    class Calc:
        directory = str(tmp_path)

    with pytest.raises(FileNotFoundError):
        reader(Calc(), None)
    (tmp_path / "a.molden").write_text("[Molden Format]\n", encoding="utf-8")
    found = reader(Calc(), None)
    assert found["wavefunction"].startswith("[Molden Format]")
    assert found["name"].endswith("a.molden")
    assert program_orbitals.normalized(None) is None
    assert program_orbitals.normalized(tmp_path / "a.molden")["name"].endswith("a.molden")
    with pytest.raises(TypeError):
        program_orbitals.normalized(3)


@needs
def test_descriptors_of_a_program_through_ase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pyscf import gto, scf

    monkeypatch.chdir(tmp_path)
    (tmp_path / "h2o.xyz").write_text(WATER, encoding="utf-8")
    arguments = [
        "h2o.xyz",
        "-os",
        "ase:test_program_orbitals:PySCFMolden",
        "-calc_opt",
        f"directory={tmp_path / 'run'}",
        "orbital_reader=molden:*.molden",
        "-desc",
        "dipole",
        "-desc_gradients",
    ]
    assert _core.run_cli("run_descriptors", arguments) == 0
    run = next(tmp_path.glob("**/h2o_DESC_*"))
    atoms = _rows(run / "descriptors_atoms.csv")
    # PySCF directly.
    mol = gto.M(atom="O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    s = mol.intor("int1e_ovlp")
    _, mulliken = mf.mulliken_pop(mol, mf.make_rdm1(), s=s, verbose=0)
    w, u = np.linalg.eigh(s)
    root = (u * np.sqrt(w)) @ u.T
    pop = np.zeros(3)
    for mu, label in enumerate(mol.ao_labels(fmt=False)):
        pop[int(label[0])] += (root @ mf.make_rdm1() @ root)[mu, mu]
    loewdin = mol.atom_charges() - pop
    mine = np.array([float(a["mulliken"]) for a in atoms])
    assert np.abs(mine - mulliken).max() < 1e-6, (mine, mulliken)
    mine = np.array([float(a["lowdin"]) for a in atoms])
    assert np.abs(mine - loewdin).max() < 1e-6, (mine, loewdin)
    # The ions (UHF doublets through the same reader): Fukui functions of one electron each.
    for column in ("f_plus", "f_minus"):
        assert abs(sum(float(a[column]) for a in atoms) - 1.0) < 1e-6
    # The dipole from the basis of the file, and its gradient by central differences.
    rows = _rows(run / "descriptors_extended.csv")
    z = next(r for r in rows if r["name"] == "dipole" and r["component"] == "z")
    assert z["method"] == "density"
    expected = mf.dip_moment(unit="AU", verbose=0)[2]
    assert abs(float(z["value_au"]) - expected) < 1e-5, (z, expected)
    gradients = _rows(run / "descriptors_gradients.csv")
    dz = [g for g in gradients if g["name"] == "dipole" and g["component"] == "z"]
    assert len(dz) == 3 and all(g["method"] == "finite differences" for g in dz)
    # Translation leaves the dipole of a neutral molecule unchanged: the gradients sum to zero.
    total = sum(float(g["dz"]) for g in dz)
    assert abs(total) < 1e-4, dz
