"""Bond dissociation energies from Python: ``run_bde`` run on a structure, its tables read back
as objects.

    >>> from mopt_rs.bde import bond_dissociation_energies
    >>> r = bond_dissociation_energies("ethanol.xyz", calculator="gxtb")
    >>> [(b.bond, round(b.dh_kcal_mol, 1)) for b in r.bonds]

The run directory (``directory``, a new temporary one unless given) keeps every file of the
command (``bde.csv``, ``species.csv``, ``bde_report.html``, the optimizations and analyses).

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import csv
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from mopt_rs import _core

__all__ = [
    "BdeResult",
    "BdeSpecies",
    "BondEnergy",
    "bond_dissociation_energies",
    "read_bde_directory",
]


@dataclass(frozen=True)
class BdeSpecies:
    """A species of a run: the molecule (``AB``) or a fragment (``F1``, ...), with its state,
    its energies (Hartree) and its structure file."""

    label: str
    formula: str
    charge: int
    multiplicity: int
    energy: float
    zero_point: float
    enthalpy: float
    gibbs: float
    imaginary_modes: int
    converged: bool
    file: Path


@dataclass(frozen=True)
class BondEnergy:
    """One line of ``bde.csv``: the bond (atoms from 0), the bonds equivalent to it, the
    cleavage, the two fragments, and ``De``, ``D0``, ``dH(T)``, ``dG(T)`` in kcal/mol."""

    bond: tuple[int, int]
    equivalent: tuple[tuple[int, int], ...]
    cleavage: str
    fragments: tuple[BdeSpecies, BdeSpecies]
    de_kcal_mol: float
    d0_kcal_mol: float
    dh_kcal_mol: float
    dg_kcal_mol: float


@dataclass(frozen=True)
class BdeResult:
    """The result of a run: the lines, the species (the molecule first), the notes of the run
    (bonds and cleavages left out, saddle points left, spins chosen), and the run directory."""

    bonds: list[BondEnergy]
    species: list[BdeSpecies]
    notes: list[str]
    directory: Path


def _bond(text: str) -> tuple[int, int]:
    """``C1-H2`` as the atoms (0, 1)."""
    a, b = text.split("-")
    return (
        int("".join(c for c in a if c.isdigit())) - 1,
        int("".join(c for c in b if c.isdigit())) - 1,
    )


def _species(row: dict[str, str]) -> BdeSpecies:
    return BdeSpecies(
        label=row["species"],
        formula=row["formula"],
        charge=int(row["charge"]),
        multiplicity=int(row["multiplicity"]),
        energy=float(row["energy_hartree"]),
        zero_point=float(row["zero_point_hartree"]),
        enthalpy=float(row["enthalpy_hartree"]),
        gibbs=float(row["gibbs_hartree"]),
        imaginary_modes=int(row["imaginary_modes"]),
        converged=row["converged"] == "true",
        file=Path(row["file"]),  # relative to the run directory
    )


def read_bde_directory(directory: str | Path) -> BdeResult:
    """The tables of a finished ``run_bde`` directory as a :class:`BdeResult`."""
    d = Path(directory)
    with (d / "species.csv").open(encoding="utf-8") as f:
        species = [_species(r) for r in csv.DictReader(f)]
    # The structure files: relative to the run directory (as written from 2.4.0).
    species = [s if s.file.is_absolute() else replace(s, file=d / s.file) for s in species]
    by_label = {s.label: s for s in species}
    lines = []
    with (d / "bde.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lines.append(
                BondEnergy(
                    bond=_bond(r["bond"]),
                    equivalent=tuple(_bond(b) for b in r["equivalent_bonds"].split()),
                    cleavage=r["cleavage"],
                    fragments=(by_label[r["fragment_1"]], by_label[r["fragment_2"]]),
                    de_kcal_mol=float(r["De_kcal_mol"]),
                    d0_kcal_mol=float(r["D0_kcal_mol"]),
                    dh_kcal_mol=float(r["dH_kcal_mol"]),
                    dg_kcal_mol=float(r["dG_kcal_mol"]),
                )
            )
    notes = []
    log = d / "mopt.log"
    if log.exists():
        text = log.read_text(encoding="utf-8", errors="replace").splitlines()
        # The log is appended to: the notes of the last run, after its first line.
        starts = [
            k
            for k, line in enumerate(text)
            if line.startswith("run_bde: ") and " bond(s) of " in line
        ]
        head = "Warning: run_bde: "
        for line in text[starts[-1] if starts else 0 :]:
            if line.startswith(head):
                notes.append(line[len(head) :].rstrip("."))
    return BdeResult(bonds=lines, species=species, notes=notes, directory=d)


def bond_dissociation_energies(
    structure: str | Path,
    calculator: str | None = "gxtb",
    *,
    bonds: Sequence[tuple[int, int]] | None = None,
    heterolytic: bool = False,
    fragment_spin: str = "ground",
    options: Sequence[str] = (),
    directory: str | Path | None = None,
) -> BdeResult:
    """Run ``run_bde`` on the structure file ``structure`` (xyz; its line ``charge
    multiplicity`` gives the state) and read its tables.

    ``calculator`` is the name of ``-os`` (``None``: give the calculator in ``options``, as
    ``["-pyscf", ...]``); ``bonds`` are pairs of atoms from 0 (``None``: every bond of the bond
    graph); ``options`` are further options of ``optmain`` and the thermochemistry
    (``["-temp", "350"]``). Raises ``RuntimeError`` when the command fails."""
    out = Path(directory) if directory is not None else Path(tempfile.mkdtemp(prefix="mopt_bde_"))
    args = [str(Path(structure).resolve())]
    if calculator is not None:
        args += ["-os", calculator]
    if bonds is not None:
        args += ["-bonds", *(f"{a + 1}-{b + 1}" for a, b in bonds)]
    if heterolytic:
        args.append("-heterolytic")
    args += ["-fragment_spin", fragment_spin, *options, "-o", str(out.resolve())]
    code = _core.run_cli("run_bde", args)
    if code != 0:
        raise RuntimeError(f"run_bde ended with exit code {code} (the run directory: {out})")
    return read_bde_directory(out)
