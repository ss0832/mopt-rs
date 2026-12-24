"""The chemistry layer of mopt-rs from Python: structures from SMILES, perception of a molecule
from coordinates, UFF, the structure edits, the descriptors of the graph and of the geometry,
the files of other programs, and spectra.

These are the operations the page of ``moledit`` runs in the browser (the crates ``mopt-chem``
and ``mopt-descriptors``), called through ``mopt_rs._core.chem_call`` with a JSON request.
Coordinates are in Angstrom, energies of UFF in kcal/mol, atom indices count from 0.

    >>> from mopt_rs import chem
    >>> ethanol = chem.from_smiles("CCO")
    >>> ether = chem.edit(ethanol, "replace", target=[8], fragment="methyl")
    >>> chem.to_smiles(ether)

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mopt_rs import _core

__all__ = [
    "Structure",
    "call",
    "descriptor",
    "edit",
    "fragments",
    "from_smiles",
    "geometry_descriptors",
    "graph_descriptors",
    "modes_from_hessian",
    "perceive",
    "read_file",
    "read_wavefunction",
    "relax",
    "spectrum",
    "to_smiles",
    "uff_energy",
]


def call(op: str, **arguments: Any) -> dict[str, Any]:
    """One request of the chemistry layer: ``op`` with its arguments (the table of
    ``mopt_wasm::api``); returns the results. Raises ``ValueError`` with the message of the
    layer when the request is refused."""
    answer: dict[str, Any] = json.loads(_core.chem_call(json.dumps({"op": op, **arguments})))
    if not answer.pop("ok", False):
        raise ValueError(f"{op}: {answer.get('error', 'refused')}")
    return answer


@dataclass
class Structure:
    """A molecule with its coordinates: the graph (``molecule``, the JSON form of mopt-chem with
    bonds, charges, handedness and double-bond configurations), the element symbols, the
    coordinates (Angstrom) and the UFF energy (kcal/mol) where it is known."""

    molecule: dict[str, Any]
    coords: list[list[float]]
    energy: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def elements(self) -> list[str]:
        """The element symbols, in the order of the atoms."""
        return [a["symbol"] for a in self.molecule["atoms"]]

    @property
    def charge(self) -> int:
        """The total of the formal charges."""
        return int(sum(a.get("charge", 0) for a in self.molecule["atoms"]))

    def xyz(self, comment: str = "") -> str:
        """The structure as the text of an xyz file (the comment line ``comment``)."""
        lines = [str(len(self.coords)), comment]
        for e, (x, y, z) in zip(self.elements, self.coords, strict=True):
            lines.append(f"{e} {x:.10f} {y:.10f} {z:.10f}")
        return "\n".join(lines) + "\n"

    def write(self, path: str | Path, comment: str | None = None) -> Path:
        """Write the structure as an xyz file; the comment line is ``charge multiplicity`` (the
        lowest multiplicity for the number of electrons) unless ``comment`` is given."""
        if comment is None:
            numbers = [int(a["z"]) for a in self.molecule["atoms"]]
            electrons = sum(numbers) - self.charge
            comment = f"{self.charge} {1 if electrons % 2 == 0 else 2}"
        p = Path(path)
        p.write_text(self.xyz(comment), encoding="utf-8")
        return p


def _structure(answer: dict[str, Any], molecule: dict[str, Any] | None = None) -> Structure:
    m = answer.get("molecule", molecule)
    if m is None:
        raise ValueError("the answer has no molecule")
    extra = {k: v for k, v in answer.items() if k not in ("molecule", "coords", "energy")}
    return Structure(molecule=m, coords=answer["coords"], energy=answer.get("energy"), extra=extra)


def from_smiles(smiles: str, *, seed: int = 0, relax: bool = True) -> Structure:
    """A 3D structure of ``smiles`` with its hydrogens as atoms, R/S and E/Z kept, relaxed with
    UFF unless ``relax`` is false; the same ``seed`` gives the same structure."""
    return _structure(call("embed", smiles=smiles, seed=seed, relax=relax))


def perceive(
    elements: Sequence[str | int], coords: Sequence[Sequence[float]], charge: int = 0
) -> Structure:
    """The molecule of a structure: bonds, bond orders, formal charges, aromaticity from the
    coordinates (Angstrom) and the total ``charge``."""
    rows = [list(map(float, p)) for p in coords]
    answer = call("perceive", elements=list(elements), coords=rows, charge=charge)
    return Structure(molecule=answer["molecule"], coords=rows)


def to_smiles(structure: Structure | dict[str, Any]) -> str:
    """The canonical SMILES of a structure or of a molecule (the JSON form)."""
    m = structure.molecule if isinstance(structure, Structure) else structure
    return str(call("write_smiles", molecule=m)["smiles"])


def uff_energy(structure: Structure) -> dict[str, Any]:
    """The UFF energy of a structure (kcal/mol), its components and the atom types."""
    return call("uff_energy", molecule=structure.molecule, coords=structure.coords)


def relax(
    structure: Structure,
    *,
    frozen: Sequence[int] = (),
    max_iterations: int = 2000,
    gradient_tolerance: float = 0.01,
) -> Structure:
    """The structure relaxed with UFF (L-BFGS); the atoms of ``frozen`` stay where they are.
    ``extra`` of the result has ``converged`` and ``iterations``."""
    answer = call(
        "relax",
        molecule=structure.molecule,
        coords=structure.coords,
        frozen=list(frozen),
        max_iterations=max_iterations,
        gradient_tolerance=gradient_tolerance,
    )
    return _structure(answer, structure.molecule)


def edit(structure: Structure, operation: str, **arguments: Any) -> Structure:
    """A structure edit of mopt-chem: ``replace`` (``target``, ``fragment``), ``delete``
    (``target``, ``caps``), ``insert`` (``left``, ``right``, ``fragment``), ``contract``
    (``target``, ``fragment``), ``resize`` (``target``, ``fragment``), ``excise`` (``target``,
    ``order``), ``ligand`` (``center``, ``remove``, ``add``, ``geometry``, ``vacant_sites``);
    ``options`` (a dict: ``relax``, ``frozen``, ``seed``, ...). A fragment is a name of
    :func:`fragments` or a SMILES with ports ``[*:1]``. ``extra`` of the result has
    ``old_to_new``, ``added``, ``converged`` and ``clash_score``."""
    answer = call(
        "edit",
        molecule=structure.molecule,
        coords=structure.coords,
        operation=operation,
        **arguments,
    )
    return _structure(answer)


def fragments() -> list[str]:
    """The names of the built-in fragments of the edits."""
    return list(call("fragments")["names"])


def graph_descriptors(structure: Structure | str) -> dict[str, Any]:
    """Formula, molecular weight, counts (heavy atoms, rings, aromatic rings, rotatable bonds,
    hydrogen-bond donors and acceptors), the fraction of sp3 carbons and Crippen's logP of a
    structure or a SMILES."""
    if isinstance(structure, str):
        return call("descriptors", smiles=structure)
    return call("descriptors", molecule=structure.molecule)


def geometry_descriptors(
    structure: Structure | None = None,
    *,
    elements: Sequence[str | int] | None = None,
    coords: Sequence[Sequence[float]] | None = None,
    charge: int = 0,
) -> dict[str, Any]:
    """The descriptors of the geometry of the page of ``moledit``: shape (radius of gyration,
    principal moments, asphericity), volume, solvent-accessible surface, logP, bonds, and the
    rings with HOMA, planarity and puckering."""
    if structure is not None:
        elements, coords, charge = structure.elements, structure.coords, structure.charge
    if elements is None or coords is None:
        raise ValueError("give a structure, or elements and coords")
    return call(
        "geometry_descriptors",
        elements=list(elements),
        coords=[list(map(float, p)) for p in coords],
        charge=charge,
    )


def descriptor(
    name: str,
    structure: Structure | None = None,
    *,
    elements: Sequence[str | int] | None = None,
    coords: Sequence[Sequence[float]] | None = None,
    groups: Sequence[Sequence[int]] = (),
) -> list[float]:
    """One descriptor of the crate ``mopt-descriptors`` by its name (``run_descriptors -desc
    list`` names them) on the atom groups ``groups`` (lists of atoms from 0, as the descriptor
    takes them: a ring, a pair of rings, a centre and its ligand atoms, ...; none for those of the
    whole molecule), with the default parameters of the descriptor; the values in atomic units.
    For other parameters use ``run_descriptors`` (``-desc_param``) or the expressions of
    ``-ubias``."""
    if structure is not None:
        elements, coords = structure.elements, structure.coords
    if elements is None or coords is None:
        raise ValueError("give a structure, or elements and coords")
    answer = call(
        "descriptor",
        name=name,
        elements=list(elements),
        coords=[list(map(float, p)) for p in coords],
        args=[[int(a) for a in g] for g in groups],
    )
    return [float(v) for v in answer["values"]]


def read_file(path: str | Path) -> dict[str, Any]:
    """A file of another program (Gaussian or ORCA output, ORCA ``.hess``, xtb ``g98.out`` and
    ``hessian``, VASP POSCAR, CONTCAR and OUTCAR, cube, CHGCAR, LOCPOT, Molden, fchk, wfn, wfx):
    ``kind`` and what the file holds (structures, vibrations with intensities, shieldings,
    charges, orbitals, grids)."""
    p = Path(path)
    return call("read_file", name=p.name, text=p.read_text(encoding="utf-8", errors="replace"))


def read_wavefunction(
    path: str | Path, *, frame: int = 0, spinors: str | Path | None = None, properties: bool = True
) -> dict[str, Any]:
    """A Molden, fchk, wfn or wfx file: the frames with elements, coordinates, orbitals, modes,
    charges, and (``properties``) the dipole, Mulliken charges, Mayer bond orders and the blocks
    of the density matrix; ``spinors`` is the JSON file of mopt-rs for the spinors of G."""
    arguments: dict[str, Any] = {
        "text": Path(path).read_text(encoding="utf-8", errors="replace"),
        "frame": frame,
        "properties": properties,
    }
    if spinors is not None:
        arguments["spinors"] = Path(spinors).read_text(encoding="utf-8")
    return call("wavefunction", **arguments)


def modes_from_hessian(
    path: str | Path, elements: Sequence[str | int], coords: Sequence[Sequence[float]]
) -> dict[str, Any]:
    """The normal modes (``wavenumbers``, ``displacements``) of the Hessian of an ORCA ``.hess``
    or xtb ``hessian`` file, with translations and rotations projected out."""
    p = Path(path)
    return call(
        "modes_from_hessian",
        name=p.name,
        text=p.read_text(encoding="utf-8", errors="replace"),
        elements=list(elements),
        coords=[list(map(float, c)) for c in coords],
    )


def spectrum(
    wavenumbers: Sequence[float],
    intensities: Sequence[float],
    *,
    kind: str = "ir",
    scale: float = 1.0,
    shape: str = "lorentzian",
    width: float = 10.0,
    points: int = 2000,
    range: Sequence[float] | None = None,  # noqa: A002 (the name of the argument of the layer)
) -> dict[str, Any]:
    """An IR (``kind="ir"``, intensities) or Raman (``kind="raman"``, activities) spectrum drawn
    from sticks: Lorentzian or Gaussian lines of unit area and ``width`` (cm^-1), wavenumbers
    times ``scale``; ``x``, ``y``, the ``sticks``, and the same as ``csv`` and ``svg``."""
    kind = kind.lower()
    if kind not in ("ir", "raman"):
        raise ValueError(f"spectrum: kind is ir or raman, not {kind!r}")
    arguments: dict[str, Any] = {
        "kind": kind,
        "wavenumbers": [float(w) for w in wavenumbers],
        kind: [float(i) for i in intensities],
        "scale": scale,
        "shape": shape,
        "width": width,
        "points": points,
    }
    if range is not None:
        arguments["range"] = [float(v) for v in range]
    return call("spectrum", **arguments)
