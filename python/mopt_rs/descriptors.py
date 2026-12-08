"""Descriptors from Python: ``run_descriptors`` run on a structure (or on a Molden or fchk file),
its tables read back as objects.

    >>> from mopt_rs.descriptors import descriptors
    >>> d = descriptors("water.xyz", calculator="gxtb", desc=["geometry", "reactivity"])
    >>> d.global_values["homo"], d.atoms[0]["lowdin"], d.value("koopmans_ip")

The run directory (``directory``) keeps every file of the command.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import csv
import glob
import json
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mopt_rs import _core

__all__ = ["DescriptorResult", "descriptors", "read_descriptor_directory"]


def _number(text: str) -> Any:
    """A number where the text is one, else the text (an empty cell is ``None``)."""
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [{k: _number(v) for k, v in r.items()} for r in csv.DictReader(f)]


@dataclass(frozen=True)
class DescriptorResult:
    """The descriptors of one structure: ``global_values`` (quantity -> Hartree: HOMO, LUMO,
    gap, IP, EA, chemical potential, hardness, ...), the rows of ``descriptors_global.csv`` with
    eV as well, ``atoms`` (charges, Fukui functions, ...), ``bonds`` (Mayer and Wiberg bond
    orders), ``extended`` (the rows of ``descriptors_extended.csv`` with ``-desc``: name, atoms,
    component, value, unit, value in atomic units, method), ``extended_json``, ``missing`` (the
    quantities not computed, with the reasons), and the run directory."""

    global_values: dict[str, float]
    global_rows: list[dict[str, Any]]
    atoms: list[dict[str, Any]]
    bonds: list[dict[str, Any]]
    extended: list[dict[str, Any]] = field(default_factory=list)
    extended_json: Any = None
    missing: list[str] = field(default_factory=list)
    directory: Path = Path()

    def value(self, name: str, component: str | int | None = None) -> float:
        """The value of the extended descriptor ``name`` (and ``component``, as in the table:
        a lag, a label, ...); ``KeyError`` when the table has none."""
        want = "" if component is None else str(component)
        for r in self.extended:
            c = r.get("component")
            if r.get("name") == name and ("" if c is None else str(c)) == want:
                return float(r["value"])
        raise KeyError(f"{name} {want}".strip())


def read_descriptor_directory(directory: str | Path) -> DescriptorResult:
    """The tables of a finished ``run_descriptors`` run directory (``<stem>_DESC_<time>``)."""
    d = Path(directory)
    rows = _rows(d / "descriptors_global.csv")
    extended_json = None
    if (d / "descriptors_extended.json").exists():
        extended_json = json.loads((d / "descriptors_extended.json").read_text(encoding="utf-8"))
    missing_file = d / "descriptors_missing.txt"
    missing = missing_file.read_text(encoding="utf-8").splitlines() if missing_file.exists() else []
    return DescriptorResult(
        global_values={
            str(r["quantity"]): float(r["hartree"]) for r in rows if r.get("hartree") is not None
        },
        global_rows=rows,
        atoms=_rows(d / "descriptors_atoms.csv"),
        bonds=_rows(d / "descriptors_bonds.csv"),
        extended=_rows(d / "descriptors_extended.csv"),
        extended_json=extended_json,
        missing=[m for m in missing if m.strip()],
        directory=d,
    )


def descriptors(
    structure: str | Path,
    calculator: str | None = "gxtb",
    *,
    desc: Sequence[str] | None = None,
    options: Sequence[str] = (),
    directory: str | Path | None = None,
) -> DescriptorResult:
    """Run ``run_descriptors`` on ``structure`` (an xyz file whose line ``charge
    multiplicity`` gives the state, or a Molden or fchk file: then no calculator runs and
    ``calculator`` is not used; give the ions with ``options=["-wfn_minus", ..., "-wfn_plus",
    ...]``) and read its tables.

    ``calculator`` is the name of ``-os`` (``None``: give it in ``options``, as
    ``["-pyscf", ...]`` or ``["-func", "hf", "-bs", "sto-3g"]``); ``desc`` the names or classes
    of ``-desc`` (``["all"]``, ``["geometry", "cpsa"]``, ...). The input is copied into the run
    directory (``directory``, a new temporary one unless given). Raises ``RuntimeError`` when the
    command fails."""
    out = Path(directory) if directory is not None else Path(tempfile.mkdtemp(prefix="mopt_desc_"))
    out.mkdir(parents=True, exist_ok=True)
    source = Path(structure)
    copy = out / source.name
    if source.resolve() != copy.resolve():
        shutil.copyfile(source, copy)
    wavefunction = source.suffix.lower() in (".molden", ".fchk", ".fch")
    args = [str(copy.resolve())]
    if calculator is not None and not wavefunction:
        args += ["-os", calculator]
    if desc:
        args += ["-desc", *desc]
    args += list(options)
    code = _core.run_cli("run_descriptors", args)
    if code != 0:
        raise RuntimeError(f"run_descriptors ended with exit code {code} (the directory: {out})")
    runs = sorted(out.glob(f"{glob.escape(copy.stem)}_DESC_*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise RuntimeError(f"run_descriptors left no run directory in {out}")
    return read_descriptor_directory(runs[-1])
