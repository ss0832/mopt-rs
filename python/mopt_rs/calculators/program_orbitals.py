"""The orbitals of a program outside the package, read after every calculation.

The electronic descriptors (``run_descriptors``, with ``-desc_gradients`` their central
differences) and the analyses of orbitals need, at every structure, the orbitals with the overlap
of the basis functions and the atom of every basis function (:meth:`mopt_rs.calculators.base.
Engine.orbitals`). A program run through ASE (a program of :mod:`mopt_rs.calculators.programs`,
or any ``ase:module:Class``) hands them out through a reader named on the command line:

``-calc_opt orbital_reader=molden:PATTERN``
    after the calculation, the newest file matching ``PATTERN`` (a glob, e.g. ``*.molden`` or
    ``molden.input``) in the directory of the calculator, a Molden file;
``-calc_opt orbital_reader=fchk:PATTERN``
    the same for a formatted checkpoint file of Gaussian (``*.fchk``);
``-calc_opt orbital_reader=module:function``
    ``function(calculator, structure)`` returns the path of a Molden or fchk file, a mapping
    ``{"wavefunction": text, "name": name}`` with the text of one, a mapping in the form of
    :meth:`~mopt_rs.calculators.base.Engine.orbitals` (overlap and sets), or ``None``. A script
    of your own converts what the program wrote (for example runs ``orca_2mkl`` or
    ``formchk``) and returns the file.

The text of a Molden or fchk file goes to the Rust side, which reads it as the file route of
``run_descriptors`` does (``mopt_rs::io::wavefunction_files``): the overlap from the basis of the
file (spherical and Cartesian functions), the electrons of the neutral atoms from the file (fchk
``Nuclear charges``; a Molden file where its electrons are all those of the atoms at the charge
of the structure, else the charges are refused, never guessed), and the atoms of the file
checked against the structure (a file of another structure, a stale one, or one in the
program's own orientation is refused).

Nothing here knows a program; the readers are tested with a model program (PySCF through ASE in
``tests/test_program_orbitals.py``).

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

OrbitalReader = Callable[[Any, Any], Any]
"""``function(calculator, structure)``: see the module."""

KINDS = ("molden", "fchk")
"""The kinds of files a reader ``KIND:PATTERN`` reads."""


class FileReader:
    """``molden:PATTERN`` or ``fchk:PATTERN``: the newest file matching ``PATTERN`` in the
    directory of the calculator (``calculator.directory``, else the working directory)."""

    def __init__(self, kind: str, pattern: str) -> None:
        self.kind = kind
        self.pattern = pattern

    def __call__(self, calculator: Any, structure: Any) -> dict[str, str]:
        del structure
        directory = Path(str(getattr(calculator, "directory", ".") or "."))
        found = sorted(directory.glob(self.pattern), key=lambda p: p.stat().st_mtime)
        if not found:
            raise FileNotFoundError(
                f"orbital_reader={self.kind}:{self.pattern}: no such file in {directory}"
            )
        return read_file(found[-1])

    def __repr__(self) -> str:
        return f"{self.kind}:{self.pattern}"


def read_file(path: str | os.PathLike[str]) -> dict[str, str]:
    """The text of the Molden or fchk file ``path`` as the readers hand it on."""
    p = Path(path)
    return {"wavefunction": p.read_text(encoding="utf-8", errors="replace"), "name": str(p)}


def resolve(reader: Any) -> OrbitalReader:
    """``reader`` as a function: itself, ``molden:PATTERN``, ``fchk:PATTERN`` or
    ``module:function``."""
    from mopt_rs.calculators.ase import resolve_object

    if callable(reader):
        found: OrbitalReader = reader
        return found
    text = str(reader).strip()
    kind, colon, pattern = text.partition(":")
    if colon and kind.lower() in KINDS:
        if not pattern.strip():
            raise ValueError(f"orbital_reader={text}: a file pattern is needed after '{kind}:'")
        return FileReader(kind.lower(), pattern.strip())
    obj = resolve_object(text)
    if not callable(obj):
        raise TypeError(f"orbital_reader={text} is not a function")
    found = obj
    return found


def normalized(found: Any) -> dict[str, Any] | None:
    """What a reader returned, in the form :meth:`~mopt_rs.calculators.base.Engine.orbitals`
    returns: ``None``, ``{"wavefunction": text, "name": name}``, or the mapping itself."""
    if found is None:
        return None
    if isinstance(found, (str, os.PathLike)):
        return read_file(found)
    if isinstance(found, Mapping):
        out = dict(found)
        if "wavefunction" in out:
            out["wavefunction"] = str(out["wavefunction"])
            out["name"] = str(out.get("name", "the file of the orbital reader"))
        return out
    raise TypeError(
        f"an orbital reader returned {type(found).__name__}: a path, a mapping or None is expected"
    )
