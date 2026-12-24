"""Energy decomposition of the fragments of structures (``docs/energy_decomposition.md``).

``run_edamain`` runs the command ``edamain`` and returns its numbers; ``decompose`` analyses
structures given as arrays. The energy of a structure is the distortion of its fragments and the
interaction between them, with every calculator; with the built-in g-xTB the interaction is also
given as electrostatic, exchange-repulsion, orbital and dispersion parts.

MultiOptPy: no counterpart (new in mopt-rs 2.6.0).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import _core

__all__ = ["decompose", "run_edamain"]


def run_edamain(
    args: Sequence[str], console: bool = True, base: str | Path | None = None
) -> list[dict[str, Any]]:
    """Run ``edamain`` with ``args`` (as on the command line; its directory below ``base``, the
    current one by default) and return, for every input, its ``directory``, its ``fragments``
    (atoms from 0, charge, multiplicity, reference) and its ``structures``: ``energy``,
    ``strain`` (one per fragment), ``interaction``, ``relative_energy`` (Hartree), and with
    g-xTB ``parts``, ``charge_shift`` and every term of every state (``states``)."""
    return _core.run_edamain([str(a) for a in args], console, None if base is None else Path(base))


def decompose(
    symbols: Sequence[str],
    coordinates: ArrayLike,
    fragments: Sequence[Sequence[int]] | None = None,
    *,
    calculator: str = "gxtb",
    charge: int = 0,
    multiplicity: int = 1,
    fragment_charges: Sequence[int] | None = None,
    fragment_multiplicities: Sequence[int] | None = None,
    reference: str = "relaxed",
    options: Sequence[str] = (),
) -> dict[str, Any]:
    """The energy decomposition of one structure (``coordinates`` ``(N, 3)``, Angstrom) or of a
    path (``(M, N, 3)``) of the atoms ``symbols`` into ``fragments`` (lists of atoms from 0; by
    default the molecules). ``options`` are further options of ``edamain`` (``["-calc_opt",
    "accuracy=0.1"]``). The result is that of :func:`run_edamain` for one input, without files."""
    x = np.asarray(coordinates, dtype=float)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or x.shape[1:] != (len(symbols), 3):
        raise ValueError(
            f"coordinates of shape {x.shape}: (N, 3) or (M, N, 3) with N = {len(symbols)}"
        )
    text = "".join(
        f"{len(symbols)}\n\n"
        + "".join(
            f"{s} {a:.12f} {b:.12f} {c:.12f}\n" for s, (a, b, c) in zip(symbols, frame, strict=True)
        )
        for frame in x
    )
    args = ["-os", calculator, "-elec", str(charge), "-spin", str(multiplicity)]
    args += ["-eda_reference", reference]
    if fragments is not None:
        args += ["-eda", *(",".join(str(int(a) + 1) for a in f) for f in fragments)]
    if fragment_charges is not None:
        args += ["-eda_charges", *(str(int(q)) for q in fragment_charges)]
    if fragment_multiplicities is not None:
        args += ["-eda_mults", *(str(int(m)) for m in fragment_multiplicities)]
    with tempfile.TemporaryDirectory(prefix="mopt_eda_") as scratch:
        file = Path(scratch) / "structures.xyz"
        file.write_text(text, encoding="utf-8")
        result = run_edamain([str(file), *args, *options], console=False, base=scratch)[0]
    del result["directory"]
    return result
