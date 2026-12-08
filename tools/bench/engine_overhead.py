"""Measure what an evaluation costs through the calculators of mopt-rs, engine by engine.

For every engine that is installed, a structure is evaluated ``--evaluations`` times (energy
and gradient), each time moved a little, as an optimization does. The mean time per
evaluation is reported, and for tblite also the time of the same calculations made directly
with its own Python interface on one ``Calculator`` whose atoms are moved (the least any
interface to it can take): the difference is what mopt-rs adds. A Hessian by finite
differences (tblite) and the built-in GFN1-xTB with and without its analytic Hessian are
timed as well.

The tool was written for the 2.2.0 changes of ``docs/source/benchmarks.md`` (a Calculator of
tblite kept per set of atoms, the SCF object of PySCF kept per structure, the forces asked
before the energy with ASE, one SCC for gradient and Hessian in the built-in GFN1-xTB). To
compare with an older version, run it once with each version of the Python package on the
path (``PYTHONPATH=<old>/python``; the compiled module can be the same)::

    python tools/bench/engine_overhead.py <structure.xyz> <output.json> [--evaluations 30]
        [--engines tblite:GFN2-xTB pyscf gfn1xtb ase:ase.calculators.emt:EMT]

MultiOptPy: no counterpart (new in mopt-rs 2.2.0).

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903


def read_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    """Symbols and positions (Bohr) of the first structure of an xyz file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    n = int(lines[0].split()[0])
    symbols, rows = [], []
    for line in lines[2 : 2 + n]:
        parts = line.split()
        symbols.append(parts[0])
        rows.append([float(v) for v in parts[1:4]])
    return symbols, np.array(rows) * ANGSTROM_TO_BOHR


def moved(positions: np.ndarray, count: int, seed: int = 7) -> list[np.ndarray]:
    """``count`` structures, each a small random step from the one before."""
    rng = np.random.default_rng(seed)
    out, x = [], positions.copy()
    for _ in range(count):
        x = x + rng.normal(scale=0.01, size=x.shape)
        out.append(x.copy())
    return out


def time_engine(name: str, symbols: list[str], steps: list[np.ndarray]) -> dict[str, Any]:
    """Seconds per evaluation of the calculator ``name`` over ``steps``."""
    from mopt_rs.calculators import Structure, create

    calc = create(name)
    # The first evaluation pays for imports and set-up; it is reported apart.
    started = time.perf_counter()
    calc.evaluate_structure(Structure.build(symbols, steps[0]))
    first = time.perf_counter() - started
    started = time.perf_counter()
    for x in steps[1:]:
        calc.evaluate_structure(Structure.build(symbols, x))
    rest = (time.perf_counter() - started) / max(len(steps) - 1, 1)
    return {"first_seconds": first, "seconds_per_evaluation": rest}


def time_tblite_directly(symbols: list[str], steps: list[np.ndarray]) -> dict[str, Any] | None:
    """The same calculations with tblite's own interface: one Calculator, its atoms moved."""
    try:
        from tblite.interface import Calculator
    except ImportError:
        return None
    from mopt_rs.calculators import Structure

    numbers = Structure.build(symbols, steps[0]).numbers
    calc = Calculator("GFN2-xTB", numbers, steps[0])
    calc.set("verbosity", 0)
    result = calc.singlepoint()
    started = time.perf_counter()
    for x in steps[1:]:
        calc.update(positions=x)
        result = calc.singlepoint(result)
        result.get("gradient")
    rest = (time.perf_counter() - started) / max(len(steps) - 1, 1)
    return {"seconds_per_evaluation": rest}


def time_hessian(name: str, symbols: list[str], positions: np.ndarray) -> dict[str, Any]:
    """Seconds of one evaluation with a Hessian."""
    from mopt_rs.calculators import Structure, create

    calc = create(name)
    calc.evaluate_structure(Structure.build(symbols, positions))
    started = time.perf_counter()
    calc.evaluate_structure(Structure.build(symbols, positions + 1e-3), need_hessian=True)
    return {"seconds_with_hessian": time.perf_counter() - started}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("structure", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluations", type=int, default=30)
    parser.add_argument(
        "--engines",
        nargs="*",
        default=["tblite:GFN2-xTB", "pyscf", "gfn1xtb", "gfnff", "ase:ase.calculators.emt:EMT"],
    )
    parser.add_argument("--hessian", nargs="*", default=["tblite:GFN2-xTB", "gfn1xtb"])
    args = parser.parse_args()

    import mopt_rs

    symbols, positions = read_xyz(args.structure)
    steps = moved(positions, args.evaluations)
    report: dict[str, Any] = {
        "mopt_rs": mopt_rs.__version__,
        "package": str(Path(mopt_rs.__file__).parent),
        "structure": args.structure.name,
        "atoms": len(symbols),
        "evaluations": args.evaluations,
        "engines": {},
    }
    print(f"{'engine':<34} {'first / s':>10} {'per evaluation / ms':>20} {'with Hessian / s':>17}")
    for name in args.engines:
        entry: dict[str, Any] = {}
        try:
            entry.update(time_engine(name, symbols, steps))
            if name in args.hessian:
                entry.update(time_hessian(name, symbols, positions))
        except Exception as e:  # noqa: BLE001 (an engine that is not installed is skipped)
            entry["error"] = f"{type(e).__name__}: {e}"[:300]
        report["engines"][name] = entry
        if "error" in entry:
            print(f"{name:<34} skipped: {entry['error'][:80]}")
        else:
            with_hessian = entry.get("seconds_with_hessian")
            print(
                f"{name:<34} {entry['first_seconds']:>10.3f} "
                f"{1e3 * entry['seconds_per_evaluation']:>20.2f} "
                f"{'' if with_hessian is None else format(with_hessian, '.3f'):>17}"
            )
        sys.stdout.flush()
    direct = time_tblite_directly(symbols, steps)
    if direct is not None:
        report["tblite_directly"] = direct
        print(
            f"{'tblite, its own interface':<34} {'':>10} {1e3 * direct['seconds_per_evaluation']:>20.2f}"
        )
        through = report["engines"].get("tblite:GFN2-xTB", {}).get("seconds_per_evaluation")
        if through is not None:
            added = through - direct["seconds_per_evaluation"]
            report["tblite_added_seconds_per_evaluation"] = added
            print(f"{'added by mopt-rs':<34} {'':>10} {1e3 * added:>20.2f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
