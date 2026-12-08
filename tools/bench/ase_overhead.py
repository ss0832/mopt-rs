"""What one evaluation costs through mopt-rs with ASE's EMT (a calculator that itself takes
almost nothing), split into its parts: EMT alone on one Atoms object, the Python engine of
mopt-rs (EngineCalculator.evaluate_structure), and the bridge function the Rust side calls
(lists in, lists out). The difference to EMT alone is what mopt-rs adds per evaluation.

Usage: emt_overhead.py [atoms=32] [evaluations=2000]

This file is part of mopt-rs.
"""

from __future__ import annotations

import sys
import time

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

from mopt_rs.calculators import _bridge
from mopt_rs.calculators.base import Structure
from mopt_rs.calculators.registry import CalculatorOptions, create

n_rep = 2 if len(sys.argv) < 2 else max(1, round((int(sys.argv[1]) / 4) ** (1 / 3)))
count = 2000 if len(sys.argv) < 3 else int(sys.argv[2])
atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((n_rep, n_rep, n_rep))
atoms.pbc = False
atoms.cell = None
rng = np.random.default_rng(1)
base = atoms.get_positions()
moves = [base + rng.normal(scale=0.01, size=base.shape) for _ in range(count)]
symbols = atoms.get_chemical_symbols()
BOHR = 1.0 / 0.529177210903


def timed(label: str, call) -> float:
    start = time.perf_counter()
    for x in moves:
        call(x)
    per = (time.perf_counter() - start) / count * 1e6
    print(f"{label:58s} {per:9.1f} us per evaluation")
    return per


# 1. EMT alone: one Atoms object, positions moved.
atoms.calc = EMT()


def direct(x):
    atoms.set_positions(x)
    atoms.get_forces()
    atoms.get_potential_energy()


t_direct = timed(f"EMT alone ({len(atoms)} atoms)", direct)

# 2. The engine of mopt-rs in Python.
calc = create("ase:ase.calculators.emt:EMT", CalculatorOptions())


def engine(x):
    s = Structure.build(symbols, (x * BOHR).ravel().tolist(), charge=0, multiplicity=1)
    calc.evaluate_structure(s, False, False, True)


t_engine = timed("mopt_rs engine (Structure + evaluate_structure)", engine)


# 3. The bridge function the Rust side calls: lists in, lists out.
def bridge(x):
    _bridge.evaluate(calc, symbols, (x * BOHR).ravel().tolist(), 0, 1, None, [False] * 3, False, 0)


t_bridge = timed("bridge (what the Rust calculator calls)", bridge)
print(
    f"added by the engine: {t_engine - t_direct:.1f} us; by the bridge on top: {t_bridge - t_engine:.1f} us"
)
