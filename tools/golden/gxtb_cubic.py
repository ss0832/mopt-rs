"""Reference third derivatives of g-xTB v2.0.1 along displacement patterns from gxtb-rs 0.5.2.

Run it inside WSL from the repository root with the virtual environment of `gxtb_reference.py`:

    ~/gxtb-ref-venv/bin/python -I tools/golden/gxtb_cubic.py --golden tests/golden

Reads the geometries of `tests/golden/gxtb_R.json` and `gxtb_U.json` and writes
`tests/golden/gxtb_cubic.json`: per molecule three seeded random patterns (3N numbers, uniform
in [-1, 1], Bohr per unit) and the contractions of the third derivatives for the triples listed
(`gxtb_native.analytic_cubic_force_constants_along`, atomic units, official EEQ-BC model, SCF
tightened as in the other files). gxtb-rs has analytic third derivatives for R and U only.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-rs.
"""

import argparse
import json
import random
import zlib
from pathlib import Path

from gxtb_rs import gxtb_native

CASES = {
    "R": ["H2", "H2O", "NH3", "HCN", "formaldehyde", "OH-", "PH3"],
    "U": ["O2_triplet", "CH2_triplet", "CH3", "H2O+"],
}
TRIPLES = [[0, 0, 0], [0, 0, 1], [0, 1, 2], [1, 1, 2], [2, 2, 2]]
SCF = {
    "scf_energy_tol": 1e-12,
    "scf_density_tol": 1e-10,
    "scf_residual_tol": 1e-9,
    "scf_max_cycles": 1000,
    "etemp": 0.0,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, required=True)
    args = parser.parse_args()
    out = {
        "description": "Third derivatives of the energy along displacement patterns, "
        "sum_ijk (d^3 E / dx_i dx_j dx_k) u_a,i u_b,j u_c,k (Hartree per unit cubed).",
        "program": "gxtb-rs 0.5.2 (gxtb_native.analytic_cubic_force_constants_along)",
        "generator": "tools/golden/gxtb_cubic.py",
        "units": "Bohr, Hartree",
        "scf": SCF,
        "eeqbc": "original",
        "cases": [],
    }
    for kind, names in CASES.items():
        doc = json.loads((args.golden / f"gxtb_{kind}.json").read_text())
        for name in names:
            case = next(c for c in doc["cases"] if c["name"] == name)
            numbers = case["numbers"]
            flat = case["positions_bohr"]
            positions = [flat[3 * a : 3 * a + 3] for a in range(len(numbers))]
            rng = random.Random(zlib.crc32(f"cubic:{name}:{kind}".encode()))
            patterns = [
                [[rng.uniform(-1.0, 1.0) for _ in range(3)] for _ in numbers] for _ in range(3)
            ]
            uhf = 0 if kind == "R" else case["multiplicity"] - 1
            found = gxtb_native.analytic_cubic_force_constants_along(
                numbers,
                positions,
                patterns,
                TRIPLES,
                charge=case["charge"],
                uhf=uhf,
                response_tolerance=1e-11,
                **SCF,
            )
            print(kind, name, found.get("converged"), found["values"])
            out["cases"].append(
                {
                    "name": name,
                    "reference_kind": kind,
                    "charge": case["charge"],
                    "multiplicity": case["multiplicity"],
                    "numbers": numbers,
                    "positions_bohr": flat,
                    "energy": case["energy"],
                    "patterns": [[x for row in p for x in row] for p in patterns],
                    "triples": TRIPLES,
                    "values": [float(v) for v in found["values"]],
                    "converged": found.get("converged"),
                }
            )
    (args.golden / "gxtb_cubic.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
