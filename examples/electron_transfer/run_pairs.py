"""Electron self-exchange of the pairs of ``pairs.json`` with ``mopt etmain``.

    python build_pairs.py pairs
    python run_pairs.py pairs --mopt path/to/mopt --calculator gxtb [--jobs 4] [--only V_aq,Fe_aq]

Every pair runs in ``OUTPUT/NAME`` (default ``results``): the equilibria of the molecule in both
charges, the crossings at five distances around the one of ``pairs.json``, the coupling, and the
rate constant. ``--rate edeel`` (the default) follows the paper of EDEEL: the diabatic states of the
whole pair, the coupling from its energies, and free energies (``--free-energy off``: electronic
energies), in vacuum when the calculator has no solvent model. ``--rate pair`` counts the barrier from the pair relaxed at the
same distance, without the repulsion of the ions. ``--rate encounter`` takes the crossing
of the two molecules alone (``--contact off``), the coupling of the projection method, and the solvent
as a continuum. A pair whose result is there is not run again. The table goes to
``OUTPUT/table.csv``: the change of the metal-ligand bonds, the parts of the barrier, and
``log10 k`` next to the experiment.

This file is part of mopt-rs.
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def command(entry: dict, structure: Path, args: argparse.Namespace) -> list[str]:
    half = int(structure.read_text(encoding="utf-8").split()[0]) // 2
    without, with_ = entry["multiplicities"]
    q = entry["charges"]
    r = entry["distance"]
    around = [r + d for d in (-0.6, -0.3, 0.0, 0.3, 0.6)]
    pair_without = 2 * without - 1
    spins = [pair_without, without, with_, without, with_]
    crossing = entry.get("multiplicities_crossing")
    if args.rate != "encounter":
        rate = ["-et_rate", args.rate, "-et_free_energy", args.free_energy]
        if crossing:
            a, b = crossing
            rate += ["-et_mult_crossing", *(str(m) for m in (2 * a - 1, a, b, a, b))]
    else:
        rate = ["-et_rate", "encounter", "-et_contact", args.contact]
        rate += ["-et_medium", entry["medium"], "-et_ionic", str(args.ionic)]
        crossing = None
    # The high-spin cobalt(II) complexes need the search of a stable electronic state.
    options = entry.get("gxtb_options", []) if args.calculator == "gxtb" else []
    solvent = ["-cpcm", args.solvent] if args.solvent else []
    if args.hessian_memory:
        options = [*options, f"hessian_memory={args.hessian_memory}"]
    options = ["-calc_opt", *options] if options else []
    # The pair with the moving electron at the crossing, its spins parallel.
    spin = sum(crossing or (without, with_)) - 1
    return [
        args.mopt, "etmain", str(structure), "-os", args.calculator, *options, *solvent,
        "-elec", str(2 * q - 1), "-spin", str(spin),
        "-et_donor", f"1-{half}", "-et_acceptor", f"{half + 1}-{2 * half}",
        "-et_charges", str(q), str(q),
        "-et_mult", *(str(m) for m in spins),
        *rate,
        "-et_distance", *(f"{x:.2f}" for x in entry.get("distances", around)),
        "-ns", "300",
    ]  # fmt: skip


def run(entry: dict, args: argparse.Namespace) -> str:
    name = entry["name"]
    out = args.output / name
    if list(out.glob("**/et_pair.json")):
        return f"{name}: already there"
    out.mkdir(parents=True, exist_ok=True)
    # The run writes its directory next to its input.
    structure = out.resolve() / f"{name}.xyz"
    shutil.copyfile(args.structures / f"{name}.xyz", structure)
    start = time.time()
    environment = {**os.environ, "RAYON_NUM_THREADS": str(args.threads)}
    with (out / "output.txt").open("w", encoding="utf-8") as log:
        code = subprocess.run(
            command(entry, structure, args), cwd=out, stdout=log, stderr=subprocess.STDOUT,
            env=environment, check=False,
        ).returncode  # fmt: skip
    return f"{name}: exit {code} in {time.time() - start:.0f} s"


def bonds(path: Path) -> float | None:
    """The mean distance of the metal to the six (ten) atoms bonded to it."""
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines()[2:]]
    if rows[0][0] not in {"V", "Cr", "Fe", "Co", "Ru"}:
        return None
    m = [float(v) for v in rows[0][1:4]]
    d = sorted(
        sum((float(v) - c) ** 2 for v, c in zip(row[1:4], m, strict=True)) ** 0.5
        for row in rows[1:]
        if row[0] != "H"
    )
    count = 10 if sum(row[0] == "C" for row in rows) == 10 and len(rows) == 21 else 6
    return sum(d[:count]) / count


def table(entries: list[dict], args: argparse.Namespace) -> None:
    rows = []
    for entry in entries:
        found = sorted((args.output / entry["name"]).glob("**/et_pair.json"))
        if not found:
            continue
        directory = found[-1].parent
        summary = json.loads(found[-1].read_text(encoding="utf-8"))
        with (directory / "et_pair.csv").open(encoding="utf-8") as f:
            scan = list(csv.DictReader(f))
        best = min(scan, key=lambda c: abs(float(c["distance_A"]) - (summary["distance_A"] or 0)))
        lengths = [bonds(directory / f"donor_{w}.xyz") for w in ("with", "without")]
        reference = entry.get("edeel_dft", {})
        inside = float(best["distortion_donor_eV"]) + float(best["distortion_acceptor_eV"])

        def show(value: float | None, digits: int = 2) -> str:
            return "" if value is None else f"{value:.{digits}f}"

        def number(column: str) -> str:
            return show(float(best[column]) if best.get(column) else None)

        rows.append(
            {
                "pair": entry["name"],
                "converged": best["converged"],
                "bond_with": show(lengths[0], 3),
                "bond_without": show(lengths[1], 3),
                "molecules_eV": show(inside),
                "lambda_in_eV": show(4 * inside),
                "lambda_out_eV": show(float(best["lambda_out_eV"])),
                "lambda_eV": show(4 * inside + float(best["lambda_out_eV"])),
                "dG_nonadiabatic_eV": number("dG_na_eV"),
                "lambda_free_eV": number("lambda_eV"),
                "dG_eV": number("dG_eV"),
                "from_pair_eV": number("barrier_from_pair_eV"),
                "log10_k_first_order": number("log10_k_first_order"),
                "lambda_dft_eV": show(reference.get("lambda_eV")),
                "work_eV": show(float(best["work_eV"])),
                "coupling_eV": show(float(best["coupling_eV"]) if best["coupling_eV"] else None, 3),
                "coupling_dft_eV": show(reference.get("coupling_eV")),
                "distance_A": show(summary["distance_A"]),
                "log10_k": show(summary["log10_k"], 1),
                "log10_k_diffusion": show(summary["log10_k_with_diffusion"], 1),
                "log10_k_dft": show(reference.get("log10_k"), 1),
                "log10_k_experiment": show(entry.get("log10_k_experiment"), 1),
            }
        )
    if not rows:
        return
    with (args.output / "table.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    widths = {k: max(len(k), *(len(r[k]) for r in rows)) for k in rows[0]}
    for row in [{k: k for k in rows[0]}, *rows]:
        print("  ".join(row[k].rjust(widths[k]) for k in rows[0]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structures", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--mopt", default="mopt")
    parser.add_argument("--calculator", default="gxtb")
    parser.add_argument("--rate", default="edeel", choices=["edeel", "pair", "encounter"])
    parser.add_argument("--free-energy", default="on", choices=["on", "off"])
    parser.add_argument("--hessian-memory", type=float, help="GiB a Hessian may take (gxtb)")
    parser.add_argument("--solvent", help="a solvent of the calculator (-cpcm; gxtb_rs, tblite)")
    parser.add_argument("--contact", default="off", choices=["on", "off"])
    parser.add_argument("--ionic", type=float, default=0.0)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    entries = json.loads((HERE / "pairs.json").read_text(encoding="utf-8"))["pairs"]
    if args.only:
        entries = [e for e in entries if e["name"] in args.only.split(",")]
    with ThreadPoolExecutor(args.jobs) as pool:
        for line in pool.map(lambda e: run(e, args), entries):
            print(line, flush=True)
    table(entries, args)


if __name__ == "__main__":
    main()
