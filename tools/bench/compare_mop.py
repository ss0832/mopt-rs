"""Compare optimizations of mopt-rs with the same ones of MultiOptPy, iteration by iteration.

Both programs get the same structure, the same calculator, and the same options of ``optmain``
(Cartesian coordinates). For every iteration the energy and the largest and RMS components of
the gradient are recorded, so that the first iteration at which the two runs part is seen, and
the iterations each needs to converge are compared. The tool was written to find why
``rsirfo_block_fsb`` and ``rsirfo_block_bofill`` of mopt-rs 2.1.1 needed more iterations than
those of MultiOptPy 1.21.2 (``docs/source/benchmarks.md``).

Usage, inside an environment that has MultiOptPy's dependencies, the calculator (tblite), and
mopt-rs installed (``tools/golden/setup_ref_env.sh`` makes one; ``pip install tblite`` and
``pip install .`` add the rest)::

    python tools/bench/compare_mop.py <multioptpy_root> <quickstart_dir> <output.json> \
        [--work DIR] [--case NAME ...] [--variant LABEL=OPTIONS ...] [--mopt COMMAND]

``<quickstart_dir>`` is ``examples/quickstart`` of this repository (the structures are those
of MultiOptPy's ``test/``). ``--variant`` adds runs of mopt-rs with further options, e.g.
``--variant "noproj=-update_proj off"``; the run without further options is ``default``. In a
variant, ``+opt SUFFIX`` appends to the method of the case (``+opt :davidson``), ``=opt
OLD:NEW`` replaces a part of it (``=opt block_bofill:ts_bfgs``), and words ``NAME=VALUE`` with
an upper-case name are environment variables of the run. ``--replicas 3`` adds two starts
displaced at random (the iteration counts of one start say little), ``--reuse-multioptpy``
takes MultiOptPy's runs from an earlier output, and the gradients each mopt-rs run took are
read from its log (``gradients``; a refinement of the lowest modes adds gradients, not
iterations).
``--mopt`` is the command that runs ``optmain`` of mopt-rs (default: this Python with the
installed package); give the path of the ``mopt`` binary followed by ``optmain`` for the
built-in calculators.

MultiOptPy: no counterpart (new in mopt-rs 2.2.0).

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# (name, structure, options of optmain common to both programs)
CASES: list[tuple[str, str, list[str]]] = [
    # SN2.xyz is an anion; MultiOptPy takes the charge only from the options.
    (
        "sn2_afir",
        "SN2.xyz",
        ["-elec", "-1", "-spin", "1", "-ma", "150", "1", "6", "-opt", "rsirfo_block_fsb"],
    ),
    (
        "sn2_afir_modelhess",
        "SN2.xyz",
        [
            "-elec",
            "-1",
            "-spin",
            "1",
            "-ma",
            "150",
            "1",
            "6",
            "-opt",
            "rsirfo_block_fsb",
            "-modelhess",
        ],
    ),
    (
        "aldol_afir",
        "aldol_rxn.xyz",
        ["-ma", "95", "1", "5", "50", "3", "11", "-opt", "rsirfo_block_fsb"],
    ),
    (
        "aldol_afir_modelhess",
        "aldol_rxn.xyz",
        ["-ma", "95", "1", "5", "50", "3", "11", "-opt", "rsirfo_block_fsb", "-modelhess"],
    ),
    ("aldol_min", "aldol_rxn.xyz", ["-opt", "rsirfo_block_fsb"]),
    ("aldol_ts", "aldol_rxn_PT.xyz", ["-opt", "rsirfo_block_bofill", "-order", "1", "-fc", "5"]),
    (
        "aldol_ts_fc1",
        "aldol_rxn_PT.xyz",
        ["-opt", "rsirfo_block_bofill", "-order", "1", "-fc", "1"],
    ),
    (
        "aldol_ts_fc3",
        "aldol_rxn_PT.xyz",
        ["-opt", "rsirfo_block_bofill", "-order", "1", "-fc", "3"],
    ),
    (
        "aldol_ts_fc10",
        "aldol_rxn_PT.xyz",
        ["-opt", "rsirfo_block_bofill", "-order", "1", "-fc", "10"],
    ),
    (
        "aldol_ts_modelhess",
        "aldol_rxn_PT.xyz",
        ["-opt", "rsirfo_block_bofill", "-order", "1", "-modelhess"],
    ),
    ("s8_min", "s8_for_confomation_search_test.xyz", ["-opt", "rsirfo_block_fsb"]),
    ("hcn_min", "ieip_test/hcn_A.xyz", ["-opt", "rsirfo_block_fsb"]),
    # Larger molecules of MultiOptPy's test/ (not in examples/quickstart).
    ("claisen_min", "claisen_rearrengment.xyz", ["-opt", "rsirfo_block_fsb"]),
    ("diels_alder_min", "diels_alder_rxn.xyz", ["-opt", "rsirfo_block_fsb"]),
    ("intramolecular_aldol_min", "intramolecular_aldol_rxn.xyz", ["-opt", "rsirfo_block_fsb"]),
    ("witting_min", "witting_rxn.xyz", ["-opt", "rsirfo_block_fsb"]),
    (
        "diels_alder_min_modelhess",
        "diels_alder_rxn.xyz",
        ["-opt", "rsirfo_block_fsb", "-modelhess"],
    ),
]

# The calculator, the same for both programs (tblite's GFN2-xTB).
CALCULATOR = ["-xtb", "GFN2-xTB"]


def norms(gradient: Any) -> tuple[float, float]:
    """Largest absolute component and RMS of a gradient."""
    flat = [abs(float(v)) for row in gradient for v in (row if hasattr(row, "__iter__") else [row])]
    if not flat:
        return 0.0, 0.0
    return max(flat), (sum(v * v for v in flat) / len(flat)) ** 0.5


def run_multioptpy(root: Path, xyz: Path, options: list[str], work: Path) -> dict[str, Any]:
    """The optimization with MultiOptPy, in this process (its ``optmain`` has no other
    interface); the energy and gradient of every iteration are taken from its handler."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.environ.setdefault("MPLBACKEND", "Agg")
    import multioptpy.interface as interface
    import multioptpy.optimization as optimization

    work.mkdir(parents=True, exist_ok=True)
    local = work / xyz.name
    shutil.copy(xyz, local)
    frames: list[dict[str, float]] = []
    original = optimization.StandardHandler.compute

    def recording(self: Any, state: Any) -> Any:
        state = original(self, state)
        largest, rms = norms(state.raw_gradient)
        frames.append(
            {"energy": float(state.raw_energy), "max_gradient": largest, "rms_gradient": rms}
        )
        return state

    argv = ["optmain", str(local), *CALCULATOR, *options]
    old_argv, old_cwd = sys.argv, os.getcwd()
    started = time.perf_counter()
    error = None
    converged = False
    try:
        optimization.StandardHandler.compute = recording
        sys.argv = argv
        os.chdir(work)
        parser = interface.init_parser()
        args = interface.optimizeparser(parser)
        # MultiOptPy's own log (step norms, trust radii, eigenvalues) is kept next to its run.
        with (
            (work / "multioptpy_stdout.log").open("w", encoding="utf-8") as out,
            contextlib.redirect_stdout(out),
        ):
            job = optimization.Optimize(args)
            job.run()
        converged = bool(getattr(job, "optimized_flag", False))
    except Exception as e:  # noqa: BLE001 (the comparison goes on with the other cases)
        error = f"{type(e).__name__}: {e}"
    finally:
        optimization.StandardHandler.compute = original
        sys.argv = old_argv
        os.chdir(old_cwd)
    return {
        "program": "MultiOptPy 1.21.2",
        "arguments": argv[2:],
        "converged": converged,
        "iterations": len(frames),
        "seconds": time.perf_counter() - started,
        "frames": frames,
        "error": error,
    }


def read_profile(path: Path) -> list[list[float]]:
    """The numeric rows of a profile written by mopt-rs (the first row is the header)."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    out = []
    for row in rows[1:]:
        try:
            out.append([float(v) for v in row])
        except ValueError:
            continue
    return out


def run_mopt(
    command: list[str], xyz: Path, options: list[str], work: Path, env: dict[str, str] | None = None
) -> dict[str, Any]:
    """The optimization with mopt-rs as its own process (with the further environment
    variables ``env``); the iterations are read from the profiles and the log of its run
    directory."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    local = work / xyz.name
    shutil.copy(xyz, local)
    argv = [*command, str(local), *CALCULATOR, *options]
    started = time.perf_counter()
    done = subprocess.run(
        argv,
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **(env or {})},
    )
    seconds = time.perf_counter() - started
    logs = sorted(work.rglob("mopt.log"))
    result: dict[str, Any] = {
        "program": "mopt-rs",
        "arguments": argv[len(command) + 1 :],
        "environment": env or {},
        "exit_code": done.returncode,
        "seconds": seconds,
        "converged": False,
        "iterations": 0,
        "frames": [],
        "error": None,
    }
    if not logs:
        result["error"] = (done.stderr or done.stdout)[-600:]
        return result
    if done.returncode != 0:
        result["error"] = (done.stderr or done.stdout)[-600:]
    run_dir = logs[0].parent
    log = logs[0].read_text(encoding="utf-8", errors="replace")
    result["converged"] = "converged!!!" in log
    # What was said about the Hessian in each iteration ("Hessian update: NAME", "Hessian not
    # updated (...)", ...), and the trust radius.
    said: list[list[str]] = []
    radii: list[float] = []
    for line in log.splitlines():
        if line.startswith("# ITR. "):
            said.append([])
        elif said and line.startswith("Hessian"):
            said[-1].append(line)
        elif said and line.startswith("trust radii (unit. Bohr):"):
            with contextlib.suppress(ValueError):
                radii.append(float(line.split(":")[1]))
    energies = read_profile(run_dir / "energy_profile.csv")
    gradients = run_dir / "gradient_profile.csv"
    gradient_rows = read_profile(gradients) if gradients.is_file() else []
    for k, row in enumerate(energies):
        frame: dict[str, Any] = {"energy": row[-1]}
        if k < len(gradient_rows) and len(gradient_rows[k]) > 1:
            frame["rms_gradient"] = gradient_rows[k][-1]
        if k < len(radii):
            frame["trust_radius"] = radii[k]
        if k < len(said):
            frame["hessian"] = said[k]
        result["frames"].append(frame)
    # Gradients at displaced structures of a refinement of the lowest modes are logged as
    # iterations at the same structure; they count as gradient calculations, not as steps.
    products = sum(
        1 for line in log.splitlines() if line.startswith("Lowest-mode refinement: gradient")
    )
    result["refinement_gradients"] = products
    result["iterations"] = len(result["frames"])
    if products:
        result["iterations"] = (
            sum(1 for line in log.splitlines() if line.startswith("# ITR. ")) - products
        )
    for line in log.splitlines():
        if line.startswith("Evaluations (this input):"):
            words = line.split(":", 1)[1].split()
            with contextlib.suppress(ValueError, IndexError):
                result["gradients"] = int(words[0])
                result["hessians"] = int(words[3])
    return result


def perturbed(xyz: Path, directory: Path, seed: int, sigma: float) -> Path:
    """A copy of ``xyz`` in ``directory`` with every coordinate displaced by a Gaussian of
    standard deviation ``sigma`` (Angstrom), the generator seeded by ``seed`` (the count and
    comment lines are kept: mopt-rs reads the charge from the comment)."""
    import random

    rng = random.Random(seed)
    lines = xyz.read_text(encoding="utf-8").splitlines()
    out = lines[:2]
    for line in lines[2:]:
        words = line.split()
        if len(words) >= 4:
            coords = [float(w) + rng.gauss(0.0, sigma) for w in words[1:4]]
            out.append(f"{words[0]} " + " ".join(f"{c:.10f}" for c in coords))
        elif line.strip():
            out.append(line)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / xyz.name
    target.write_text("\n".join(out) + "\n", encoding="utf-8")
    return target


def with_method(options: list[str], extra: list[str]) -> list[str]:
    """The options of a case followed by those of a variant. The variant's ``+opt SUFFIX``
    appends ``SUFFIX`` to the method of ``-opt`` (``+opt _gpr_step``), and ``=opt OLD:NEW``
    replaces ``OLD`` in it by ``NEW`` (``=opt rsirfo:rsprfo``)."""
    options = list(options)
    rest: list[str] = []
    words = iter(extra)
    for word in words:
        if word in ("+opt", "=opt") and "-opt" in options:
            value = next(words, "")
            k = options.index("-opt") + 1
            if word == "+opt":
                options[k] += value
            else:
                old, _, new = value.partition(":")
                options[k] = options[k].replace(old, new)
        else:
            rest.append(word)
    return [*options, *rest]


def first_difference(
    a: list[dict[str, Any]], b: list[dict[str, Any]], tolerance: float
) -> int | None:
    """The first iteration whose energies differ by more than ``tolerance`` (Hartree)."""
    for k, (x, y) in enumerate(zip(a, b, strict=False)):
        if abs(x["energy"] - y["energy"]) > tolerance:
            return k
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("multioptpy_root", type=Path)
    parser.add_argument("quickstart_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--work", type=Path, default=Path.home() / ".cache" / "mopt-compare-work")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--variant", action="append", default=[], help="LABEL=OPTIONS of mopt-rs")
    parser.add_argument("--mopt", default="", help="the command that runs optmain of mopt-rs")
    parser.add_argument("--skip-multioptpy", action="store_true")
    parser.add_argument("--only-multioptpy", action="store_true", help="run MultiOptPy alone")
    parser.add_argument(
        "--reuse-multioptpy",
        type=Path,
        action="append",
        default=[],
        help="an earlier output whose MultiOptPy runs are taken instead of running it again",
    )
    parser.add_argument(
        "--replicas", type=int, default=1, help="starts per case (1: the structure as given)"
    )
    parser.add_argument("--replicas-only", action="store_true", help="the displaced starts alone")
    parser.add_argument(
        "--perturbation",
        type=float,
        default=0.03,
        help="standard deviation of the displacements of the replicas (Angstrom)",
    )
    args = parser.parse_args()
    reused: dict[str, Any] = {}
    for path in args.reuse_multioptpy:
        for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
            if "multioptpy" in case["runs"]:
                reused[case["case"]] = case["runs"]["multioptpy"]

    known = {case[0] for case in CASES}
    unknown = set(args.case) - known
    if unknown:
        parser.error(f"unknown cases {sorted(unknown)}; there are {sorted(known)}")
    command = (
        shlex.split(args.mopt)
        if args.mopt
        else [sys.executable, "-c", "from mopt_rs.cli import optmain; optmain()"]
    )
    variants: list[tuple[str, list[str], dict[str, str]]] = [("default", [], {})]
    for item in args.variant:
        label, _, options = item.partition("=")
        # Words NAME=VALUE with an upper-case NAME are environment variables of the run.
        words = shlex.split(options)
        env = dict(w.split("=", 1) for w in words if "=" in w and w.split("=", 1)[0].isupper())
        variants.append(
            (label, [w for w in words if not ("=" in w and w.split("=", 1)[0].isupper())], env)
        )

    results = []
    print(
        f"{'case':<22} {'program':<24} {'iterations':>10} {'converged':>9} {'final energy':>18} {'parts at':>8}"
    )
    jobs: list[tuple[str, str, list[str], Path]] = []
    for base, structure, options in CASES:
        if args.case and base not in args.case:
            continue
        xyz = (args.quickstart_dir / structure).resolve()
        if not xyz.is_file():
            xyz = (args.multioptpy_root / "test" / structure).resolve()
        if not args.replicas_only:
            jobs.append((base, structure, options, xyz))
        # Replicas: the same case from starting structures displaced at random (the iteration
        # counts of long runs change by tens of percent with the rounding of one step, so a
        # single start per case says little about a change of the method).
        for r in range(1, args.replicas):
            jobs.append(
                (
                    f"{base}~{r}",
                    structure,
                    options,
                    perturbed(xyz, args.work / "structures" / f"{base}~{r}", r, args.perturbation),
                )
            )
    for name, structure, options, xyz in jobs:
        entry: dict[str, Any] = {
            "case": name,
            "structure": structure,
            "options": options,
            "runs": {},
        }
        reference = None
        if name in reused:
            reference = reused[name]
            entry["runs"]["multioptpy"] = reference
        elif not args.skip_multioptpy:
            reference = run_multioptpy(
                args.multioptpy_root.resolve(), xyz, options, args.work / name / "multioptpy"
            )
            entry["runs"]["multioptpy"] = reference
        for label, extra, env in [] if args.only_multioptpy else variants:
            run = run_mopt(
                command, xyz, with_method(options, extra), args.work / name / f"mopt_{label}", env
            )
            if reference is not None:
                run["first_difference_1e-6"] = first_difference(
                    reference["frames"], run["frames"], 1e-6
                )
            entry["runs"][f"mopt-rs:{label}"] = run
        for program, run in entry["runs"].items():
            final = run["frames"][-1]["energy"] if run["frames"] else float("nan")
            parts = run.get("first_difference_1e-6")
            print(
                f"{name:<22} {program:<24} {run['iterations']:>10} {str(run['converged']):>9} "
                f"{final:>18.10f} {'' if parts is None else parts:>8}"
                + (f"  ERROR {run['error']}" if run.get("error") else "")
            )
        sys.stdout.flush()
        results.append(entry)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"calculator": CALCULATOR, "cases": results}, indent=1), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
