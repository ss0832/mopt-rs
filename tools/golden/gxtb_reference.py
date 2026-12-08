"""Reference g-xTB v2.0.1 data from gxtb-rs 0.5.2 (an independent implementation) and from the
official g-xTB program, for mopt-rs's g-xTB.

Run it inside WSL (Linux), from the repository root, with the gxtb-rs 0.5.2 Python wheel
(PyPI `gxtb-rs-python==0.5.2`, import name `gxtb_rs`; it brings numpy) in a virtual
environment, and the gxtb-rs 0.5.2 release CLI for the cross-check:

    python3 -m venv ~/gxtb-ref-venv && ~/gxtb-ref-venv/bin/pip install gxtb-rs-python==0.5.2
    ~/gxtb-ref-venv/bin/python -I tools/golden/gxtb_reference.py \
        --gxtb-rs ~/gxtb-rs-target/release/gxtb-rs \
        --out tests/golden \
        --axtb ../axtb-0.2.0/crates/gxtb/tests/reference_v2/reference \
        --oracle ../gxtb-rs-0.5.2/validation/oracle/official-v2.0.1

(`~/gxtb-rs-target/release/gxtb-rs` is `cargo build --release --bin gxtb-rs` of the gxtb-rs
0.5.2 source.) Apart from the wheel and numpy, only the standard library is used. `--jobs`
(default 2) calculations (library or CLI) run at once, each with RAYON_NUM_THREADS=2. `--only` restricts the
run to some output files (for example `--only gxtb_R,gxtb_official`).

Every value comes from the wheel's native API (`gxtb_rs.gxtb_native`, atomic units); the
call is recorded per record (`api_call`), with the equivalent CLI command (`cli_command`),
which is run on the same input as a cross-check (`cli_check`: its energy and gradient, and,
for R and U, the residuals of the last SCF cycle printed by `--scf-verbose`).

How each reference is requested:

* R: `single_point(numbers, positions, charge=Q, uhf=0, gradient=True, orbitals=True, ...)`;
  Hessian `hessian_report(..., method="analytic")`. CLI `gxtb-rs energy` / `gxtb-rs hessian`.
* U: the same with `uhf=M-1`; the broken-symmetry singlet with `unrestricted=True`
  (CLI `--unrestricted`). <S^2>, the spin densities and the shell spin populations are
  computed here from the returned orbitals (coefficients, occupations) and the overlap of
  `electronic_structure` (same geometry and charge, hence the same q-vSZP basis).
* RO: `roks(numbers, positions, charge=Q, uhf=M-1, tolerance=T, hessian=...)`
  (CLI `gxtb-rs roks [--roks-hessian]`).
* G: `gks(numbers, positions, charge=Q, uhf=M-1, order=0|1|2, spin_rotations=[[x, y, z,
  degrees], ...], spin_weights=True)` (CLI `gxtb-rs gks --gks-gradient|--gks-hessian
  --gks-spin x,y,z,deg ...`). The multiplicity only prepares the collinear seed.

Not offered by gxtb-rs 0.5.2 through Python or the CLI (so not stored): the per-term energy
breakdown and the Mulliken charges of the RO and G references (`roks` and `gks` return the
total energy only; their CLI reports print the UHF breakdown of the seed). The EEQ-BC charges
stored with RO and G records are those of `electronic_structure` for the same geometry and
charge (they depend on nothing else). For RO, <S^2> is not returned (high-spin ROKS is an
eigenfunction: S(S+1)).

Files written (`tests/golden/`):

* `gxtb_R.json`, `gxtb_U.json`, `gxtb_RO.json`, `gxtb_G.json`: one file per reference kind:
  total energy, per-term breakdown (R, U), analytic gradient, analytic Hessian (small cases),
  Mulliken atomic and shell charges (R, U), EEQ-BC charges, <S^2>, shell spin populations (U),
  per-shell and per-atom magnetization vectors (G), and the checks below.
* `gxtb_charge_multiplicity.json`: energies for charges -2..+2 times every allowed
  multiplicity up to 7 (H2O, O2, the triplet CH2 geometry, the Fe atom): R and G for singlets,
  U, RO and G above; failures are kept with `converged: false` and the program's message.
* `gxtb_size_consistency.json`: dimer energies at growing separation and the fragments alone,
  with E(AB) - sum E(fragments) and the EEQ-BC charges.
* `gxtb_official.json`: values of the official g-xTB program shipped with axtb 0.2.0
  (`reference_v2/reference`, xtb 6.7.1 + g-xTB 2.0.1, tight convergence where present) and
  with gxtb-rs 0.5.2 (`validation/oracle/official-v2.0.1`), with the gxtb-rs 0.5.2 values at
  the same geometry (`gxtb_rs_0_5_2`).

Conventions: Hartree, Bohr, Hartree/Bohr, Hartree/Bohr^2. Positions are stored flat (3N,
Bohr) at full precision and are exactly what the program was given. Geometries made here are
built in Angstrom and converted with 1.8897261246204404 Bohr/Angstrom (the factor of the
official program); the records of the four per-kind files are displaced by a seeded
pseudo-random vector (uniform, 0.02 Angstrom per component, seed crc32("disp:" + name)) so
that their gradients have no symmetry zeros, unless their note says otherwise. Hessians are
row-major 3N x 3N. Charges are positive for electron deficiency. Electronic temperature 0
(integer aufbau filling, the g-xTB default; passed explicitly as etemp=0).

Checks stored with each record (summarized at the end of the run):

* `fd_gradient`: central differences of the energy along 2 random unit directions
  (step 1e-3 Bohr, seed crc32("fd:" + name + ":" + kind)) against g.d; also at the half step
  and Richardson-extrapolated, (4 D(h/2) - D(h)) / 3, which removes the O(h^2) truncation
  error that dominates the plain 1e-3 Bohr difference (1e-8 .. 1e-6 here).
* `fd_hessian`: the same differences of the analytic gradient along the same 2 directions
  against H.d, and the largest asymmetry |H - H^T| of the stored matrix.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import zlib

BOHR_PER_ANGSTROM = 1.8897261246204404  # the official g-xTB / xtb value
SCF = {
    "scf_energy_tol": 1.0e-12,
    "scf_density_tol": 1.0e-10,
    "scf_residual_tol": 1.0e-9,
    "scf_max_cycles": 1000,
    "scf_max_cycles_gks": 8000,
    "roks_tolerance": 1.0e-10,
    "etemp_kelvin": 0.0,
    "mixer": "gxtb-rs default",
    "fallback_mixers_energy_only_files": ["soscf", "gdm"],
}
FALLBACK = SCF["fallback_mixers_energy_only_files"]
SCF_NOTE = (
    "keywords of gxtb_native (scf_energy_tol, scf_density_tol, scf_residual_tol, "
    "scf_max_cycles; scf_max_cycles_gks for gks, whose spinor SCF is damped and slow; "
    "roks_tolerance is roks(tolerance=), the max |orbital gradient| of the ROKS minimization; "
    "etemp=0). Reached residuals: R/U `cli_check.scf_last_cycle` (dE, dP, residual of the last "
    "cycle printed by the CLI with --scf-verbose, the same SCF), RO `roks_gradient_max`, G "
    "only `converged` (the spinor SCF met all three tolerances). In the charge/multiplicity, "
    "size-consistency and official files a calculation whose SCF fails with the default mixer "
    "is repeated with the fallback mixers in turn (record keys mixer_used, "
    "default_mixer_error); a different mixer can reach a different SCF solution."
)
FD_STEP = 1.0e-3
DISPLACEMENT_ANGSTROM = 0.02

SYMBOLS = [
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
]
NUMBER = {s: i + 1 for i, s in enumerate(SYMBOLS)}
# g-xTB valence electron counts of the elements used in the charge/multiplicity matrix.
VALENCE = {"H": 1, "C": 4, "N": 5, "O": 6, "Fe": 8}

API = {
    "R": "gxtb_native.single_point(numbers, positions, charge=Q, uhf=0, gradient=True, "
    "orbitals=True, etemp=0, scf_*=...)",
    "U": "gxtb_native.single_point(numbers, positions, charge=Q, uhf=M-1, gradient=True, "
    "orbitals=True, unrestricted=<forced>, etemp=0, scf_*=...)",
    "RO": "gxtb_native.roks(numbers, positions, charge=Q, uhf=M-1, tolerance=roks_tolerance, "
    "etemp=0, scf_*=...)",
    "G": "gxtb_native.gks(numbers, positions, charge=Q, uhf=M-1, order=1, spin_rotations=..., "
    "spin_weights=True, etemp=0, scf_*=...)",
}
API_HESSIAN = {
    "R": "gxtb_native.hessian_report(numbers, positions, charge=Q, uhf=0, method='analytic', ...)",
    "U": "gxtb_native.hessian_report(numbers, positions, charge=Q, uhf=M-1, "
    "method='analytic', ...)",
    "RO": "gxtb_native.roks(..., hessian=True)",
    "G": "gxtb_native.gks(..., order=2)",
}
CLI_HESSIAN = {
    "R": "gxtb-rs hessian INPUT.xyz --bohr --charge Q --multiplicity 1 --hessian-save H.txt",
    "U": "gxtb-rs hessian INPUT.xyz --bohr --charge Q --multiplicity M --hessian-save H.txt",
    "RO": "gxtb-rs roks INPUT.xyz --bohr --charge Q --multiplicity M --roks-hessian",
    "G": "gxtb-rs gks INPUT.xyz --bohr --charge Q --multiplicity M --gks-hessian [--gks-spin ...]",
}

# ------------------------------------------------------------------ geometry helpers


def add(a, b):
    return [a[i] + b[i] for i in range(3)]


def sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def scale(a, s):
    return [a[i] * s for i in range(3)]


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(a):
    n = math.sqrt(dot(a, a))
    return [x / n for x in a]


def zmat(rows):
    """rows: (symbol,), (symbol, (i, r)), (symbol, (i, r), (j, angle)),
    (symbol, (i, r), (j, angle), (k, dihedral)); 0-based references, Angstrom, degrees."""
    syms, xyz = [], []
    for n, row in enumerate(rows):
        syms.append(row[0])
        if n == 0:
            xyz.append([0.0, 0.0, 0.0])
            continue
        i, r = row[1]
        if n == 1:
            xyz.append(add(xyz[i], [0.0, 0.0, r]))
            continue
        j, ang = row[2]
        ang = math.radians(ang)
        if len(row) == 3:
            u = unit(sub(xyz[j], xyz[i]))
            perp = [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0]
            perp = unit(sub(perp, scale(u, dot(perp, u))))
            xyz.append(
                add(xyz[i], add(scale(u, r * math.cos(ang)), scale(perp, r * math.sin(ang))))
            )
            continue
        k, dih = row[3]
        dih = math.radians(dih)
        a, b, c = xyz[i], xyz[j], xyz[k]
        bc = unit(sub(a, b))
        nrm = unit(cross(sub(b, c), bc))
        m = cross(nrm, bc)
        d = [
            -r * math.cos(ang),
            r * math.sin(ang) * math.cos(dih),
            r * math.sin(ang) * math.sin(dih),
        ]
        xyz.append(add(a, add(scale(bc, d[0]), add(scale(m, d[1]), scale(nrm, d[2])))))
    return syms, xyz


def star(center, distances, ligands, dirs):
    syms = [center] + list(ligands)
    xyz = [[0.0, 0.0, 0.0]] + [scale(unit(d), r) for r, d in zip(distances, dirs, strict=False)]
    return syms, xyz


TETRA = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
PYRAMID = [[1, 0, -0.35], [-0.5, 0.8660254037844386, -0.35], [-0.5, -0.8660254037844386, -0.35]]
TRIGONAL = [[1, 0, 0], [-0.5, 0.8660254037844386, 0], [-0.5, -0.8660254037844386, 0]]


def diatomic(a, b, r):
    return [a, b], [[0.0, 0.0, 0.0], [0.0, 0.0, r]]


def atom(s):
    return [s], [[0.0, 0.0, 0.0]]


def benzene():
    syms, xyz = [], []
    for k in range(6):
        phi = math.radians(60.0 * k)
        syms.append("C")
        xyz.append([1.397 * math.cos(phi), 1.397 * math.sin(phi), 0.0])
    for k in range(6):
        phi = math.radians(60.0 * k)
        syms.append("H")
        xyz.append([2.481 * math.cos(phi), 2.481 * math.sin(phi), 0.0])
    return syms, xyz


def ethene():
    return zmat(
        [
            ("C",),
            ("C", (0, 1.339)),
            ("H", (0, 1.087), (1, 121.3)),
            ("H", (0, 1.087), (1, 121.3), (2, 180.0)),
            ("H", (1, 1.087), (0, 121.3), (2, 0.0)),
            ("H", (1, 1.087), (0, 121.3), (2, 180.0)),
        ]
    )


def formaldehyde():
    return zmat(
        [
            ("C",),
            ("O", (0, 1.205)),
            ("H", (0, 1.111), (1, 121.9)),
            ("H", (0, 1.111), (1, 121.9), (2, 180.0)),
        ]
    )


def water(r=0.958, a=104.5):
    return zmat([("O",), ("H", (0, r)), ("H", (0, r), (1, a))])


def methylene():
    """Triplet CH2 of the gxtb-rs size-consistency test (C at the origin, Angstrom)."""
    return ["C", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.9953, 0.4128], [0.0, -0.9953, 0.4128]]


def to_bohr(xyz):
    return [c * BOHR_PER_ANGSTROM for p in xyz for c in p]


def displaced_bohr(name, xyz):
    rng = random.Random(zlib.crc32(("disp:" + name).encode()))
    out = []
    for p in xyz:
        for c in p:
            out.append(
                (c + rng.uniform(-DISPLACEMENT_ANGSTROM, DISPLACEMENT_ANGSTROM)) * BOHR_PER_ANGSTROM
            )
    return out


def directions(name, n, count=2):
    rng = random.Random(zlib.crc32(("fd:" + name).encode()))
    out = []
    for _ in range(count):
        v = [rng.gauss(0.0, 1.0) for _ in range(n)]
        norm = math.sqrt(sum(x * x for x in v))
        out.append([x / norm for x in v])
    return out


# ------------------------------------------------------------------ the calculations (worker)


def plain(v):
    """numpy -> lists (matrices flattened row-major), recursively."""
    if hasattr(v, "tolist") and hasattr(v, "ndim"):
        return [float(x) for x in v.ravel().tolist()] if v.dtype.kind == "f" else v.ravel().tolist()
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if hasattr(v, "item"):
        return v.item()
    return v


def _density(orbset):
    import numpy as np

    c = np.asarray(orbset["coefficients"])
    f = np.asarray(orbset["occupations"])
    return (c * f) @ c.T


def compute(req):
    """One calculation through gxtb_native; returns a JSON-ready dict (`ok`, values).

    With `fallback_mixers`, a calculation whose SCF fails with the default mixer is repeated
    with each of them in turn; the record then says which mixer gave the value
    (`mixer_used`) and why the default did not (`default_mixer_error`)."""
    errors = []
    for mixer in [None] + list(req.get("fallback_mixers") or []):
        try:
            out = _compute(req, mixer)
        except BaseException as exc:  # refusal, non-convergence or a Rust panic, kept verbatim
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            errors.append(f"{type(exc).__name__}: {exc}")
            continue
        if mixer is not None:
            out["mixer_used"] = mixer
            out["default_mixer_error"] = errors[0]
            out["fallback_errors"] = errors[1:]
        return out
    return {"ok": False, "error": errors[0], "fallback_errors": errors[1:]}


def _compute(req, mixer=None):
    import numpy as np
    from gxtb_rs import gxtb_native as g

    z = np.array([NUMBER[s] for s in req["symbols"]], dtype=np.int64)
    x = np.array(req["positions"], dtype=float).reshape(-1, 3)
    kind = req["kind"]
    common = dict(
        charge=req["charge"],
        uhf=req["multiplicity"] - 1,
        etemp=SCF["etemp_kelvin"],
        scf_energy_tol=SCF["scf_energy_tol"],
        scf_density_tol=SCF["scf_density_tol"],
        scf_residual_tol=SCF["scf_residual_tol"],
        scf_max_cycles=SCF["scf_max_cycles"],
    )
    if mixer is not None:
        common["mixer"] = mixer
    out = {"ok": True}
    want_maps = req.get("maps", True)
    es = None
    if want_maps:
        # Geometry/charge-only quantities (q-vSZP basis, overlap, EEQ-BC charges, AO/shell/atom
        # maps). For a forced-UHF singlet this SCF is the restricted one: only its maps are used.
        es = g.electronic_structure(z, x, **common)
        out["eeq_bc_charges"] = plain(es["eeq_charges"])
        out["eeq_bc_charges_are_the_eeq_solution"] = bool(es["eeq_charges_are_seeded"])
        shell_atoms = list(es["mulliken"]["shell_atoms"])
    if kind in ("R", "U"):
        sp = g.single_point(
            z,
            x,
            gradient=req.get("gradient", True),
            orbitals=want_maps,
            unrestricted=bool(req.get("forced")),
            **common,
        )
        out["energy"] = float(sp["energy"])
        out["free_energy"] = float(sp["free_energy"])
        out["energy_breakdown"] = plain(sp["energy_breakdown"])
        if sp.get("gradient") is not None:
            out["gradient"] = plain(sp["gradient"])
        out["mulliken_atomic_charges"] = plain(sp["charges"])
        if sp.get("dipole") is not None:
            out["dipole"] = plain(sp["dipole"])
        out["warnings"] = plain(sp.get("warnings") or [])
        out["converged"] = True  # single_point raises on an unconverged SCF
        if want_maps:
            s = np.asarray(es["overlap"])
            ao_shell = np.asarray(es["mulliken"]["ao_shell"])
            ref = np.asarray(es["reference_shell_populations"])
            orb = sp["orbitals"]

            def shell_pop(p):
                return np.bincount(ao_shell, weights=(p * s).sum(axis=1), minlength=len(ref))

            if orb.get("restricted") is not None:
                p = _density(orb["restricted"])
            else:
                pa, pb = _density(orb["alpha"]), _density(orb["beta"])
                p = pa + pb
                na, nb = float(np.trace(pa @ s)), float(np.trace(pb @ s))
                sz = 0.5 * (na - nb)
                out["s_squared"] = sz * (sz + 1.0) + nb - float(np.trace(pa @ s @ pb @ s))
                out["alpha_electrons"], out["beta_electrons"] = na, nb
                out["mulliken_shell_spin_populations"] = plain(shell_pop(pa) - shell_pop(pb))
            shell_q = ref - shell_pop(p)
            out["mulliken_shell_charges"] = plain(shell_q)
            out["shell_atoms"] = shell_atoms
            atomic = np.bincount(np.asarray(shell_atoms), weights=shell_q, minlength=len(z))
            out["mulliken_charge_route_difference"] = float(
                np.abs(atomic - np.asarray(sp["charges"])).max()
            )
        if req.get("hessian"):
            hr = g.hessian_report(z, x, method="analytic", **common)
            out["hessian"] = {
                "api": API_HESSIAN[kind],
                "matrix": plain(hr["hessian"]),
                "symmetrized_by_program": True,
                "antisymmetry_before_symmetrization": float(hr["antisymmetry"]),
                "converged": bool(hr["converged"]),
                "max_cg_residual": plain(hr["max_residual"]),
                "warnings": plain(hr.get("warnings") or []),
            }
    elif kind == "RO":
        r = g.roks(
            z, x, tolerance=SCF["roks_tolerance"], hessian=bool(req.get("hessian")), **common
        )
        out["energy"] = float(r["energy"])
        out["gradient"] = plain(r["gradient"])
        out["converged"] = bool(r["converged"])
        for key in (
            "energy_electronic",
            "uhf_energy_electronic",
            "n_closed",
            "n_open",
            "cycles",
            "gradient_max",
            "multiplier_asymmetry",
        ):
            out[
                "roks_" + key if key in ("cycles", "gradient_max", "multiplier_asymmetry") else key
            ] = plain(r[key])
        s = (req["multiplicity"] - 1) / 2.0
        out["s_squared_exact"] = s * (s + 1.0)
        if req.get("hessian"):
            h = r["hessian"]
            out["hessian"] = {
                "api": API_HESSIAN[kind],
                "matrix": plain(h["hessian"]),
                "symmetrized_by_program": False,
                "asymmetry": float(h["asymmetry"]),
                "max_orbital_response_residual": float(h["max_residual"]),
            }
    elif kind == "G":
        common["scf_max_cycles"] = SCF["scf_max_cycles_gks"]
        order = 2 if req.get("hessian") else (1 if req.get("gradient", True) else 0)
        r = g.gks(
            z,
            x,
            order=order,
            spin_rotations=req.get("rotations") or None,
            spin_weights=True,
            **common,
        )
        out["energy"] = float(r["energy"])
        out["free_energy"] = float(r["free_energy"])
        out["converged"] = bool(r["converged"])
        out["scf_cycles"] = plain(r["scf_cycles"])
        out["warnings"] = plain(r.get("warnings") or [])
        if r.get("gradient") is not None:
            out["gradient"] = plain(r["gradient"])
        mag = np.asarray(r["shell_magnetization"]).reshape(-1, 3)
        out["shell_magnetization"] = plain(mag)
        if want_maps:
            per_atom = np.zeros((len(z), 3))
            for shell, atom_index in enumerate(shell_atoms):
                per_atom[atom_index] += mag[shell]
            out["atom_magnetization"] = plain(per_atom)
            out["shell_atoms"] = shell_atoms
            # Non-collinearity: largest |m_A x m_B| over atom pairs (0 for a collinear state).
            cr = 0.0
            for a in range(len(z)):
                for b in range(a + 1, len(z)):
                    cr = max(cr, float(np.linalg.norm(np.cross(per_atom[a], per_atom[b]))))
            out["max_atom_moment_cross_product"] = cr
        sa = r["spin_analysis"]
        out["s_squared"] = float(sa["spin_squared"])
        out["spin_analysis"] = plain(sa)
        out["spin_weights"] = plain(r["spin_weights"])
        if req.get("hessian"):
            out["hessian"] = {
                "api": API_HESSIAN[kind],
                "matrix": plain(r["hessian"]),
                "symmetrized_by_program": False,
                "asymmetry": float(r["hessian_asymmetry"]),
                "spin_rotation_nullity": plain(r.get("spin_rotation_nullity")),
                "smallest_orbital_curvature": plain(r.get("smallest_orbital_curvature")),
                "max_residual": plain(r.get("max_residual")),
            }
    else:
        raise ValueError(f"unknown kind {kind}")
    return out


# ------------------------------------------------------------------ the CLI cross-check


FLOAT = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"


def cli_args(req, xyz_name="INPUT.xyz"):
    kind = req["kind"]
    args = [
        {"R": "energy", "U": "energy", "RO": "roks", "G": "gks"}[kind],
        xyz_name,
        "--bohr",
        "--charge",
        str(req["charge"]),
        "--multiplicity",
        str(req["multiplicity"]),
    ]
    if req.get("forced"):
        args.append("--unrestricted")
    args += [
        "--scf-energy-tol",
        repr(SCF["scf_energy_tol"]),
        "--scf-density-tol",
        repr(SCF["scf_density_tol"]),
        "--scf-residual-tol",
        repr(SCF["scf_residual_tol"]),
        "--scf-max-cycles",
        str(SCF["scf_max_cycles_gks"] if kind == "G" else SCF["scf_max_cycles"]),
    ]
    if kind in ("R", "U"):
        args.append("--scf-verbose")
    if kind == "G":
        args.append("--gks-gradient")
        for r in req.get("rotations") or []:
            args += ["--gks-spin", ",".join(repr(float(v)) for v in r)]
    return args


def run_cli(cli, req, workdir, env):
    fd, xyz = tempfile.mkstemp(suffix=".xyz", dir=workdir)
    pos = req["positions"]
    with os.fdopen(fd, "w") as fh:
        fh.write(f"{len(req['symbols'])}\n{req['name']}\n")
        for k, s in enumerate(req["symbols"]):
            fh.write(f"{s} {pos[3 * k]!r} {pos[3 * k + 1]!r} {pos[3 * k + 2]!r}\n")
    proc = subprocess.run(
        [cli] + cli_args(req, xyz), capture_output=True, text=True, env=env, timeout=7200
    )
    kind = req["kind"]
    text = proc.stdout
    lines = text.splitlines()
    out = {"exit": proc.returncode}
    grad = []
    if kind in ("R", "U"):
        m = re.search(r"^total = (" + FLOAT + ")", text, re.M)
        if "gradient" in lines:
            i = lines.index("gradient") + 1
            while i < len(lines) and re.match(r"^\s+\d+\s", lines[i]):
                grad += [float(v) for v in lines[i].split()[1:4]]
                i += 1
        cyc = re.findall(
            r"^\s*\w+\s+(\d+) energy=\s*(\S+) dE=\s*(\S+) dP=\s*(\S+) residual=\s*(\S+)",
            text + "\n" + proc.stderr,
            re.M,
        )
        if cyc:
            c = cyc[-1]
            out["scf_last_cycle"] = {
                "cycle": int(c[0]),
                "energy_delta": float(c[2]),
                "density_rms": float(c[3]),
                "residual_rms": float(c[4]),
            }
    elif kind == "RO":
        m = re.search(r"ROKS total energy = (" + FLOAT + ") Eh", text)
        for i, line in enumerate(lines):
            if line.startswith("ROKS total energy"):
                j = i + 1
                while j < len(lines) and re.match(r"^\s+\d+\s+" + FLOAT, lines[j]):
                    grad += [float(v) for v in lines[j].split()[1:4]]
                    j += 1
    else:
        m = re.search(r"GKS total energy \(Eh\): (" + FLOAT + ")", text)
        tag = "# GKS analytic gradient (Eh/bohr)"
        if tag in lines:
            i = lines.index(tag) + 1
            while i < len(lines) and re.match("^" + FLOAT + " ", lines[i]):
                grad += [float(v) for v in lines[i].split()[:3]]
                i += 1
    out["energy"] = float(m.group(1)) if m else None
    out["gradient"] = grad or None
    if proc.returncode != 0 or not m:
        out["error"] = (proc.stderr or text)[-600:]
    return out


# ------------------------------------------------------------------ cases


def case(
    name,
    kind,
    charge,
    mult,
    geom,
    gradient=True,
    hessian=False,
    forced=False,
    rotations=None,
    displace=True,
    note=None,
):
    syms, xyz = geom
    out = {
        "name": name,
        "kind": kind,
        "charge": charge,
        "multiplicity": mult,
        "forced": forced,
        "symbols": list(syms),
        "positions": displaced_bohr(name, xyz) if displace else to_bohr(xyz),
        "gradient": gradient,
        "hessian": hessian,
        "rotations": rotations,
    }
    if note:
        out["note"] = note
    return out


def bohr_case(name, kind, charge, mult, syms, pos_bohr, note=None):
    out = case(name, kind, charge, mult, (syms, [[0, 0, 0]] * len(syms)), displace=False, note=note)
    out["positions"] = list(pos_bohr)
    return out


def read_axtb_gradient(path):
    """Bohr geometry and gradient of an xtb `gradient` file."""
    with open(path) as fh:
        rows = [
            line.split()
            for line in fh
            if line.strip() and not line.startswith("$") and "cycle" not in line
        ]
    nat = len(rows) // 2
    syms = [r[3].capitalize() for r in rows[:nat]]
    pos = [float(v) for r in rows[:nat] for v in r[:3]]
    grad = [float(v.replace("D", "E")) for r in rows[nat:] for v in r[:3]]
    return syms, pos, grad


def r_cases(axtb):
    hess = {"H2", "H2O", "NH3", "CH4", "HCN", "formaldehyde"}
    geoms = [
        ("H2", 0, diatomic("H", "H", 0.741)),
        ("H2O", 0, water()),
        ("NH3", 0, star("N", [1.012] * 3, ["H"] * 3, PYRAMID)),
        ("CH4", 0, star("C", [1.087] * 4, ["H"] * 4, TETRA)),
        ("HCN", 0, (["C", "N", "H"], [[0, 0, 0], [0, 0, 1.156], [0, 0, -1.066]])),
        ("formaldehyde", 0, formaldehyde()),
        ("ethene", 0, ethene()),
        ("benzene", 0, benzene()),
        ("CO2", 0, (["C", "O", "O"], [[0, 0, 0], [0, 0, 1.160], [0, 0, -1.160]])),
        ("HF", 0, diatomic("F", "H", 0.917)),
        ("LiH", 0, diatomic("Li", "H", 1.595)),
        ("NH4+", 1, star("N", [1.030] * 4, ["H"] * 4, TETRA)),
        ("OH-", -1, diatomic("O", "H", 0.970)),
        (
            "H3O+",
            1,
            star(
                "O",
                [0.980] * 3,
                ["H"] * 3,
                [
                    [1, 0, -0.30],
                    [-0.5, 0.8660254037844386, -0.30],
                    [-0.5, -0.8660254037844386, -0.30],
                ],
            ),
        ),
        ("SiH4", 0, star("Si", [1.480] * 4, ["H"] * 4, TETRA)),
        ("PH3", 0, star("P", [1.420] * 3, ["H"] * 3, PYRAMID)),
        ("HCl", 0, diatomic("Cl", "H", 1.275)),
        ("HBr", 0, diatomic("Br", "H", 1.414)),
    ]
    out = [case(n, "R", q, 1, g, hessian=n in hess) for n, q, g in geoms]
    syms, pos, _ = read_axtb_gradient(os.path.join(axtb, "nickel_tetracarbonyl", "gradient_tight"))
    out.append(
        bohr_case(
            "Ni(CO)4",
            "R",
            0,
            1,
            syms,
            pos,
            note="geometry of axtb reference_v2/reference/nickel_tetracarbonyl "
            "(gradient_tight, Bohr), not displaced; energy and gradient only",
        )
    )
    return out


def open_shell_geoms():
    return {
        "H": atom("H"),
        "O2_triplet": diatomic("O", "O", 1.208),
        "CH2_triplet": methylene(),
        "CH3": star("C", [1.079] * 3, ["H"] * 3, TRIGONAL),
        "OH": diatomic("O", "H", 0.970),
        "NO": diatomic("N", "O", 1.151),
        "H2O+": water(1.000, 109.0),
        "O2-": diatomic("O", "O", 1.330),
        "N_quartet": atom("N"),
    }


OPEN_SHELL = {  # name: (charge, multiplicity)
    "H": (0, 2),
    "O2_triplet": (0, 3),
    "CH2_triplet": (0, 3),
    "CH3": (0, 2),
    "OH": (0, 2),
    "NO": (0, 2),
    "H2O+": (1, 2),
    "O2-": (-1, 2),
    "N_quartet": (0, 4),
}


def u_cases(oracle):
    g = open_shell_geoms()
    hess = {"OH", "CH2_triplet", "O2_triplet", "CH3"}
    out = [case(n, "U", q, m, g[n], hessian=n in hess) for n, (q, m) in OPEN_SHELL.items()]
    with open(os.path.join(oracle, "distorted", "A025_MnCl2.json")) as fh:
        d = json.load(fh)
    geo = d["input"]["geometry"]
    out.append(
        bohr_case(
            "MnCl2_sextet",
            "U",
            0,
            6,
            geo["symbols"],
            to_bohr(geo["angstrom"]),
            note="geometry of the gxtb-rs oracle case distorted/A025_MnCl2 "
            "(official g-xTB: uhf 5, see gxtb_official.json), not displaced; "
            "the default, soscf and gdm mixers reach the same state here and "
            "at the finite-difference points (unlike CuCl2 and FeCl2, see the "
            "report)",
        )
    )
    out.append(
        case(
            "H2_stretched_bs",
            "U",
            0,
            1,
            diatomic("H", "H", 2.5),
            forced=True,
            note="H-H 2.5 Angstrom (displaced), broken-symmetry M_s = 0 UHF "
            "(unrestricted=True / --unrestricted)",
        )
    )
    return out


def ro_cases():
    g = open_shell_geoms()
    hess = {"OH", "CH2_triplet", "O2_triplet", "CH3"}
    return [
        case(n, "RO", OPEN_SHELL[n][0], OPEN_SHELL[n][1], g[n], hessian=n in hess)
        for n in ["CH2_triplet", "O2_triplet", "CH3", "OH", "NO", "N_quartet"]
    ]


def h3(sides):
    """A triangle with sides (|12|, |13|, |23|) in Bohr, as Angstrom positions."""
    a, b, c = sides
    x = (a * a + b * b - c * c) / (2 * a)
    y = math.sqrt(b * b - x * x)
    return ["H", "H", "H"], [
        [0, 0, 0],
        [a / BOHR_PER_ANGSTROM, 0, 0],
        [x / BOHR_PER_ANGSTROM, y / BOHR_PER_ANGSTROM, 0],
    ]


def g_cases():
    g = open_shell_geoms()
    out = []
    for n, hess in (("H", False), ("O2_triplet", True), ("CH2_triplet", True), ("CH3", True)):
        q, m = OPEN_SHELL[n]
        out.append(
            case(
                n,
                "G",
                q,
                m,
                g[n],
                hessian=hess,
                note="collinear limit (no seed rotation): must equal the U record",
            )
        )
    spin120 = [[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 120.0], [0.0, 1.0, 0.0, 240.0]]
    out.append(
        case(
            "H3_triangle_120",
            "G",
            0,
            4,
            h3((4.0, 4.0, 4.0)),
            rotations=spin120,
            hessian=True,
            displace=False,
            note="equilateral H3, side 4 Bohr, not displaced (the gxtb-rs test "
            "frustrated_hydrogen_triangle_geometry): collinear quartet seed (all "
            "three spins along z), rotated per atom by 0, 120, 240 degrees about y",
        )
    )
    out.append(
        case(
            "H3_scalene_120",
            "G",
            0,
            4,
            h3((4.0, 4.1, 4.2)),
            rotations=spin120,
            displace=False,
            note="scalene H3, sides |12| = 4.0, |13| = 4.1, |23| = 4.2 Bohr, not "
            "displaced: the same seed",
        )
    )
    li3 = h3((5.5, 5.5, 5.5))
    out.append(
        case(
            "Li3_triangle_120",
            "G",
            0,
            4,
            (["Li"] * 3, li3[1]),
            rotations=spin120,
            displace=False,
            note="equilateral Li3, side 5.5 Bohr, not displaced: collinear quartet seed "
            "rotated per atom by 0, 120, 240 degrees about y",
        )
    )
    o2 = case(
        "O2_triplet_90",
        "G",
        0,
        3,
        g["O2_triplet"],
        rotations=[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 90.0]],
        note="the geometry of the O2_triplet record (same displacement) with the seed spin "
        "of the second atom turned by 90 degrees about x (shows whether the spinor "
        "SCF returns to the collinear state)",
    )
    o2["positions"] = displaced_bohr("O2_triplet", g["O2_triplet"][1])
    out.append(o2)
    return out


# ------------------------------------------------------------------ assembly


class Runner:
    def __init__(self, cli, jobs, workdir):
        self.cli = cli
        self.workdir = workdir
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("DIAG_")}
        self.env["RAYON_NUM_THREADS"] = "2"
        os.environ.update({"RAYON_NUM_THREADS": "2"})
        for k in [k for k in os.environ if k.startswith("DIAG_")]:
            del os.environ[k]  # gxtb-rs development overrides must not leak in
        # One pool for both the library calculations and the CLI runs: at most `jobs` at once.
        self.procs = concurrent.futures.ProcessPoolExecutor(max_workers=jobs)

    def calc(self, req):
        return self.procs.submit(compute, req)

    def cli_run(self, req):
        return self.procs.submit(run_cli, self.cli, req, self.workdir, self.env)


def matvec(m, v):
    n = len(v)
    return [sum(m[i * n + j] * v[j] for j in range(n)) for i in range(n)]


def base_record(req):
    rec = {
        "name": req["name"],
        "reference_kind": req["kind"],
        "charge": req["charge"],
        "multiplicity": req["multiplicity"],
        "unpaired_electrons": req["multiplicity"] - 1,
        "forced_unrestricted": req["forced"],
        "symbols": req["symbols"],
        "numbers": [NUMBER[s] for s in req["symbols"]],
        "positions_bohr": req["positions"],
    }
    if req.get("rotations"):
        rec["gks_seed_rotations_axis_xyz_angle_degrees"] = req["rotations"]
    if req.get("note"):
        rec["note"] = req["note"]
    return rec


def run_kind(runner, cases, checks):
    """Main calculation, CLI cross-check and finite-difference checks of every case."""
    jobs = []
    for req in cases:
        main = runner.calc(req)
        cli = runner.cli_run(req)
        fd = []
        for d in directions(req["name"] + ":" + req["kind"], len(req["positions"])):
            points = {}
            for step in (FD_STEP, 0.5 * FD_STEP):
                for sign in (1.0, -1.0):
                    r = dict(req, hessian=False, gradient=bool(req.get("hessian")), maps=False)
                    r["positions"] = [
                        p + sign * step * v for p, v in zip(req["positions"], d, strict=False)
                    ]
                    points[(step, sign)] = runner.calc(r)
            fd.append((d, points))
        jobs.append((req, main, cli, fd))
    records = []
    for req, main, cli, fd in jobs:
        res = main.result()
        rec = base_record(req)
        rec["api_call"] = API[req["kind"]] + (
            "; Hessian: " + API_HESSIAN[req["kind"]] if req.get("hessian") else ""
        )
        rec["cli_command"] = "gxtb-rs " + " ".join(cli_args(req))
        if req.get("hessian"):
            rec["cli_command_hessian"] = CLI_HESSIAN[req["kind"]]
        if not res.get("ok"):
            rec["converged"] = False
            rec["error"] = res.get("error")
        else:
            rec.update({k: v for k, v in res.items() if k != "ok"})
        c = cli.result()
        if rec.get("energy") is not None and c.get("energy") is not None:
            c["energy_difference"] = c["energy"] - rec["energy"]
            if (
                c.get("gradient")
                and rec.get("gradient")
                and len(c["gradient"]) == len(rec["gradient"])
            ):
                c["gradient_max_difference"] = max(
                    abs(a - b) for a, b in zip(c["gradient"], rec["gradient"], strict=False)
                )
        c.pop("gradient", None)
        rec["cli_check"] = c
        if "gradient" in rec:
            g = rec["gradient"]
            rows, hrows = [], []
            h, h2 = FD_STEP, 0.5 * FD_STEP
            for d, points in fd:
                res_ = {k: f.result() for k, f in points.items()}
                bad = [v for v in res_.values() if not v.get("ok")]
                if bad:
                    rows.append({"error": bad[0].get("error")})
                    continue
                e = {k: v["energy"] for k, v in res_.items()}
                fd1 = (e[(h, 1.0)] - e[(h, -1.0)]) / (2 * h)
                fd2 = (e[(h2, 1.0)] - e[(h2, -1.0)]) / (2 * h2)
                rich = (4.0 * fd2 - fd1) / 3.0
                an = sum(a * b for a, b in zip(g, d, strict=False))
                rows.append(
                    {
                        "analytic": an,
                        "central_difference": fd1,
                        "abs_error": abs(an - fd1),
                        "central_difference_half_step": fd2,
                        "richardson": rich,
                        "abs_error_richardson": abs(an - rich),
                    }
                )
                if "hessian" in rec:
                    hd = matvec(rec["hessian"]["matrix"], d)
                    gr = {k: v["gradient"] for k, v in res_.items()}
                    c1 = [
                        (a - b) / (2 * h) for a, b in zip(gr[(h, 1.0)], gr[(h, -1.0)], strict=False)
                    ]
                    c2 = [
                        (a - b) / (2 * h2)
                        for a, b in zip(gr[(h2, 1.0)], gr[(h2, -1.0)], strict=False)
                    ]
                    cr = [(4.0 * b - a) / 3.0 for a, b in zip(c1, c2, strict=False)]
                    hrows.append(
                        {
                            "max_abs_error": max(abs(a - b) for a, b in zip(hd, c1, strict=False)),
                            "max_abs_error_richardson": max(
                                abs(a - b) for a, b in zip(hd, cr, strict=False)
                            ),
                            "max_abs_H_d": max(abs(a) for a in hd),
                        }
                    )
            rec["fd_gradient"] = {
                "step_bohr": h,
                "half_step_bohr": h2,
                "directions": "2 random unit vectors",
                "note": "abs_error: central difference at step_bohr (O(h^2) truncation "
                "included); abs_error_richardson: (4 D(h/2) - D(h)) / 3",
                "results": rows,
            }
            checks.append(
                (
                    req["kind"],
                    req["name"],
                    "gradient FD",
                    max([r.get("abs_error", float("inf")) for r in rows]),
                )
            )
            checks.append(
                (
                    req["kind"],
                    req["name"],
                    "gradient FD Richardson",
                    max([r.get("abs_error_richardson", float("inf")) for r in rows]),
                )
            )
            if "hessian" in rec:
                h = rec["hessian"]["matrix"]
                n = len(g)
                asym = max(abs(h[i * n + j] - h[j * n + i]) for i in range(n) for j in range(n))
                rec["fd_hessian"] = {
                    "step_bohr": FD_STEP,
                    "directions": "the 2 of fd_gradient",
                    "results": hrows,
                    "max_asymmetry_of_stored_matrix": asym,
                }
                checks.append(
                    (
                        req["kind"],
                        req["name"],
                        "Hessian FD",
                        max([r["max_abs_error"] for r in hrows] or [float("inf")]),
                    )
                )
                checks.append(
                    (
                        req["kind"],
                        req["name"],
                        "Hessian FD Richardson",
                        max([r["max_abs_error_richardson"] for r in hrows] or [float("inf")]),
                    )
                )
                checks.append(
                    (
                        req["kind"],
                        req["name"],
                        "Hessian asymmetry",
                        rec["hessian"].get(
                            "asymmetry", rec["hessian"].get("antisymmetry_before_symmetrization")
                        ),
                    )
                )
        else:
            checks.append((req["kind"], req["name"], "FAILED", rec.get("error")))
        if c.get("energy_difference") is not None:
            checks.append((req["kind"], req["name"], "CLI energy", abs(c["energy_difference"])))
        records.append(rec)
        print(
            f"{req['kind']:3s} {req['name']:22s} E = {rec.get('energy')}  "
            f"conv = {rec.get('converged')}  cli dE = {c.get('energy_difference')}",
            flush=True,
        )
    return records


def header(description, extra=None):
    import gxtb_rs

    doc = {
        "description": description,
        "program": f"gxtb-rs {gxtb_rs.__version__}",
        "program_note": "gxtb-rs (independent Rust implementation of g-xTB v2.0.1 preliminary), "
        "Python wheel gxtb-rs-python (gxtb_rs.gxtb_native, standard embedded "
        "parameters); the release CLI of the same version as a cross-check",
        "generator": "tools/golden/gxtb_reference.py",
        "units": {
            "positions": "Bohr",
            "energy": "Hartree",
            "gradient": "Hartree/Bohr",
            "hessian": "Hartree/Bohr^2 (3N x 3N, row-major)",
            "charges": "e (Mulliken / EEQ-BC, positive = electron deficient)",
            "magnetization": "electron (per-shell vectors <sigma>; per atom = sum over its shells)",
            "dipole": "e*Bohr",
        },
        "bohr_per_angstrom": BOHR_PER_ANGSTROM,
        "scf": SCF,
        "scf_note": SCF_NOTE,
    }
    if extra:
        doc.update(extra)
    return doc


def write(path, doc):
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=1)
        fh.write("\n")
    print(f"wrote {path} ({os.path.getsize(path)} bytes)", flush=True)


# ------------------------------------------------------------------ matrix and size consistency


def matrix_cases():
    systems = [
        ("H2O", water()),
        ("O2", diatomic("O", "O", 1.208)),
        ("CH2", methylene()),
        ("Fe_atom", atom("Fe")),
    ]
    out = []
    for name, geom in systems:
        nval = sum(VALENCE[s] for s in geom[0])
        for q in range(-2, 3):
            n = nval - q
            for mult in range(1, 8):
                if (n + mult - 1) % 2 or mult - 1 > n:
                    continue
                for kind in ["R", "G"] if mult == 1 else ["U", "RO", "G"]:
                    r = case(
                        f"{name}_q{q:+d}_m{mult}",
                        kind,
                        q,
                        mult,
                        geom,
                        gradient=False,
                        displace=False,
                    )
                    r["system"] = name
                    r["maps"] = False
                    r["fallback_mixers"] = FALLBACK
                    out.append(r)
    return out


def run_matrix(runner):
    cases = matrix_cases()
    futs = [(r, runner.calc(r)) for r in cases]
    rows = []
    for r, f in futs:
        res = f.result()
        row = {
            "system": r["system"],
            "reference_kind": r["kind"],
            "charge": r["charge"],
            "multiplicity": r["multiplicity"],
        }
        if res.get("ok"):
            row["converged"] = bool(res.get("converged"))
            row["energy"] = res["energy"]
            for k in (
                "s_squared",
                "roks_gradient_max",
                "scf_cycles",
                "mixer_used",
                "default_mixer_error",
            ):
                if k in res:
                    row[k] = res[k]
        else:
            row["converged"] = False
            row["error"] = res.get("error")
        rows.append(row)
        print(
            f"matrix {row['system']:8s} q={row['charge']:+d} m={row['multiplicity']} "
            f"{row['reference_kind']:2s} E = {row.get('energy')} conv = {row['converged']}",
            flush=True,
        )
    geoms = {}
    for r in cases:
        geoms.setdefault(r["system"], {"symbols": r["symbols"], "positions_bohr": r["positions"]})
    return header(
        "g-xTB energies (no gradient) for charges -2..+2 and every multiplicity from the lowest "
        "allowed up to 7, per reference kind: R and G (unrotated seed) for singlets, U, RO and G "
        "(unrotated seed) above. Failed calculations are kept with converged = false and the "
        "program's message. Geometries are not displaced.",
        {"geometries": geoms, "api_call": API, "entries": rows},
    )


def shifted(geom, dx):
    syms, xyz = geom
    return syms, [[p[0] + dx, p[1], p[2]] for p in xyz]


def combine(a, b):
    return a[0] + b[0], a[1] + b[1]


def slim(req, res):
    e = {
        "name": req["name"],
        "reference_kind": req["kind"],
        "charge": req["charge"],
        "multiplicity": req["multiplicity"],
        "symbols": req["symbols"],
        "positions_bohr": req["positions"],
    }
    if res.get("ok"):
        for k in (
            "converged",
            "energy",
            "energy_breakdown",
            "eeq_bc_charges",
            "mulliken_atomic_charges",
            "s_squared",
            "roks_gradient_max",
            "mixer_used",
            "default_mixer_error",
        ):
            if k in res:
                e[k] = res[k]
    else:
        e["converged"] = False
        e["error"] = res.get("error")
    return e


def run_size(runner):
    a = 1.0 / BOHR_PER_ANGSTROM
    h2 = (["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    ch2, w, na, cl = methylene(), water(), atom("Na"), atom("Cl")
    probes = [
        (
            "CH2(triplet) + H2",
            [("CH2_triplet", ch2, 0, 3), ("H2", h2, 0, 1)],
            [
                (f"CH2+H2_{d}bohr", combine(ch2, shifted(h2, d * a)), 0, 3, d)
                for d in (25, 50, 100, 200)
            ],
            ["U", "RO"],
        ),
        (
            "H2O + H2O (copy translated along x)",
            [("H2O_a", w, 0, 1), ("H2O_b", w, 0, 1)],
            [
                (f"H2O+H2O_{d}bohr", combine(w, shifted(w, d * a)), 0, 1, d)
                for d in (4, 6, 10, 25, 60)
            ],
            ["R"],
        ),
        (
            "Na+ ... Cl- (neutral closed-shell pair)",
            [("Na+", na, 1, 1), ("Cl-", cl, -1, 1)],
            [(f"NaCl_{d}bohr", combine(na, shifted(cl, d * a)), 0, 1, d) for d in (10, 25, 60)],
            ["R"],
        ),
    ]
    out = []
    for title, frags, dims, kinds in probes:
        for kind in kinds:
            fr = [
                dict(
                    case(n, kind if m > 1 else "R", q, m, g, gradient=False, displace=False),
                    fallback_mixers=FALLBACK,
                )
                for n, g, q, m in frags
            ]
            dr = [
                (
                    dict(
                        case(n, kind, q, m, g, gradient=False, displace=False),
                        fallback_mixers=FALLBACK,
                    ),
                    d,
                )
                for n, g, q, m, d in dims
            ]
            ff = [(r, runner.calc(r)) for r in fr]
            dd = [(r, d, runner.calc(r)) for r, d in dr]
            fragments = [slim(r, f.result()) for r, f in ff]
            fsum = sum(f.get("energy", float("nan")) for f in fragments)
            dimers = []
            for r, d, f in dd:
                e = slim(r, f.result())
                e["separation_bohr"] = d
                if e.get("energy") is not None:
                    e["non_additivity"] = e["energy"] - fsum
                dimers.append(e)
                print(
                    f"size {kind:2s} {r['name']:22s} E(AB) - sum = {e.get('non_additivity')}",
                    flush=True,
                )
            out.append(
                {
                    "probe": title,
                    "dimer_reference_kind": kind,
                    "fragments": fragments,
                    "fragment_energy_sum": fsum,
                    "dimers": dimers,
                }
            )
    return header(
        "Size-consistency probes (energies only): E(AB) - sum E(fragments) at growing "
        "separation, with the EEQ-BC charges. Separations are along x between the first atoms "
        "of the two fragments; the second fragment is the first one's geometry translated. "
        "The CH2 + H2 non-additivity is the g-xTB model's (global EEQ-BC basis-charge "
        "equilibration; gxtb-rs 0.5.2 CHANGELOG: -8.707e-5 Eh, the same in the official "
        "g-xTB v2.0.1). In the RO probes the closed-shell H2 fragment is R.",
        {"probes": out, "api_call": API},
    )


# ------------------------------------------------------------------ official values


ORACLE_PICKS = [
    "distorted/A001_H2",
    "distorted/A003_LiH",
    "distorted/A006_CH4",
    "distorted/A007_NH3",
    "distorted/A008_H2O",
    "distorted/A009_HF",
    "distorted/A014_SiH4",
    "distorted/A015_PH3",
    "distorted/A017_HCl",
    "distorted/A035_HBr",
    "distorted/A030_ZnCl2",
    "distorted/A023_VCl4",
    "distorted/A024_CrCl2",
    "distorted/A025_MnCl2",
    "distorted/A026_FeCl2",
    "distorted/A027_CoCl2",
    "distorted/A028_NiCl2",
    "distorted/A029_CuCl2",
    "noncovalent/nc01_water2",
    "noncovalent/nc32_na_water",
    "organometallic/om20_VCO6",
    "organometallic/om33_nickelocene",
]


def official_entries(axtb, oracle):
    entries = []
    for mol in sorted(os.listdir(axtb)):
        d = os.path.join(axtb, mol)
        if not os.path.isfile(os.path.join(d, "summary.json")):
            continue
        with open(os.path.join(d, "input.json")) as fh:
            inp = json.load(fh)
        with open(os.path.join(d, "summary.json")) as fh:
            summ = json.load(fh)
        gfile = (
            "gradient_tight" if os.path.isfile(os.path.join(d, "gradient_tight")) else "gradient"
        )
        syms, pos, grad = read_axtb_gradient(os.path.join(d, gfile))
        tight = summ.get("tight")
        entries.append(
            {
                "name": mol,
                "set": "axtb reference_v2/reference",
                "source": f"axtb-0.2.0/crates/gxtb/tests/reference_v2/reference/{mol}/"
                f"{{{gfile},summary.json,input.json}}",
                "program": inp.get("program"),
                "command": inp.get("command"),
                "charge": inp["charge"],
                "unpaired_electrons": inp["uhf"],
                "symbols": syms,
                "positions_bohr": pos,
                "geometry_note": f"Bohr coordinates as printed by the official program ({gfile})",
                "total_energy": tight["total_energy"] if tight else summ["total_energy"],
                "total_energy_default_accuracy": summ["total_energy"],
                "convergence": tight
                and {k: tight[k] for k in ("econv", "pconv") if k in tight}
                or {"econv": summ.get("econv"), "pconv": summ.get("pconv")},
                "gradient": grad,
                "gradient_source": gfile,
                "terms": summ.get("terms"),
                "terms_note": "official per-term energies as read by axtb from the official program "
                "(its term names; default accuracy)",
                "charges": summ.get("charges"),
            }
        )
    for pick in ORACLE_PICKS:
        with open(os.path.join(oracle, pick + ".json")) as fh:
            d = json.load(fh)
        inp = d["input"]
        geo = inp["geometry"]
        entries.append(
            {
                "name": d["id"],
                "set": "gxtb-rs oracle official-v2.0.1/" + d["set"],
                "source": f"gxtb-rs-0.5.2/validation/oracle/official-v2.0.1/{pick}.json",
                "program": d["program"]["name"],
                "command": "xtb " + inp["command"],
                "charge": d["charge"],
                "unpaired_electrons": d["uhf"],
                "symbols": geo["symbols"],
                "positions_bohr": to_bohr(geo["angstrom"]),
                "positions_angstrom": geo["angstrom"],
                "geometry_note": "converted from the Angstrom input with bohr_per_angstrom",
                "total_energy": inp["total_eh"],
                "convergence": {"official_accuracy": inp.get("official_accuracy")},
                "gradient": [v for row in inp["gradient_eh_per_bohr"] for v in row],
                "terms": {
                    "core_increment": inp.get("core_increment_eh"),
                    "dispersion": inp.get("dispersion_eh"),
                    "electronic": inp.get("electronic_eh"),
                },
                "terms_note": "only the increment, (non-self-consistent) dispersion and electronic "
                "parts are given",
                "charges": inp.get("charges"),
                "dipole": inp.get("dipole_au"),
                "wavefunction": inp.get("wavefunction"),
            }
        )
    return entries


def run_official(runner, axtb, oracle):
    entries = official_entries(axtb, oracle)
    futs = []
    for e in entries:
        mult = e["unpaired_electrons"] + 1
        req = {
            "name": e["name"],
            "kind": "R" if mult == 1 else "U",
            "charge": e["charge"],
            "multiplicity": mult,
            "forced": False,
            "symbols": e["symbols"],
            "positions": e["positions_bohr"],
            "gradient": True,
            "hessian": False,
            "fallback_mixers": FALLBACK,
        }
        futs.append((e, req, runner.calc(req)))
    for e, req, f in futs:
        res = f.result()
        chk = {"reference_kind": req["kind"], "api_call": API[req["kind"]]}
        if res.get("ok"):
            chk["energy"] = res["energy"]
            chk["energy_difference"] = res["energy"] - e["total_energy"]
            chk["gradient_max_difference"] = max(
                abs(a - b) for a, b in zip(res["gradient"], e["gradient"], strict=False)
            )
            if e.get("charges"):
                chk["charges_max_difference"] = max(
                    abs(a - b)
                    for a, b in zip(res["mulliken_atomic_charges"], e["charges"], strict=False)
                )
            for k in ("s_squared", "mixer_used", "default_mixer_error"):
                if k in res:
                    chk[k] = res[k]
        else:
            chk["error"] = res.get("error")
        e["gxtb_rs_0_5_2"] = chk
        print(
            f"official {e['name']:24s} dE = {chk.get('energy_difference')}  "
            f"dg = {chk.get('gradient_max_difference')}",
            flush=True,
        )
    return {
        "description": "Values of the official g-xTB v2.0.1 (preliminary) program (xtb 6.7.1 "
        "with --gxtb, grimme-lab/g-xtb) as shipped with axtb 0.2.0 and gxtb-rs "
        "0.5.2, with the gxtb-rs 0.5.2 values at the same geometry "
        "('gxtb_rs_0_5_2'; SCF settings as 'scf').",
        "generator": "tools/golden/gxtb_reference.py",
        "units": {
            "positions": "Bohr",
            "energy": "Hartree",
            "gradient": "Hartree/Bohr",
            "charges": "e (Mulliken of the official program)",
            "dipole": "e*Bohr",
        },
        "bohr_per_angstrom": BOHR_PER_ANGSTROM,
        "bohr_per_angstrom_note": "used to convert the Angstrom geometries of the oracle set "
        "(the official program's own factor)",
        "scf": SCF,
        "entries": entries,
    }


# ------------------------------------------------------------------ main


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    parent = os.path.dirname(root)
    p = argparse.ArgumentParser(description="g-xTB reference data from gxtb-rs 0.5.2")
    p.add_argument("--gxtb-rs", required=True, help="gxtb-rs 0.5.2 release CLI")
    p.add_argument("--out", default=os.path.join(root, "tests", "golden"))
    p.add_argument(
        "--axtb",
        default=os.path.join(
            parent, "axtb-0.2.0", "crates", "gxtb", "tests", "reference_v2", "reference"
        ),
    )
    p.add_argument(
        "--oracle",
        default=os.path.join(parent, "gxtb-rs-0.5.2", "validation", "oracle", "official-v2.0.1"),
    )
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--only", default="")
    args = p.parse_args()
    only = set(filter(None, args.only.split(",")))

    def want(name):
        return not only or name in only

    started = time.time()
    checks = []
    with tempfile.TemporaryDirectory() as work:
        runner = Runner(os.path.expanduser(args.gxtb_rs), args.jobs, work)
        kinds = [
            ("gxtb_R", "R", lambda: r_cases(args.axtb), "Restricted closed-shell g-xTB (R)."),
            (
                "gxtb_U",
                "U",
                lambda: u_cases(args.oracle),
                "Unrestricted g-xTB (U): open shells at their multiplicity, and a broken-symmetry "
                "singlet with forced UHF.",
            ),
            (
                "gxtb_RO",
                "RO",
                ro_cases,
                "Restricted open-shell high-spin g-xTB (RO: the ROKS minimum of the UHF "
                "functional). No per-term breakdown or Mulliken charges: not offered by gxtb-rs.",
            ),
            (
                "gxtb_G",
                "G",
                g_cases,
                "Generalized non-collinear two-component spinor g-xTB (G, GKS): collinear limits "
                "(equal to U) and non-collinear seeds. No per-term breakdown or Mulliken charges: "
                "not offered by gxtb-rs.",
            ),
        ]
        for fname, kind, make, desc in kinds:
            if not want(fname):
                continue
            t0 = time.time()
            recs = run_kind(runner, make(), checks)
            write(
                os.path.join(args.out, fname + ".json"),
                header(
                    desc,
                    {
                        "reference_kind": kind,
                        "api_call": API[kind],
                        "api_call_hessian": API_HESSIAN[kind],
                        "cases": recs,
                    },
                ),
            )
            print(f"{fname}: {time.time() - t0:.1f} s", flush=True)
        if want("gxtb_charge_multiplicity"):
            t0 = time.time()
            write(os.path.join(args.out, "gxtb_charge_multiplicity.json"), run_matrix(runner))
            print(f"matrix: {time.time() - t0:.1f} s", flush=True)
        if want("gxtb_size_consistency"):
            t0 = time.time()
            write(os.path.join(args.out, "gxtb_size_consistency.json"), run_size(runner))
            print(f"size: {time.time() - t0:.1f} s", flush=True)
        if want("gxtb_official"):
            t0 = time.time()
            write(
                os.path.join(args.out, "gxtb_official.json"),
                run_official(runner, args.axtb, args.oracle),
            )
            print(f"official: {time.time() - t0:.1f} s", flush=True)
    print("\nchecks (worst absolute error):")
    for kind, name, what, value in checks:
        flag = (
            "  FAILED"
            if what == "FAILED"
            else ("  > 1e-6" if isinstance(value, float) and value > 1e-6 else "")
        )
        print(f"  {kind:3s} {name:22s} {what:18s} {value}{flag}")
    print(f"total time {time.time() - started:.1f} s")


if __name__ == "__main__":
    sys.exit(main())
