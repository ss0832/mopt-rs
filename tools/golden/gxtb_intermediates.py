"""Intermediate g-xTB v2.0.1 quantities from gxtb-rs 0.5.2 for the tests of mopt-rs's basis and
coordination numbers (`crates/mopt-rs/src/pes/native/gxtb/{cn,basis}.rs`).

Run it inside WSL (Linux), from the repository root, with the gxtb-rs 0.5.2 Python wheel
(PyPI `gxtb-rs-python==0.5.2`, import name `gxtb_rs`) in a virtual environment; its `gxtb-rs`
command (or `--gxtb-rs PATH`, the release CLI of the same version) is the CLI used below:

    ~/gxtb-ref-venv/bin/python -I tools/golden/gxtb_intermediates.py --out tests/golden

Only the standard library and the wheel are used. Per molecule (Bohr; geometries of
`tests/golden/gxtb_R.json` where named so, CeF4 built here):

* `layout`: `n_ao`, `ao_shell`, `shell_atoms` of `gxtb_native.electronic_structure`
  (`mulliken`), and `shell_l`, the angular momenta of the shells of `write_molden`.
* `eeqbc_charges`, `basis_cn`, `qeff`: the q-vSZP drivers of gxtb-rs itself, printed with all
  digits (Rust `{:?}`) by the CLI's diagnostic report (`DIAG_NO_GRADIENT=1
  DIAG_SCF_STEP_FROM=<one-entry density> DIAG_DUMP_BASIS_QEFF=1 gxtb-rs energy`):
  `basis_q_input` (the EEQ-BC charges), `basis_cn_input` (the basis CN), `basis_qeff`
  (the effective charges of the SCF basis). The density file only drives the diagnostic SCF
  step; these three do not depend on it.
* `gxtb_cn_printed`: the g-xTB CN as printed (4 decimals) by `DIAG_DUMP_H0LEVEL=1`;
  `revd4_cn_printed`: the revD4 CN as printed (6 decimals, `raw`) by `DIAG_DUMP_D4_CN=1`
  (both from a normal `gxtb-rs energy` run, standard error).
* `molden_shells`: per shell (atom by atom, as written) the exponents and contraction
  coefficients of the SCF basis from `gxtb_native.write_molden` (coefficients over normalized
  primitives, the contracted function normalized).
* `formula`: values computed here from the formulas of gxtb-rs 0.5.2 and the parameter tables
  shipped in the wheel (`gxtb_rs/data/parameters/*.tsv`), not by gxtb-rs: the four CNs
  `0.5 (1 + erf(-k (r - rc) / rc^p))` summed over all pairs (g-xTB 2.068/1 `pa_cn_rcov`,
  basis 3.75/1 `qvszp_cov_radii`, EEQ-BC 2/0.75 `eeqbc_cov_radii`, revD4 7.5/1
  `mctc_covrad_d3`; every pair is far inside the cutoffs), and `qeff_h0`, the effective charges
  of the H0 basis (`k0 s0, k1, k2 s2, k3 s3`) from `eeqbc_charges` and `basis_cn`.
* `h0_shells_formula`: the H0-basis contraction from the formula (exponents times
  `ps_h0_qvszp_exp_scal`, `(c0 + c1 q_eff) / sqrt(raw^T M raw)` with
  `M_ij = (2 sqrt(a_i a_j) / (a_i + a_j))^(l + 3/2)`), which gxtb-rs does not export.
  The `formula` CNs of the basis and the q_eff of the SCF basis computed the same way are
  compared here with gxtb-rs's own (`checks` of the file).
* `matrices`: gxtb-rs's own overlap (SCF basis), core Hamiltonian, converged density, Mulliken
  shell charges, molecular dipole and quadrupole (cartesian, origin 0, electronic and nuclear
  parts), and finite-difference derivatives of the EEQ-BC charges (see `matrices`); from
  the CLI's diagnostic dumps `core_hamiltonian_anisotropic` (H0 + Delta H_aniso,
  `DIAG_DUMP_HCORE`, 12 decimals) and `acp_hamiltonian` (the `acp` term of
  `DIAG_DUMP_TERM_FOCK`, 10 decimals, entries below 1e-10 not printed).
* WP5 (`--extend-wp5`, adds keys to the existing file, changes none):
  `matrices.step_from_energy_density`, gxtb-rs's per-term energies at exactly
  `energy_density` (the CLI's `DIAG_SCF_STEP_FROM`, `STEP_FROM_RHO term_energy`, 12 decimals),
  and the top-level `open_shell_cases` (O2 triplet, OH and CH3 doublets: layout, EEQ-BC charges,
  basis CN, the alpha/beta densities and `energy_breakdown` of a tightly converged
  `single_point`, the CLI's electronic energy at these densities (`DIAG_UHF_STEP_FROM`) and its
  per-term energies at their sum). The wheel exposes no generalized (two-component) densities
  or per-term energies (`gks` gives the total energy only), so the G forms are tested by their
  identities.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-rs.
"""

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

BOHR_PER_ANGSTROM = 1.8897261246204404
FLOAT = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"
FROM_GOLDEN = ["H2", "H2O", "NH3", "CH4", "HCN", "benzene", "PH3", "Ni(CO)4"]
SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 28: "Ni", 58: "Ce"}


def cef4():
    r = 2.05 * BOHR_PER_ANGSTROM / math.sqrt(3.0)
    pos = [0.0, 0.0, 0.0]
    for s in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
        pos += [r * s[0], r * s[1], r * s[2]]
    return {
        "name": "CeF4",
        "numbers": [58, 9, 9, 9, 9],
        "positions_bohr": pos,
        "charge": 0,
        "note": "tetrahedral, Ce-F 2.05 Angstrom, built here",
    }


def tables():
    import gxtb_rs

    base = os.path.join(os.path.dirname(gxtb_rs.__file__), "data", "parameters")
    out = {}
    for path in glob.glob(os.path.join(base, "*.tsv")):
        with open(path) as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if p[0] == "name" or len(p) < 4:
                    continue
                out.setdefault(p[0], {})[int(p[2])] = float(p[3])
    return out


def formula_cn(t, numbers, pos, k, p, radius):
    n = len(numbers)
    cn = [0.0] * n
    for a in range(n):
        for b in range(a):
            d = [pos[3 * a + i] - pos[3 * b + i] for i in range(3)]
            r = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
            assert r < 25.0
            rc = t[radius][numbers[a] - 1] + t[radius][numbers[b] - 1]
            c = 0.5 * (1.0 + math.erf(-k * (r - rc) / rc**p))
            cn[a] += c
            cn[b] += c
    return cn


def qeff(k0, k1, k2, k3, q, cn):
    channel = math.sqrt(cn + 1e-12) - 1e-6 if cn + 1e-12 > 0.0 else -1e-6
    return (k0 * (q - k1 * q * q) + k3 * cn * q) + k2 * channel


def h0_shells(t, numbers, q_h0):
    shells = []
    for atom, z in enumerate(numbers):
        for s in range(int(t["pa_nshell"][z - 1])):
            ks = (z - 1) * 4 + s
            l = int(t["ang_shell"][ks])  # noqa: E741
            n = int(t["n_prim"][ks])
            scale = t["ps_h0_qvszp_exp_scal"][ks]
            exps = [t["exponents"][ks * 12 + i] * scale for i in range(n)]
            raw = [
                t["coefficients"][ks * 12 + i] + t["coefficients_env"][ks * 12 + i] * q_h0[atom]
                for i in range(n)
            ]
            norm2 = 0.0
            for i in range(n):
                for j in range(n):
                    m = (2.0 * math.sqrt(exps[i] * exps[j]) / (exps[i] + exps[j])) ** (l + 1.5)
                    norm2 += raw[i] * m * raw[j]
            shells.append(
                {
                    "atom": atom,
                    "l": l,
                    "exponents": exps,
                    "coefficients": [c / math.sqrt(norm2) for c in raw],
                }
            )
    return shells


def read_molden(path):
    shells, atom, lines = [], None, Path(path).read_text(encoding="utf-8").splitlines()
    i = lines.index("[GTO]") + 1
    while i < len(lines) and not lines[i].startswith("["):
        parts = lines[i].split()
        if len(parts) == 2 and parts[0].isdigit():
            atom = int(parts[0]) - 1
        elif len(parts) == 3 and parts[0] in "spdfg":
            n = int(parts[1])
            prim = [[float(v) for v in lines[i + 1 + k].split()] for k in range(n)]
            shells.append(
                {
                    "atom": atom,
                    "l": "spdfg".index(parts[0]),
                    "exponents": [p[0] for p in prim],
                    "coefficients": [p[1] for p in prim],
                }
            )
            i += n
        i += 1
    return shells


def run_cli(cli, mol, workdir, env_extra, density=None):
    xyz = os.path.join(workdir, "input.xyz")
    pos = mol["positions_bohr"]
    with open(xyz, "w") as fh:
        fh.write(f"{len(mol['numbers'])}\n{mol['name']}\n")
        for k, z in enumerate(mol["numbers"]):
            fh.write(
                f"{SYMBOLS[z]} {float(pos[3 * k])!r} {float(pos[3 * k + 1])!r} "
                f"{float(pos[3 * k + 2])!r}\n"
            )
    env = dict(os.environ, RAYON_NUM_THREADS="2", **env_extra)
    if density:
        env["DIAG_SCF_STEP_FROM"] = density
    proc = subprocess.run(
        [
            cli,
            "energy",
            xyz,
            "--bohr",
            "--charge",
            str(mol["charge"]),
            "--multiplicity",
            str(mol.get("uhf", 0) + 1),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=workdir,
        timeout=3600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{mol['name']}: {proc.stderr[-600:]}")
    return proc.stdout, proc.stderr


def vector(text, key):
    m = re.search(r"^" + key + r" = \[(.*)\]$", text, re.M)
    return [float(v) for v in m.group(1).split(",")]


def first_per_atom(text, pattern, n):
    out = [None] * n
    for m in re.finditer(pattern, text):
        a = int(m.group(1))
        if out[a] is None:
            out[a] = float(m.group(2))
    return out


def harmonics(l, u):  # noqa: E741
    """Real solid harmonics m = -l..l at the unit vector u, normalized alike (tblite order)."""
    x, y, z = u
    if l == 1:
        return [y, z, x]
    if l == 2:
        s3 = math.sqrt(3.0)
        return [
            s3 * x * y,
            s3 * y * z,
            0.5 * (3 * z * z - 1),
            s3 * x * z,
            0.5 * s3 * (x * x - y * y),
        ]
    a, b, c = math.sqrt(5 / 8), math.sqrt(15.0), math.sqrt(3 / 8)
    return [
        a * (3 * x * x * y - y**3),
        b * x * y * z,
        c * y * (5 * z * z - 1),
        0.5 * z * (5 * z * z - 3),
        c * x * (5 * z * z - 1),
        0.5 * b * (x * x - y * y) * z,
        a * (x**3 - 3 * x * y * y),
    ]


def order_check(es, numbers, pos, shell_l):
    """Largest 1 - |cos| between the overlap of each p, d, f shell with the s function of every
    other atom and the harmonics of the direction: the overlap of Y_lm with a distant s function
    is a common radial factor times Y_lm(u), so this pins the m order and the signs."""
    ao_shell = [int(v) for v in es["mulliken"]["ao_shell"]]
    shell_atoms = [int(v) for v in es["mulliken"]["shell_atoms"]]
    s = es["overlap"]
    first = {}
    for ao, sh in enumerate(ao_shell):
        first.setdefault(sh, ao)
    worst = 0.0
    for sh, l in enumerate(shell_l):  # noqa: E741
        if l == 0:
            continue
        a = shell_atoms[sh]
        for other, osh in ((shell_atoms[k], k) for k in range(len(shell_l)) if shell_l[k] == 0):
            if other == a:
                continue
            d = [pos[3 * other + i] - pos[3 * a + i] for i in range(3)]
            r = math.sqrt(sum(v * v for v in d))
            y = harmonics(l, [v / r for v in d])
            v = [float(s[first[sh] + m, first[osh]]) for m in range(2 * l + 1)]
            nv, ny = math.sqrt(sum(x * x for x in v)), math.sqrt(sum(x * x for x in y))
            if nv < 1e-8 or ny < 1e-8:
                continue
            worst = max(
                worst, 1.0 - abs(sum(p * q for p, q in zip(v, y, strict=False))) / (nv * ny)
            )
    return worst


def compute(mol, cli, t):
    import numpy as np
    from gxtb_rs import gxtb_native as g

    numbers, pos = mol["numbers"], mol["positions_bohr"]
    n = len(numbers)
    xyz = np.array(pos).reshape(n, 3)
    es = g.electronic_structure(numbers, xyz, charge=mol["charge"], uhf=0, etemp=0)
    work = tempfile.mkdtemp()
    try:
        molden = os.path.join(work, "out.molden")
        g.write_molden(numbers, xyz, molden, charge=mol["charge"], uhf=0, etemp=0)
        shells = read_molden(molden)
        density = os.path.join(work, "rho.txt")
        with open(density, "w") as fh:
            fh.write("PRHO 0 0 0.0\n")
        out, _ = run_cli(
            cli, mol, work, {"DIAG_NO_GRADIENT": "1", "DIAG_DUMP_BASIS_QEFF": "1"}, density
        )
        _, err = run_cli(cli, mol, work, {"DIAG_DUMP_H0LEVEL": "1", "DIAG_DUMP_D4_CN": "1"})
        os.makedirs(os.path.join(work, "debug_dumps"), exist_ok=True)
        _, err_tf = run_cli(
            cli,
            mol,
            work,
            {"DIAG_NO_GRADIENT": "1", "DIAG_DUMP_HCORE": "1", "DIAG_DUMP_TERM_FOCK": "1"},
            density,
        )
        nao = int(es["overlap"].shape[0])
        hcore = [0.0] * (nao * nao)
        with open(os.path.join(work, "debug_dumps", "rust_hcore.txt")) as fh:
            for line in fh:
                p = line.split()
                if len(p) == 3 and p[0] == "HCORE":
                    idx = int(p[1])
                    hcore[(idx % nao) * nao + idx // nao] = float(p[2])
        acp = [0.0] * (nao * nao)
        for m in re.finditer(r"^TF acp (\d+) (\d+) (" + FLOAT + ")$", err_tf, re.M):
            acp[int(m.group(1)) * nao + int(m.group(2))] = float(m.group(3))
    finally:
        shutil.rmtree(work)
    q, cn_basis, q_eff = (vector(out, k) for k in ("basis_q_input", "basis_cn_input", "basis_qeff"))
    gxtb_cn = first_per_atom(err, r"H0LEVEL atom=(\d+) .*? cn=(" + FLOAT + ")", n)
    d4_cn = first_per_atom(err, r"D4CN atom=(\d+) raw=(" + FLOAT + ")", n)

    def e(name, z):
        return t[name][z - 1]

    q_h0 = [
        qeff(
            e("p_k0", z) * e("pa_h0_qvszp_k0_scal", z),
            e("p_k1", z),
            e("p_k2", z) * e("pa_h0_qvszp_k2_scal", z),
            e("p_k3", z) * e("pa_h0_qvszp_k3_scal", z),
            q[a],
            cn_basis[a],
        )
        for a, z in enumerate(numbers)
    ]
    q_scf = [
        qeff(e("p_k0", z), e("p_k1", z), e("p_k2", z), e("p_k3", z), q[a], cn_basis[a])
        for a, z in enumerate(numbers)
    ]
    formula = {
        "cn_gxtb": formula_cn(t, numbers, pos, 2.068, 1.0, "pa_cn_rcov"),
        "cn_basis": formula_cn(t, numbers, pos, 3.75, 1.0, "qvszp_cov_radii"),
        "cn_eeqbc": formula_cn(t, numbers, pos, 2.0, 0.75, "eeqbc_cov_radii"),
        "cn_revd4": formula_cn(t, numbers, pos, 7.5, 1.0, "mctc_covrad_d3"),
        "qeff_h0": q_h0,
    }
    rec = {
        "name": mol["name"],
        "numbers": numbers,
        "positions_bohr": pos,
        "charge": mol["charge"],
        "layout": {
            "n_ao": int(es["overlap"].shape[0]),
            "ao_shell": [int(v) for v in es["mulliken"]["ao_shell"]],
            "shell_atoms": [int(v) for v in es["mulliken"]["shell_atoms"]],
            "shell_l": [s["l"] for s in shells],
        },
        "eeqbc_charges": q,
        "basis_cn": cn_basis,
        "qeff": q_eff,
        "gxtb_cn_printed": gxtb_cn,
        "revd4_cn_printed": d4_cn,
        "molden_shells": [
            {"exponents": s["exponents"], "coefficients": s["coefficients"]} for s in shells
        ],
        "formula": formula,
        "h0_shells_formula": [
            {"exponents": s["exponents"], "coefficients": s["coefficients"]}
            for s in h0_shells(t, numbers, q_h0)
        ],
        "checks": {
            "formula_basis_cn_vs_gxtb_rs": max(
                abs(a - b) for a, b in zip(formula["cn_basis"], cn_basis, strict=False)
            ),
            "formula_qeff_vs_gxtb_rs": max(abs(a - b) for a, b in zip(q_scf, q_eff, strict=False)),
            "formula_gxtb_cn_vs_printed": max(
                abs(a - b) for a, b in zip(formula["cn_gxtb"], gxtb_cn, strict=False)
            ),
            "formula_revd4_cn_vs_printed": max(
                abs(a - b) for a, b in zip(formula["cn_revd4"], d4_cn, strict=False)
            ),
            "eeqbc_charges_vs_electronic_structure": max(
                abs(a - float(b)) for a, b in zip(q, es["eeq_charges"], strict=False)
            ),
            "ao_order_vs_harmonics": order_check(es, numbers, pos, [s["l"] for s in shells]),
        },
    }
    rec["matrices"] = matrices(g, es, mol, xyz)
    rec["matrices"]["core_hamiltonian_anisotropic"] = hcore
    rec["matrices"]["acp_hamiltonian"] = acp
    if "note" in mol:
        rec["note"] = mol["note"]
    return rec


def flat(m):
    return [float(v) for v in np.asarray(m, dtype=float).ravel()]


def matrices(g, es, mol, xyz):
    """Reference matrices for the integral, EEQ-BC and kernel packages (row-major, AO order of
    `layout`): the SCF-basis overlap, gxtb-rs's core Hamiltonian H0 and converged closed-shell
    density, Mulliken shell charges, the cartesian electronic and nuclear dipole and quadrupole
    about the origin (`molecular_multipole`, so `electronic = -tr(P D)` checks the multipole
    integrals), and dq_A/dR_Bk of the EEQ-BC charges by central differences (h = 1e-4 Bohr,
    index [3 B + k][A]). `energy_breakdown` (Hartree) is the per-term energy of `single_point`
    (its own SCF, converged slightly differently from `electronic_structure`'s): `eht_h0` =
    Tr(P (H0 + Delta H_aniso)), `acp` = Tr(P H_ACP), with `energy_density` = C diag(n) C^T
    of the same run, which checks the anisotropy and ACP matrices."""
    numbers, n = mol["numbers"], len(mol["numbers"])
    out = {
        "overlap": flat(es["overlap"]),
        "core_hamiltonian": flat(es["core_hamiltonian"]),
        "density": flat(es["density"]),
        "shell_charges": flat(es["mulliken"]["shell_charges"]),
        "converged": bool(es["converged"]),
    }
    sp = g.single_point(numbers, xyz, charge=mol["charge"], uhf=0, orbitals=True)
    out["energy_breakdown"] = {k: float(v) for k, v in sp["energy_breakdown"].items()}
    out["energy_total"] = float(sp["energy"])
    orb = sp["orbitals"]["restricted"]
    c = np.asarray(orb["coefficients"], dtype=float)
    out["energy_density"] = flat(c @ np.diag(np.asarray(orb["occupations"], dtype=float)) @ c.T)
    for order, key in ((1, "dipole"), (2, "quadrupole")):
        m = g.molecular_multipole(
            numbers,
            xyz,
            order,
            convention="cartesian",
            origin=np.zeros(3),
            charge=mol["charge"],
            uhf=0,
        )
        out[key + "_electronic"] = flat(m["electronic"])
        out[key + "_nuclear"] = flat(m["nuclear"])
    h, dq = 1e-4, []
    for b in range(n):
        for k in range(3):
            q = []
            for s in (h, -h):
                x = xyz.copy()
                x[b, k] += s
                q.append(
                    np.asarray(
                        g.electronic_structure(numbers, x, charge=mol["charge"], uhf=0, etemp=0)[
                            "eeq_charges"
                        ],
                        dtype=float,
                    )
                )
            dq.append(flat((q[0] - q[1]) / (2.0 * h)))
    out["eeqbc_charge_derivatives_fd"] = dq
    return out


STEP_TERM = re.compile(r"^STEP_FROM_RHO term_energy (\S+)\s+(" + FLOAT + r")\s*$", re.M)


def step_terms(cli, mol, p):
    """gxtb-rs's per-term energies at the density `p` (row-major n x n): the CLI's diagnostic
    SCF step from a given density (`DIAG_SCF_STEP_FROM`, `STEP_FROM_RHO term_energy` lines, 12
    decimals; `electronic` of the report, 12 decimals)."""
    work = tempfile.mkdtemp()
    try:
        os.makedirs(os.path.join(work, "debug_dumps"), exist_ok=True)
        rho = os.path.join(work, "rho.txt")
        n = p.shape[0]
        with open(rho, "w") as fh:
            for i in range(n):
                for j in range(n):
                    fh.write(f"PRHO {i} {j} {float(p[i, j])!r}\n")
        out, err = run_cli(cli, mol, work, {"DIAG_NO_GRADIENT": "1"}, rho)
    finally:
        shutil.rmtree(work)
    terms = {m.group(1): float(m.group(2)) for m in STEP_TERM.finditer(err)}
    terms["electronic"] = float(re.search(r"^electronic = (" + FLOAT + ")$", out, re.M).group(1))
    return terms


def tight_single_point(g, numbers, xyz, charge, uhf):
    """`single_point` with the SCF converged as tightly as the wheel allows, so that the
    densities of its orbitals are the ones its per-term energies were evaluated at."""
    for kw in (
        {
            "scf_max_cycles": 1000,
            "scf_energy_tol": 1e-14,
            "scf_density_tol": 1e-12,
            "scf_residual_tol": 1e-12,
        },
        {"scf_max_cycles": 1000, "scf_energy_tol": 1e-13, "scf_density_tol": 1e-10},
        {},
    ):
        try:
            return g.single_point(numbers, xyz, charge=charge, uhf=uhf, orbitals=True, **kw), kw
        except Exception:  # noqa: BLE001 (an option the wheel refuses: try the next set)
            continue
    raise RuntimeError("single_point failed")


def direction(v, length):
    s = math.sqrt(sum(x * x for x in v))
    return [length * x / s for x in v]


def open_shell_molecules():
    a = BOHR_PER_ANGSTROM
    o2 = [0.1, -0.2, 0.05]
    d = direction([0.2, 0.3, 1.0], 1.208 * a)
    oh = direction([0.3, -0.5, 0.8], 0.97 * a)
    ch = [
        direction(v, 1.079 * a)
        for v in ([1.0, 0.0, -0.2], [-0.5, 0.866, -0.2], [-0.5, -0.866, -0.25])
    ]
    return [
        {
            "name": "O2",
            "numbers": [8, 8],
            "charge": 0,
            "uhf": 2,
            "positions_bohr": o2 + [o2[k] + d[k] for k in range(3)],
            "note": "triplet, O-O 1.208 Angstrom",
        },
        {
            "name": "OH",
            "numbers": [8, 1],
            "charge": 0,
            "uhf": 1,
            "positions_bohr": [0.0, 0.0, 0.0] + oh,
            "note": "doublet, O-H 0.97 Angstrom",
        },
        {
            "name": "CH3",
            "numbers": [6, 1, 1, 1],
            "charge": 0,
            "uhf": 1,
            "positions_bohr": [0.0, 0.0, 0.0] + ch[0] + ch[1] + ch[2],
            "note": "doublet, slightly pyramidal and distorted, C-H 1.079 Angstrom",
        },
    ]


def open_shell_case(g, cli, mol):
    """An open-shell (U) case: layout, EEQ-BC charges and basis CN as for the closed shells,
    the per-term energies of a tightly converged `single_point` with the alpha and beta
    densities of its orbitals, gxtb-rs's electronic energy at exactly these densities
    (`DIAG_UHF_STEP_FROM`, 10 decimals) and its per-term energies at their sum
    (`DIAG_SCF_STEP_FROM`: the charge terms, and `unified_kfock` of the total density)."""
    numbers = mol["numbers"]
    n_at = len(numbers)
    xyz = np.array(mol["positions_bohr"], dtype=float).reshape(n_at, 3)
    es = g.electronic_structure(numbers, xyz, charge=mol["charge"], uhf=mol["uhf"], etemp=0)
    ao_shell = [int(v) for v in es["mulliken"]["ao_shell"]]
    shell_atoms = [int(v) for v in es["mulliken"]["shell_atoms"]]
    shell_l = [(ao_shell.count(s) - 1) // 2 for s in range(len(shell_atoms))]
    work = tempfile.mkdtemp()
    try:
        os.makedirs(os.path.join(work, "debug_dumps"), exist_ok=True)
        rho = os.path.join(work, "rho.txt")
        with open(rho, "w") as fh:
            fh.write("PRHO 0 0 0.0\n")
        out, _ = run_cli(
            cli, mol, work, {"DIAG_NO_GRADIENT": "1", "DIAG_DUMP_BASIS_QEFF": "1"}, rho
        )
        sp, used = tight_single_point(g, numbers, xyz, mol["charge"], mol["uhf"])
        dens = {}
        for spin in ("alpha", "beta"):
            o = sp["orbitals"][spin]
            c = np.asarray(o["coefficients"], dtype=float)
            dens[spin] = c @ np.diag(np.asarray(o["occupations"], dtype=float)) @ c.T
        n = dens["alpha"].shape[0]
        pspin = os.path.join(work, "pspin.txt")
        with open(pspin, "w") as fh:
            for tag, spin in (("PALPHA", "alpha"), ("PBETA", "beta")):
                for j in range(n):
                    for i in range(n):
                        fh.write(f"{tag} {i + n * j} {float(dens[spin][i, j])!r}\n")
        _, err = run_cli(cli, mol, work, {"DIAG_UHF_STEP_FROM": pspin})
    finally:
        shutil.rmtree(work)
    uhf_e = float(re.search(r"UHF_STEP_FROM electronic_energy=(" + FLOAT + ")", err).group(1))
    rec = {k: mol[k] for k in ("name", "numbers", "positions_bohr", "charge", "uhf", "note")}
    rec["layout"] = {
        "n_ao": n,
        "ao_shell": ao_shell,
        "shell_atoms": shell_atoms,
        "shell_l": shell_l,
    }
    rec["eeqbc_charges"] = vector(out, "basis_q_input")
    rec["basis_cn"] = vector(out, "basis_cn_input")
    rec["qeff"] = vector(out, "basis_qeff")
    rec["matrices"] = {
        "alpha_density": flat(dens["alpha"]),
        "beta_density": flat(dens["beta"]),
        "energy_breakdown": {k: float(v) for k, v in sp["energy_breakdown"].items()},
        "energy_total": float(sp["energy"]),
        "scf_options": {k: float(v) for k, v in used.items()},
        "uhf_step_electronic_energy": uhf_e,
        "step_from_total_density": step_terms(cli, mol, dens["alpha"] + dens["beta"]),
    }
    return rec


def extend_wp5(path, cli):
    """Add the WP5 keys to an existing file (no existing key is changed): per closed-shell case
    `matrices.step_from_energy_density` (gxtb-rs's per-term energies at `energy_density`),
    and the top-level `open_shell_cases` (see `open_shell_case`)."""
    from gxtb_rs import gxtb_native as g

    with open(path) as fh:
        doc = json.load(fh)
    for case in doc["cases"]:
        n = case["layout"]["n_ao"]
        p = np.asarray(case["matrices"]["energy_density"], dtype=float).reshape(n, n)
        case["matrices"]["step_from_energy_density"] = step_terms(cli, case, p)
        print(case["name"], case["matrices"]["step_from_energy_density"], flush=True)
    doc["open_shell_cases"] = []
    for mol in open_shell_molecules():
        rec = open_shell_case(g, cli, mol)
        print(
            mol["name"],
            rec["matrices"]["energy_breakdown"],
            rec["matrices"]["scf_options"],
            flush=True,
        )
        doc["open_shell_cases"].append(rec)
    doc["wp5_note"] = (
        "matrices.step_from_energy_density: per-term energies of gxtb-rs's CLI at exactly "
        "matrices.energy_density (DIAG_SCF_STEP_FROM, 12 decimals; charge.second + "
        "charge.second_reference = second_order_charge, unified_kfock = fock_mfx = all exchange, "
        "charge.d4 = revD4 two-body). open_shell_cases: U cases (uhf = number of unpaired "
        "electrons) with the alpha/beta densities of a tightly converged single_point and its "
        "energy_breakdown, the CLI's electronic energy at these densities (DIAG_UHF_STEP_FROM, "
        "10 decimals) and its per-term energies at their sum (DIAG_SCF_STEP_FROM)."
    )
    with open(path, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
        fh.write("\n")
    print(f"extended {path} ({os.path.getsize(path)} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/golden")
    ap.add_argument("--gxtb-rs", default=shutil.which("gxtb-rs") or "gxtb-rs")
    ap.add_argument(
        "--extend-wp5", action="store_true", help="only add the WP5 keys to the existing file"
    )
    args = ap.parse_args()
    import gxtb_rs

    if args.extend_wp5:
        extend_wp5(os.path.join(args.out, "gxtb_intermediates.json"), args.gxtb_rs)
        return

    with open(os.path.join(args.out, "gxtb_R.json")) as fh:
        golden = {c["name"]: c for c in json.load(fh)["cases"]}
    mols = [
        {
            "name": k,
            "numbers": golden[k]["numbers"],
            "positions_bohr": golden[k]["positions_bohr"],
            "charge": golden[k]["charge"],
        }
        for k in FROM_GOLDEN
    ] + [cef4()]
    t = tables()
    cases = []
    for mol in mols:
        rec = compute(mol, args.gxtb_rs, t)
        print(mol["name"], rec["checks"], flush=True)
        cases.append(rec)
    doc = {
        "description": "g-xTB intermediates (basis layout, EEQ-BC charges, coordination numbers, "
        "effective charges, q-vSZP contraction coefficients).",
        "program": f"gxtb-rs {gxtb_rs.__version__}",
        "program_note": "gxtb-rs (independent Rust implementation of g-xTB v2.0.1 preliminary): "
        "Python wheel gxtb-rs-python (electronic_structure, write_molden) and the "
        "CLI of the same version (diagnostic dumps); `formula` and "
        "`h0_shells_formula` are computed by this script, see its docstring",
        "generator": "tools/golden/gxtb_intermediates.py",
        "units": {
            "positions": "Bohr",
            "exponents": "Bohr^-2",
            "charges": "e (positive = electron deficient)",
            "coordination_numbers": "dimensionless",
            "coefficients": "over normalized primitives, contracted function normalized",
        },
        "bohr_per_angstrom": BOHR_PER_ANGSTROM,
        "cases": cases,
    }
    path = os.path.join(args.out, "gxtb_intermediates.json")
    with open(path, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
        fh.write("\n")
    print(f"wrote {path} ({os.path.getsize(path)} bytes)")


if __name__ == "__main__":
    main()
