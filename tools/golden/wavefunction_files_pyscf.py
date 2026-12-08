"""Molden and fchk files written from PySCF calculations, with PySCF's own numbers of the
electronic descriptors, for the test of the file route of run_descriptors
(crates/mopt-rs/tests/descriptors_files.rs, data in crates/mopt-rs/tests/data/wavefunction_files).

Usage: python tools/golden/wavefunction_files_pyscf.py <output directory>
(the reference venv ~/.cache/mopt-venv-ref has PySCF).

The Molden files are written by PySCF (pyscf.tools.molden). The fchk files are written here
after Gaussian's description of the format (gaussian.com/interfacing): the keys a reader needs,
integers six to a line (I12), reals five to a line (E16.8); shell types 0, 1, -2, -3 (pure) and
2, 3 (Cartesian); the functions of a pure shell in the order d0, d+1, d-1, d+2, d-2 (PySCF's real
solid harmonics, which carry the signs of mopt-rs, put in that order), of a Cartesian shell in the
order xx, yy, zz, xy, xz, yz (f: xxx, yyy, zzz, xyy, xxy, xxz, xzz, yzz, yyz, xyz), every
function normalized (PySCF's Cartesian functions are scaled to norm one); `Nuclear charges` the
charges PySCF gives the nuclei (less the electrons of effective core potentials). These fchk files
are therefore our own reading of the description, not files of Gaussian.

Cases: formaldehyde RHF/def2-SVP with its cation and anion (UHF doublets) for the Fukui
functions and the energies; formaldehyde RHF/6-31G* with Cartesian d functions; the amidogen
radical UHF/def2-SVP; hydrogen iodide RHF/def2-SVP (an effective core potential of 28 electrons
on iodine: the fchk file says it, the Molden file does not).

The reference numbers (reference.json): Mulliken charges (PySCF's mulliken_pop), Loewdin
charges (in the basis of functions of norm one, as the files have it: PySCF's Cartesian functions
are not all of norm one, and Loewdin charges change when functions are scaled), Mayer bond orders (from PySCF's overlap and densities), HOMO and LUMO, the total
energies, the dipole (PySCF's dip_moment, a.u.), the traceless quadrupole about the centre of
the nuclear charges and the electrostatic potential at the nuclei (int1e_rr, int1e_rinv), and
the Mulliken populations of the ions.

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

import json
import sys
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.tools import molden

FORMALDEHYDE = [
    ("C", 0, 0, -0.5297),
    ("O", 0, 0, 0.6744),
    ("H", 0, 0.9353, -1.1132),
    ("H", 0, -0.9353, -1.1132),
]
AMIDOGEN = [("N", 0, 0, 0.1407), ("H", 0, 0.8024, -0.4221), ("H", 0, -0.8024, -0.4221)]
HI = [("H", 0, 0, 0), ("I", 0, 0, 1.609)]

PURE_ORDER = {ang: [0] + [s * m for m in range(1, ang + 1) for s in (1, -1)] for ang in range(5)}
CART_ORDER = {
    2: ["xx", "yy", "zz", "xy", "xz", "yz"],
    3: ["xxx", "yyy", "zzz", "xyy", "xxy", "xxz", "xzz", "yzz", "yyz", "xyz"],
}


def powers(name):
    return (name.count("x"), name.count("y"), name.count("z"))


def cart_pyscf(ang):
    """PySCF's order of the Cartesian functions: x from ang down, then y."""
    return [(i, j, ang - i - j) for i in range(ang, -1, -1) for j in range(ang - i, -1, -1)]


def run(atoms, basis, charge=0, spin=0, cart=False, ecp=None):
    mol = gto.M(
        atom=[(s, (x, y, z)) for s, x, y, z in atoms],
        basis=basis,
        ecp=ecp,
        unit="Angstrom",
        charge=charge,
        spin=spin,
        cart=cart,
        verbose=0,
    )
    mf = scf.UHF(mol) if spin else scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    if not mf.converged:
        raise SystemExit(f"{atoms[0][0]}...: no convergence")
    return mol, mf


def fchk_order(mol):
    """For every function of the fchk order, its index in PySCF's order (and the shells)."""
    order = []
    types = []
    start = 0
    for ib in range(mol.nbas):
        ang = mol.bas_angular(ib)
        nctr = mol.bas_nctr(ib)
        for _ in range(nctr):
            if ang < 2:
                if ang == 0:
                    order.append(start)
                else:
                    order.extend([start, start + 1, start + 2])
                types.append(ang)
                start += 2 * ang + 1
            elif mol.cart:
                own = cart_pyscf(ang)
                order.extend(start + own.index(powers(n)) for n in CART_ORDER[ang])
                types.append(ang)
                start += len(own)
            else:
                order.extend(start + ang + m for m in PURE_ORDER[ang])
                types.append(-ang)
                start += 2 * ang + 1
    return order, types


def write_fchk(path, mol, mf, title):
    order, types = fchk_order(mol)
    s = mol.intor("int1e_ovlp")
    norm = np.sqrt(np.diag(s))  # PySCF's Cartesian functions are not all of norm one
    lines = [title[:72], f"{'SP':<10}{'UHF' if mol.spin else 'RHF':<30}{mol.basis:<30}"]

    def scalar(name, kind, value):
        lines.append(
            f"{name:<40}   {kind}     {value:>12d}"
            if kind == "I"
            else f"{name:<40}   {kind}     {value:>22.15E}"
        )

    def array(name, kind, values):
        lines.append(f"{name:<40}   {kind}   N={len(values):>12d}")
        per = 6 if kind == "I" else 5
        for k in range(0, len(values), per):
            chunk = values[k : k + per]
            lines.append(
                "".join(f"{int(v):>12d}" for v in chunk)
                if kind == "I"
                else "".join(f"{float(v):>16.8E}" for v in chunk)
            )

    nalpha, nbeta = mol.nelec
    scalar("Number of atoms", "I", mol.natm)
    scalar("Charge", "I", mol.charge)
    scalar("Multiplicity", "I", mol.spin + 1)
    scalar("Number of electrons", "I", nalpha + nbeta)
    scalar("Number of alpha electrons", "I", nalpha)
    scalar("Number of beta electrons", "I", nbeta)
    scalar("Number of basis functions", "I", mol.nao)
    array("Atomic numbers", "I", [gto.charge(mol.atom_pure_symbol(a)) for a in range(mol.natm)])
    array("Nuclear charges", "R", mol.atom_charges().astype(float))
    array("Current cartesian coordinates", "R", mol.atom_coords().ravel())
    exps, coefs, prims, atoms = [], [], [], []
    for ib in range(mol.nbas):
        c = mol.bas_ctr_coeff(ib)
        for k in range(c.shape[1]):
            exps.extend(mol.bas_exp(ib))
            coefs.extend(c[:, k])
            prims.append(len(mol.bas_exp(ib)))
            atoms.append(mol.bas_atom(ib) + 1)
    array("Shell types", "I", types)
    array("Number of primitives per shell", "I", prims)
    array("Shell to atom map", "I", atoms)
    array("Primitive exponents", "R", exps)
    array("Contraction coefficients", "R", coefs)
    scalar("Total Energy", "R", float(mf.e_tot))
    sets = [("Alpha", 0), ("Beta", 1)] if mol.spin else [("Alpha", None)]
    for label, k in sets:
        e = mf.mo_energy if k is None else mf.mo_energy[k]
        c = mf.mo_coeff if k is None else mf.mo_coeff[k]
        c = (c * norm[:, None])[order, :]
        array(f"{label} Orbital Energies", "R", e)
        array(f"{label} MO coefficients", "R", c.T.ravel())
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def sqrtm(s):
    w, u = np.linalg.eigh(s)
    return (u * np.sqrt(w)) @ u.T


def atom_of_ao(mol):
    return [int(lab[0]) for lab in mol.ao_labels(fmt=False)]


def per_atom(mol, diag):
    out = np.zeros(mol.natm)
    for mu, a in enumerate(atom_of_ao(mol)):
        out[a] += diag[mu]
    return out


def spins_of(mol, mf):
    dm = mf.make_rdm1()
    return [dm[0], dm[1]] if mol.spin else [dm / 2, dm / 2]


def reference(mol, mf):
    s = mol.intor("int1e_ovlp")
    spins = spins_of(mol, mf)
    dm = spins[0] + spins[1]
    z = mol.atom_charges().astype(float)
    _, mulliken = mf.mulliken_pop(mol, mf.make_rdm1(), s=s, verbose=0)
    # Loewdin in the functions of norm one: S_n = N^-1 S N^-1, P_n = N P N (N: the norms).
    norm = np.sqrt(np.diag(s))
    root = sqrtm(s / np.outer(norm, norm))
    loewdin = z - per_atom(mol, np.diag(root @ (dm * np.outer(norm, norm)) @ root))
    atoms = atom_of_ao(mol)
    mayer = np.zeros((mol.natm, mol.natm))
    for p in spins:
        ps = p @ s
        for mu, a in enumerate(atoms):
            for nu, b in enumerate(atoms):
                if a != b:
                    mayer[a, b] += 2 * ps[mu, nu] * ps[nu, mu]
    r = mol.atom_coords()
    centre = (z[:, None] * r).sum(0) / z.sum()
    with mol.with_common_orig(centre):
        rr = mol.intor("int1e_rr").reshape(3, 3, mol.nao, mol.nao)
    m = np.einsum("a,ai,aj->ij", z, r - centre, r - centre) - np.einsum("ijmn,nm->ij", rr, dm)
    theta = 1.5 * m - 0.5 * np.trace(m) * np.eye(3)
    esp = []
    for a in range(mol.natm):
        with mol.with_rinv_origin(r[a]):
            v = mol.intor("int1e_rinv")
        nuc = sum(z[b] / np.linalg.norm(r[a] - r[b]) for b in range(mol.natm) if b != a)
        esp.append(nuc - np.einsum("ij,ji->", dm, v))
    occ = mf.mo_occ
    energies = mf.mo_energy
    if mol.spin:
        occupied = np.concatenate([energies[0][occ[0] > 0], energies[1][occ[1] > 0]])
        empty = np.concatenate([energies[0][occ[0] == 0], energies[1][occ[1] == 0]])
    else:
        occupied, empty = energies[occ > 0], energies[occ == 0]
    with mol.with_common_orig(centre):
        dip = mf.dip_moment(unit="AU", verbose=0)
    return {
        "mulliken": [float(x) for x in mulliken],
        "loewdin": loewdin.tolist(),
        "mulliken_populations": per_atom(mol, np.diag(dm @ s)).tolist(),
        "mayer": [
            [a, b, float(mayer[a, b])]
            for a in range(mol.natm)
            for b in range(a + 1, mol.natm)
            if mayer[a, b] >= 0.05
        ],
        "homo": float(occupied.max()),
        "lumo": float(empty.min()),
        "energy": float(mf.e_tot),
        "dipole": [float(x) for x in dip],
        "quadrupole": [
            float(x)
            for x in (theta[0, 0], theta[1, 1], theta[2, 2], theta[0, 1], theta[0, 2], theta[1, 2])
        ],
        "esp_nuclei": [float(x) for x in esp],
    }


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "wavefunction_files")
    out.mkdir(parents=True, exist_ok=True)
    doc = {"pyscf": pyscf.__version__, "cases": []}
    cases = [
        ("formaldehyde_svp", FORMALDEHYDE, "def2-svp", 0, False, None, True),
        ("formaldehyde_631gs_cart", FORMALDEHYDE, "6-31g*", 0, True, None, False),
        ("amidogen_uhf", AMIDOGEN, "def2-svp", 1, False, None, False),
        ("hydrogen_iodide_ecp", HI, "def2-svp", 0, False, "def2-svp", False),
    ]
    for name, atoms, basis, spin, cart, ecp, ions in cases:
        entry = {"name": name, "basis": basis, "cartesian": cart}
        systems = [("n", 0, spin)]
        if ions:
            systems += [("minus", 1, spin + 1), ("plus", -1, spin + 1)]
        for key, charge, s in systems:
            mol, mf = run(atoms, basis, charge=charge, spin=s, cart=cart, ecp=ecp)
            stem = f"{name}_{key}"
            molden.from_scf(mf, str(out / f"{stem}.molden"))
            write_fchk(
                out / f"{stem}.fchk",
                mol,
                mf,
                f"{stem} (PySCF {pyscf.__version__}, "
                "fchk written by tools/golden/wavefunction_files_pyscf.py)",
            )
            entry[key] = reference(mol, mf)
            entry[key]["files"] = [f"{stem}.molden", f"{stem}.fchk"]
            entry[key]["charge"] = charge
            entry[key]["multiplicity"] = s + 1
        doc["cases"].append(entry)
        print(name, "done")
    (out / "reference.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
