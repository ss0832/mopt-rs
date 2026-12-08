"""Reference values of the electronic descriptors from PySCF (HF), for the tests of the crate
mopt-descriptors and of run_descriptors (crates/mopt-rs/tests/descriptors_pyscf.rs).

Usage: python tools/golden/descriptors_pyscf.py <output json>
(the reference venv ~/.cache/mopt-venv-ref has PySCF).

Two sets:

- ``formulas``: three molecules with their basis (shells: centre in Bohr, angular momentum,
  exponents, coefficients of normalized primitives, one entry per contraction, in the order of
  PySCF's atomic orbitals), the overlap and the densities in PySCF's order of the atomic
  orbitals (spherical; p as x, y, z), and the values from PySCF's integrals and densities:
  Mulliken charges (PySCF's ``mulliken_pop``), Loewdin charges and spin populations, Mayer bond
  orders and delocalization indices of the Loewdin atoms (numpy, from the matrices of PySCF), the
  dipole (PySCF's ``dip_moment``), the traceless quadrupole about the centre of nuclear charge
  (``int1e_rr``) and the electrostatic potential at the nuclei (``int1e_rinv``). The tests
  compute the same with the integrals and formulas of mopt-descriptors.
- ``rank``: nine molecules at HF/def2-SVP with their Loewdin charges, delocalization indices of
  pairs (>= 0.05), dipoles and, for the six-membered rings, I_ring, MCI, PDI, AV1245 and AVmin;
  the tests compare the values of g-xTB with them by rank correlation (the numbers depend on the
  method and basis).

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

import itertools
import json
import math
import sys

import numpy as np
import pyscf
from pyscf import gto, scf


def ring(symbols_at, radius_c=1.3915, radius_h=2.4715):
    """A planar six-membered ring with hydrogen atoms on the atoms that are carbon."""
    atoms = []
    for j in range(6):
        t = math.pi / 3 * j
        atoms.append((symbols_at(j), radius_c * math.cos(t), radius_c * math.sin(t), 0.0))
    for j in range(6):
        if symbols_at(j) == "C":
            t = math.pi / 3 * j
            atoms.append(("H", radius_h * math.cos(t), radius_h * math.sin(t), 0.0))
    return atoms


MOLECULES = {
    "water": [("O", 0, 0, 0.1173), ("H", 0, 0.7572, -0.4692), ("H", 0, -0.7572, -0.4692)],
    "ammonia": [
        ("N", 0, 0, 0.1127),
        ("H", 0, 0.9377, -0.2630),
        ("H", 0.8121, -0.4689, -0.2630),
        ("H", -0.8121, -0.4689, -0.2630),
    ],
    "formaldehyde": [
        ("C", 0, 0, -0.5297),
        ("O", 0, 0, 0.6744),
        ("H", 0, 0.9353, -1.1132),
        ("H", 0, -0.9353, -1.1132),
    ],
    "methanol": [
        ("C", -0.0465, 0.6638, 0),
        ("O", -0.0465, -0.7558, 0),
        ("H", -1.0858, 0.9826, 0),
        ("H", 0.4337, 1.0758, 0.8885),
        ("H", 0.4337, 1.0758, -0.8885),
        ("H", 0.8742, -1.0590, 0),
    ],
    "hydrogen_fluoride": [("H", 0, 0, 0), ("F", 0, 0, 0.9168)],
    "acetonitrile": [
        ("N", 0, 0, 1.4612),
        ("C", 0, 0, 0.3040),
        ("C", 0, 0, -1.1550),
        ("H", 1.0255, 0, -1.5317),
        ("H", -0.5128, 0.8881, -1.5317),
        ("H", -0.5128, -0.8881, -1.5317),
    ],
    "ethylene": [
        ("C", 0, 0, 0.6695),
        ("C", 0, 0, -0.6695),
        ("H", 0, 0.9289, 1.2321),
        ("H", 0, -0.9289, 1.2321),
        ("H", 0, 0.9289, -1.2321),
        ("H", 0, -0.9289, -1.2321),
    ],
    "benzene": ring(lambda j: "C"),
    "pyridine": ring(lambda j: "N" if j == 0 else "C"),
    "amidogen": [("N", 0, 0, 0.1407), ("H", 0, 0.8024, -0.4221), ("H", 0, -0.8024, -0.4221)],
}
SPIN = {"amidogen": 1}


def run(name, basis):
    atoms = MOLECULES[name]
    mol = gto.M(
        atom=[(s, (x, y, z)) for s, x, y, z in atoms],
        basis=basis,
        unit="Angstrom",
        spin=SPIN.get(name, 0),
        cart=False,
        verbose=0,
    )
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    if not mf.converged:
        raise SystemExit(f"{name}: no convergence")
    dm = mf.make_rdm1()
    spins = [dm[0], dm[1]] if mol.spin else [dm / 2, dm / 2]
    return mol, mf, spins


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


def pairs(mol, matrix, threshold):
    out = []
    for a in range(mol.natm):
        for b in range(a + 1, mol.natm):
            if matrix[a, b] >= threshold:
                out.append([a, b, float(matrix[a, b])])
    return out


def indices(mol, spins, s):
    """Mayer bond orders and Loewdin delocalization indices (all pairs)."""
    atoms = atom_of_ao(mol)
    root = sqrtm(s)
    n = mol.natm
    mayer = np.zeros((n, n))
    di = np.zeros((n, n))
    for p in spins:
        ps = p @ s
        po = root @ p @ root
        for mu, a in enumerate(atoms):
            for nu, b in enumerate(atoms):
                if a != b:
                    mayer[a, b] += 2 * ps[mu, nu] * ps[nu, mu]
                    di[a, b] += 2 * po[mu, nu] ** 2
    return mayer, di, [root @ p @ root for p in spins]


def ring_indices(mol, orth, ring_atoms):
    atoms = atom_of_ao(mol)
    aos = [[mu for mu, a in enumerate(atoms) if a == k] for k in range(mol.natm)]

    def cyclic(order):
        total = 0.0
        for p in orth:
            prod = np.eye(len(aos[order[0]]))
            for k in range(len(order)):
                a, b = order[k], order[(k + 1) % len(order)]
                prod = prod @ p[np.ix_(aos[a], aos[b])]
            total += np.trace(prod)
        return total * 2 ** (len(order) - 1)

    i_ring = cyclic(ring_atoms)
    mci = 0.0
    first, rest = ring_atoms[0], ring_atoms[1:]
    for perm in itertools.permutations(rest):
        if perm[0] > perm[-1]:
            continue
        mci += cyclic([first, *perm])
    return i_ring, mci


def moments(mol, dm):
    z = mol.atom_charges().astype(float)
    r = mol.atom_coords()
    centre = (z[:, None] * r).sum(0) / z.sum()
    with mol.with_common_orig(centre):
        rr = mol.intor("int1e_rr").reshape(3, 3, mol.nao, mol.nao)
    m = np.einsum("a,ai,aj->ij", z, r - centre, r - centre) - np.einsum("ijmn,nm->ij", rr, dm)
    theta = 1.5 * m - 0.5 * np.trace(m) * np.eye(3)
    quad = [theta[0, 0], theta[1, 1], theta[2, 2], theta[0, 1], theta[0, 2], theta[1, 2]]
    esp = []
    for a in range(mol.natm):
        with mol.with_rinv_origin(r[a]):
            v = mol.intor("int1e_rinv")
        nuc = sum(z[b] / np.linalg.norm(r[a] - r[b]) for b in range(mol.natm) if b != a)
        esp.append(nuc - np.einsum("ij,ji->", dm, v))
    return quad, esp


def shells(mol):
    out = []
    for ib in range(mol.nbas):
        exps = mol.bas_exp(ib)
        coefs = mol.bas_ctr_coeff(ib)
        for k in range(coefs.shape[1]):
            out.append(
                {
                    "center": [float(c) for c in mol.atom_coord(mol.bas_atom(ib))],
                    "l": int(mol.bas_angular(ib)),
                    "exponents": [float(e) for e in exps],
                    "coefficients": [float(c) for c in coefs[:, k]],
                }
            )
    return out


def formula_entry(name, basis):
    mol, mf, spins = run(name, basis)
    s = mol.intor("int1e_ovlp")
    dm = spins[0] + spins[1]
    root = sqrtm(s)
    z = mol.atom_charges().astype(float)
    _, mulliken = mf.mulliken_pop(mol, mf.make_rdm1(), s=s, verbose=0)
    loewdin = z - per_atom(mol, np.diag(root @ dm @ root))
    spin = spins[0] - spins[1]
    mayer, di, _ = indices(mol, spins, s)
    quad, esp = moments(mol, dm)
    return {
        "name": name,
        "basis": basis,
        "elements": [mol.atom_symbol(a) for a in range(mol.natm)],
        "coordinates_bohr": mol.atom_coords().tolist(),
        "shells": shells(mol),
        "atom_of_ao": atom_of_ao(mol),
        "overlap": s.tolist(),
        "density_alpha": spins[0].tolist(),
        "density_beta": spins[1].tolist(),
        "mulliken_charges": [float(x) for x in mulliken],
        "loewdin_charges": loewdin.tolist(),
        "mulliken_spin": per_atom(mol, np.diag(spin @ s)).tolist(),
        "loewdin_spin": per_atom(mol, np.diag(root @ spin @ root)).tolist(),
        "mayer": mayer.tolist(),
        "delocalization": di.tolist(),
        "dipole": [float(x) for x in mf.dip_moment(unit="AU", verbose=0)],
        "quadrupole": [float(x) for x in quad],
        "esp_nuclei": [float(x) for x in esp],
    }


def rank_entry(name):
    mol, mf, spins = run(name, "def2-svp")
    s = mol.intor("int1e_ovlp")
    dm = spins[0] + spins[1]
    root = sqrtm(s)
    z = mol.atom_charges().astype(float)
    loewdin = z - per_atom(mol, np.diag(root @ dm @ root))
    _, di, orth = indices(mol, spins, s)
    entry = {
        "name": name,
        "elements": [mol.atom_symbol(a) for a in range(mol.natm)],
        "coordinates_angstrom": [[x, y, w] for _, x, y, w in MOLECULES[name]],
        "multiplicity": mol.spin + 1,
        "loewdin_charges": loewdin.tolist(),
        "delocalization": pairs(mol, di, 0.05),
        "dipole": [float(x) for x in mf.dip_moment(unit="AU", verbose=0)],
    }
    if name in ("benzene", "pyridine"):
        i_ring, mci = ring_indices(mol, orth, list(range(6)))
        entry["ring"] = list(range(6))
        entry["ring_index"] = float(i_ring)
        entry["mci"] = float(mci)
        entry["pdi"] = float((di[0, 3] + di[1, 4] + di[2, 5]) / 3)
        four = [
            ring_indices(mol, orth, [i, (i + 1) % 6, (i + 3) % 6, (i + 4) % 6])[1] for i in range(6)
        ]
        # The four-centre ESI: the four-centre MCI over its three orders of the atoms.
        entry["av1245"] = float(1000 * sum(four) / 6 / 3)
        entry["avmin"] = float(1000 * min(abs(x) for x in four) / 3)
    return entry


def main():
    out = {
        "generator": f"tools/golden/descriptors_pyscf.py with PySCF {pyscf.__version__}, "
        f"numpy {np.__version__}; RHF/UHF, conv_tol 1e-12",
        "formulas": [
            formula_entry("water", "def2-tzvp"),
            formula_entry("formaldehyde", "def2-svp"),
            formula_entry("amidogen", "def2-svp"),
        ],
        "rank": [
            rank_entry(n)
            for n in (
                "water",
                "ammonia",
                "formaldehyde",
                "methanol",
                "hydrogen_fluoride",
                "acetonitrile",
                "ethylene",
                "benzene",
                "pyridine",
            )
        ],
    }
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=None, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
