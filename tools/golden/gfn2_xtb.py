"""Reference GFN2-xTB energies, gradients, charges and Hessians from tblite, for mopt-rs's
GFN2-xTB.

Usage (in an environment with tblite installed):

    python -I tools/golden/gfn2_xtb.py tests/golden/gfn2_xtb.json

Every record names the tblite version that made it (``program``) and stores
``electron_count_error``, the sum of tblite's orbital occupations less the nearest integer:
tblite ends its search of the Fermi level within about sqrt(machine epsilon) of the electron
count, which moves its energy by that times the Fermi level.

The systems: main-group molecules, anions and cations, open shells (a doublet, a triplet,
high-spin aqua complexes of Fe(II) and Fe(III)), fractional occupations (a rectangle of four
hydrogen atoms), hydrogen-bonded and dispersion-bound dimers, halogen bonds, the heavier main
group (Br, I, Sn, Pb, Bi, Xe, Cs, Ba) and transition metals (carbonyls, halides, aqua and
ammine complexes, ferrocene, cisplatin, Mo, W, Pd, Au), and a lanthanide. ``hessians`` holds
tblite's Hessians of a few of them (closed and open shells, ions, a halogen, a d-block
complex) by central differences of its analytic gradient: ``hessian`` with the step
``step_bohr`` (the form of mopt-rs's numerical GFN2-xTB Hessian), and
``hessian_extrapolated``, the Richardson extrapolation ``(4 H(h/2) - H(h)) / 3`` of the steps
``step_bohr`` and half of it, whose error falls as the fourth power of the step (the
reference of mopt-rs's analytic Hessian).

Geometries are built here from internal coordinates (Angstrom, degrees), then displaced by a
fixed pseudo-random vector (seeded) so that the gradients have no symmetry zeros, and
converted to Bohr. The JSON stores the Bohr coordinates actually used (flat, 3N). tblite runs
at accuracy 1e-4 (SCC thresholds 1e-10 Hartree and 2e-9 e).

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

import json
import math
import os
import re
import sys
import tempfile

import numpy as np
from tblite.interface import Calculator

# CODATA 2018 Bohr radius in Angstrom (used only to build the geometries).
BOHR_IN_ANGSTROM = 0.529177210903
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
NUMBERS = {s: k + 1 for k, s in enumerate(SYMBOLS)}
# The step (Bohr) of the Hessians by central differences of the gradient (mopt-rs's default).
HESSIAN_STEP = 5.0e-3
HESSIANS = ["H2O", "formamide", "NH2_radical", "hydroxide", "CH2Cl2", "Ni(CO)4"]


def zmat_to_xyz(rows):
    """rows: list of (symbol, (i, r), (j, angle), (k, dihedral)); 0-based refs."""
    xyz = []
    syms = []
    for n, row in enumerate(rows):
        syms.append(row[0])
        if n == 0:
            xyz.append(np.zeros(3))
            continue
        i, r = row[1]
        if n == 1:
            xyz.append(xyz[i] + np.array([0.0, 0.0, r]))
            continue
        j, ang = row[2]
        ang = math.radians(ang)
        if n == 2:
            a, b = xyz[i], xyz[j]
            u = (b - a) / np.linalg.norm(b - a)
            perp = np.array([1.0, 0.0, 0.0])
            if abs(np.dot(perp, u)) > 0.9:
                perp = np.array([0.0, 1.0, 0.0])
            perp = perp - np.dot(perp, u) * u
            perp /= np.linalg.norm(perp)
            xyz.append(a + r * (math.cos(ang) * u + math.sin(ang) * perp))
            continue
        k, dih = row[3]
        dih = math.radians(dih)
        a, b, c = xyz[i], xyz[j], xyz[k]
        bc = (a - b) / np.linalg.norm(a - b)
        nrm = np.cross(b - c, bc)
        nrm /= np.linalg.norm(nrm)
        m = np.cross(nrm, bc)
        d2 = np.array(
            [
                -r * math.cos(ang),
                r * math.sin(ang) * math.cos(dih),
                r * math.sin(ang) * math.sin(dih),
            ]
        )
        xyz.append(a + d2[0] * bc + d2[1] * m + d2[2] * nrm)
    return syms, np.array(xyz)


def star(center, distance, ligands, directions):
    """`center` with the atoms `ligands` at `distance` along `directions`."""
    syms = [center] + list(ligands)
    xyz = [np.zeros(3)] + [
        distance[k] * np.asarray(d, dtype=float) / np.linalg.norm(d)
        for k, d in enumerate(directions)
    ]
    return syms, np.array(xyz)


TETRAHEDRON = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
TRIGONAL = [[1, 0, 0], [-0.5, 0.8660254, 0], [-0.5, -0.8660254, 0]]
TRIGONAL_PYRAMID = [[1, 0, -0.2], [-0.5, 0.866, -0.2], [-0.5, -0.866, -0.2]]
OCTAHEDRON = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
SQUARE = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
PYRAMID = [[1, 0, -0.35], [-0.5, 0.866, -0.35], [-0.5, -0.866, -0.35]]


def coordination(metal, ligands):
    """`metal` with `ligands`, each (kind, distance, direction): an atom symbol, "CO", "H2O",
    or "NH3" (with its hydrogens turned away from the metal)."""
    syms = [metal]
    xyz = [np.zeros(3)]
    for k, (kind, distance, direction) in enumerate(ligands):
        u = np.asarray(direction, dtype=float)
        u /= np.linalg.norm(u)
        donor = distance * u
        w = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.5 else np.array([1.0, 0.0, 0.0])
        w = w - np.dot(w, u) * u
        w /= np.linalg.norm(w)
        v = np.cross(u, w)
        if kind == "CO":
            syms += ["C", "O"]
            xyz += [donor, (distance + 1.15) * u]
        elif kind == "H2O":
            syms += ["O", "H", "H"]
            xyz.append(donor)
            for sign in (1.0, -1.0):
                d = math.cos(math.radians(52.0)) * u + sign * math.sin(math.radians(52.0)) * w
                xyz.append(donor + 0.97 * d)
        elif kind == "NH3":
            syms += ["N", "H", "H", "H"]
            xyz.append(donor)
            for j in range(3):
                phi = 2.0 * math.pi * j / 3.0 + 0.3 * k
                d = math.cos(math.radians(70.0)) * u + math.sin(math.radians(70.0)) * (
                    math.cos(phi) * w + math.sin(phi) * v
                )
                xyz.append(donor + 1.02 * d)
        else:
            syms.append(kind)
            xyz.append(donor)
    return syms, np.array(xyz)


def ferrocene():
    syms = ["Fe"]
    xyz = [np.zeros(3)]
    for z, offset in ((1.66, 0.0), (-1.66, 36.0)):
        for k in range(5):
            phi = math.radians(72.0 * k + offset)
            syms.append("C")
            xyz.append(np.array([1.22 * math.cos(phi), 1.22 * math.sin(phi), z]))
        for k in range(5):
            phi = math.radians(72.0 * k + offset)
            syms.append("H")
            xyz.append(np.array([2.30 * math.cos(phi), 2.30 * math.sin(phi), 1.04 * z]))
    return syms, np.array(xyz)


def tetra(center, r, ligand="H"):
    return zmat_to_xyz(
        [
            (center,),
            (ligand, (0, r)),
            (ligand, (0, r), (1, 109.47)),
            (ligand, (0, r), (1, 109.47), (2, 120.0)),
            (ligand, (0, r), (1, 109.47), (2, -120.0)),
        ]
    )


def shifted(a, b, offset):
    """The atoms of `a`, and those of `b` moved by `offset` (Angstrom)."""
    return a[0] + b[0], np.vstack([a[1], b[1] + np.asarray(offset)])


def benzene():
    syms, xyz = [], []
    for k in range(6):
        phi = math.radians(60.0 * k)
        syms.append("C")
        xyz.append([1.39 * math.cos(phi), 1.39 * math.sin(phi), 0.0])
    for k in range(6):
        phi = math.radians(60.0 * k)
        syms.append("H")
        xyz.append([2.47 * math.cos(phi), 2.47 * math.sin(phi), 0.0])
    return syms, np.array(xyz)


def systems():
    """(name, charge, unpaired electrons, (symbols, Angstrom))."""
    water = zmat_to_xyz([("O",), ("H", (0, 0.958)), ("H", (0, 0.958), (1, 104.5))])
    methane = tetra("C", 1.09)
    out = [
        ("H2", 0, 0, zmat_to_xyz([("H",), ("H", (0, 0.74))])),
        ("H2O", 0, 0, water),
        ("HCN", 0, 0, zmat_to_xyz([("C",), ("N", (0, 1.156)), ("H", (0, 1.066), (1, 179.0))])),
        (
            "formamide",
            0,
            0,
            zmat_to_xyz(
                [
                    ("C",),
                    ("O", (0, 1.212)),
                    ("N", (0, 1.360), (1, 124.7)),
                    ("H", (0, 1.100), (1, 122.0), (2, 180.0)),
                    ("H", (2, 1.010), (0, 121.0), (1, 0.0)),
                    ("H", (2, 1.010), (0, 120.0), (1, 180.0)),
                ]
            ),
        ),
        (
            "thiophene",
            0,
            0,
            zmat_to_xyz(
                [
                    ("S",),
                    ("C", (0, 1.714)),
                    ("C", (1, 1.370), (0, 111.5)),
                    ("C", (2, 1.423), (1, 112.4), (0, 0.0)),
                    ("C", (3, 1.370), (2, 112.4), (1, 0.0)),
                    ("H", (1, 1.078), (2, 128.0), (3, 180.0)),
                    ("H", (2, 1.081), (1, 123.5), (0, 180.0)),
                    ("H", (3, 1.081), (4, 123.5), (0, 180.0)),
                    ("H", (4, 1.078), (3, 128.0), (2, 180.0)),
                ]
            ),
        ),
        (
            "allyl_vinyl_ether",
            0,
            0,
            zmat_to_xyz(
                [
                    ("C",),
                    ("C", (0, 1.335)),
                    ("O", (1, 1.360), (0, 127.0)),
                    ("C", (2, 1.420), (1, 118.0), (0, 180.0)),
                    ("C", (3, 1.500), (2, 108.0), (1, 180.0)),
                    ("C", (4, 1.335), (3, 124.0), (2, 120.0)),
                    ("H", (0, 1.083), (1, 121.0), (2, 0.0)),
                    ("H", (0, 1.083), (1, 121.0), (2, 180.0)),
                    ("H", (1, 1.087), (0, 122.0), (2, 180.0)),
                    ("H", (3, 1.095), (2, 110.0), (4, 120.0)),
                    ("H", (3, 1.095), (2, 110.0), (4, -120.0)),
                    ("H", (4, 1.088), (3, 116.0), (5, 180.0)),
                    ("H", (5, 1.085), (4, 121.5), (3, 0.0)),
                    ("H", (5, 1.085), (4, 121.5), (3, 180.0)),
                ]
            ),
        ),
        ("BF3", 0, 0, star("B", [1.307] * 3, ["F"] * 3, TRIGONAL)),
        ("SiH4", 0, 0, tetra("Si", 1.480)),
        (
            "POCl3",
            0,
            0,
            zmat_to_xyz(
                [
                    ("P",),
                    ("O", (0, 1.450)),
                    ("Cl", (0, 1.990), (1, 115.0)),
                    ("Cl", (0, 1.990), (1, 115.0), (2, 120.0)),
                    ("Cl", (0, 1.990), (1, 115.0), (2, -120.0)),
                ]
            ),
        ),
        ("LiF", 0, 0, zmat_to_xyz([("Li",), ("F", (0, 1.564))])),
        ("NaCl", 0, 0, zmat_to_xyz([("Na",), ("Cl", (0, 2.361))])),
        # Ions.
        ("hydroxide", -1, 0, zmat_to_xyz([("O",), ("H", (0, 0.970))])),
        ("BH4_anion", -1, 0, tetra("B", 1.239)),
        ("NH4_cation", 1, 0, tetra("N", 1.03)),
        (
            "Na_cation_water",
            1,
            0,
            zmat_to_xyz(
                [
                    ("O",),
                    ("H", (0, 0.958)),
                    ("H", (0, 0.958), (1, 104.5)),
                    ("Na", (0, 2.240), (1, 127.0), (2, 180.0)),
                ]
            ),
        ),
        # Open shells and fractional occupations.
        (
            "NH2_radical",
            0,
            1,
            zmat_to_xyz([("N",), ("H", (0, 1.024)), ("H", (0, 1.024), (1, 103.4))]),
        ),
        ("O2_triplet", 0, 2, zmat_to_xyz([("O",), ("O", (0, 1.210))])),
        (
            "H4_rectangle",
            0,
            0,
            (
                ["H", "H", "H", "H"],
                np.array(
                    [[0.0, 0.0, 0.0], [1.20, 0.0, 0.0], [1.20, 1.25, 0.03], [0.0, 1.20, -0.02]]
                ),
            ),
        ),
        # Hydrogen-bonded and dispersion-bound dimers.
        (
            "water_dimer",
            0,
            0,
            zmat_to_xyz(
                [
                    ("O",),
                    ("H", (0, 0.966)),
                    ("O", (1, 1.950), (0, 172.0)),
                    ("H", (0, 0.958), (1, 105.0), (2, 120.0)),
                    ("H", (2, 0.960), (1, 112.0), (0, 60.0)),
                    ("H", (2, 0.960), (1, 112.0), (0, -60.0)),
                ]
            ),
        ),
        ("methane_dimer", 0, 0, shifted(methane, methane, [0.3, 0.2, 3.7])),
        ("benzene_dimer", 0, 0, shifted(benzene(), benzene(), [1.6, 0.1, 3.5])),
        (
            "Ar_HF",
            0,
            0,
            zmat_to_xyz([("Ar",), ("F", (0, 3.340)), ("H", (1, 0.920), (0, 175.0))]),
        ),
        # Halogens and halogen bonds.
        (
            "CH2Cl2",
            0,
            0,
            zmat_to_xyz(
                [
                    ("C",),
                    ("Cl", (0, 1.772)),
                    ("Cl", (0, 1.772), (1, 112.0)),
                    ("H", (0, 1.087), (1, 108.0), (2, 121.0)),
                    ("H", (0, 1.087), (1, 108.0), (2, -121.0)),
                ]
            ),
        ),
        (
            "NH3_Br2",
            0,
            0,
            zmat_to_xyz(
                [
                    ("N",),
                    ("Br", (0, 2.750)),
                    ("Br", (1, 2.310), (0, 178.0)),
                    ("H", (0, 1.012), (1, 110.5), (2, 0.0)),
                    ("H", (0, 1.012), (1, 110.5), (3, 120.0)),
                    ("H", (0, 1.012), (1, 110.5), (3, 240.0)),
                ]
            ),
        ),
        (
            "NH3_ICF3",
            0,
            0,
            zmat_to_xyz(
                [
                    ("N",),
                    ("I", (0, 2.950)),
                    ("C", (1, 2.150), (0, 178.0)),
                    ("F", (2, 1.335), (1, 110.5), (0, 0.0)),
                    ("F", (2, 1.335), (1, 110.5), (3, 120.0)),
                    ("F", (2, 1.335), (1, 110.5), (3, 240.0)),
                    ("H", (0, 1.012), (1, 110.5), (2, 60.0)),
                    ("H", (0, 1.012), (1, 110.5), (6, 120.0)),
                    ("H", (0, 1.012), (1, 110.5), (6, 240.0)),
                ]
            ),
        ),
        # Heavier main group.
        ("SnH4", 0, 0, star("Sn", [1.71] * 4, ["H"] * 4, TETRAHEDRON)),
        ("PbH4", 0, 0, star("Pb", [1.75] * 4, ["H"] * 4, TETRAHEDRON)),
        ("BiCl3", 0, 0, star("Bi", [2.42] * 3, ["Cl"] * 3, PYRAMID)),
        ("XeF2", 0, 0, star("Xe", [1.98, 1.98], ["F", "F"], [[1, 0, 0], [-1, 0.02, 0]])),
        ("CsF", 0, 0, zmat_to_xyz([("Cs",), ("F", (0, 2.35))])),
        ("CaCl2", 0, 0, star("Ca", [2.48, 2.48], ["Cl", "Cl"], [[1, 0, 0], [-1, 0.05, 0]])),
        # Transition metals.
        ("TiCl4", 0, 0, star("Ti", [2.17] * 4, ["Cl"] * 4, TETRAHEDRON)),
        (
            "Fe(CO)5",
            0,
            0,
            coordination(
                "Fe",
                [("CO", 1.81, [0, 0, 1]), ("CO", 1.81, [0, 0, -1])]
                + [("CO", 1.83, d) for d in TRIGONAL],
            ),
        ),
        ("Fe(H2O)6_2+", 2, 4, coordination("Fe", [("H2O", 2.12, d) for d in OCTAHEDRON])),
        ("Fe(H2O)6_3+", 3, 5, coordination("Fe", [("H2O", 2.00, d) for d in OCTAHEDRON])),
        ("Co(NH3)6_3+", 3, 0, coordination("Co", [("NH3", 1.97, d) for d in OCTAHEDRON])),
        ("Ni(CO)4", 0, 0, coordination("Ni", [("CO", 1.82, d) for d in TETRAHEDRON])),
        (
            "CuCl4_2-",
            -2,
            1,
            star(
                "Cu",
                [2.25] * 4,
                ["Cl"] * 4,
                [[1, 0, 0.2], [-1, 0, 0.2], [0, 1, -0.2], [0, -1, -0.2]],
            ),
        ),
        ("ZnCl2", 0, 0, star("Zn", [2.07, 2.07], ["Cl", "Cl"], [[1, 0, 0], [-1, 0.03, 0]])),
        ("Ferrocene", 0, 0, ferrocene()),
        ("Mo(CO)6", 0, 0, coordination("Mo", [("CO", 2.06, d) for d in OCTAHEDRON])),
        ("PdCl4_2-", -2, 0, star("Pd", [2.31] * 4, ["Cl"] * 4, SQUARE)),
        ("W(CO)6", 0, 0, coordination("W", [("CO", 2.06, d) for d in OCTAHEDRON])),
        (
            "cisplatin",
            0,
            0,
            coordination(
                "Pt",
                [
                    ("Cl", 2.32, [1, 0, 0]),
                    ("Cl", 2.32, [0, 1, 0]),
                    ("NH3", 2.05, [-1, 0, 0]),
                    ("NH3", 2.05, [0, -1, 0]),
                ],
            ),
        ),
        ("AuCl4-", -1, 0, star("Au", [2.28] * 4, ["Cl"] * 4, SQUARE)),
        ("LaCl3", 0, 0, star("La", [2.59] * 3, ["Cl"] * 3, TRIGONAL_PYRAMID)),
    ]
    return out


def parse_log(log):
    """Energy decomposition printed by tblite at verbosity 2 (the dispersion printed before
    the SCC is its non-self-consistent part, the three-body term)."""
    keys = {
        "repulsion": "repulsion energy",
        "dispersion_three_body": "dispersion energy",
        "electronic": "electronic energy",
        "total": "total energy",
    }
    out = {}
    for k, label in keys.items():
        m = re.search(label + r"\s+([-+]?\d\.\d+E[-+]\d+)", log)
        out[k] = float(m.group(1)) if m else 0.0
    return out


class CaptureStdout:
    """Capture output written by the Fortran library to file descriptor 1."""

    def __enter__(self):
        sys.stdout.flush()
        self.tmp = tempfile.TemporaryFile(mode="w+b")
        self.saved = os.dup(1)
        os.dup2(self.tmp.fileno(), 1)
        return self

    def __exit__(self, *exc):
        sys.stdout.flush()
        os.dup2(self.saved, 1)
        os.close(self.saved)
        self.tmp.seek(0)
        self.text = self.tmp.read().decode("utf-8", errors="replace")
        self.tmp.close()
        return False


def run(numbers, pos_bohr, charge, uhf, verbosity=0):
    calc = Calculator("GFN2-xTB", numbers, pos_bohr, charge=float(charge), uhf=int(uhf))
    calc.set("accuracy", 1.0e-4)
    calc.set("max-iter", 500)
    calc.set("verbosity", verbosity)
    with CaptureStdout() as cap:
        res = calc.singlepoint()
    return res, cap.text


def hessian(numbers, pos, charge, uhf, step=HESSIAN_STEP):
    """Central differences of tblite's analytic gradient (step ``step``), symmetrized."""
    x0 = pos.ravel()
    dim = x0.size
    h = np.zeros((dim, dim))
    for k in range(dim):
        cols = []
        for sign in (1.0, -1.0):
            x = x0.copy()
            x[k] += sign * step
            res, _ = run(numbers, x.reshape(-1, 3), charge, uhf)
            cols.append(np.asarray(res.get("gradient")).ravel())
        h[:, k] = (cols[0] - cols[1]) / (2.0 * step)
    return 0.5 * (h + h.T)


def tblite_version():
    from tblite.library import get_version

    return "tblite " + ".".join(str(v) for v in get_version())


def main():
    out_path = sys.argv[1]
    version = tblite_version()
    rng = np.random.RandomState(20261208)
    records = []
    hessians = []
    for name, charge, uhf, (syms, xyz_ang) in systems():
        numbers = np.array([NUMBERS[s] for s in syms], dtype=np.int32)
        # fixed displacement, amplitude 0.03 Angstrom per Cartesian component
        disp = rng.uniform(-0.03, 0.03, size=xyz_ang.shape)
        xyz_ang = xyz_ang - xyz_ang.mean(axis=0) + disp
        pos = xyz_ang / BOHR_IN_ANGSTROM
        res, log = run(numbers, pos, charge, uhf, verbosity=2)
        occupations = np.asarray(res.get("orbital-occupations")).ravel()
        total = float(occupations.sum())
        rec = {
            "name": name,
            "symbols": syms,
            "positions_bohr": pos.ravel().tolist(),
            "charge": charge,
            "uhf": uhf,
            "energy": float(res.get("energy")),
            "gradient": np.asarray(res.get("gradient")).ravel().tolist(),
            "charges": np.asarray(res.get("charges")).tolist(),
            "energy_decomposition": parse_log(log),
            "electron_count_error": total - round(total),
            "program": version,
        }
        records.append(rec)
        print(f"{name:20s} E = {rec['energy']:.12f}", flush=True)
        if name in HESSIANS:
            coarse = hessian(numbers, pos, charge, uhf)
            fine = hessian(numbers, pos, charge, uhf, 0.5 * HESSIAN_STEP)
            hessians.append(
                {
                    "name": name,
                    "step_bohr": HESSIAN_STEP,
                    "hessian": coarse.ravel().tolist(),
                    "hessian_extrapolated": ((4.0 * fine - coarse) / 3.0).ravel().tolist(),
                    "program": version,
                }
            )
    doc = {
        "description": "GFN2-xTB reference data from tblite (Python API, Calculator('GFN2-xTB')).",
        "program": version,
        "units": {
            "positions": "Bohr",
            "energy": "Hartree",
            "gradient": "Hartree/Bohr",
            "charges": "e (Mulliken, positive = electron deficient)",
            "hessian": "Hartree/Bohr^2",
        },
        "settings": {
            "accuracy": 1.0e-4,
            "accuracy_note": "accuracy 1e-4 gives SCC thresholds 1e-10 Eh (energy) and 2e-9 e "
            "(charges)",
            "electronic_temperature": "tblite default, kT = 300 K * 3.166808578545117e-6 Eh/K",
            "energy_decomposition_note": "parsed from the tblite printout (verbosity 2); "
            "'electronic' includes H0, the electrostatics, the self-consistent (two-body) "
            "dispersion and -TS; 'dispersion_three_body' is the dispersion printed before the "
            "SCC",
            "guess": "tblite default (SAD)",
            "max_iter": 500,
            "hessian_note": "central differences of tblite's analytic gradient, symmetrized; "
            "hessian_extrapolated: (4 H(step/2) - H(step)) / 3",
        },
        "geometry_note": "Built from internal coordinates in Angstrom (0.529177210903 A/Bohr), "
        "centred, then displaced by a seeded uniform random vector of amplitude "
        "0.03 A per component (numpy RandomState(20261208)).",
        "generator": "tools/golden/gfn2_xtb.py",
        "systems": records,
        "hessians": hessians,
    }
    with open(out_path, "w") as fh:
        json.dump(doc, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
