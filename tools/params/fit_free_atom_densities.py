"""Fit the spherical free-atom densities of IGM and IGMH (crates/mopt-descriptors/src/igm.rs).

Usage:

    python -I tools/params/fit_free_atom_densities.py [--profiles FILE.npz] [--write IGM_RS]

(the reference venv ``~/.cache/mopt-venv-ref`` has PySCF and SciPy). Without ``--write`` the
generated Rust tables are printed; with it, the text between the lines
``// BEGIN fit_free_atom_densities.py: NAME`` and ``// END fit_free_atom_densities.py: NAME``
of the file is replaced. ``--profiles`` keeps the radial densities of the atoms in a file
(computed when the file does not exist), so that the fit can be repeated without the
Hartree-Fock calculations (about an hour for H to Xe on two cores; the fit takes a minute).
The largest errors are written to the standard error. Run ``cargo fmt`` after ``--write``.

The free atoms, H to Xe (Z = 1 to 54), with PySCF (Q. Sun et al., J. Chem. Phys. 2020, 153,
024109):

1. The ground configuration: the order of Madelung, with the ground configurations of Cr, Cu,
   Nb, Mo, Ru, Rh, Pd and Ag (NIST Atomic Spectra Database) where they differ from it; in every
   open subshell as many alpha electrons as it holds (Hund's first rule), which gives the spin
   of the ground term.
2. Spin-unrestricted Hartree-Fock, non-relativistic, all electrons, in the primitives of the
   ANO-RCC basis (uncontracted; B. O. Roos, R. Lindh, P.-A. Malmqvist, V. Veryazov,
   P.-O. Widmark, J. Phys. Chem. A 2004, 108, 2851 and 2005, 109, 6575). First with the
   electrons of every open subshell spread equally over its m components (a spherical
   atom, one radial function per subshell and spin), whose orbitals start the determinant
   with integer occupations: the electrons of the partly filled spin channel of an open
   subshell in its first real m components, kept there by the maximum overlap method
   (A. T. B. Gilbert, N. A. Besley, P. M. W. Gill, J. Phys. Chem. A 2008, 112, 13164).
3. The density of that determinant averaged over the directions (the Lebedev grid of 590
   points, V. I. Lebedev, D. N. Laikov, Dokl. Math. 1999, 59, 477; exact for the angular
   functions of these densities), and its radial derivative, on 1200 radii from 1e-4 to 30
   Bohr.

The spherical atom of step 2 is not taken itself: a subshell whose electrons are spread over
its m components repels itself in Hartree-Fock (the Coulomb energy between the components is
not cancelled by their exchange), and its orbitals come out too diffuse. Measured at 3 Bohr,
where the intermolecular regions of IGM lie: the density of that atom is 9 % (C) and 25 % (O)
above that of the determinant, and PySCF's spin-restricted spherical atom (``atom_hf``,
fractional occupations in both spins) 18 % and 28 %. The basis: in the uncontracted
def2-QZVPPD basis the densities of H, C and O differ from these by less than 0.5 % over the
valence region (below).

The fit: ``rho(r) = sum_k c_k g_(m_k)(b_k r)`` with ``g_m(t) = exp(-t) sum_(j <= m) t^j / j!``
(Slater-type functions grouped so that each term is positive and decreases: its derivative
is ``-b (b r)^m / m! exp(-b r)``), ``c_k, b_k > 0``, ``m_k`` from 0 to 8, and ``sum_k c_k 4 pi
(m_k + 1)(m_k + 2)(m_k + 3) / (3 b_k^3) = Z`` exactly (the coefficients are scaled to it). A sum
of plain exponentials is not enough: its logarithm is convex in ``r``, that of an atom is not
where a shell ends (carbon: 6 % in the density and 26 % in its derivative at best with three
to eight exponentials). The least squares are of the relative errors of the density from
1e-3 Bohr out to where it is 1e-6, and of its derivative from the start of the valence
region out (next to the nucleus the derivative of a Gaussian basis goes to zero), the valence
region weighted ten times the rest, with the number of electrons as a row of large weight.
The valence region is beyond the outermost maximum of ``r^2 rho``, where the density is between
0.3 and 1e-4. The terms are chosen one at a time: the ``(m, b)`` of a dictionary (``m`` 0 to 8,
70 exponents) that lowers the residual most (coefficients by non-negative least squares), then
all exponents refined; until the largest errors in the valence region down to ``rho = 1e-3``
(where the intermolecular regions of IGM lie) are 1 % (density) and 3 % (derivative), else the
best of twelve additions. Below 1e-3 the errors grow (to 4 % in the density at 1e-4 for Sb),
where the tail of a density in a Gaussian basis is itself less certain (H: 0.6 % off the exact
density at 1e-4 in this basis).

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.optimize
from pyscf import gto, scf
from pyscf.data import elements
from pyscf.dft.LebedevGrid import MakeAngularGrid

ZMAX = 54
BASIS = "ano-rcc"
MEMORY_MB = 700
MADELUNG = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (3, 2), (4, 1), (5, 0), (4, 2), (5, 1)]
# Ground configurations (NIST Atomic Spectra Database) that differ from the order of Madelung.
EXCEPTIONS = {
    24: {(4, 0): 1, (3, 2): 5},
    29: {(4, 0): 1, (3, 2): 10},
    41: {(5, 0): 1, (4, 2): 4},
    42: {(5, 0): 1, (4, 2): 5},
    44: {(5, 0): 1, (4, 2): 7},
    45: {(5, 0): 1, (4, 2): 8},
    46: {(5, 0): 0, (4, 2): 10},
    47: {(5, 0): 1, (4, 2): 10},
}
# The radial grid of the profiles (Bohr).
PROFILE_R = np.geomspace(1e-4, 30.0, 1200)
# The valence region: beyond the outermost maximum of r^2 rho, where the density is between
# these two values (e/Bohr^3).
VALENCE_TOP = 0.3
VALENCE_END = 1e-4
# The fit runs out to this density.
FIT_END = 1e-6
# The largest errors of the density and of its derivative in the valence region at which the
# selection of terms stops, and its limits.
TARGET_DENSITY = 0.01
TARGET_GRADIENT = 0.03
MAX_TERMS = 12
MAX_POWER = 8
# The points of the profiles kept for the tests: so many, spread over the valence region down
# to this density.
TEST_POINTS = 6
TEST_END = 1e-3


def configuration(z: int) -> dict[tuple[int, int], int]:
    """Electrons of every subshell (n, l) of the ground configuration."""
    left, out = z, {}
    for n, ang in MADELUNG:
        take = min(left, 2 * (2 * ang + 1))
        out[(n, ang)] = take
        left -= take
    out.update(EXCEPTIONS.get(z, {}))
    out = {k: v for k, v in out.items() if v}
    if sum(out.values()) != z:
        raise SystemExit(f"element {z}: configuration {out}")
    return out


def spins(z: int) -> dict[int, list[tuple[int, int]]]:
    """(alpha, beta) electrons of every subshell, by l and in the order of n."""
    out: dict[int, list[tuple[int, int]]] = {}
    for (_, ang), e in sorted(configuration(z).items()):
        a = min(e, 2 * ang + 1)
        out.setdefault(ang, []).append((a, e - a))
    return out


def angular_momentum_of_aos(mol: gto.Mole) -> np.ndarray:
    out = np.zeros(mol.nao, dtype=int)
    loc = mol.ao_loc_nr()
    for i in range(mol.nbas):
        out[loc[i] : loc[i + 1]] = mol.bas_angular(i)
    return out


class SphericalUHF(scf.uhf.UHF):
    """UHF of an atom whose open subshells have their electrons spread over the m components:
    the Fock matrix averaged over m in every l block (as PySCF's ``atom_hf`` does for RHF)."""

    def __init__(self, mol: gto.Mole, z: int):
        super().__init__(mol)
        self.shells = spins(z)
        self.ao_l = angular_momentum_of_aos(mol)
        self.mo_l = np.zeros(0, dtype=int)

    def _eig1(self, f: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nao = f.shape[0]
        es, cs, ls = [], [], []
        for ang in range(int(self.ao_l.max()) + 1):
            d = 2 * ang + 1
            idx = np.where(self.ao_l == ang)[0]
            if len(idx) == 0:
                continue
            nsh = len(idx) // d
            fl = np.einsum("piqi->pq", f[idx[:, None], idx].reshape(nsh, d, nsh, d)) / d
            sl = np.einsum("piqi->pq", s[idx[:, None], idx].reshape(nsh, d, nsh, d)) / d
            e, c = scipy.linalg.eigh(fl, sl)
            mo = np.zeros((nao, nsh, d))
            for m in range(d):
                mo[idx[m::d], :, m] = c
            es.append(np.repeat(e, d))
            cs.append(mo.reshape(nao, nsh * d))
            ls.append(np.full(nsh * d, ang))
        self.mo_l = np.hstack(ls)
        return np.hstack(es), np.hstack(cs)

    def eig(self, fock, s, overwrite=False, x=None):
        ea, ca = self._eig1(fock[0], s)
        eb, cb = self._eig1(fock[1], s)
        return np.array((ea, eb)), np.array((ca, cb))

    def get_occ(self, mo_energy=None, mo_coeff=None):
        out = np.zeros((2, len(self.mo_l)))
        for ang, shells in self.shells.items():
            d = 2 * ang + 1
            cols = np.where(self.mo_l == ang)[0]
            for k, (a, b) in enumerate(shells):
                out[0, cols[k * d : (k + 1) * d]] = a / d
                out[1, cols[k * d : (k + 1) * d]] = b / d
        return out


def integer_occupation(z: int, mo_l: np.ndarray) -> np.ndarray:
    """The occupations of the determinant: full spin channels of a subshell occupied, the
    partly filled one in its first m components."""
    occ = np.zeros((2, len(mo_l)))
    for ang, shells in spins(z).items():
        d = 2 * ang + 1
        cols = np.where(mo_l == ang)[0]
        for k, (a, b) in enumerate(shells):
            block = cols[k * d : (k + 1) * d]
            occ[0, block[:a]] = 1.0
            occ[1, block[:b]] = 1.0
    return occ


def free_atom(z: int) -> tuple[gto.Mole, scf.uhf.UHF]:
    sym = elements.ELEMENTS[z]
    basis = gto.uncontract(gto.basis.load(BASIS, sym))
    unpaired = sum(a - b for shells in spins(z).values() for a, b in shells)
    mol = gto.M(
        atom=f"{sym} 0 0 0", basis={sym: basis}, spin=unpaired, verbose=0, max_memory=MEMORY_MB
    )
    sph = SphericalUHF(mol, z)
    sph.conv_tol = 1e-10
    sph.max_cycle = 300
    sph.kernel()
    if not sph.converged:
        raise SystemExit(f"element {z}: the spherical UHF did not converge")
    occ = integer_occupation(z, sph.mo_l)
    det = scf.addons.mom_occ(scf.UHF(mol), sph.mo_coeff, occ)
    det.max_memory = MEMORY_MB
    det.conv_tol = 1e-10
    det.max_cycle = 300
    det.kernel(dm0=det.make_rdm1(sph.mo_coeff, occ))
    if not det.converged:
        raise SystemExit(f"element {z}: the UHF determinant did not converge")
    return mol, det


def profile(z: int) -> tuple[np.ndarray, np.ndarray, float]:
    """The spherically averaged density and its radial derivative on ``PROFILE_R``, and the
    energy of the determinant."""
    mol, det = free_atom(z)
    dm = det.make_rdm1()
    dm = dm[0] + dm[1]
    grid = np.array(MakeAngularGrid(590))
    weights = grid[:, 3] / grid[:, 3].sum()
    rho = np.zeros(len(PROFILE_R))
    drho = np.zeros(len(PROFILE_R))
    for chunk in np.array_split(np.arange(len(PROFILE_R)), len(PROFILE_R) // 8):
        pts = (PROFILE_R[chunk, None, None] * grid[None, :, :3]).reshape(-1, 3)
        ao = mol.eval_gto("GTOval_sph_deriv1", pts)
        half = ao[0] @ dm
        value = np.sum(half * ao[0], axis=1)
        unit = np.tile(grid[:, :3], (len(chunk), 1))
        # d rho / dr = 2 sum_ij D_ij (d phi_i / dr) phi_j.
        along = np.einsum("xpi,px->pi", ao[1:], unit)
        radial = 2.0 * np.sum(half * along, axis=1)
        rho[chunk] = value.reshape(len(chunk), -1) @ weights
        drho[chunk] = radial.reshape(len(chunk), -1) @ weights
    return rho, drho, float(det.e_tot)


def profiles(cache: Path | None) -> dict[str, np.ndarray]:
    if cache is not None and cache.exists():
        data = dict(np.load(cache))
        if np.array_equal(data["r"], PROFILE_R) and all(
            f"rho{z}" in data for z in range(1, ZMAX + 1)
        ):
            return data
    data: dict[str, np.ndarray] = {"r": PROFILE_R}
    for z in range(1, ZMAX + 1):
        start = time.time()
        rho, drho, energy = profile(z)
        data[f"rho{z}"], data[f"drho{z}"], data[f"e{z}"] = rho, drho, np.array(energy)
        electrons = np.trapezoid(4.0 * math.pi * PROFILE_R**2 * rho, PROFILE_R)
        print(
            f"{elements.ELEMENTS[z]:>2} E {energy:.6f} electrons {electrons:.6f} "
            f"{time.time() - start:.0f} s",
            file=sys.stderr,
            flush=True,
        )
        if cache is not None:
            np.savez(cache, **data)
    return data


def regions(r: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points of the fit and those of the valence region: beyond the outermost maximum of
    ``r^2 rho``, where the density is between ``VALENCE_TOP`` and ``VALENCE_END``."""
    fit = (r >= 1e-3) & (rho >= FIT_END)
    shell = r * r * rho
    peaks = np.where((shell[1:-1] > shell[:-2]) & (shell[1:-1] >= shell[2:]))[0] + 1
    valence = fit & (r >= r[peaks[-1]]) & (rho >= VALENCE_END) & (rho <= VALENCE_TOP)
    return fit, valence


def term(m: int, b: float, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``g_m(b r) = exp(-b r) sum_(j <= m) (b r)^j / j!`` and its derivative in ``r``,
    ``-b (b r)^m / m! exp(-b r)``."""
    t = b * r
    last = np.ones_like(t)
    total = np.ones_like(t)
    for j in range(1, m + 1):
        last = last * t / j
        total = total + last
    e = np.exp(-t)
    return total * e, -b * last * e


def electrons(m: int, b: float) -> float:
    """``4 pi int r^2 g_m(b r) dr = 4 pi (m + 1)(m + 2)(m + 3) / (3 b^3)``."""
    return 4.0 * math.pi * (m + 1) * (m + 2) * (m + 3) / (3.0 * b**3)


class Problem:
    """The least squares of one element (module documentation)."""

    def __init__(self, z: int, r: np.ndarray, rho: np.ndarray, drho: np.ndarray):
        fit, valence = regions(r, rho)
        self.z = z
        self.x, self.y, self.dy = r[fit], rho[fit], drho[fit]
        self.weight = np.where(valence[fit], 1.0, 0.1)
        self.slope_weight = np.where(self.x >= r[valence][0], self.weight, 0.0)
        self.target = np.concatenate([self.weight, self.slope_weight, [1e3]])
        # The decay of the tail (about 2 sqrt(2 I)): the slope of ln rho where rho = 1e-5.
        i = np.argmin(np.abs(np.log(rho) - math.log(1e-5)))
        self.tail = abs(drho[i] / rho[i])

    def column(self, m: int, b: float) -> np.ndarray:
        f, d = term(m, b, self.x)
        return np.concatenate(
            [
                f / self.y * self.weight,
                d / self.dy * self.slope_weight,
                [1e3 * electrons(m, b) / self.z],
            ]
        )

    def solve(self, terms: list[tuple[int, float]]) -> tuple[np.ndarray, float]:
        """Non-negative coefficients of ``terms`` ((m, b) pairs) and the norm of the
        residual."""
        a = np.stack([self.column(m, b) for m, b in terms], axis=1)
        return scipy.optimize.nnls(a, self.target, maxiter=100 * len(terms))

    def refine(self, terms: list[tuple[int, float]]) -> list[tuple[int, float]]:
        """The exponents of ``terms`` by least squares (their coefficients by :meth:`solve`)."""
        powers = [m for m, _ in terms]
        lo, hi = math.log(0.3 * self.tail), math.log(40.0 * self.z)

        def residuals(p):
            a = np.stack(
                [self.column(m, math.exp(q)) for m, q in zip(powers, p, strict=True)], axis=1
            )
            c, _ = scipy.optimize.nnls(a, self.target, maxiter=100 * len(powers))
            return a @ c - self.target

        p0 = np.clip([math.log(b) for _, b in terms], lo + 1e-9, hi - 1e-9)
        res = scipy.optimize.least_squares(residuals, p0, bounds=(lo, hi), method="trf")
        return [(m, math.exp(q)) for m, q in zip(powers, res.x, strict=True)]


def evaluate(table, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The fitted density and its derivative at ``r``; ``table`` of ``(c, m, b)``."""
    f, d = np.zeros_like(r), np.zeros_like(r)
    for c, m, b in table:
        v, dv = term(int(m), b, r)
        f, d = f + c * v, d + c * dv
    return f, d


def errors(table, r, rho, drho, mask) -> tuple[float, float]:
    f, d = evaluate(table, r[mask])
    return (
        float(np.max(np.abs(f / rho[mask] - 1.0))),
        float(np.max(np.abs(d / drho[mask] - 1.0))),
    )


def fit_element(z: int, data: dict[str, np.ndarray]):
    """The fit of element ``z`` (module documentation): the table ``(c, m, b)`` scaled to
    ``z`` electrons, and its largest errors (density, derivative) in the valence region down to
    ``TEST_END``, which the selection judges, and down to ``VALENCE_END``."""
    r, rho, drho = data["r"], data[f"rho{z}"], data[f"drho{z}"]
    problem = Problem(z, r, rho, drho)
    _, valence = regions(r, rho)
    judged = valence & (rho >= TEST_END)
    exponents = np.geomspace(0.5 * problem.tail, 30.0 * z, 70)
    terms: list[tuple[int, float]] = []
    best = None
    for _ in range(MAX_TERMS):
        trials = [terms + [(m, b)] for m in range(MAX_POWER + 1) for b in exponents]
        terms = problem.refine(min(trials, key=lambda t: problem.solve(t)[1]))
        c, _ = problem.solve(terms)
        terms = [t for t, ck in zip(terms, c, strict=True) if ck > 0]
        c = c[c > 0]
        c = c * z / sum(ck * electrons(m, b) for ck, (m, b) in zip(c, terms, strict=True))
        table = sorted(
            ((ck, m, b) for ck, (m, b) in zip(c, terms, strict=True)), key=lambda t: -t[2]
        )
        e_judged = errors(table, r, rho, drho, judged)
        score = max(e_judged[0] / TARGET_DENSITY, e_judged[1] / TARGET_GRADIENT)
        if best is None or score < best[0]:
            best = (score, table, e_judged)
        if score <= 1.0:
            break
    _, table, e_judged = best
    return table, e_judged, errors(table, r, rho, drho, valence)


def test_points(z: int, data: dict[str, np.ndarray]) -> list[tuple[float, float, float]]:
    """``(r, rho, d rho / dr)`` of the profile at ``TEST_POINTS`` radii spread evenly in
    ``ln rho`` over the valence region down to ``TEST_END`` (on the grid of the profile)."""
    r, rho, drho = data["r"], data[f"rho{z}"], data[f"drho{z}"]
    _, valence = regions(r, rho)
    inside = np.where(valence & (rho >= TEST_END))[0]
    out = []
    for target in np.geomspace(rho[inside[0]], rho[inside[-1]], TEST_POINTS):
        i = inside[np.argmin(np.abs(np.log(rho[inside]) - math.log(target)))]
        out.append((float(r[i]), float(rho[i]), float(drho[i])))
    return out


def number(v: float) -> str:
    return f"{v:.10e}"


def rust_blocks(data: dict[str, np.ndarray]) -> tuple[dict[str, str], list[str]]:
    lines = [
        "/// `(c, m, b)` of the terms `c g_m(b r)`, `g_m(t) = exp(-t) sum_(j <= m) t^j / j!`",
        f"/// (e/Bohr^3, 1/Bohr), of the fitted free atoms H to {elements.ELEMENTS[ZMAX]} "
        "(module documentation).",
        "/// The comment of every element: its largest errors of the density and of its",
        f"/// derivative in the valence region down to `rho = {TEST_END:g}` and down to "
        f"`{VALENCE_END:g}`.",
        f"const FITTED: [&[(f64, u8, f64)]; {ZMAX}] = [",
    ]
    report = []
    for z in range(1, ZMAX + 1):
        table, e_test, e_all = fit_element(z, data)
        report.append((z, len(table), *e_test, *e_all))
        lines.append(
            f"    // {elements.ELEMENTS[z]}, {len(table)} term{'s' * (len(table) > 1)}: "
            f"{100 * e_test[0]:.2f} %, "
            f"{100 * e_test[1]:.2f} % to {TEST_END:g}; {100 * e_all[0]:.2f} %, "
            f"{100 * e_all[1]:.2f} % to {VALENCE_END:g}"
        )
        lines.append("    &[")
        for c, m, b in table:
            lines.append(f"        ({number(c)}, {m}, {number(b)}),")
        lines.append("    ],")
        print(
            f"{elements.ELEMENTS[z]:>2} {len(table)} terms: down to {TEST_END:g} "
            f"{100 * e_test[0]:.2f} % / {100 * e_test[1]:.2f} %, down to {VALENCE_END:g} "
            f"{100 * e_all[0]:.2f} % / {100 * e_all[1]:.2f} %",
            file=sys.stderr,
            flush=True,
        )
    lines.append("];")
    refs = [
        "    /// `(r, rho, d rho / dr)` of the profiles of PySCF (Bohr, e/Bohr^3, e/Bohr^4) at",
        f"    /// {TEST_POINTS} radii spread evenly in `ln rho` over the valence region down to "
        f"`rho = {TEST_END:g}`.",
        f"    const PROFILE: [[(f64, f64, f64); {TEST_POINTS}]; {ZMAX}] = [",
    ]
    for z in range(1, ZMAX + 1):
        refs.append("        [")
        for a, b, c in test_points(z, data):
            refs.append(f"            ({number(a)}, {number(b)}, {number(c)}),")
        refs.append("        ],")
    refs.append("    ];")
    summary = []
    labels = (
        f"density down to {TEST_END:g}",
        f"derivative down to {TEST_END:g}",
        f"density down to {VALENCE_END:g}",
        f"derivative down to {VALENCE_END:g}",
    )
    for k, label in zip(range(2, 6), labels, strict=True):
        worst = max(report, key=lambda t, k=k: t[k])
        summary.append(f"{label}: {100 * worst[k]:.2f} % ({elements.ELEMENTS[worst[0]]})")
    terms = [t[1] for t in report]
    summary.append(f"terms: {min(terms)} to {max(terms)}")
    return {"FITTED": "\n".join(lines), "PROFILE": "\n".join(refs)}, summary


def write(path: Path, blocks: dict[str, str]) -> None:
    text = path.read_text(encoding="utf-8")
    for name, body in blocks.items():
        pattern = re.compile(
            rf"(^[ \t]*// BEGIN fit_free_atom_densities\.py: {name}\n).*?"
            rf"(^[ \t]*// END fit_free_atom_densities\.py: {name}\n)",
            re.S | re.M,
        )
        if not pattern.search(text):
            raise SystemExit(f"{path}: no block {name}")
        text = pattern.sub(lambda m, body=body: m.group(1) + body + "\n" + m.group(2), text)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--profiles", type=Path, help="cache of the radial densities (.npz)")
    parser.add_argument("--write", type=Path, help="igm.rs whose generated blocks are replaced")
    args = parser.parse_args()
    blocks, summary = rust_blocks(profiles(args.profiles))
    print("largest errors: " + "; ".join(summary), file=sys.stderr)
    if args.write is None:
        for body in blocks.values():
            print(body)
    else:
        write(args.write, blocks)


if __name__ == "__main__":
    main()
