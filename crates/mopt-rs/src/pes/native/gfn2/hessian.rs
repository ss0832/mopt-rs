//! The analytic Hessian of GFN2-xTB (C. Bannwarth, S. Ehlert, S. Grimme, J. Chem. Theory
//! Comput. 2019, 15, 1652, DOI 10.1021/acs.jctc.8b01176).
//!
//! The state `z` of the SCC holds the shell charges, the atomic dipoles and the atomic
//! quadrupoles; the energy is `E = sum P H0 + E_el(z) - TS + E_rep + E_3b`, `E_el` the
//! isotropic Coulomb and third-order terms, the anisotropic electrostatics and
//! exchange-correlation, and the self-consistent two-body D4 term, and `V = dE_el/dz` the
//! potentials of the Fock matrix. The gradient of [`super::result_of`] is
//! `G_x = sum P H0^(x) - sum W S^(x) + V . z^(x)(P) + E_el^(x)|_z + E_rep^(x) + E_3b^(x)`, with
//! `z^(x)(P)` the change of the state at fixed density (through the overlap and the multipole
//! integrals). Its total derivative is
//!
//! ```text
//! H_xy = dG_x/dy |_(P, W, z) + tr(Ft^(x) P^y) - tr(S^(x) W^y) + sum_c (U_cx + (K z^(x))_c) z^y_c
//! ```
//!
//! - the first part holds `P`, `W` and `z`: the second derivatives of the overlaps, of the
//!   distance polynomial, of the multipole integrals contracted with the potentials, of the
//!   kernels (Coulomb, the damped multipole kernels with their radii, D4 with its C6
//!   coefficients) at fixed multipoles, of the repulsion and of the three-body term, every
//!   coordination number (that of the self energies and the multipole radii, and the D4 one)
//!   with its first and second derivatives, and the cross term `sum_c U_cy z^(x)_c`;
//! - `Ft^(x)` is the derivative of the Fock matrix at fixed potentials, `U = dV/dx` at fixed
//!   state, and `K = d2 E_el / dz dz` (the Coulomb kernel with `2 Gamma q` of the third order,
//!   the multipole kernels with the on-site exchange-correlation ones, and `d2 E_D4 / dq dq`);
//! - the responses solve the coupled-perturbed equations in the space of the state (shell
//!   charges, dipoles and quadrupoles): with the uncoupled susceptibility `chi = dz/dV` (one
//!   response of the density per component of the state) and the uncoupled response `z0^y` to
//!   the perturbation (the Fock derivative with the potential change `U_.y` at fixed state,
//!   and `S^(y)`), `(1 - chi K) z^y = z0^y`; the density responses `P^y`, `W^y` come from the
//!   Fock derivative with the potential change `K z^y` added
//!   ([`crate::pes::native::tb_response`], Fermi smearing with the chemical potentials of the
//!   two spins kept).
//!
//! The derivation is mopt-rs's own, written from the energy expression of [`super`] in the
//! plan of the analytic Hessian of GFN1-xTB in mopt-rs ([`crate::pes::native::gfn1`]), with the
//! space of the state widened from the shell charges to the multipoles. Checked against central
//! differences of the analytic gradient in the tests.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use super::classical::repulsion_hessian;
use super::hamiltonian::{bohr, diff, dot, gamma_derivative, pair_scale};
use super::multipole::{pair_moment_derivatives, pair_moment_hessian, traceless, MomentWeights};
use super::params::{Gfn2Element, CN_CUTOFF, CN_SHIFT, CN_STEEPNESS, D4_CN_CUTOFF};
use super::{Gfn2Xtb, Model, Scc};
use crate::domain::MolecularSystem;
use crate::error::MoptResult;
use crate::math::linalg::{mul, DenseLu};
use crate::pes::dispersion::d4::covalent_coordination_pairs;
use crate::pes::native::fd_hessian::parallel_within_memory;
use crate::pes::native::gfn0::basis::{pair_overlap_gradient, pair_overlap_hessian, BasisShell};
use crate::pes::native::tb_response::OrbitalResponse;

/// A 3 x 3 block.
pub(super) type M3 = [[f64; 3]; 3];

/// The second derivative in `R_A` of `F(|R_A - R_B|)` with `F'` = `f1` and `F''` = `f2`,
/// `d = R_A - R_B`.
pub(super) fn radial(d: [f64; 3], f1: f64, f2: f64) -> M3 {
    let r2 = dot(d, d);
    let r = r2.sqrt();
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            let dd = d[i] * d[j] / r2;
            let delta = if i == j { 1.0 } else { 0.0 };
            *v = f2 * dd + f1 / r * (delta - dd);
        }
    }
    out
}

/// Add the block of a function of `R_A - R_B` (its second derivative in `R_A`) to the
/// Hessian.
pub(super) fn add_pair(h: &mut Mat<f64>, a: usize, b: usize, block: &M3) {
    for i in 0..3 {
        for j in 0..3 {
            let v = block[i][j];
            h[(3 * a + i, 3 * a + j)] += v;
            h[(3 * b + i, 3 * b + j)] += v;
            h[(3 * a + i, 3 * b + j)] -= v;
            h[(3 * b + i, 3 * a + j)] -= v;
        }
    }
}

/// One pair of atoms of a set of coordination numbers: `d = R_i - R_j` and the first and
/// second derivatives of its count in the distance.
#[derive(Debug, Clone, Copy)]
pub(super) struct CountPair {
    i: usize,
    j: usize,
    d: [f64; 3],
    f1: f64,
    f2: f64,
}

/// What a part of the energy that depends on the positions directly and through a set of
/// coordination numbers contributes beyond its direct second derivatives.
#[derive(Debug, Clone)]
pub(super) struct CnTerms {
    /// `d2E / dx dCN_A` (coordinates by atoms).
    pub xc: Mat<f64>,
    /// `d2E / dCN_A dCN_B`.
    pub cc: Mat<f64>,
    /// `dE / dCN_A`.
    pub c: Vec<f64>,
}

impl CnTerms {
    /// No terms for `n` atoms.
    pub fn new(n: usize) -> Self {
        Self {
            xc: Mat::zeros(3 * n, n),
            cc: Mat::zeros(n, n),
            c: vec![0.0; n],
        }
    }

    /// Add the terms of `other`.
    pub fn add(&mut self, other: &CnTerms) {
        self.xc += &other.xc;
        self.cc += &other.cc;
        for (a, b) in self.c.iter_mut().zip(&other.c) {
            *a += b;
        }
    }

    /// `h += xc J + (xc J)^T + J^T cc J + sum_A c_A d2CN_A` with the Jacobian `jac` of the
    /// coordination numbers and their `pairs`.
    fn apply(&self, h: &mut Mat<f64>, jac: &Mat<f64>, pairs: &[CountPair]) {
        let xj = mul(self.xc.as_ref(), jac.as_ref());
        let jcj = mul(
            jac.transpose(),
            mul(self.cc.as_ref(), jac.as_ref()).as_ref(),
        );
        let dof = h.nrows();
        for x in 0..dof {
            for y in 0..dof {
                h[(x, y)] += xj[(x, y)] + xj[(y, x)] + jcj[(x, y)];
            }
        }
        for p in pairs {
            let w = self.c[p.i] + self.c[p.j];
            if w != 0.0 {
                let block = radial(p.d, w * p.f1, w * p.f2);
                add_pair(h, p.i, p.j, &block);
            }
        }
    }
}

/// `dCN_A / dx` of the `pairs` (atoms by coordinates).
fn jacobian(n: usize, pairs: &[CountPair]) -> Mat<f64> {
    let mut jac = Mat::<f64>::zeros(n, 3 * n);
    for p in pairs {
        let r = dot(p.d, p.d).sqrt();
        for k in 0..3 {
            let g = p.f1 * p.d[k] / r;
            for atom in [p.i, p.j] {
                jac[(atom, 3 * p.i + k)] += g;
                jac[(atom, 3 * p.j + k)] -= g;
            }
        }
    }
    jac
}

/// `1 / (1 + exp(-k (r0 / r - 1)))` with its first and second derivatives in `r`.
fn count_second(k: f64, r: f64, r0: f64) -> (f64, f64, f64) {
    let e = (-k * (r0 / r - 1.0)).exp();
    let f = 1.0 / (1.0 + e);
    let s1 = -k * r0 / (r * r);
    let s2 = 2.0 * k * r0 / (r * r * r);
    let g = f * (1.0 - f);
    (f, g * s1, g * (1.0 - 2.0 * f) * s1 * s1 + g * s2)
}

/// The pairs of the coordination numbers of GFN2-xTB ([`super::hamiltonian::Coordination`]).
fn count_pairs(el: &[&Gfn2Element], x: &[[f64; 3]]) -> Vec<CountPair> {
    let n = x.len();
    let rcov: Vec<f64> = el.iter().map(|e| 4.0 / 3.0 * bohr(e.cov_rad_d3)).collect();
    let mut out = Vec::new();
    for i in 0..n {
        for j in 0..i {
            let d = diff(x, i, j);
            let r2 = dot(d, d);
            if !(1e-12..=CN_CUTOFF * CN_CUTOFF).contains(&r2) {
                continue;
            }
            let r = r2.sqrt();
            let rc = rcov[i] + rcov[j];
            let (g, g1, g2) = count_second(CN_STEEPNESS, r, rc);
            let (k, k1, k2) = count_second(2.0 * CN_STEEPNESS, r, rc + CN_SHIFT);
            out.push(CountPair {
                i,
                j,
                d,
                f1: g1 * k + g * k1,
                f2: g2 * k + 2.0 * g1 * k1 + g * k2,
            });
        }
    }
    out
}

/// `d2 Pi / dR_A2` of the distance polynomial of the shells `sa`, `sb`
/// ([`super::hamiltonian::pair_scale`]).
fn poly_second(sa: &BasisShell, sb: &BasisShell, d: [f64; 3]) -> M3 {
    let r = dot(d, d).sqrt();
    let x = (r / (sa.atomic_radius + sb.atomic_radius)).sqrt();
    let (ka, kb) = (sa.poly, sb.poly);
    let x1 = x / (2.0 * r);
    let x2 = -x / (4.0 * r * r);
    let lin = ka * (1.0 + kb * x) + kb * (1.0 + ka * x);
    radial(d, lin * x1, 2.0 * ka * kb * x1 * x1 + lin * x2)
}

/// `d2 gamma / dR_A2` of `gamma = (r^2 + 1/g^2)^(-1/2)` with `g` the arithmetic mean of the
/// hardnesses.
fn gamma_second(eta_a: f64, eta_b: f64, d: [f64; 3]) -> M3 {
    let g = 0.5 * (eta_a + eta_b);
    let t = dot(d, d) + 1.0 / (g * g);
    let t32 = 1.0 / (t * t.sqrt());
    let t52 = t32 / t;
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = 3.0 * t52 * d[i] * d[j] - if i == j { t32 } else { 0.0 };
        }
    }
    out
}

/// Everything of a shell pair on two atoms that the response columns need.
struct ShellPair {
    a: usize,
    b: usize,
    ia: usize,
    ib: usize,
    /// `S`, `dS/dR_A` of the orbital block (row-major), and `d/dR_A` of the multipole
    /// integrals contracted with the potentials of the two atoms.
    s: Vec<f64>,
    ds: Vec<[f64; 3]>,
    dmv: Vec<[f64; 3]>,
    km: f64,
    poly: f64,
    dpoly: [f64; 3],
}

/// The terms of a shell pair at fixed density and state.
struct PairExplicit {
    /// `d2/dR_A2` of the pair terms (the derivatives in `R_B` follow from translation).
    block: M3,
    /// `d/dR_A` and the value of the pair energy per unit of a self energy.
    grad_levels: [f64; 3],
    energy_levels: f64,
    /// `sum P dS/dR_A`, and `sum P d(moments)/dR_A` about A and about B.
    overlap: [f64; 3],
    about_a: [[f64; 3]; 9],
    about_b: [[f64; 3]; 9],
}

/// The pair `a < b` (atoms A != B) of the converged `scc`, with the potentials of the
/// Cartesian moments of every atom `vm`.
fn shell_pair(scc: &Scc, vm: &[[f64; 9]], a: usize, b: usize) -> (ShellPair, PairExplicit) {
    let model = &scc.model;
    let basis = &model.basis;
    let (p, w) = (&scc.elec.density, &scc.elec.weighted);
    let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
    let (ia, ib) = (sa.atom, sb.atom);
    let (ca, cb) = (model.x[ia], model.x[ib]);
    let d = diff(&model.x, ia, ib);
    let ds = pair_overlap_gradient(basis, a, b, ca, cb);
    let d2s = pair_overlap_hessian(basis, a, b, ca, cb);
    let md = pair_moment_derivatives(basis, a, b, ca, cb);
    let ps = pair_scale(sa, sb, d);
    let d2poly = poly_second(sa, sb, d);
    let hav = 0.5 * ps.km * (model.levels[a] + model.levels[b]);
    let vv = scc.potential.shell[a] + scc.potential.shell[b];
    let (va, vb) = (vm[ia], vm[ib]);
    let size = sa.nao * sb.nao;
    let mut s = Vec::with_capacity(size);
    let mut dmv = Vec::with_capacity(size);
    let mut weights = Vec::with_capacity(size);
    let (mut t1, mut dt1, mut d2t1, mut d2t2) = (0.0, [0.0; 3], [[0.0; 3]; 3], [[0.0; 3]; 3]);
    let mut overlap = [0.0; 3];
    let (mut about_a, mut about_b) = ([[0.0; 3]; 9], [[0.0; 3]; 9]);
    for row in 0..sa.nao {
        for col in 0..sb.nao {
            let (mu, nu) = (sa.first_ao + row, sb.first_ao + col);
            let k = row * sb.nao + col;
            let pmn = p[(mu, nu)];
            let smn = model.s[(mu, nu)];
            s.push(smn);
            let pw = 2.0 * pmn;
            let ww = 2.0 * (w[(mu, nu)] + 0.5 * vv * pmn);
            t1 += pw * smn;
            for i in 0..3 {
                dt1[i] += pw * ds[k][i];
                overlap[i] += pmn * ds[k][i];
                for j in 0..3 {
                    d2t1[i][j] += pw * d2s[k][i][j];
                    d2t2[i][j] += ww * d2s[k][i][j];
                }
            }
            let mut v = [0.0; 3];
            for m in 0..9 {
                for i in 0..3 {
                    about_a[m][i] += pmn * md[k][m][i];
                    about_b[m][i] += pmn * md[k][9 + m][i];
                    v[i] += va[m] * md[k][m][i] + vb[m] * md[k][9 + m][i];
                }
            }
            dmv.push(v);
            weights.push(MomentWeights {
                about_a: va.map(|x| -pmn * x),
                about_b: vb.map(|x| -pmn * x),
            });
        }
    }
    let hm = pair_moment_hessian(basis, a, b, ca, cb, &weights);
    let mut block = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            block[i][j] = hav
                * (d2poly[i][j] * t1
                    + ps.dpoly[i] * dt1[j]
                    + dt1[i] * ps.dpoly[j]
                    + ps.poly * d2t1[i][j])
                - d2t2[i][j]
                + hm[i][j];
        }
    }
    let half = 0.5 * ps.km;
    let explicit = PairExplicit {
        block,
        grad_levels: std::array::from_fn(|k| half * (ps.dpoly[k] * t1 + ps.poly * dt1[k])),
        energy_levels: half * ps.poly * t1,
        overlap,
        about_a,
        about_b,
    };
    let pair = ShellPair {
        a,
        b,
        ia,
        ib,
        s,
        ds,
        dmv,
        km: ps.km,
        poly: ps.poly,
        dpoly: ps.dpoly,
    };
    (pair, explicit)
}

/// The Fock matrix of a change `dv` of the potentials of the state (shell charges, dipoles,
/// quadrupoles), without `H0`: `-1/2 S (dv_mu + dv_nu) - 1/2 (T + T^T)` as in
/// [`Model::fock`].
fn potential_fock(model: &Model, dv: &[f64]) -> Mat<f64> {
    let (n, ns) = (model.atoms(), model.shells());
    let nao = model.basis.len();
    let t = Mat::from_fn(nao, nao, |nu, mu| {
        let atom = model.ao_atom[mu];
        let mut sum = 0.0;
        for k in 0..3 {
            sum += dv[ns + 3 * atom + k] * model.moments.dipole[k][(nu, mu)];
        }
        for c in 0..6 {
            sum += dv[ns + 3 * n + 6 * atom + c] * model.moments.quadrupole[c][(nu, mu)];
        }
        sum
    });
    Mat::from_fn(nao, nao, |i, j| {
        -0.5 * model.s[(i, j)] * (dv[model.ao_shell[i]] + dv[model.ao_shell[j]])
            - 0.5 * (t[(i, j)] + t[(j, i)])
    })
}

/// The change of the state of a change `p1` of the density ([`Model::state`] without the
/// reference occupations).
fn state_change(model: &Model, p1: &Mat<f64>) -> Vec<f64> {
    let (n, ns) = (model.atoms(), model.shells());
    let nao = model.basis.len();
    let mut v = vec![0.0; model.len()];
    for mu in 0..nao {
        let atom = model.ao_atom[mu];
        let (mut pop, mut dip, mut quad) = (0.0, [0.0; 3], [0.0; 6]);
        for nu in 0..nao {
            let pmn = p1[(nu, mu)];
            pop += pmn * model.s[(nu, mu)];
            for (k, d) in dip.iter_mut().enumerate() {
                *d += pmn * model.moments.dipole[k][(nu, mu)];
            }
            for (c, q) in quad.iter_mut().enumerate() {
                *q += pmn * model.moments.quadrupole[c][(nu, mu)];
            }
        }
        v[model.ao_shell[mu]] -= pop;
        for k in 0..3 {
            v[ns + 3 * atom + k] -= dip[k];
        }
        for c in 0..6 {
            v[ns + 3 * n + 6 * atom + c] -= quad[c];
        }
    }
    v
}

impl Gfn2Xtb {
    /// The analytic Hessian (Hartree/Bohr^2) of `sys`.
    pub fn analytic_hessian_at(&self, sys: &MolecularSystem) -> MoptResult<Mat<f64>> {
        let scc = self.scc(sys)?;
        analytic_hessian_of(&scc)
    }
}

/// The analytic Hessian of the converged `scc` (see the module documentation).
pub(super) fn analytic_hessian_of(scc: &Scc) -> MoptResult<Mat<f64>> {
    let model = &scc.model;
    let basis = &model.basis;
    let (n, ns, nao) = (model.atoms(), model.shells(), basis.len());
    let (dof, nz) = (3 * n, model.len());
    let x = &model.x;
    let z = &scc.state;
    let pot = &scc.potential;
    // The potentials of the Cartesian moments of every atom: of the dipoles, and the
    // (symmetric) traceless map of those of the quadrupoles.
    let vm: Vec<[f64; 9]> = (0..n)
        .map(|a| {
            let t = traceless(pot.quadrupole[a]);
            let dpl = pot.dipole[a];
            [dpl[0], dpl[1], dpl[2], t[0], t[1], t[2], t[3], t[4], t[5]]
        })
        .collect();
    // The coordination numbers of the self energies and the multipole radii, and of D4.
    let cn_pairs = count_pairs(&model.el, x);
    let jac = jacobian(n, &cn_pairs);
    let numbers: Vec<u8> = model.el.iter().map(|e| e.z).collect();
    let cn4_pairs: Vec<CountPair> = covalent_coordination_pairs(&numbers, x, D4_CN_CUTOFF)?
        .into_iter()
        .map(|(i, j, d, f1, f2)| CountPair { i, j, d, f1, f2 })
        .collect();
    let jac4 = jacobian(n, &cn4_pairs);

    let mut h = Mat::<f64>::zeros(dof, dof);
    let mut cn = CnTerms::new(n);
    let mut cn4 = CnTerms::new(n);
    // z^(x)(P): the change of the state at fixed density.
    let mut zx = Mat::<f64>::zeros(nz, dof);

    // The shell pairs on two atoms, in fixed chunks of the first shell in parallel, added in
    // their order.
    let built = super::chunked(ns, |rows| {
        let mut out = Vec::new();
        for a in rows {
            for b in a + 1..ns {
                let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
                if sa.atom == sb.atom {
                    continue;
                }
                let d = diff(x, sa.atom, sb.atom);
                if basis.negligible(a, b, dot(d, d)) {
                    continue;
                }
                out.push(shell_pair(scc, &vm, a, b));
            }
        }
        out
    });
    let mut pairs = Vec::new();
    let quad = |atom: usize, c: usize| ns + 3 * n + 6 * atom + c;
    for (pr, ex) in built.into_iter().flatten() {
        let (ia, ib) = (pr.ia, pr.ib);
        add_pair(&mut h, ia, ib, &ex.block);
        let (ka, kb) = (-basis.shells[pr.a].kcn, -basis.shells[pr.b].kcn);
        cn.c[ia] += ex.energy_levels * ka;
        cn.c[ib] += ex.energy_levels * kb;
        for k in 0..3 {
            let g = ex.grad_levels[k];
            cn.xc[(3 * ia + k, ia)] += g * ka;
            cn.xc[(3 * ib + k, ia)] -= g * ka;
            cn.xc[(3 * ia + k, ib)] += g * kb;
            cn.xc[(3 * ib + k, ib)] -= g * kb;
            // The state at fixed density: the populations of both shells, the moments of both
            // atoms (`d/dR_B = -d/dR_A`).
            for (row, v) in [(pr.a, ex.overlap[k]), (pr.b, ex.overlap[k])] {
                zx[(row, 3 * ia + k)] -= v;
                zx[(row, 3 * ib + k)] += v;
            }
            for (atom, moments) in [(ia, &ex.about_a), (ib, &ex.about_b)] {
                for c in 0..3 {
                    let v = moments[c][k];
                    zx[(ns + 3 * atom + c, 3 * ia + k)] -= v;
                    zx[(ns + 3 * atom + c, 3 * ib + k)] += v;
                }
                let t = traceless(std::array::from_fn(|c| moments[3 + c][k]));
                for (c, v) in t.iter().enumerate() {
                    zx[(quad(atom, c), 3 * ia + k)] -= v;
                    zx[(quad(atom, c), 3 * ib + k)] += v;
                }
            }
        }
        pairs.push(pr);
    }
    // The diagonal self energies through the coordination numbers.
    let p = &scc.elec.density;
    for sh in &basis.shells {
        let diag: f64 = (sh.first_ao..sh.first_ao + sh.nao)
            .map(|mu| p[(mu, mu)])
            .sum();
        cn.c[sh.atom] -= diag * sh.kcn;
    }

    // The Coulomb kernel at fixed shell charges, and the derivatives of the shell potentials
    // `gamma q` (the potentials of the state by coordinates).
    let mut u = Mat::<f64>::zeros(nz, dof);
    for a in 0..ns {
        for b in 0..ns {
            let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
            if sa.atom == sb.atom {
                continue;
            }
            let d = diff(x, sa.atom, sb.atom);
            let dg = gamma_derivative(model.eta[a], model.eta[b], d);
            for k in 0..3 {
                u[(a, 3 * sa.atom + k)] += dg[k] * z[b];
                u[(a, 3 * sb.atom + k)] -= dg[k] * z[b];
            }
            if b > a {
                let qq = z[a] * z[b];
                let block = gamma_second(model.eta[a], model.eta[b], d).map(|r| r.map(|e| e * qq));
                add_pair(&mut h, sa.atom, sb.atom, &block);
            }
        }
    }
    // The multipole kernels and D4 in the atomic multipoles (charges, dipoles, quadrupoles).
    let mut u_atom = Mat::<f64>::zeros(10 * n, dof);
    let mut uc = Mat::<f64>::zeros(10 * n, n);
    let mut uc4 = Mat::<f64>::zeros(10 * n, n);
    let mut k_atom = model.aes.kernel();
    model.aes.second_derivatives(
        &scc.multipoles,
        &model.coord.cn,
        &mut h,
        &mut cn,
        &mut u_atom,
        &mut uc,
    );
    model.d4.second_derivatives(
        &scc.multipoles.charge,
        &mut h,
        &mut cn4,
        &mut u_atom,
        &mut uc4,
        &mut k_atom,
    );
    model.d4.three_body_second(x, &mut h, &mut cn4);
    repulsion_hessian(&model.el, x, &mut h);
    let u_atom = &u_atom + mul(uc.as_ref(), jac.as_ref()) + mul(uc4.as_ref(), jac4.as_ref());
    // The atomic multipoles in the state: the charge of an atom is the sum of its shell
    // charges; the dipoles and quadrupoles are those of the state.
    let atom_row = |c: usize| -> usize {
        if c < ns {
            basis.shells[c].atom
        } else {
            n + (c - ns)
        }
    };
    for c in 0..nz {
        let r = atom_row(c);
        for y in 0..dof {
            u[(c, y)] += u_atom[(r, y)];
        }
    }
    let kmat = Mat::from_fn(nz, nz, |c, d| {
        let mut v = k_atom[(atom_row(c), atom_row(d))];
        if c < ns && d < ns {
            v += model.gamma[(c, d)];
            if c == d {
                v += 2.0 * model.gamma3[c] * z[c];
            }
        }
        v
    });
    // The cross term of the potentials at fixed density, and the coordination numbers.
    h += mul(zx.transpose(), u.as_ref());
    cn.apply(&mut h, &jac, &cn_pairs);
    cn4.apply(&mut h, &jac4, &cn4_pairs);

    // The response.
    let elec = &scc.elec;
    let [fa_occ, fb_occ] = &elec.spin_occupations;
    let orb = OrbitalResponse::new(
        elec.coefficients.clone(),
        elec.eigenvalues.clone(),
        [fa_occ.as_slice(), fb_occ.as_slice()],
        model.kt,
    );
    // The orbitals of every atom and shell (contiguous).
    let mut atom_first = vec![usize::MAX; n];
    let mut atom_nao = vec![0; n];
    for sh in &basis.shells {
        atom_first[sh.atom] = atom_first[sh.atom].min(sh.first_ao);
        atom_nao[sh.atom] += sh.nao;
    }
    let c_mat = &orb.c;
    // Each perturbation holds about a dozen matrices of the atomic orbitals at once.
    let per_task = crate::core_infra::memory::f64_bytes(12.0 * (nao * nao) as f64);
    // The uncoupled susceptibility dz/dV, one column per component of the state: its Fock
    // matrix is -1/2 (B + B^T) with B the columns of one shell (the overlap) or one atom (a
    // dipole or quadrupole integral), so that C^T B C = (C^T B_I) C_I costs nao^2 |I|.
    let chi_columns: Vec<Vec<f64>> = parallel_within_memory(nz, per_task, |col| {
        let (first, len, m) = if col < ns {
            let sh = &basis.shells[col];
            (sh.first_ao, sh.nao, &model.s)
        } else if col < ns + 3 * n {
            let (atom, k) = ((col - ns) / 3, (col - ns) % 3);
            (atom_first[atom], atom_nao[atom], &model.moments.dipole[k])
        } else {
            let (atom, c) = ((col - ns - 3 * n) / 6, (col - ns - 3 * n) % 6);
            (
                atom_first[atom],
                atom_nao[atom],
                &model.moments.quadrupole[c],
            )
        };
        let left = mul(c_mat.transpose(), m.as_ref().subcols(first, len));
        let xb = mul(left.as_ref(), c_mat.as_ref().subrows(first, len));
        let f = Mat::from_fn(xb.nrows(), xb.ncols(), |i, j| {
            -0.5 * (xb[(i, j)] + xb[(j, i)])
        });
        let r = orb.respond_density(&f, None);
        state_change(model, &r.p)
    });
    let chi = Mat::from_fn(nz, nz, |a, b| chi_columns[b][a]);
    drop(chi_columns);
    let dielectric = Mat::<f64>::identity(nz, nz) - mul(chi.as_ref(), kmat.as_ref());
    drop(chi);
    let lu = DenseLu::new(dielectric.as_ref())?;
    // The coefficients of z^y in G_x: U_cx + (K z^(x))_c.
    let gz = &u + mul(kmat.as_ref(), zx.as_ref());

    let shell_kcn: Vec<f64> = basis.shells.iter().map(|s| s.kcn).collect();
    let v = &pot.shell;
    // S^(y), and the Fock derivative at fixed state F^(y) = Ft^(y) + Fv(U_.y).
    let derivatives = |y: usize| -> (Mat<f64>, Mat<f64>) {
        let mut sy = Mat::<f64>::zeros(nao, nao);
        let mut fy = Mat::<f64>::zeros(nao, nao);
        let (atom, k) = (y / 3, y % 3);
        let dh: Vec<f64> = basis
            .shells
            .iter()
            .enumerate()
            .map(|(a, sh)| -shell_kcn[a] * jac[(sh.atom, y)])
            .collect();
        for (a, sh) in basis.shells.iter().enumerate() {
            for mu in sh.first_ao..sh.first_ao + sh.nao {
                fy[(mu, mu)] += dh[a];
            }
        }
        for pr in &pairs {
            let (sa, sb) = (&basis.shells[pr.a], &basis.shells[pr.b]);
            let hav = 0.5 * pr.km * (model.levels[pr.a] + model.levels[pr.b]);
            let vv = v[pr.a] + v[pr.b];
            let sign = if atom == pr.ia {
                1.0
            } else if atom == pr.ib {
                -1.0
            } else {
                0.0
            };
            let dhav = 0.5 * pr.km * (dh[pr.a] + dh[pr.b]);
            if sign == 0.0 && dhav == 0.0 {
                continue;
            }
            for r in 0..sa.nao {
                for c in 0..sb.nao {
                    let kk = r * sb.nao + c;
                    let mut f = dhav * pr.poly * pr.s[kk];
                    let mut sv = 0.0;
                    if sign != 0.0 {
                        let dsk = pr.ds[kk][k];
                        sv = sign * dsk;
                        f += sign
                            * (hav * (pr.poly * dsk + pr.dpoly[k] * pr.s[kk])
                                - 0.5 * vv * dsk
                                - 0.5 * pr.dmv[kk][k]);
                    }
                    let (mu, nu) = (sa.first_ao + r, sb.first_ao + c);
                    fy[(mu, nu)] += f;
                    fy[(nu, mu)] += f;
                    sy[(mu, nu)] += sv;
                    sy[(nu, mu)] += sv;
                }
            }
        }
        let uy: Vec<f64> = (0..nz).map(|c| u[(c, y)]).collect();
        fy += potential_fock(model, &uy);
        (sy, fy)
    };
    // One column of the response per coordinate: independent of the others, so the columns
    // run in parallel, each written to its own place. Each gives tr(Ft^(x) P^y) -
    // tr(S^(x) W^y) for every x without the coordination numbers, the weights of the
    // coordination numbers of the self energies, and z^y.
    let response_column = |y: usize| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (sy, fy) = derivatives(y);
        let f1 = orb.to_orbitals(&fy);
        let s1 = orb.to_orbitals(&sy);
        let r0 = orb.respond_density(&f1, Some(&s1));
        let mut z0 = state_change(model, &r0.p);
        for (c, val) in z0.iter_mut().enumerate() {
            *val += zx[(c, y)];
        }
        let sol = lu.solve_col(&Col::from_fn(nz, |c| z0[c]));
        let zy: Vec<f64> = (0..nz).map(|c| sol[c]).collect();
        let dv: Vec<f64> = (0..nz)
            .map(|c| (0..nz).map(|d| kmat[(c, d)] * zy[d]).sum())
            .collect();
        let ftot = &f1 + orb.to_orbitals(&potential_fock(model, &dv));
        let r = orb.respond(&ftot, Some(&s1));
        let mut col = vec![0.0; dof];
        let mut dlev = vec![0.0; ns];
        for (a, sh) in basis.shells.iter().enumerate() {
            dlev[a] += (sh.first_ao..sh.first_ao + sh.nao)
                .map(|mu| r.p[(mu, mu)])
                .sum::<f64>();
        }
        for pr in &pairs {
            let (sa, sb) = (&basis.shells[pr.a], &basis.shells[pr.b]);
            let hav = 0.5 * pr.km * (model.levels[pr.a] + model.levels[pr.b]);
            let vv = v[pr.a] + v[pr.b];
            let (mut lp, mut lw, mut ps) = ([0.0; 3], [0.0; 3], 0.0);
            for rr in 0..sa.nao {
                for c in 0..sb.nao {
                    let kk = rr * sb.nao + c;
                    let (mu, nu) = (sa.first_ao + rr, sb.first_ao + c);
                    let p2 = 2.0 * r.p[(mu, nu)];
                    let w2 = 2.0 * r.w[(mu, nu)];
                    ps += p2 * pr.s[kk];
                    for kx in 0..3 {
                        lp[kx] += p2
                            * (hav * (pr.poly * pr.ds[kk][kx] + pr.dpoly[kx] * pr.s[kk])
                                - 0.5 * vv * pr.ds[kk][kx]
                                - 0.5 * pr.dmv[kk][kx]);
                        lw[kx] += w2 * pr.ds[kk][kx];
                    }
                }
            }
            for kx in 0..3 {
                col[3 * pr.ia + kx] += lp[kx] - lw[kx];
                col[3 * pr.ib + kx] -= lp[kx] - lw[kx];
            }
            let half = 0.5 * pr.km * pr.poly * ps;
            dlev[pr.a] += half;
            dlev[pr.b] += half;
        }
        let mut per_atom = vec![0.0; n];
        for (a, sh) in basis.shells.iter().enumerate() {
            per_atom[sh.atom] -= shell_kcn[a] * dlev[a];
        }
        (col, per_atom, zy)
    };
    let columns = parallel_within_memory(dof, per_task, response_column);
    let hresp = Mat::from_fn(dof, dof, |xx, y| columns[y].0[xx]);
    let levels = Mat::from_fn(n, dof, |a, y| columns[y].1[a]);
    let states = Mat::from_fn(nz, dof, |c, y| columns[y].2[c]);
    drop(columns);
    h += &hresp;
    // The coordination numbers of the self energies, and (U_.x + K z^(x)) . z^y.
    h += mul(jac.transpose(), levels.as_ref());
    h += mul(gz.transpose(), states.as_ref());
    Ok(Mat::from_fn(dof, dof, |i, j| 0.5 * (h[(i, j)] + h[(j, i)])))
}
