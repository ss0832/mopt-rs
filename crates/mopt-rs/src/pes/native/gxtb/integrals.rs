//! Overlap, dipole and quadrupole integrals of the q-vSZP bases, the overlap of the ACP
//! projectors, and their first and second derivatives.
//!
//! All integrals are over normalized spherical AOs ([`super::basis`]): Cartesian Gaussian
//! primitives `x^i y^j z^k exp(-alpha r^2)` by the Obara-Saika recurrence of the
//! one-dimensional overlaps (gxtb-rs 0.5.2 `formula/overlap.rs`, `moment_cgto_multi`), then
//! the real solid harmonics of gxtb-rs `formula/diatomic.rs` (`real_spherical_polynomials`,
//! tblite's order and signs), each harmonic scaled to unit norm in the metric of the
//! Cartesian monomials (`cartesian_to_spherical_transform`, `normalize_column_metric`). The
//! contraction coefficients of [`super::basis::Contraction`] already carry the norm of
//! `x^l exp(-alpha r^2)`, so the harmonics are normalized relative to that monomial.
//!
//! **Screening.** gxtb-rs screens no primitive pair and cuts no shell pair of a molecule;
//! neither does this module: a primitive pair is dropped only where its Gaussian product
//! underflows (`a_i a_j R^2 / (a_i + a_j) >` [`PRIMITIVE_SCREENING`], `exp(-700) ~ 1e-304`).
//! (The skeleton's 25 of axtb's convention would be a step of ~1e-11 in the energy, which
//! gxtb-rs does not have.) Every integral is therefore a smooth function of the geometry.
//!
//! Operators about the centre `R_A` of the **row** AO's atom (v1.1 §4.9):
//!
//! - `S_mu,nu = <mu|nu>`;
//! - `D^k_mu,nu = <mu|(r - R_A(mu))_k|nu>`, so `<mu|(r - R_A(nu))_k|nu> = D^k_nu,mu`;
//! - `Q^kl_mu,nu = <mu| 3/2 (r - R_A)_k (r - R_A)_l - 1/2 delta_kl |r - R_A|^2 |nu>`,
//!   traceless, components (xx, xy, yy, xz, yz, zz).
//!
//! **Derivatives** are analytic. With the operator centred on the bra's atom, a moment
//! integral is an overlap of the bra function times the monomial, so every block is a
//! function of `d = R_B - R_A` alone (translation invariance): `d/dR_B = d/dd`,
//! `d/dR_A = -d/dd`. The derivative of a one-dimensional bra factor `x_A^n exp(-a x_A^2)`
//! with respect to `A` is `2a |n+1> - n |n-1>` (applied twice for the second derivatives).
//! The derivatives with respect to the effective charge of either atom come from
//! [`super::basis::Contraction::d_qeff`] and `d2_qeff` (the integrals are bilinear in the
//! coefficients). They are never stored as `3N` matrices: the gradient contracts them with
//! weight matrices ([`IntegralWeights`], [`contract_first`]), the Hessian takes the
//! contracted second derivatives ([`contract_second`]) and per-variable tangents
//! ([`tangent`]).
//!
//! **Parallelism.** Shell pairs run in parallel (rayon) in fixed chunks whose results are
//! merged in pair order, so every result is the same for any number of threads.
//!
//! Reference: Obara, Saika, J. Chem. Phys. 1986, 84, 3963, doi:10.1063/1.450106.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over Cartesian components, AOs and local variables read clearer here.
#![allow(clippy::needless_range_loop)]

use std::f64::consts::PI;
use std::sync::OnceLock;

use faer::Mat;
use rayon::prelude::*;

use super::basis::{aos_of, primitive_norm, BasisLayout, QvszpBasis, MAX_L};
use super::scalar::GxtbScalar;
use crate::error::{MoptError, MoptResult};

/// A primitive pair with `a_i a_j R^2 / (a_i + a_j)` above this is dropped (its Gaussian
/// product underflows; see the module documentation).
pub const PRIMITIVE_SCREENING: f64 = 700.0;

/// Shell pairs per parallel chunk (results are merged in pair order).
const PAIR_CHUNK: usize = 1024;

/// The raw Cartesian moments about the bra centre: overlap, x, y, z, xx, xy, yy, xz, yz, zz
/// (gxtb-rs `H0_MULTIPOLE_POWERS`).
const MOMENTS: [[usize; 3]; 10] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [2, 0, 0],
    [1, 1, 0],
    [0, 2, 0],
    [1, 0, 1],
    [0, 1, 1],
    [0, 0, 2],
];

/// The overlap alone.
const OVERLAP: [[usize; 3]; 1] = [[0, 0, 0]];

/// Derivative slots of a block: value, `d/dd` (x, y, z), `d^2/dd dd` (xx, xy, xz, yy, yz, zz).
const DERIVATIVE_SLOTS: [usize; 3] = [1, 4, 10];

/// The slot of `d^2/dd_k dd_l`.
const HESSIAN_SLOT: [[usize; 3]; 3] = [[4, 5, 6], [5, 7, 8], [6, 8, 9]];

/// Coefficient vectors of a side: the coefficients, their first and their second
/// derivatives with respect to `q_eff`.
const VALUE: usize = 0;
const FIRST: usize = 1;
const SECOND: usize = 2;

/// The integrals of the SCF basis.
#[derive(Debug, Clone, PartialEq)]
pub struct MultipoleIntegrals {
    /// Overlap `S` (`n_ao x n_ao`, symmetric).
    pub overlap: Mat<f64>,
    /// Dipole `D^k` about the row atom, `k` = x, y, z (not symmetric).
    pub dipole: [Mat<f64>; 3],
    /// Traceless quadrupole about the row atom, (xx, xy, yy, xz, yz, zz) (not symmetric).
    pub quadrupole: [Mat<f64>; 6],
}

/// A normalized single-Gaussian projector function of the ACP (spec §4.6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Projector {
    /// Its atom.
    pub atom: usize,
    /// Angular momentum.
    pub l: usize,
    /// Exponent (Bohr^-2).
    pub exponent: f64,
    /// Weight `w` (Hartree).
    pub weight: f64,
    /// The index of its first component in the projector columns (`2l + 1` components,
    /// `m = -l..l`).
    pub first: usize,
}

/// The number of projector columns of `projectors`.
pub fn projector_columns(projectors: &[Projector]) -> usize {
    projectors
        .iter()
        .map(|p| p.first + aos_of(p.l))
        .max()
        .unwrap_or(0)
}

/// The weights of the integrals in a first derivative:
/// `dE = sum W_S . dS + sum_k W_D^k . dD^k + sum W_Q . dQ` (elementwise products summed over
/// all AO pairs), plus the weights of the H0-basis overlap and of the projector overlap.
#[derive(Debug, Clone, PartialEq)]
pub struct IntegralWeights {
    /// Weight of the SCF overlap (includes `-W`, the energy-weighted density).
    pub overlap: Mat<f64>,
    /// Weights of the dipole integrals.
    pub dipole: [Mat<f64>; 3],
    /// Weights of the quadrupole integrals.
    pub quadrupole: [Mat<f64>; 6],
    /// Weight of the H0-basis overlap (any block; [`super::h0`] fills those of different
    /// atoms).
    pub h0_overlap: Mat<f64>,
    /// Weight of the projector overlap (`n_ao x n_projector_components`).
    pub projector_overlap: Mat<f64>,
}

impl IntegralWeights {
    /// All weights zero.
    pub fn zeros(n_ao: usize, n_projector_columns: usize) -> Self {
        let z = || Mat::zeros(n_ao, n_ao);
        Self {
            overlap: z(),
            dipole: std::array::from_fn(|_| z()),
            quadrupole: std::array::from_fn(|_| z()),
            h0_overlap: z(),
            projector_overlap: Mat::zeros(n_ao, n_projector_columns),
        }
    }
}

/// The contracted first derivatives: per atom the derivative with respect to its position at
/// fixed effective charges, and with respect to its effective charges (SCF and H0 basis).
#[derive(Debug, Clone, PartialEq)]
pub struct IntegralGradient {
    /// `dE/dR_A` at fixed `q_eff` (Hartree/Bohr).
    pub positions: Vec<[f64; 3]>,
    /// `dE/dq_eff,A` of the SCF basis (incl. the projector overlap).
    pub q_eff: Vec<f64>,
    /// `dE/dq_eff,A` of the H0 basis.
    pub q_eff_h0: Vec<f64>,
}

/// The local variables of the integrals of one atom: position (x, y, z), `q_eff` of the SCF
/// basis, `q_eff` of the H0 basis; atom `A` has the variables `5A..5A + 5`.
pub const LOCAL_VARIABLES: usize = 5;

/// The local variable of the SCF-basis `q_eff`.
const Q_SCF: usize = 3;
/// The local variable of the H0-basis `q_eff`.
const Q_H0: usize = 4;

/// The derivatives of the integrals along one local variable ([`LOCAL_VARIABLES`]) of one
/// atom: only the rows and columns of that atom's AOs (and, for the projector overlap, its
/// projector columns) are non-zero; returned dense for simplicity of the first version.
/// QUESTION: store the rows only (`n_atom_ao x n_ao`) once the Hessian is profiled (axtb's
/// "local rows", spec §11.3).
#[derive(Debug, Clone, PartialEq)]
pub struct IntegralTangent {
    /// `dS`.
    pub overlap: Mat<f64>,
    /// `dD^k`.
    pub dipole: [Mat<f64>; 3],
    /// `dQ`.
    pub quadrupole: [Mat<f64>; 6],
    /// `dS` of the H0 basis.
    pub h0_overlap: Mat<f64>,
    /// `dS_pv`.
    pub projector_overlap: Mat<f64>,
}

// ---- real solid harmonics ----

/// The real solid harmonics of one `l`: the Cartesian monomials (gxtb-rs
/// `cartesian_angular_tuples` order) and per `m` the sparse coefficients over them.
struct Harmonics {
    cart: Vec<[usize; 3]>,
    rows: Vec<Vec<(usize, f64)>>,
}

fn double_factorial(n: i64) -> f64 {
    let mut out = 1.0;
    let mut k = n;
    while k > 1 {
        out *= k as f64;
        k -= 2;
    }
    out
}

/// gxtb-rs `real_spherical_polynomials` (unnormalized), `m = -l..l`.
fn spherical_polynomials(l: usize) -> Vec<Vec<([usize; 3], f64)>> {
    match l {
        0 => vec![vec![([0, 0, 0], 1.0)]],
        1 => vec![
            vec![([0, 1, 0], 1.0)],
            vec![([0, 0, 1], 1.0)],
            vec![([1, 0, 0], 1.0)],
        ],
        2 => vec![
            vec![([1, 1, 0], 1.0)],
            vec![([0, 1, 1], 1.0)],
            vec![([0, 0, 2], 2.0), ([2, 0, 0], -1.0), ([0, 2, 0], -1.0)],
            vec![([1, 0, 1], 1.0)],
            vec![([2, 0, 0], 1.0), ([0, 2, 0], -1.0)],
        ],
        _ => vec![
            vec![([2, 1, 0], 3.0), ([0, 3, 0], -1.0)],
            vec![([1, 1, 1], 1.0)],
            vec![([0, 1, 2], 4.0), ([2, 1, 0], -1.0), ([0, 3, 0], -1.0)],
            vec![([0, 0, 3], 2.0), ([2, 0, 1], -3.0), ([0, 2, 1], -3.0)],
            vec![([1, 0, 2], 4.0), ([3, 0, 0], -1.0), ([1, 2, 0], -1.0)],
            vec![([2, 0, 1], 1.0), ([0, 2, 1], -1.0)],
            vec![([3, 0, 0], 1.0), ([1, 2, 0], -3.0)],
        ],
    }
}

fn build_harmonics(l: usize) -> Harmonics {
    let mut cart = Vec::new();
    for lx in (0..=l).rev() {
        for ly in (0..=l - lx).rev() {
            cart.push([lx, ly, l - lx - ly]);
        }
    }
    // Overlap of two monomials of the same exponent relative to that of x^l.
    let reference = double_factorial(2 * l as i64 - 1);
    let metric = |p: [usize; 3], q: [usize; 3]| -> f64 {
        let mut m = 1.0;
        for k in 0..3 {
            let s = p[k] + q[k];
            if s % 2 == 1 {
                return 0.0;
            }
            m *= double_factorial(s as i64 - 1);
        }
        m / reference
    };
    let rows = spherical_polynomials(l)
        .into_iter()
        .map(|terms| {
            let mut row: Vec<(usize, f64)> = terms
                .iter()
                .filter_map(|(pw, c)| cart.iter().position(|q| q == pw).map(|i| (i, *c)))
                .collect();
            let mut norm2 = 0.0;
            for &(i, ci) in &row {
                for &(j, cj) in &row {
                    norm2 += ci * cj * metric(cart[i], cart[j]);
                }
            }
            let inv = 1.0 / norm2.sqrt();
            for t in &mut row {
                t.1 *= inv;
            }
            row
        })
        .collect();
    Harmonics { cart, rows }
}

fn harmonics(l: usize) -> &'static Harmonics {
    static TABLE: OnceLock<Vec<Harmonics>> = OnceLock::new();
    &TABLE.get_or_init(|| (0..=MAX_L).map(build_harmonics).collect())[l.min(MAX_L)]
}

// ---- the shell-pair kernel ----

/// One side of a shell pair: a contracted shell (or a projector) with its coefficient
/// vectors (value, `d/dq_eff`, `d^2/dq_eff^2`).
#[derive(Clone, Copy)]
struct Side<'a> {
    atom: usize,
    l: usize,
    /// First AO (or first projector column).
    first: usize,
    exponents: &'a [f64],
    coefficients: [&'a [f64]; 3],
}

/// One contraction requested from [`shell_pair`]: which coefficient vector of the bra and
/// of the ket, and the derivative order in `d`.
#[derive(Clone, Copy)]
struct Request {
    bra: usize,
    ket: usize,
    order: usize,
}

impl Request {
    const fn new(bra: usize, ket: usize, order: usize) -> Self {
        Self { bra, ket, order }
    }
}

/// Whether every primitive pair of `a`, `b` at separation `d` is screened.
fn negligible(a: &Side, b: &Side, d: [f64; 3]) -> bool {
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let amin = a.exponents.iter().copied().fold(f64::INFINITY, f64::min);
    let bmin = b.exponents.iter().copied().fold(f64::INFINITY, f64::min);
    amin * bmin / (amin + bmin) * r2 > PRIMITIVE_SCREENING
}

/// Largest bra power of the one-dimensional tables: `l + 2` (quadrupole) `+ 2` (second
/// derivative).
const TABLE_ROWS: usize = MAX_L + 5;
type Table = [[f64; MAX_L + 1]; TABLE_ROWS];

/// The spherical blocks of the operators `ops` (raw Cartesian moments about the bra centre)
/// between bra `a` and ket `b` with `d = R_b - R_a`, for each request: a flat vector
/// `[slot][op][m_a][m_b]` with `DERIVATIVE_SLOTS[order]` slots (value, `d/dd`, `d^2/dd dd`).
fn shell_pair(
    a: &Side,
    b: &Side,
    d: [f64; 3],
    ops: &[[usize; 3]],
    requests: &[Request],
) -> Vec<Vec<f64>> {
    let (ha, hb) = (harmonics(a.l), harmonics(b.l));
    let (nca, ncb) = (ha.cart.len(), hb.cart.len());
    let (na, nb) = (aos_of(a.l), aos_of(b.l));
    let nops = ops.len();
    let order = requests.iter().map(|r| r.order).max().unwrap_or(0);
    let kop = ops
        .iter()
        .map(|o| o.iter().sum::<usize>())
        .max()
        .unwrap_or(0);
    let nmax = a.l + kop + order;
    let block = nops * nca * ncb;
    let mut prim = vec![0.0; DERIVATIVE_SLOTS[order] * block];
    let mut cart: Vec<Vec<f64>> = requests
        .iter()
        .map(|r| vec![0.0; DERIVATIVE_SLOTS[r.order] * block])
        .collect();
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let mut s: [Table; 3] = [[[0.0; MAX_L + 1]; TABLE_ROWS]; 3];
    let mut ds: [Table; 3] = [[[0.0; MAX_L + 1]; TABLE_ROWS]; 3];
    let mut dds: [Table; 3] = [[[0.0; MAX_L + 1]; TABLE_ROWS]; 3];
    let mut weights = vec![0.0; requests.len()];
    for (i, &ai) in a.exponents.iter().enumerate() {
        for (j, &bj) in b.exponents.iter().enumerate() {
            let p = ai + bj;
            let mu = ai * bj / p;
            if mu * r2 > PRIMITIVE_SCREENING {
                continue;
            }
            let e = (PI / p).powf(1.5) * (-mu * r2).exp();
            for (w, r) in weights.iter_mut().zip(requests) {
                *w = a.coefficients[r.bra][i] * b.coefficients[r.ket][j] * e;
            }
            if weights.iter().all(|w| *w == 0.0) {
                continue;
            }
            let inv2p = 0.5 / p;
            for k in 0..3 {
                // A at the origin, B at d: P - A = b d / p, P - B = -a d / p.
                let pa = bj * d[k] / p;
                let pb = -ai * d[k] / p;
                let t = &mut s[k];
                t[0][0] = 1.0;
                for n in 0..nmax {
                    let lower = if n > 0 { n as f64 * t[n - 1][0] } else { 0.0 };
                    t[n + 1][0] = pa * t[n][0] + inv2p * lower;
                }
                for jj in 0..b.l {
                    for n in 0..=nmax {
                        let mut v = pb * t[n][jj];
                        if n > 0 {
                            v += inv2p * n as f64 * t[n - 1][jj];
                        }
                        if jj > 0 {
                            v += inv2p * jj as f64 * t[n][jj - 1];
                        }
                        t[n][jj + 1] = v;
                    }
                }
                if order >= 1 {
                    for n in 0..nmax {
                        for jj in 0..=b.l {
                            let lower = if n > 0 { n as f64 * t[n - 1][jj] } else { 0.0 };
                            ds[k][n][jj] = 2.0 * ai * t[n + 1][jj] - lower;
                        }
                    }
                }
                if order >= 2 {
                    for n in 0..nmax - 1 {
                        for jj in 0..=b.l {
                            let lower = if n > 0 {
                                n as f64 * ds[k][n - 1][jj]
                            } else {
                                0.0
                            };
                            dds[k][n][jj] = 2.0 * ai * ds[k][n + 1][jj] - lower;
                        }
                    }
                }
            }
            for (o, op) in ops.iter().enumerate() {
                for (ci, pa) in ha.cart.iter().enumerate() {
                    let n = [pa[0] + op[0], pa[1] + op[1], pa[2] + op[2]];
                    for (cj, pb) in hb.cart.iter().enumerate() {
                        let idx = (o * nca + ci) * ncb + cj;
                        let (sx, sy, sz) =
                            (s[0][n[0]][pb[0]], s[1][n[1]][pb[1]], s[2][n[2]][pb[2]]);
                        prim[idx] = sx * sy * sz;
                        if order >= 1 {
                            // d/dd = -d/dA (the bra centre and the operator's origin).
                            let (dx, dy, dz) =
                                (ds[0][n[0]][pb[0]], ds[1][n[1]][pb[1]], ds[2][n[2]][pb[2]]);
                            prim[block + idx] = -dx * sy * sz;
                            prim[2 * block + idx] = -sx * dy * sz;
                            prim[3 * block + idx] = -sx * sy * dz;
                            if order >= 2 {
                                prim[4 * block + idx] = dds[0][n[0]][pb[0]] * sy * sz;
                                prim[5 * block + idx] = dx * dy * sz;
                                prim[6 * block + idx] = dx * sy * dz;
                                prim[7 * block + idx] = sx * dds[1][n[1]][pb[1]] * sz;
                                prim[8 * block + idx] = sx * dy * dz;
                                prim[9 * block + idx] = sx * sy * dds[2][n[2]][pb[2]];
                            }
                        }
                    }
                }
            }
            for (acc, &w) in cart.iter_mut().zip(&weights) {
                if w != 0.0 {
                    for (x, y) in acc.iter_mut().zip(&prim) {
                        *x += w * y;
                    }
                }
            }
        }
    }
    let sblock = nops * na * nb;
    cart.into_iter()
        .zip(requests)
        .map(|(c, r)| {
            let slots = DERIVATIVE_SLOTS[r.order];
            let mut out = vec![0.0; slots * sblock];
            for so in 0..slots * nops {
                let src = &c[so * nca * ncb..(so + 1) * nca * ncb];
                let dst = &mut out[so * na * nb..(so + 1) * na * nb];
                for (ma, ra) in ha.rows.iter().enumerate() {
                    for (mb, rb) in hb.rows.iter().enumerate() {
                        let mut v = 0.0;
                        for &(ci, ta) in ra {
                            for &(cj, tb) in rb {
                                v += ta * tb * src[ci * ncb + cj];
                            }
                        }
                        dst[ma * nb + mb] = v;
                    }
                }
            }
            out
        })
        .collect()
}

/// `sum w . block[slot]` for a flat weight `w` over (op, m_a, m_b).
fn weighted(w: &[f64], block: &[f64], slot: usize) -> f64 {
    let n = w.len();
    w.iter()
        .zip(&block[slot * n..(slot + 1) * n])
        .map(|(a, b)| a * b)
        .sum()
}

/// The traceless quadrupole from the raw second moments (xx, xy, yy, xz, yz, zz).
fn traceless(m: [f64; 6]) -> [f64; 6] {
    let half_trace = 0.5 * (m[0] + m[2] + m[5]);
    [
        1.5 * m[0] - half_trace,
        1.5 * m[1],
        1.5 * m[2] - half_trace,
        1.5 * m[3],
        1.5 * m[4],
        1.5 * m[5] - half_trace,
    ]
}

/// The weights of the raw second moments equivalent to weights `w` of the traceless
/// quadrupole (the transpose of [`traceless`], which is symmetric).
fn traceless_weights(w: [f64; 6]) -> [f64; 6] {
    traceless(w)
}

// ---- the sides of the bases and projectors ----

fn shell_sides<'a>(layout: &BasisLayout, basis: &'a QvszpBasis) -> MoptResult<Vec<Side<'a>>> {
    if basis.shells.len() != layout.n_shells() {
        return Err(MoptError::calc(format!(
            "g-xTB integrals: {} contracted shells for a layout of {}",
            basis.shells.len(),
            layout.n_shells()
        )));
    }
    layout
        .shells
        .iter()
        .zip(&basis.shells)
        .map(|(s, c)| {
            if c.l != s.l || c.l > MAX_L {
                return Err(MoptError::calc(format!(
                    "g-xTB integrals: shell of l = {} for a layout shell of l = {}",
                    c.l, s.l
                )));
            }
            Ok(Side {
                atom: s.atom,
                l: s.l,
                first: s.first_ao,
                exponents: &c.exponents,
                coefficients: [&c.coefficients, &c.d_qeff, &c.d2_qeff],
            })
        })
        .collect()
}

/// Owned one-primitive data of the projectors (exponent, normalization `N_l(alpha)`).
struct ProjectorData {
    exponents: Vec<[f64; 1]>,
    norms: Vec<[f64; 1]>,
}

static ZERO: [f64; 1] = [0.0];

impl ProjectorData {
    fn new(projectors: &[Projector], n_atoms: usize) -> MoptResult<Self> {
        for p in projectors {
            if p.l > MAX_L || p.atom >= n_atoms || p.exponent.is_nan() || p.exponent <= 0.0 {
                return Err(MoptError::calc(format!(
                    "g-xTB ACP: invalid projector (atom {}, l = {}, exponent {})",
                    p.atom, p.l, p.exponent
                )));
            }
        }
        Ok(Self {
            exponents: projectors.iter().map(|p| [p.exponent]).collect(),
            norms: projectors
                .iter()
                .map(|p| [primitive_norm(p.l, p.exponent)])
                .collect(),
        })
    }

    fn sides<'a>(&'a self, projectors: &[Projector]) -> Vec<Side<'a>> {
        projectors
            .iter()
            .enumerate()
            .map(|(k, p)| Side {
                atom: p.atom,
                l: p.l,
                first: p.first,
                exponents: &self.exponents[k],
                coefficients: [&self.norms[k], &ZERO, &ZERO],
            })
            .collect()
    }
}

fn separation(coords: &[[f64; 3]], a: usize, b: usize) -> [f64; 3] {
    [
        coords[b][0] - coords[a][0],
        coords[b][1] - coords[a][1],
        coords[b][2] - coords[a][2],
    ]
}

fn check_coords(layout: &BasisLayout, coords: &[[f64; 3]]) -> MoptResult<()> {
    if coords.len() != layout.n_atoms() {
        return Err(MoptError::calc(format!(
            "g-xTB integrals: {} positions for {} atoms",
            coords.len(),
            layout.n_atoms()
        )));
    }
    Ok(())
}

fn check_shape(what: &str, m: &Mat<f64>, rows: usize, cols: usize) -> MoptResult<()> {
    if m.nrows() != rows || m.ncols() != cols {
        return Err(MoptError::calc(format!(
            "g-xTB integrals: {what} is {}x{}, expected {rows}x{cols}",
            m.nrows(),
            m.ncols()
        )));
    }
    Ok(())
}

fn ordered_pairs(n: usize) -> Vec<(usize, usize)> {
    (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).collect()
}

fn unordered_pairs(n: usize) -> Vec<(usize, usize)> {
    (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).collect()
}

// ---- values ----

/// Overlap, dipole and quadrupole integrals of `basis` at `coords` (Bohr).
///
/// Test: the overlap against gxtb-rs's (`matrices.overlap` of
/// `tests/golden/gxtb_intermediates.json`, nine molecules up to f shells, 1e-10), the
/// dipole and the traceless quadrupole through `-Tr(P D)` at gxtb-rs's converged density
/// against its molecular electronic moments (1e-8).
pub fn multipole_integrals(
    layout: &BasisLayout,
    basis: &QvszpBasis,
    coords: &[[f64; 3]],
) -> MoptResult<MultipoleIntegrals> {
    check_coords(layout, coords)?;
    let sides = shell_sides(layout, basis)?;
    let n = layout.n_ao();
    let mut overlap = Mat::zeros(n, n);
    let mut dipole: [Mat<f64>; 3] = std::array::from_fn(|_| Mat::zeros(n, n));
    let mut quadrupole: [Mat<f64>; 6] = std::array::from_fn(|_| Mat::zeros(n, n));
    let pairs = ordered_pairs(sides.len());
    let req = [Request::new(VALUE, VALUE, 0)];
    for chunk in pairs.chunks(PAIR_CHUNK) {
        let blocks: Vec<Option<Vec<f64>>> = chunk
            .par_iter()
            .map(|&(i, j)| {
                let (a, b) = (&sides[i], &sides[j]);
                let d = separation(coords, a.atom, b.atom);
                if negligible(a, b, d) {
                    return None;
                }
                shell_pair(a, b, d, &MOMENTS, &req).into_iter().next()
            })
            .collect();
        for (&(i, j), blk) in chunk.iter().zip(blocks) {
            let Some(blk) = blk else { continue };
            let (a, b) = (&sides[i], &sides[j]);
            let nb = aos_of(b.l);
            let sb = aos_of(a.l) * nb;
            for ma in 0..aos_of(a.l) {
                for mb in 0..nb {
                    let (mu, nu) = (a.first + ma, b.first + mb);
                    let m = |o: usize| blk[o * sb + ma * nb + mb];
                    if i <= j {
                        overlap[(mu, nu)] = m(0);
                        overlap[(nu, mu)] = m(0);
                    }
                    for (k, dk) in dipole.iter_mut().enumerate() {
                        dk[(mu, nu)] = m(1 + k);
                    }
                    let q = traceless([m(4), m(5), m(6), m(7), m(8), m(9)]);
                    for (qc, v) in quadrupole.iter_mut().zip(q) {
                        qc[(mu, nu)] = v;
                    }
                }
            }
        }
    }
    Ok(MultipoleIntegrals {
        overlap,
        dipole,
        quadrupole,
    })
}

/// The overlap of the H0 basis (all blocks; [`super::h0`] uses those of different atoms).
///
/// Test: through H0 against gxtb-rs's core Hamiltonian ([`super::h0`]).
pub fn overlap(
    layout: &BasisLayout,
    basis: &QvszpBasis,
    coords: &[[f64; 3]],
) -> MoptResult<Mat<f64>> {
    check_coords(layout, coords)?;
    let sides = shell_sides(layout, basis)?;
    let n = layout.n_ao();
    let mut out = Mat::zeros(n, n);
    let pairs = unordered_pairs(sides.len());
    let req = [Request::new(VALUE, VALUE, 0)];
    for chunk in pairs.chunks(PAIR_CHUNK) {
        let blocks: Vec<Option<Vec<f64>>> = chunk
            .par_iter()
            .map(|&(i, j)| {
                let (a, b) = (&sides[i], &sides[j]);
                let d = separation(coords, a.atom, b.atom);
                if negligible(a, b, d) {
                    return None;
                }
                shell_pair(a, b, d, &OVERLAP, &req).into_iter().next()
            })
            .collect();
        for (&(i, j), blk) in chunk.iter().zip(blocks) {
            let Some(blk) = blk else { continue };
            let (a, b) = (&sides[i], &sides[j]);
            let nb = aos_of(b.l);
            for ma in 0..aos_of(a.l) {
                for mb in 0..nb {
                    let v = blk[ma * nb + mb];
                    out[(a.first + ma, b.first + mb)] = v;
                    out[(b.first + mb, a.first + ma)] = v;
                }
            }
        }
    }
    Ok(out)
}

/// `S_pv`: the overlap of the SCF AOs (rows) with the projector components (columns), the
/// projectors normalized single Gaussians over the same harmonics (gxtb-rs
/// `integrals/aux_build.rs` `acp_projector_shell_overlap`, wavefunction basis).
///
/// Test: `Tr(P S_pv diag(w) S_pv^T)` against gxtb-rs's ACP energy ([`super::h0`]).
pub fn projector_overlap(
    layout: &BasisLayout,
    basis: &QvszpBasis,
    projectors: &[Projector],
    coords: &[[f64; 3]],
) -> MoptResult<Mat<f64>> {
    check_coords(layout, coords)?;
    let sides = shell_sides(layout, basis)?;
    let data = ProjectorData::new(projectors, layout.n_atoms())?;
    let psides = data.sides(projectors);
    let mut out = Mat::zeros(layout.n_ao(), projector_columns(projectors));
    let pairs: Vec<(usize, usize)> = (0..psides.len())
        .flat_map(|p| (0..sides.len()).map(move |j| (p, j)))
        .collect();
    let req = [Request::new(VALUE, VALUE, 0)];
    for chunk in pairs.chunks(PAIR_CHUNK) {
        let blocks: Vec<Option<Vec<f64>>> = chunk
            .par_iter()
            .map(|&(p, j)| {
                let (a, b) = (&psides[p], &sides[j]);
                let d = separation(coords, a.atom, b.atom);
                if negligible(a, b, d) {
                    return None;
                }
                shell_pair(a, b, d, &OVERLAP, &req).into_iter().next()
            })
            .collect();
        for (&(p, j), blk) in chunk.iter().zip(blocks) {
            let Some(blk) = blk else { continue };
            let (a, b) = (&psides[p], &sides[j]);
            let nb = aos_of(b.l);
            for ma in 0..aos_of(a.l) {
                for mb in 0..nb {
                    out[(b.first + mb, a.first + ma)] = blk[ma * nb + mb];
                }
            }
        }
    }
    Ok(out)
}

// ---- derivatives ----

/// Which integral family a shell pair belongs to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    /// SCF basis, ordered pair with all moments (row = bra).
    ScfMoments,
    /// SCF basis, unordered pair, overlap only.
    ScfOverlap,
    /// H0 basis, unordered pair, overlap only.
    H0,
    /// Projector (bra) with an SCF shell (ket).
    Projector,
}

#[derive(Clone, Copy)]
struct Job {
    family: Family,
    i: usize,
    j: usize,
}

/// Everything the derivative passes share.
struct Context<'a> {
    scf: Vec<Side<'a>>,
    h0: Vec<Side<'a>>,
    projectors: Vec<Side<'a>>,
    coords: &'a [[f64; 3]],
}

impl<'a> Context<'a> {
    fn sides(&self, job: Job) -> (&Side<'a>, &Side<'a>) {
        match job.family {
            Family::ScfMoments | Family::ScfOverlap => (&self.scf[job.i], &self.scf[job.j]),
            Family::H0 => (&self.h0[job.i], &self.h0[job.j]),
            Family::Projector => (&self.projectors[job.i], &self.scf[job.j]),
        }
    }

    /// The local `q_eff` variable of the bra and of the ket (none for a projector).
    fn q_variables(job: Job) -> (Option<usize>, usize) {
        match job.family {
            Family::ScfMoments | Family::ScfOverlap => (Some(Q_SCF), Q_SCF),
            Family::H0 => (Some(Q_H0), Q_H0),
            Family::Projector => (None, Q_SCF),
        }
    }

    fn ops(job: Job) -> &'static [[usize; 3]] {
        match job.family {
            Family::ScfMoments => &MOMENTS,
            _ => &OVERLAP,
        }
    }
}

/// The flat weight `[op][m_a][m_b]` of a job (`None` if it is zero).
fn job_weight(ctx: &Context, job: Job, w: &IntegralWeights) -> Option<Vec<f64>> {
    let (a, b) = ctx.sides(job);
    let (na, nb) = (aos_of(a.l), aos_of(b.l));
    let ops = Context::ops(job).len();
    let mut out = vec![0.0; ops * na * nb];
    let sb = na * nb;
    for ma in 0..na {
        for mb in 0..nb {
            let (mu, nu) = (a.first + ma, b.first + mb);
            let at = ma * nb + mb;
            match job.family {
                Family::ScfMoments => {
                    out[at] = w.overlap[(mu, nu)];
                    for k in 0..3 {
                        out[(1 + k) * sb + at] = w.dipole[k][(mu, nu)];
                    }
                    let q = traceless_weights(std::array::from_fn(|c| w.quadrupole[c][(mu, nu)]));
                    for (c, v) in q.into_iter().enumerate() {
                        out[(4 + c) * sb + at] = v;
                    }
                }
                Family::ScfOverlap | Family::H0 => {
                    let m = if job.family == Family::H0 {
                        &w.h0_overlap
                    } else {
                        &w.overlap
                    };
                    out[at] = if job.i == job.j {
                        m[(mu, nu)]
                    } else {
                        m[(mu, nu)] + m[(nu, mu)]
                    };
                }
                Family::Projector => out[at] = w.projector_overlap[(nu, mu)],
            }
        }
    }
    out.iter().any(|x| *x != 0.0).then_some(out)
}

fn any_nonzero(m: &[Mat<f64>]) -> bool {
    m.iter()
        .any(|x| (0..x.nrows()).any(|i| (0..x.ncols()).any(|j| x[(i, j)] != 0.0)))
}

/// Every job of a weighted contraction.
fn weighted_jobs(ctx: &Context, w: &IntegralWeights) -> Vec<Job> {
    let moments = any_nonzero(&w.dipole) || any_nonzero(&w.quadrupole);
    let mut jobs = Vec::new();
    let n = ctx.scf.len();
    if moments {
        for (i, j) in ordered_pairs(n) {
            jobs.push(Job {
                family: Family::ScfMoments,
                i,
                j,
            });
        }
    } else {
        for (i, j) in unordered_pairs(n) {
            jobs.push(Job {
                family: Family::ScfOverlap,
                i,
                j,
            });
        }
    }
    for (i, j) in unordered_pairs(n) {
        jobs.push(Job {
            family: Family::H0,
            i,
            j,
        });
    }
    for p in 0..ctx.projectors.len() {
        for j in 0..n {
            jobs.push(Job {
                family: Family::Projector,
                i: p,
                j,
            });
        }
    }
    jobs
}

fn check_weights(layout: &BasisLayout, ncols: usize, w: &IntegralWeights) -> MoptResult<()> {
    let n = layout.n_ao();
    check_shape("the overlap weight", &w.overlap, n, n)?;
    for m in &w.dipole {
        check_shape("a dipole weight", m, n, n)?;
    }
    for m in &w.quadrupole {
        check_shape("a quadrupole weight", m, n, n)?;
    }
    check_shape("the H0-overlap weight", &w.h0_overlap, n, n)?;
    check_shape("the projector weight", &w.projector_overlap, n, ncols)
}

/// One job's contribution to the first derivatives.
struct FirstPart {
    a: usize,
    b: usize,
    /// `dE/dd`.
    grad: [f64; 3],
    qa: f64,
    qb: f64,
    family: Family,
}

fn first_part(ctx: &Context, job: Job, w: &IntegralWeights) -> Option<FirstPart> {
    let (a, b) = ctx.sides(job);
    let d = separation(ctx.coords, a.atom, b.atom);
    if negligible(a, b, d) {
        return None;
    }
    let weight = job_weight(ctx, job, w)?;
    let apart = a.atom != b.atom;
    let (qa_var, _) = Context::q_variables(job);
    let mut requests = vec![Request::new(VALUE, VALUE, usize::from(apart))];
    if qa_var.is_some() {
        requests.push(Request::new(FIRST, VALUE, 0));
    }
    requests.push(Request::new(VALUE, FIRST, 0));
    let blocks = shell_pair(a, b, d, Context::ops(job), &requests);
    let mut grad = [0.0; 3];
    if apart {
        for (k, g) in grad.iter_mut().enumerate() {
            *g = weighted(&weight, &blocks[0], 1 + k);
        }
    }
    let qa = if qa_var.is_some() {
        weighted(&weight, &blocks[1], 0)
    } else {
        0.0
    };
    let qb = weighted(&weight, &blocks[blocks.len() - 1], 0);
    Some(FirstPart {
        a: a.atom,
        b: b.atom,
        grad,
        qa,
        qb,
        family: job.family,
    })
}

fn context<'a>(
    layout: &BasisLayout,
    scf: &'a QvszpBasis,
    h0: &'a QvszpBasis,
    data: &'a ProjectorData,
    projectors: &[Projector],
    coords: &'a [[f64; 3]],
) -> MoptResult<Context<'a>> {
    check_coords(layout, coords)?;
    Ok(Context {
        scf: shell_sides(layout, scf)?,
        h0: shell_sides(layout, h0)?,
        projectors: data.sides(projectors),
        coords,
    })
}

/// Contract the first derivatives of every integral with `weights`.
///
/// Test: against central differences of `sum W . I(R, q_eff)` with fixed random weights
/// (1e-7 relative), for positions and both `q_eff`, with and without moment weights;
/// translational invariance of `positions`.
pub fn contract_first(
    layout: &BasisLayout,
    scf: &QvszpBasis,
    h0: &QvszpBasis,
    projectors: &[Projector],
    coords: &[[f64; 3]],
    weights: &IntegralWeights,
) -> MoptResult<IntegralGradient> {
    let data = ProjectorData::new(projectors, layout.n_atoms())?;
    let ctx = context(layout, scf, h0, &data, projectors, coords)?;
    check_weights(layout, projector_columns(projectors), weights)?;
    let n_atoms = layout.n_atoms();
    let mut out = IntegralGradient {
        positions: vec![[0.0; 3]; n_atoms],
        q_eff: vec![0.0; n_atoms],
        q_eff_h0: vec![0.0; n_atoms],
    };
    let jobs = weighted_jobs(&ctx, weights);
    for chunk in jobs.chunks(PAIR_CHUNK) {
        let parts: Vec<Option<FirstPart>> = chunk
            .par_iter()
            .map(|&job| first_part(&ctx, job, weights))
            .collect();
        for part in parts.into_iter().flatten() {
            if part.a != part.b {
                for k in 0..3 {
                    out.positions[part.b][k] += part.grad[k];
                    out.positions[part.a][k] -= part.grad[k];
                }
            }
            let q = if part.family == Family::H0 {
                &mut out.q_eff_h0
            } else {
                &mut out.q_eff
            };
            if part.family != Family::Projector {
                q[part.a] += part.qa;
            }
            q[part.b] += part.qb;
        }
    }
    Ok(out)
}

/// One job's local second derivatives over `(d_x, d_y, d_z, q_a, q_b)`.
struct SecondPart {
    a: usize,
    b: usize,
    qa_var: Option<usize>,
    qb_var: usize,
    h: [[f64; 5]; 5],
}

fn second_part(ctx: &Context, job: Job, w: &IntegralWeights) -> Option<SecondPart> {
    let (a, b) = ctx.sides(job);
    let d = separation(ctx.coords, a.atom, b.atom);
    if negligible(a, b, d) {
        return None;
    }
    let weight = job_weight(ctx, job, w)?;
    let apart = a.atom != b.atom;
    let (qa_var, qb_var) = Context::q_variables(job);
    let has_qa = qa_var.is_some();
    let o = usize::from(apart);
    // 0: (c, c), 1: (c, dc), 2: (c, d2c), then with a q on the bra 3: (dc, c), 4: (d2c, c),
    // 5: (dc, dc).
    let mut requests = vec![
        Request::new(VALUE, VALUE, 2 * o),
        Request::new(VALUE, FIRST, o),
        Request::new(VALUE, SECOND, 0),
    ];
    if has_qa {
        requests.push(Request::new(FIRST, VALUE, o));
        requests.push(Request::new(SECOND, VALUE, 0));
        requests.push(Request::new(FIRST, FIRST, 0));
    }
    let blocks = shell_pair(a, b, d, Context::ops(job), &requests);
    let mut h = [[0.0; 5]; 5];
    if apart {
        for k in 0..3 {
            for l in k..3 {
                h[k][l] = weighted(&weight, &blocks[0], HESSIAN_SLOT[k][l]);
            }
            h[k][4] = weighted(&weight, &blocks[1], 1 + k);
            if has_qa {
                h[k][3] = weighted(&weight, &blocks[3], 1 + k);
            }
        }
    }
    h[4][4] = weighted(&weight, &blocks[2], 0);
    if has_qa {
        h[3][3] = weighted(&weight, &blocks[4], 0);
        h[3][4] = weighted(&weight, &blocks[5], 0);
    }
    for k in 0..5 {
        for l in 0..k {
            h[k][l] = h[l][k];
        }
    }
    Some(SecondPart {
        a: a.atom,
        b: b.atom,
        qa_var,
        qb_var,
        h,
    })
}

/// Contract the second derivatives of every integral with `weights`: the `5N x 5N` matrix of
/// `sum W . d^2(integral) / du dv` over the local variables `u, v` ([`LOCAL_VARIABLES`];
/// symmetric). The Hessian chains it with the Jacobians of `q_eff` ([`super::geometry`]).
///
/// Memory: `(5N)^2`; the shell-pair loop is parallel over pairs, merged in pair order.
///
/// Test: against central differences of [`contract_first`] (1e-6 relative); independent of
/// the number of threads.
pub fn contract_second(
    layout: &BasisLayout,
    scf: &QvszpBasis,
    h0: &QvszpBasis,
    projectors: &[Projector],
    coords: &[[f64; 3]],
    weights: &IntegralWeights,
) -> MoptResult<Mat<f64>> {
    let data = ProjectorData::new(projectors, layout.n_atoms())?;
    let ctx = context(layout, scf, h0, &data, projectors, coords)?;
    check_weights(layout, projector_columns(projectors), weights)?;
    let nv = LOCAL_VARIABLES * layout.n_atoms();
    let mut out = Mat::<f64>::zeros(nv, nv);
    let jobs = weighted_jobs(&ctx, weights);
    for chunk in jobs.chunks(PAIR_CHUNK) {
        let parts: Vec<Option<SecondPart>> = chunk
            .par_iter()
            .map(|&job| second_part(&ctx, job, weights))
            .collect();
        for part in parts.into_iter().flatten() {
            // Each local variable as (global variable, sign) terms.
            let mut map: [Vec<(usize, f64)>; 5] = Default::default();
            if part.a != part.b {
                for (k, m) in map.iter_mut().take(3).enumerate() {
                    m.push((LOCAL_VARIABLES * part.b + k, 1.0));
                    m.push((LOCAL_VARIABLES * part.a + k, -1.0));
                }
            }
            if let Some(v) = part.qa_var {
                map[3].push((LOCAL_VARIABLES * part.a + v, 1.0));
            }
            map[4].push((LOCAL_VARIABLES * part.b + part.qb_var, 1.0));
            for (k, mk) in map.iter().enumerate() {
                for (l, ml) in map.iter().enumerate() {
                    let v = part.h[k][l];
                    if v == 0.0 {
                        continue;
                    }
                    for &(g1, s1) in mk {
                        for &(g2, s2) in ml {
                            out[(g1, g2)] += s1 * s2 * v;
                        }
                    }
                }
            }
        }
    }
    for i in 0..nv {
        for j in 0..i {
            let v = 0.5 * (out[(i, j)] + out[(j, i)]);
            out[(i, j)] = v;
            out[(j, i)] = v;
        }
    }
    Ok(out)
}

/// The tangent of every integral along local variable `variable` of atom `atom`.
///
/// Test: against central differences of the integrals (1e-7 relative).
pub fn tangent(
    layout: &BasisLayout,
    scf: &QvszpBasis,
    h0: &QvszpBasis,
    projectors: &[Projector],
    coords: &[[f64; 3]],
    atom: usize,
    variable: usize,
) -> MoptResult<IntegralTangent> {
    if atom >= layout.n_atoms() || variable >= LOCAL_VARIABLES {
        return Err(MoptError::calc(format!(
            "g-xTB integral tangent: atom {atom} variable {variable} of {} atoms",
            layout.n_atoms()
        )));
    }
    let data = ProjectorData::new(projectors, layout.n_atoms())?;
    let ctx = context(layout, scf, h0, &data, projectors, coords)?;
    let n = layout.n_ao();
    let mut out = IntegralTangent {
        overlap: Mat::zeros(n, n),
        dipole: std::array::from_fn(|_| Mat::zeros(n, n)),
        quadrupole: std::array::from_fn(|_| Mat::zeros(n, n)),
        h0_overlap: Mat::zeros(n, n),
        projector_overlap: Mat::zeros(n, projector_columns(projectors)),
    };
    let ns = ctx.scf.len();
    let mut jobs = Vec::new();
    let touches = |a: &Side, b: &Side| {
        if variable < 3 {
            a.atom != b.atom && (a.atom == atom || b.atom == atom)
        } else {
            a.atom == atom || b.atom == atom
        }
    };
    if variable != Q_H0 {
        for (i, j) in ordered_pairs(ns) {
            if touches(&ctx.scf[i], &ctx.scf[j]) {
                jobs.push(Job {
                    family: Family::ScfMoments,
                    i,
                    j,
                });
            }
        }
        for p in 0..ctx.projectors.len() {
            for j in 0..ns {
                let (a, b) = (&ctx.projectors[p], &ctx.scf[j]);
                let relevant = if variable == Q_SCF {
                    b.atom == atom
                } else {
                    touches(a, b)
                };
                if relevant {
                    jobs.push(Job {
                        family: Family::Projector,
                        i: p,
                        j,
                    });
                }
            }
        }
    }
    if variable != Q_SCF {
        for (i, j) in unordered_pairs(ns) {
            if touches(&ctx.h0[i], &ctx.h0[j]) {
                jobs.push(Job {
                    family: Family::H0,
                    i,
                    j,
                });
            }
        }
    }
    let derivative = |job: Job| -> Option<Vec<f64>> {
        let (a, b) = ctx.sides(job);
        let d = separation(ctx.coords, a.atom, b.atom);
        if negligible(a, b, d) {
            return None;
        }
        let ops = Context::ops(job);
        if variable < 3 {
            let sign = if b.atom == atom { 1.0 } else { -1.0 };
            let blk = shell_pair(a, b, d, ops, &[Request::new(VALUE, VALUE, 1)]);
            let size = ops.len() * aos_of(a.l) * aos_of(b.l);
            let first = &blk[0][(1 + variable) * size..(2 + variable) * size];
            return Some(first.iter().map(|x| sign * x).collect());
        }
        let mut requests = Vec::new();
        if a.atom == atom && job.family != Family::Projector {
            requests.push(Request::new(FIRST, VALUE, 0));
        }
        if b.atom == atom {
            requests.push(Request::new(VALUE, FIRST, 0));
        }
        let blocks = shell_pair(a, b, d, ops, &requests);
        let mut sum = blocks.first()?.clone();
        for extra in blocks.iter().skip(1) {
            for (x, y) in sum.iter_mut().zip(extra) {
                *x += y;
            }
        }
        Some(sum)
    };
    for chunk in jobs.chunks(PAIR_CHUNK) {
        let blocks: Vec<Option<Vec<f64>>> = chunk.par_iter().map(|&job| derivative(job)).collect();
        for (&job, blk) in chunk.iter().zip(blocks) {
            let Some(blk) = blk else { continue };
            let (a, b) = ctx.sides(job);
            let nb = aos_of(b.l);
            let sb = aos_of(a.l) * nb;
            for ma in 0..aos_of(a.l) {
                for mb in 0..nb {
                    let (mu, nu) = (a.first + ma, b.first + mb);
                    let m = |o: usize| blk[o * sb + ma * nb + mb];
                    match job.family {
                        Family::ScfMoments => {
                            if job.i <= job.j {
                                out.overlap[(mu, nu)] = m(0);
                                out.overlap[(nu, mu)] = m(0);
                            }
                            for (k, dk) in out.dipole.iter_mut().enumerate() {
                                dk[(mu, nu)] = m(1 + k);
                            }
                            let q = traceless([m(4), m(5), m(6), m(7), m(8), m(9)]);
                            for (qc, v) in out.quadrupole.iter_mut().zip(q) {
                                qc[(mu, nu)] = v;
                            }
                        }
                        Family::H0 => {
                            out.h0_overlap[(mu, nu)] = m(0);
                            out.h0_overlap[(nu, mu)] = m(0);
                        }
                        Family::Projector => out.projector_overlap[(nu, mu)] = m(0),
                        Family::ScfOverlap => {}
                    }
                }
            }
        }
    }
    Ok(out)
}

// ---- per-pair jets (for the second derivatives of the one-electron matrix) ----

/// Value and derivatives of one block over the local variables `(d_x, d_y, d_z, q_a, q_b)`
/// of a pair (`d = R_b - R_a`, so `d/dR_b = d/dd`, `d/dR_a = -d/dd`; `q_a`, `q_b` the
/// `q_eff` of the bra's and the ket's atom). Blocks are flat `[op][m_a][m_b]`. For a pair on
/// one atom the position derivatives are zero (the block does not depend on the geometry).
#[derive(Debug, Clone, PartialEq)]
pub struct PairJet {
    /// The value.
    pub value: Vec<f64>,
    /// First derivatives along the five variables (empty for order 0).
    pub first: Vec<Vec<f64>>,
    /// Second derivatives `[u][v]` (empty unless order 2).
    pub second: Vec<Vec<Vec<f64>>>,
}

/// The operators of a [`PairJet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairOperators {
    /// The overlap alone (one op).
    Overlap,
    /// Overlap, dipole (x, y, z) and the **raw** second moments (xx, xy, yy, xz, yz, zz)
    /// about the bra's atom (ten ops).
    Moments,
}

fn jet(a: &Side, b: &Side, d: [f64; 3], ops: &[[usize; 3]], order: usize, has_qa: bool) -> PairJet {
    let apart = a.atom != b.atom;
    let size = ops.len() * aos_of(a.l) * aos_of(b.l);
    let lower = order.saturating_sub(1);
    let mut requests = vec![Request::new(VALUE, VALUE, order)];
    if order >= 1 {
        requests.push(Request::new(VALUE, FIRST, lower));
        requests.push(Request::new(FIRST, VALUE, lower));
    }
    if order >= 2 {
        requests.push(Request::new(VALUE, SECOND, 0));
        requests.push(Request::new(SECOND, VALUE, 0));
        requests.push(Request::new(FIRST, FIRST, 0));
    }
    let blocks = shell_pair(a, b, d, ops, &requests);
    let slot = |r: usize, s: usize| blocks[r][s * size..(s + 1) * size].to_vec();
    let zero = vec![0.0; size];
    let value = slot(0, 0);
    let mut first = Vec::new();
    let mut second = Vec::new();
    if order >= 1 {
        for k in 0..3 {
            first.push(if apart { slot(0, 1 + k) } else { zero.clone() });
        }
        first.push(if has_qa { slot(2, 0) } else { zero.clone() });
        first.push(slot(1, 0));
    }
    if order >= 2 {
        second = vec![vec![zero.clone(); 5]; 5];
        if apart {
            for k in 0..3 {
                for l in 0..3 {
                    second[k][l] = slot(0, HESSIAN_SLOT[k][l]);
                }
                second[k][4] = slot(1, 1 + k);
                second[4][k] = second[k][4].clone();
                if has_qa {
                    second[k][3] = slot(2, 1 + k);
                    second[3][k] = second[k][3].clone();
                }
            }
        }
        second[4][4] = slot(3, 0);
        if has_qa {
            second[3][3] = slot(4, 0);
            second[3][4] = slot(5, 0);
            second[4][3] = second[3][4].clone();
        }
    }
    PairJet {
        value,
        first,
        second,
    }
}

/// One contracted shell with variable coefficients (primitive norms included), for
/// [`block_of`].
#[derive(Debug, Clone)]
pub struct VariableShell<T> {
    /// Angular momentum.
    pub l: usize,
    /// Exponents (Bohr^-2).
    pub exponents: Vec<f64>,
    /// Coefficients.
    pub coefficients: Vec<T>,
}

/// The block of the operators `operators` (raw moments about the bra's centre) between the
/// shells `a` and `b` with `d = R_b - R_a`, flat `[op][m_a][m_b]`, generic over the scalar (the
/// recurrences of `shell_pair` without derivatives; the third derivatives push jets of order
/// three through).
pub fn block_of<T: GxtbScalar>(
    a: &VariableShell<T>,
    b: &VariableShell<T>,
    d: [T; 3],
    operators: PairOperators,
) -> Vec<T> {
    let ops: &[[usize; 3]] = match operators {
        PairOperators::Overlap => &OVERLAP,
        PairOperators::Moments => &MOMENTS,
    };
    let (ha, hb) = (harmonics(a.l), harmonics(b.l));
    let (nca, ncb) = (ha.cart.len(), hb.cart.len());
    let (na, nb) = (aos_of(a.l), aos_of(b.l));
    let kop = ops
        .iter()
        .map(|o| o.iter().sum::<usize>())
        .max()
        .unwrap_or(0);
    let nmax = a.l + kop;
    let z = T::zero();
    let mut cart = vec![z; ops.len() * nca * ncb];
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let mut s = [[[z; MAX_L + 1]; TABLE_ROWS]; 3];
    for (&ai, &ca) in a.exponents.iter().zip(&a.coefficients) {
        for (&bj, &cb) in b.exponents.iter().zip(&b.coefficients) {
            let p = ai + bj;
            let mu = ai * bj / p;
            if mu * r2.val() > PRIMITIVE_SCREENING {
                continue;
            }
            let w = ca * cb * T::from_f64((PI / p).powf(1.5)) * (T::from_f64(-mu) * r2).exp();
            for k in 0..3 {
                let pa = d[k] * T::from_f64(bj / p);
                let pb = d[k] * T::from_f64(-ai / p);
                let half = 0.5 / p;
                let t = &mut s[k];
                // The weight goes with the x factor.
                t[0][0] = if k == 0 { w } else { T::one() };
                for n in 0..nmax {
                    let mut v = pa * t[n][0];
                    if n > 0 {
                        v += T::from_f64(half * n as f64) * t[n - 1][0];
                    }
                    t[n + 1][0] = v;
                }
                for jj in 0..b.l {
                    for n in 0..=nmax {
                        let mut v = pb * t[n][jj];
                        if n > 0 {
                            v += T::from_f64(half * n as f64) * t[n - 1][jj];
                        }
                        if jj > 0 {
                            v += T::from_f64(half * jj as f64) * t[n][jj - 1];
                        }
                        t[n][jj + 1] = v;
                    }
                }
            }
            for (o, op) in ops.iter().enumerate() {
                for (ci, qa) in ha.cart.iter().enumerate() {
                    let n = [qa[0] + op[0], qa[1] + op[1], qa[2] + op[2]];
                    for (cj, qb) in hb.cart.iter().enumerate() {
                        cart[(o * nca + ci) * ncb + cj] +=
                            s[0][n[0]][qb[0]] * s[1][n[1]][qb[1]] * s[2][n[2]][qb[2]];
                    }
                }
            }
        }
    }
    let mut out = vec![z; ops.len() * na * nb];
    for o in 0..ops.len() {
        let src = &cart[o * nca * ncb..(o + 1) * nca * ncb];
        for (ma, ra) in ha.rows.iter().enumerate() {
            for (mb, rb) in hb.rows.iter().enumerate() {
                let mut v = z;
                for &(ci, ta) in ra {
                    for &(cj, tb) in rb {
                        v += T::from_f64(ta * tb) * src[ci * ncb + cj];
                    }
                }
                out[(o * na + ma) * nb + mb] = v;
            }
        }
    }
    out
}

/// The jets (`order` 0, 1 or 2) of the blocks of the shell pairs `pairs` (`(a, b)`: bra and
/// row shell `a`, ket shell `b`) of `basis`, in parallel, in the order of `pairs`.
///
/// Test: through the second derivatives of the one-electron matrix ([`super::h0`]).
pub fn shell_pair_jets(
    layout: &BasisLayout,
    basis: &QvszpBasis,
    coords: &[[f64; 3]],
    pairs: &[(usize, usize)],
    operators: PairOperators,
    order: usize,
) -> MoptResult<Vec<PairJet>> {
    check_coords(layout, coords)?;
    let sides = shell_sides(layout, basis)?;
    if order > 2
        || pairs
            .iter()
            .any(|&(a, b)| a >= sides.len() || b >= sides.len())
    {
        return Err(MoptError::calc(format!(
            "g-xTB pair jets: a shell beyond {} or order {order}",
            sides.len()
        )));
    }
    let ops: &[[usize; 3]] = match operators {
        PairOperators::Overlap => &OVERLAP,
        PairOperators::Moments => &MOMENTS,
    };
    Ok(pairs
        .par_iter()
        .map(|&(a, b)| {
            let d = separation(coords, sides[a].atom, sides[b].atom);
            jet(&sides[a], &sides[b], d, ops, order, true)
        })
        .collect())
}

/// The jets (`order` 0, 1 or 2) of the overlaps of projectors with SCF shells, `pairs` of
/// `(projector, shell)` (bra the projector; `q_a` absent, its derivatives zero), in parallel,
/// in the order of `pairs`.
///
/// Test: through the second derivatives of the one-electron matrix ([`super::h0`]).
pub fn projector_pair_jets(
    layout: &BasisLayout,
    basis: &QvszpBasis,
    projectors: &[Projector],
    coords: &[[f64; 3]],
    pairs: &[(usize, usize)],
    order: usize,
) -> MoptResult<Vec<PairJet>> {
    check_coords(layout, coords)?;
    let sides = shell_sides(layout, basis)?;
    let data = ProjectorData::new(projectors, layout.n_atoms())?;
    let psides = data.sides(projectors);
    if order > 2
        || pairs
            .iter()
            .any(|&(p, b)| p >= psides.len() || b >= sides.len())
    {
        return Err(MoptError::calc(format!(
            "g-xTB projector jets: a projector beyond {} or shell beyond {} or order {order}",
            psides.len(),
            sides.len()
        )));
    }
    Ok(pairs
        .par_iter()
        .map(|&(p, b)| {
            let d = separation(coords, psides[p].atom, sides[b].atom);
            jet(&psides[p], &sides[b], d, &OVERLAP, order, false)
        })
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::needless_range_loop)]
pub(crate) mod tests {
    use super::super::basis::{build, contract, BasisKind};
    use super::super::cn::tests::{geometry, intermediates, numbers_of};
    use super::super::cn::{coordination_numbers, CnKind};
    use super::super::h0::projectors as acp_projectors;
    use super::super::params::GxtbParams;
    use super::*;
    use crate::core_infra::json::JsonValue;

    /// gxtb-rs `integrals/mod.rs` `DEFAULT_OVERLAP_SHIFT`.
    pub(crate) const GXTB_RS_OVERLAP_SHIFT: f64 = 1e-8;

    pub(crate) fn params() -> &'static GxtbParams {
        GxtbParams::get().unwrap()
    }

    /// One molecule of `gxtb_intermediates.json` with its bases at gxtb-rs's EEQ-BC charges.
    pub(crate) struct Setup {
        pub(crate) name: String,
        pub(crate) numbers: Vec<u8>,
        pub(crate) coords: Vec<[f64; 3]>,
        pub(crate) charges: Vec<f64>,
        pub(crate) layout: BasisLayout,
        pub(crate) scf: QvszpBasis,
        pub(crate) h0: QvszpBasis,
        pub(crate) projectors: Vec<Projector>,
        pub(crate) case: JsonValue,
    }

    /// The SCF and H0 bases at `coords` for fixed EEQ-BC `charges` (basis CN recomputed).
    pub(crate) fn bases_at(
        layout: &BasisLayout,
        charges: &[f64],
        coords: &[[f64; 3]],
    ) -> (QvszpBasis, QvszpBasis) {
        let p = params();
        let cn = coordination_numbers(CnKind::Basis, p, &layout.numbers, coords).unwrap();
        (
            build(p, layout, BasisKind::Scf, charges, &cn).unwrap(),
            build(p, layout, BasisKind::H0, charges, &cn).unwrap(),
        )
    }

    pub(crate) fn setup(case: &JsonValue) -> Setup {
        let p = params();
        let name = case.get("name").and_then(JsonValue::as_str).unwrap();
        let (numbers, coords) = geometry(case);
        let charges = numbers_of(case, "eeqbc_charges");
        let layout = BasisLayout::new(p, &numbers).unwrap();
        let (scf, h0) = bases_at(&layout, &charges, &coords);
        Setup {
            name: name.to_string(),
            projectors: acp_projectors(p, &numbers),
            numbers,
            coords,
            charges,
            layout,
            scf,
            h0,
            case: case.clone(),
        }
    }

    pub(crate) fn cases(names: &[&str]) -> Vec<Setup> {
        intermediates()
            .iter()
            .filter(|c| {
                names.is_empty()
                    || names.contains(&c.get("name").and_then(JsonValue::as_str).unwrap())
            })
            .map(setup)
            .collect()
    }

    /// `matrices.<key>` as an `n x n` matrix.
    pub(crate) fn reference(s: &Setup, key: &str) -> Mat<f64> {
        let n = s.layout.n_ao();
        let v = numbers_of(s.case.get("matrices").unwrap(), key);
        assert_eq!(v.len(), n * n, "{} {key}", s.name);
        Mat::from_fn(n, n, |i, j| v[i * n + j])
    }

    pub(crate) fn max_abs_diff(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        let mut m = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                m = m.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        m
    }

    pub(crate) fn asymmetry(a: &Mat<f64>) -> f64 {
        max_abs_diff(a, &a.transpose().to_owned())
    }

    pub(crate) fn dot(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        let mut s = 0.0;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                s += a[(i, j)] * b[(i, j)];
            }
        }
        s
    }

    /// A deterministic pseudo-random matrix with entries in [-1, 1).
    pub(crate) fn random(rows: usize, cols: usize, seed: u64) -> Mat<f64> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        Mat::from_fn(rows, cols, |_, _| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
    }

    /// `basis` with the contractions rebuilt at `q_eff`.
    pub(crate) fn at_qeff(layout: &BasisLayout, basis: &QvszpBasis, q_eff: &[f64]) -> QvszpBasis {
        let p = params();
        let mut out = basis.clone();
        out.q_eff = q_eff.to_vec();
        out.shells = layout
            .shells
            .iter()
            .map(|s| {
                contract(
                    p,
                    layout.numbers[s.atom],
                    s.local,
                    basis.kind,
                    q_eff[s.atom],
                )
                .unwrap()
            })
            .collect();
        out
    }

    fn weights_for(s: &Setup, seed: u64, moments: bool) -> IntegralWeights {
        let n = s.layout.n_ao();
        let nc = projector_columns(&s.projectors);
        let mut w = IntegralWeights::zeros(n, nc);
        w.overlap = random(n, n, seed);
        if moments {
            w.dipole = std::array::from_fn(|k| random(n, n, seed + 1 + k as u64));
            w.quadrupole = std::array::from_fn(|k| random(n, n, seed + 4 + k as u64));
        }
        w.h0_overlap = random(n, n, seed + 10);
        w.projector_overlap = random(n, nc, seed + 11);
        w
    }

    fn energy(
        s: &Setup,
        scf: &QvszpBasis,
        h0: &QvszpBasis,
        coords: &[[f64; 3]],
        w: &IntegralWeights,
    ) -> f64 {
        let ints = multipole_integrals(&s.layout, scf, coords).unwrap();
        let s0 = overlap(&s.layout, h0, coords).unwrap();
        let spv = projector_overlap(&s.layout, scf, &s.projectors, coords).unwrap();
        let mut e = dot(&w.overlap, &ints.overlap) + dot(&w.h0_overlap, &s0);
        e += dot(&w.projector_overlap, &spv);
        for k in 0..3 {
            e += dot(&w.dipole[k], &ints.dipole[k]);
        }
        for c in 0..6 {
            e += dot(&w.quadrupole[c], &ints.quadrupole[c]);
        }
        e
    }

    /// The flat `5N` gradient `(x, y, z, q_eff, q_eff_h0)` per atom.
    fn flat(g: &IntegralGradient) -> Vec<f64> {
        let mut out = Vec::new();
        for a in 0..g.positions.len() {
            out.extend_from_slice(&g.positions[a]);
            out.push(g.q_eff[a]);
            out.push(g.q_eff_h0[a]);
        }
        out
    }

    /// The state displaced along local variable `v` of atom `a` by `h`.
    fn displaced(s: &Setup, a: usize, v: usize, h: f64) -> (QvszpBasis, QvszpBasis, Vec<[f64; 3]>) {
        let mut coords = s.coords.clone();
        let (mut scf, mut h0) = (s.scf.clone(), s.h0.clone());
        match v {
            0..=2 => coords[a][v] += h,
            3 => {
                let mut q = s.scf.q_eff.clone();
                q[a] += h;
                scf = at_qeff(&s.layout, &s.scf, &q);
            }
            _ => {
                let mut q = s.h0.q_eff.clone();
                q[a] += h;
                h0 = at_qeff(&s.layout, &s.h0, &q);
            }
        }
        (scf, h0, coords)
    }

    #[test]
    fn the_harmonics_are_orthonormal_on_one_centre() {
        let p = params();
        for z in [1, 8, 15, 28, 58, 92] {
            let layout = BasisLayout::new(p, &[z]).unwrap();
            let (scf, _) = bases_at(&layout, &[0.1], &[[0.3, -0.2, 0.5]]);
            let s = multipole_integrals(&layout, &scf, &[[0.3, -0.2, 0.5]]).unwrap();
            let n = layout.n_ao();
            let eye = Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 });
            assert!(max_abs_diff(&s.overlap, &eye) < 1e-13, "{z}");
        }
    }

    /// overlap, dipole and quadrupole against gxtb-rs for all nine molecules.
    #[test]
    fn the_integrals_are_those_of_gxtb_rs() {
        for s in cases(&[]) {
            let ints = multipole_integrals(&s.layout, &s.scf, &s.coords).unwrap();
            // gxtb-rs adds its SCF metric regularizer `overlap_diagonal_shift` (1e-8, not part
            // of g-xTB) to the diagonal of the overlap it reports.
            let mut sref = reference(&s, "overlap");
            for i in 0..s.layout.n_ao() {
                sref[(i, i)] -= GXTB_RS_OVERLAP_SHIFT;
            }
            let ds = max_abs_diff(&ints.overlap, &sref);
            assert!(ds <= 1e-10, "{}: overlap {ds:e}", s.name);
            assert!(asymmetry(&ints.overlap) <= 1e-13, "{}", s.name);
            let p = reference(&s, "density");
            let n = s.layout.n_ao();
            let matrices = s.case.get("matrices").unwrap();
            // Moments about the origin: r = (r - R_A) + R_A.
            let mut dip = [0.0; 3];
            let mut quad = [0.0; 6];
            for mu in 0..n {
                let r = s.coords[s.layout.ao_atom(mu)];
                for nu in 0..n {
                    let (pm, sm) = (p[(mu, nu)], ints.overlap[(mu, nu)]);
                    let d: [f64; 3] = std::array::from_fn(|k| ints.dipole[k][(mu, nu)]);
                    for k in 0..3 {
                        dip[k] -= pm * (d[k] + r[k] * sm);
                    }
                    let pairs = [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)];
                    let delta: [f64; 6] = std::array::from_fn(|c| {
                        let (k, l) = pairs[c];
                        r[k] * d[l] + r[l] * d[k] + r[k] * r[l] * sm
                    });
                    let shift = traceless(delta);
                    for c in 0..6 {
                        quad[c] -= pm * (ints.quadrupole[c][(mu, nu)] + shift[c]);
                    }
                }
            }
            let dref = numbers_of(matrices, "dipole_electronic");
            let ddip = (0..3).map(|k| (dip[k] - dref[k]).abs()).fold(0.0, f64::max);
            // The reference is the raw Cartesian second moment (3 x 3); its traceless part.
            let m = numbers_of(matrices, "quadrupole_electronic");
            let qref = traceless([m[0], m[1], m[4], m[2], m[5], m[8]]);
            let dquad = (0..6)
                .map(|c| (quad[c] - qref[c]).abs())
                .fold(0.0, f64::max);
            eprintln!(
                "gate {}: overlap {ds:.2e} dipole {ddip:.2e} quadrupole {dquad:.2e}",
                s.name
            );
            assert!(ddip <= 1e-8, "{}: dipole {ddip:e}", s.name);
            assert!(dquad <= 1e-8, "{}: quadrupole {dquad:e}", s.name);
        }
    }

    const DERIVATIVE_CASES: [&str; 4] = ["H2O", "PH3", "Ni(CO)4", "CeF4"];

    #[test]
    fn first_derivatives_match_central_differences() {
        let h = 1e-4;
        for s in cases(&DERIVATIVE_CASES) {
            for moments in [true, false] {
                let w = weights_for(&s, 7, moments);
                let g =
                    contract_first(&s.layout, &s.scf, &s.h0, &s.projectors, &s.coords, &w).unwrap();
                let an = flat(&g);
                let scale = an.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
                let mut worst = 0.0_f64;
                for a in 0..s.numbers.len() {
                    for v in 0..LOCAL_VARIABLES {
                        let (sp, hp, cp) = displaced(&s, a, v, h);
                        let (sm, hm, cm) = displaced(&s, a, v, -h);
                        let fd = (energy(&s, &sp, &hp, &cp, &w) - energy(&s, &sm, &hm, &cm, &w))
                            / (2.0 * h);
                        worst = worst.max((fd - an[LOCAL_VARIABLES * a + v]).abs() / scale);
                    }
                }
                eprintln!(
                    "first derivatives {} (moments {moments}): {worst:.2e}",
                    s.name
                );
                assert!(worst <= 1e-7, "{}: {worst:e}", s.name);
                for k in 0..3 {
                    let sum: f64 = g.positions.iter().map(|p| p[k]).sum();
                    assert!(sum.abs() <= 1e-10 * scale, "{}: {sum:e}", s.name);
                }
            }
        }
    }

    #[test]
    fn second_derivatives_match_differences_of_the_first() {
        let h = 1e-4;
        for s in cases(&DERIVATIVE_CASES) {
            for moments in [true, false] {
                let w = weights_for(&s, 3, moments);
                let hess = contract_second(&s.layout, &s.scf, &s.h0, &s.projectors, &s.coords, &w)
                    .unwrap();
                assert!(asymmetry(&hess) == 0.0);
                let nv = hess.nrows();
                let scale = (0..nv)
                    .flat_map(|i| (0..nv).map(move |j| (i, j)))
                    .fold(1.0_f64, |m, (i, j)| m.max(hess[(i, j)].abs()));
                let mut worst = 0.0_f64;
                for a in 0..s.numbers.len() {
                    for v in 0..LOCAL_VARIABLES {
                        let col = LOCAL_VARIABLES * a + v;
                        let g = |sign: f64| {
                            let (sc, h0, c) = displaced(&s, a, v, sign * h);
                            flat(
                                &contract_first(&s.layout, &sc, &h0, &s.projectors, &c, &w)
                                    .unwrap(),
                            )
                        };
                        let (gp, gm) = (g(1.0), g(-1.0));
                        for row in 0..nv {
                            let fd = (gp[row] - gm[row]) / (2.0 * h);
                            worst = worst.max((fd - hess[(row, col)]).abs() / scale);
                        }
                    }
                }
                eprintln!(
                    "second derivatives {} (moments {moments}): {worst:.2e}",
                    s.name
                );
                assert!(worst <= 1e-6, "{}: {worst:e}", s.name);
            }
        }
    }

    #[test]
    fn tangents_match_central_differences() {
        let h = 1e-4;
        for s in cases(&["H2O", "Ni(CO)4", "CeF4"]) {
            let mut worst = 0.0_f64;
            for a in [0, 1] {
                for v in 0..LOCAL_VARIABLES {
                    let t =
                        tangent(&s.layout, &s.scf, &s.h0, &s.projectors, &s.coords, a, v).unwrap();
                    let at = |sign: f64| {
                        let (sc, h0, c) = displaced(&s, a, v, sign * h);
                        (
                            multipole_integrals(&s.layout, &sc, &c).unwrap(),
                            overlap(&s.layout, &h0, &c).unwrap(),
                            projector_overlap(&s.layout, &sc, &s.projectors, &c).unwrap(),
                        )
                    };
                    let ((ip, sp, pp), (im, sm, pm)) = (at(1.0), at(-1.0));
                    let fd = |x: &Mat<f64>, y: &Mat<f64>| {
                        Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
                            (x[(i, j)] - y[(i, j)]) / (2.0 * h)
                        })
                    };
                    let mut pairs = vec![
                        (fd(&ip.overlap, &im.overlap), &t.overlap),
                        (fd(&sp, &sm), &t.h0_overlap),
                        (fd(&pp, &pm), &t.projector_overlap),
                    ];
                    for k in 0..3 {
                        pairs.push((fd(&ip.dipole[k], &im.dipole[k]), &t.dipole[k]));
                    }
                    for c in 0..6 {
                        pairs.push((fd(&ip.quadrupole[c], &im.quadrupole[c]), &t.quadrupole[c]));
                    }
                    for (f, an) in pairs {
                        worst = worst.max(max_abs_diff(&f, an));
                    }
                }
            }
            eprintln!("tangents {}: {worst:.2e}", s.name);
            assert!(worst <= 1e-7, "{}: {worst:e}", s.name);
        }
    }

    #[test]
    fn results_do_not_depend_on_the_thread_count() {
        let s = cases(&["Ni(CO)4"]).pop().unwrap();
        let w = weights_for(&s, 5, true);
        let run = || {
            (
                multipole_integrals(&s.layout, &s.scf, &s.coords).unwrap(),
                contract_first(&s.layout, &s.scf, &s.h0, &s.projectors, &s.coords, &w).unwrap(),
                contract_second(&s.layout, &s.scf, &s.h0, &s.projectors, &s.coords, &w).unwrap(),
            )
        };
        let many = run();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(run);
        assert!(many == one);
    }
}
