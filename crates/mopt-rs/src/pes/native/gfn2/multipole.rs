//! The anisotropic electrostatics and exchange-correlation of GFN2-xTB (C. Bannwarth,
//! S. Ehlert, S. Grimme, J. Chem. Theory Comput. 2019, 15, 1652, DOI 10.1021/acs.jctc.8b01176,
//! section 2.3) and the multipole integrals they need.
//!
//! Atomic multipoles by Mulliken partitioning: with the integrals of the operator about the
//! atom A of the orbital `mu`, `D_mu nu = <mu| r - R_A |nu>` and the traceless
//! `Q_mu nu = <mu| (3 (r - R_A)(r - R_A)^T - |r - R_A|^2) / 2 |nu>`,
//! `mu_A = -sum_(mu in A) sum_nu P_mu nu D_mu nu` and
//! `Theta_A = -sum_(mu in A) sum_nu P_mu nu Q_mu nu` (packed xx, xy, yy, xz, yz, zz).
//!
//! The energy, with `r = R_B - R_A` and the full contraction `Theta : r r = sum_kl
//! Theta_kl r_k r_l`:
//!
//! `E_AES = sum_(A<B) f3(r) (q_B mu_A . r - q_A mu_B . r) + f5(r) (q_B Theta_A : r r +
//!  q_A Theta_B : r r + |r|^2 mu_A . mu_B - 3 (mu_A . r)(mu_B . r))`,
//!
//! `f_n(r) = |r|^-n / (1 + 6 (R_AB / |r|)^a_n)`, `a_3 = 3`, `a_5 = 4`,
//! `R_AB = (R_A + R_B) / 2` with the radii `R_A = R0_A + (5 - R0_A) / (1 + exp(-4 (CN_A -
//! N_A - 1.2)))` that grow with the coordination number (`R0_A`, `N_A` of the element), and
//! `E_AXC = sum_A f_mu,A |mu_A|^2 + f_Theta,A Theta_A : Theta_A`.
//!
//! The integrals come from the one-dimensional tables of the overlaps of GFN0-xTB
//! ([`crate::pes::native::gfn0::basis`]): a moment about the centre of one Gaussian raises its
//! power. Their derivatives move the centre of the other Gaussian (the integrals depend on
//! the difference of the centres only).
//!
//! xtb: `src/aespot.F90` (`mmompop`, `aniso_electro`, `setvsdq`, `get_radcn`, `dzero`),
//! `src/xtb/hamiltonian.F90` (`build_SDQH0`), `src/xtb/data.f90` (the radii).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Mat;

use super::hamiltonian::{diff, dot};
use super::hessian::{add_pair, CnTerms};
use super::params::{Gfn2Element, AES_CN_EXP, AES_CN_SHIFT, AES_DAMP3, AES_DAMP5, AES_RMAX};
use crate::math::ad::{eval_value_grad_hessian, eval_vector_and_jacobian, Dual, HyperDual, Scalar};
use crate::pes::native::gfn0::basis::{fill_tables, Basis, Tables, MAX_POWER, OVERLAP_SCREEN};

/// The Cartesian axes of the packed components xx, xy, yy, xz, yz, zz.
pub const QUAD_AXES: [(usize, usize); 6] = [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)];
/// The weights of the packed components in a full contraction (off-diagonal ones twice).
pub const QUAD_WEIGHT: [f64; 6] = [1.0, 2.0, 1.0, 2.0, 2.0, 1.0];

/// The raised powers of the nine moments: the dipole components x, y, z, then the second
/// moments xx, xy, yy, xz, yz, zz.
const RAISE: [[usize; 3]; 9] = [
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

/// The traceless quadrupole `(3 m - tr(m)) / 2` of packed Cartesian second moments `m`. The
/// map is symmetric, so it also turns the weights of traceless components into those of the
/// Cartesian moments.
pub fn traceless(m: [f64; 6]) -> [f64; 6] {
    let tr = 0.5 * (m[0] + m[2] + m[5]);
    [
        1.5 * m[0] - tr,
        1.5 * m[1],
        1.5 * m[2] - tr,
        1.5 * m[3],
        1.5 * m[4],
        1.5 * m[5] - tr,
    ]
}

/// The multipole integrals of a basis: entry `(nu, mu)` of `dipole[k]` is
/// `<mu| r_k - R_k |nu>` and of `quadrupole[c]` the traceless component `c` about the atom of
/// the orbital `mu` (the column).
#[derive(Debug, Clone)]
pub struct MomentIntegrals {
    /// Dipole integrals.
    pub dipole: [Mat<f64>; 3],
    /// Traceless quadrupole integrals (packed).
    pub quadrupole: [Mat<f64>; 6],
}

/// The nine moments of a shell pair (row-major `nao_a x nao_b`): `[k][row * nb + col]`, the
/// dipoles then the Cartesian second moments, about the centre `A` of the first shell
/// (`about_a`) and about the centre `B` of the second (`about_b`).
struct PairMoments {
    about_a: [Vec<f64>; 9],
    about_b: [Vec<f64>; 9],
}

fn primitive_screened(alpha: f64, beta: f64, r2: f64) -> bool {
    alpha * beta / (alpha + beta) * r2 > OVERLAP_SCREEN
}

fn pair_moments(basis: &Basis, a: usize, b: usize, ca: [f64; 3], cb: [f64; 3]) -> PairMoments {
    let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
    let size = sa.nao * sb.nao;
    let mut out = PairMoments {
        about_a: std::array::from_fn(|_| vec![0.0; size]),
        about_b: std::array::from_fn(|_| vec![0.0; size]),
    };
    let mut t: Tables = [[[0.0; MAX_POWER]; MAX_POWER]; 3];
    let d = [ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]];
    let r2 = dot(d, d);
    for pa in &sa.primitives {
        for pb in &sb.primitives {
            if primitive_screened(pa.exponent, pb.exponent, r2) {
                continue;
            }
            fill_tables(sa.l + 2, sb.l + 2, ca, cb, pa.exponent, pb.exponent, &mut t);
            let pre = pa.coefficient * pb.coefficient;
            for row in 0..sa.nao {
                for col in 0..sb.nao {
                    let at = row * sb.nao + col;
                    for ac in &basis.components[sa.first_ao + row] {
                        for bc in &basis.components[sb.first_ao + col] {
                            let c = pre * ac.coefficient * bc.coefficient;
                            let (i, j) = (ac.power, bc.power);
                            for (m, raise) in RAISE.iter().enumerate() {
                                let on_a = t[0][i[0] + raise[0]][j[0]]
                                    * t[1][i[1] + raise[1]][j[1]]
                                    * t[2][i[2] + raise[2]][j[2]];
                                let on_b = t[0][i[0]][j[0] + raise[0]]
                                    * t[1][i[1]][j[1] + raise[1]]
                                    * t[2][i[2]][j[2] + raise[2]];
                                out.about_a[m][at] += c * on_a;
                                out.about_b[m][at] += c * on_b;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// The multipole integrals of the basis at the positions `x` (every one-centre block, and the
/// pairs of atoms that the overlap screening keeps).
pub fn moment_integrals(basis: &Basis, x: &[[f64; 3]]) -> MomentIntegrals {
    let n = basis.len();
    let mut dipole: [Mat<f64>; 3] = std::array::from_fn(|_| Mat::zeros(n, n));
    let mut quadrupole: [Mat<f64>; 6] = std::array::from_fn(|_| Mat::zeros(n, n));
    let ns = basis.shells.len();
    // The blocks of the pairs in parallel, by fixed chunks of the first shell.
    let blocks = super::chunked(ns, |rows| {
        let mut out = Vec::new();
        for a in rows {
            for b in a..ns {
                let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
                if sa.atom != sb.atom {
                    let d = diff(x, sa.atom, sb.atom);
                    if basis.negligible(a, b, dot(d, d)) {
                        continue;
                    }
                }
                out.push((a, b, pair_moments(basis, a, b, x[sa.atom], x[sb.atom])));
            }
        }
        out
    });
    for (a, b, m) in blocks.into_iter().flatten() {
        let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
        for row in 0..sa.nao {
            for col in 0..sb.nao {
                let at = row * sb.nao + col;
                let (mu, nu) = (sa.first_ao + row, sb.first_ao + col);
                let second_a = traceless(std::array::from_fn(|c| m.about_a[3 + c][at]));
                let second_b = traceless(std::array::from_fn(|c| m.about_b[3 + c][at]));
                for (k, d) in dipole.iter_mut().enumerate() {
                    // About the atom of mu (column mu), and about the atom of nu.
                    d[(nu, mu)] = m.about_a[k][at];
                    d[(mu, nu)] = m.about_b[k][at];
                }
                for c in 0..6 {
                    quadrupole[c][(nu, mu)] = second_a[c];
                    quadrupole[c][(mu, nu)] = second_b[c];
                }
            }
        }
    }
    MomentIntegrals { dipole, quadrupole }
}

/// The weights of the moment integrals of one pair of orbitals (`mu` on A, `nu` on B): of the
/// dipoles and of the Cartesian second moments about A, and about B.
#[derive(Debug, Clone, Copy, Default)]
pub struct MomentWeights {
    /// About A: the dipoles x, y, z, then the second moments xx, xy, yy, xz, yz, zz.
    pub about_a: [f64; 9],
    /// About B.
    pub about_b: [f64; 9],
}

/// `sum_(mu nu) w_mu nu . d(moments_mu nu) / d R_A` of the shell pair `a` (atom A), `b`
/// (atom B != A), with `weights` row-major over the orbitals of `a` and `b`. The derivative in
/// `R_B` is the negative.
pub fn pair_moment_gradient(
    basis: &Basis,
    a: usize,
    b: usize,
    ca: [f64; 3],
    cb: [f64; 3],
    weights: &[MomentWeights],
) -> [f64; 3] {
    let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
    let mut grad = [0.0; 3];
    let mut t: Tables = [[[0.0; MAX_POWER]; MAX_POWER]; 3];
    let d = [ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]];
    let r2 = dot(d, d);
    for pa in &sa.primitives {
        for pb in &sb.primitives {
            if primitive_screened(pa.exponent, pb.exponent, r2) {
                continue;
            }
            fill_tables(sa.l + 2, sb.l + 2, ca, cb, pa.exponent, pb.exponent, &mut t);
            let (two_a, two_b) = (2.0 * pa.exponent, 2.0 * pb.exponent);
            let pre = pa.coefficient * pb.coefficient;
            for row in 0..sa.nao {
                for col in 0..sb.nao {
                    let w = &weights[row * sb.nao + col];
                    let mut g = [0.0; 3];
                    for ac in &basis.components[sa.first_ao + row] {
                        for bc in &basis.components[sb.first_ao + col] {
                            let c = ac.coefficient * bc.coefficient;
                            let (i, j) = (ac.power, bc.power);
                            // The one-dimensional factor of `axis` with the powers raised by
                            // `ea` on A and `eb` on B, and its derivatives in the centres.
                            let value = |axis: usize, ea: usize, eb: usize| {
                                t[axis][i[axis] + ea][j[axis] + eb]
                            };
                            let by_b = |axis: usize, ea: usize| {
                                let (ii, jj) = (i[axis] + ea, j[axis]);
                                let mut v = two_b * t[axis][ii][jj + 1];
                                if jj > 0 {
                                    v -= jj as f64 * t[axis][ii][jj - 1];
                                }
                                v
                            };
                            let by_a = |axis: usize, eb: usize| {
                                let (ii, jj) = (i[axis], j[axis] + eb);
                                let mut v = two_a * t[axis][ii + 1][jj];
                                if ii > 0 {
                                    v -= ii as f64 * t[axis][ii - 1][jj];
                                }
                                v
                            };
                            for (m, raise) in RAISE.iter().enumerate() {
                                let (wa, wb) = (w.about_a[m], w.about_b[m]);
                                if wa == 0.0 && wb == 0.0 {
                                    continue;
                                }
                                for k in 0..3 {
                                    let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
                                    // About A: d/dR_A = -d/dR_B.
                                    let da = -by_b(k, raise[k])
                                        * value(k1, raise[k1], 0)
                                        * value(k2, raise[k2], 0);
                                    let db = by_a(k, raise[k])
                                        * value(k1, 0, raise[k1])
                                        * value(k2, 0, raise[k2]);
                                    g[k] += c * (wa * da + wb * db);
                                }
                            }
                        }
                    }
                    for k in 0..3 {
                        grad[k] += pre * g[k];
                    }
                }
            }
        }
    }
    grad
}

/// The one-dimensional factor of a moment along one axis and its first and second
/// derivatives in the centre of one Gaussian: with the power `i` on the centre that moves
/// (exponent `two_e / 2`) and the other index fixed, `t(i)` read from `at`.
fn moved(at: impl Fn(usize) -> f64, i: usize, two_e: f64) -> (f64, f64, f64) {
    let value = at(i);
    let mut first = two_e * at(i + 1);
    let mut second = two_e * two_e * at(i + 2) - two_e * (2 * i + 1) as f64 * at(i);
    if i > 0 {
        first -= i as f64 * at(i - 1);
    }
    if i > 1 {
        second += (i * (i - 1)) as f64 * at(i - 2);
    }
    (value, first, second)
}

/// The first derivatives in `R_A` of the nine moments of the shell pair `a` (atom A), `b`
/// (atom B != A), per pair of orbitals (row-major over the orbitals of `a` and `b`): entries
/// `0..9` about A, `9..18` about B (the dipoles x, y, z, then the Cartesian second moments xx,
/// xy, yy, xz, yz, zz). The derivatives in `R_B` are the negatives.
pub fn pair_moment_derivatives(
    basis: &Basis,
    a: usize,
    b: usize,
    ca: [f64; 3],
    cb: [f64; 3],
) -> Vec<[[f64; 3]; 18]> {
    let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
    let mut out = vec![[[0.0; 3]; 18]; sa.nao * sb.nao];
    let mut t: Tables = [[[0.0; MAX_POWER]; MAX_POWER]; 3];
    let d = [ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]];
    let r2 = dot(d, d);
    for pa in &sa.primitives {
        for pb in &sb.primitives {
            if primitive_screened(pa.exponent, pb.exponent, r2) {
                continue;
            }
            fill_tables(sa.l + 2, sb.l + 2, ca, cb, pa.exponent, pb.exponent, &mut t);
            let (two_a, two_b) = (2.0 * pa.exponent, 2.0 * pb.exponent);
            let pre = pa.coefficient * pb.coefficient;
            for row in 0..sa.nao {
                for col in 0..sb.nao {
                    let o = &mut out[row * sb.nao + col];
                    for ac in &basis.components[sa.first_ao + row] {
                        for bc in &basis.components[sb.first_ao + col] {
                            let c = pre * ac.coefficient * bc.coefficient;
                            let (i, j) = (ac.power, bc.power);
                            for (m, raise) in RAISE.iter().enumerate() {
                                // About A: B moves, d/dR_A = -d/dR_B.
                                let fa: [(f64, f64, f64); 3] = std::array::from_fn(|k| {
                                    let ii = i[k] + raise[k];
                                    moved(|jj| t[k][ii][jj], j[k], two_b)
                                });
                                // About B: A moves.
                                let fb: [(f64, f64, f64); 3] = std::array::from_fn(|k| {
                                    let jj = j[k] + raise[k];
                                    moved(|ii| t[k][ii][jj], i[k], two_a)
                                });
                                for k in 0..3 {
                                    let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
                                    o[m][k] -= c * fa[k].1 * fa[k1].0 * fa[k2].0;
                                    o[9 + m][k] += c * fb[k].1 * fb[k1].0 * fb[k2].0;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// `sum_(mu nu) w_mu nu . d2(moments_mu nu) / d R_A d R_A` of the shell pair `a` (atom A), `b`
/// (atom B != A), with `weights` as in [`pair_moment_gradient`]. The blocks in `R_B` follow
/// from translation: `d2/dR_B2 = d2/dR_A2 = -d2/dR_A dR_B`.
pub fn pair_moment_hessian(
    basis: &Basis,
    a: usize,
    b: usize,
    ca: [f64; 3],
    cb: [f64; 3],
    weights: &[MomentWeights],
) -> [[f64; 3]; 3] {
    let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
    let mut hess = [[0.0; 3]; 3];
    let mut t: Tables = [[[0.0; MAX_POWER]; MAX_POWER]; 3];
    let d = [ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2]];
    let r2 = dot(d, d);
    // The second derivatives of a product of three one-dimensional factors.
    let product = |f: &[(f64, f64, f64); 3], out: &mut [[f64; 3]; 3], scale: f64| {
        for p in 0..3 {
            for q in 0..3 {
                let v = if p == q {
                    let (o1, o2) = ((p + 1) % 3, (p + 2) % 3);
                    f[p].2 * f[o1].0 * f[o2].0
                } else {
                    f[p].1 * f[q].1 * f[3 - p - q].0
                };
                out[p][q] += scale * v;
            }
        }
    };
    for pa in &sa.primitives {
        for pb in &sb.primitives {
            if primitive_screened(pa.exponent, pb.exponent, r2) {
                continue;
            }
            fill_tables(sa.l + 2, sb.l + 2, ca, cb, pa.exponent, pb.exponent, &mut t);
            let (two_a, two_b) = (2.0 * pa.exponent, 2.0 * pb.exponent);
            let pre = pa.coefficient * pb.coefficient;
            for row in 0..sa.nao {
                for col in 0..sb.nao {
                    let w = &weights[row * sb.nao + col];
                    let mut h = [[0.0; 3]; 3];
                    for ac in &basis.components[sa.first_ao + row] {
                        for bc in &basis.components[sb.first_ao + col] {
                            let c = ac.coefficient * bc.coefficient;
                            let (i, j) = (ac.power, bc.power);
                            for (m, raise) in RAISE.iter().enumerate() {
                                let (wa, wb) = (w.about_a[m], w.about_b[m]);
                                if wa != 0.0 {
                                    // About A: two derivatives in R_B, the signs cancel.
                                    let fa: [(f64, f64, f64); 3] = std::array::from_fn(|k| {
                                        let ii = i[k] + raise[k];
                                        moved(|jj| t[k][ii][jj], j[k], two_b)
                                    });
                                    product(&fa, &mut h, c * wa);
                                }
                                if wb != 0.0 {
                                    let fb: [(f64, f64, f64); 3] = std::array::from_fn(|k| {
                                        let jj = j[k] + raise[k];
                                        moved(|ii| t[k][ii][jj], i[k], two_a)
                                    });
                                    product(&fb, &mut h, c * wb);
                                }
                            }
                        }
                    }
                    for p in 0..3 {
                        for q in 0..3 {
                            hess[p][q] += pre * h[p][q];
                        }
                    }
                }
            }
        }
    }
    hess
}

/// The atomic multipoles of a density: charges, dipoles, traceless quadrupoles (packed).
#[derive(Debug, Clone, PartialEq)]
pub struct Multipoles {
    /// Atomic charges.
    pub charge: Vec<f64>,
    /// Atomic dipoles.
    pub dipole: Vec<[f64; 3]>,
    /// Atomic quadrupoles.
    pub quadrupole: Vec<[f64; 6]>,
}

/// The derivatives of the energy in the atomic multipoles.
#[derive(Debug, Clone, PartialEq)]
pub struct MultipolePotential {
    /// In the charges.
    pub charge: Vec<f64>,
    /// In the dipoles.
    pub dipole: Vec<[f64; 3]>,
    /// In the packed traceless quadrupoles.
    pub quadrupole: Vec<[f64; 6]>,
}

/// One pair of atoms `(i, j)`, `j < i`: `r = R_j - R_i`, the damped kernels `f3`, `f5`, their
/// derivatives in `|r|` and in `R_ij`.
#[derive(Debug, Clone, Copy)]
struct Pair {
    i: usize,
    j: usize,
    r: [f64; 3],
    f3: f64,
    f5: f64,
    df3_dr: f64,
    df5_dr: f64,
    df3_drad: f64,
    df5_drad: f64,
}

/// `|r|^-n / (1 + 6 (r0 / |r|)^a)` and its derivatives in `|r|` and in `r0`.
fn damped(n: i32, a: f64, r: f64, r0: f64) -> (f64, f64, f64) {
    let u = 6.0 * (r0 / r).powf(a);
    let damp = 1.0 / (1.0 + u);
    let rn = r.powi(-n);
    let f = damp * rn;
    let ddamp_dr = damp * damp * a * u / r;
    let ddamp_dr0 = -damp * damp * a * u / r0;
    (f, -f64::from(n) * f / r + ddamp_dr * rn, ddamp_dr0 * rn)
}

/// The anisotropic electrostatics and exchange-correlation of a structure.
#[derive(Debug, Clone)]
pub struct Aes {
    /// The multipole radii.
    pub radius: Vec<f64>,
    /// Their derivatives in the coordination numbers.
    pub dradius: Vec<f64>,
    /// The radii `R0_A` and coordination numbers `N_A` of the elements.
    rad0: Vec<f64>,
    vcn: Vec<f64>,
    dip_kernel: Vec<f64>,
    quad_kernel: Vec<f64>,
    pairs: Vec<Pair>,
}

impl Aes {
    /// The kernels of the atoms `el` at `x` with the coordination numbers `cn`.
    pub fn new(el: &[&Gfn2Element], x: &[[f64; 3]], cn: &[f64]) -> Self {
        let n = x.len();
        let mut radius = vec![0.0; n];
        let mut dradius = vec![0.0; n];
        for i in 0..n {
            let e = el[i];
            let t = cn[i] - e.mp_vcn - AES_CN_SHIFT;
            // The exponent is at most 4 (N + 1.2) < 30: no overflow.
            let ex = (-AES_CN_EXP * t).exp();
            radius[i] = e.mp_rad + (AES_RMAX - e.mp_rad) / (1.0 + ex);
            dradius[i] = (AES_RMAX - e.mp_rad) * AES_CN_EXP * ex / ((1.0 + ex) * (1.0 + ex));
        }
        let mut pairs = Vec::with_capacity(n * n.saturating_sub(1) / 2);
        for i in 0..n {
            for j in 0..i {
                let r = diff(x, j, i);
                let dist = dot(r, r).sqrt();
                let r0 = 0.5 * (radius[i] + radius[j]);
                let (f3, df3_dr, df3_drad) = damped(3, AES_DAMP3, dist, r0);
                let (f5, df5_dr, df5_drad) = damped(5, AES_DAMP5, dist, r0);
                pairs.push(Pair {
                    i,
                    j,
                    r,
                    f3,
                    f5,
                    df3_dr,
                    df5_dr,
                    df3_drad,
                    df5_drad,
                });
            }
        }
        Self {
            radius,
            dradius,
            rad0: el.iter().map(|e| e.mp_rad).collect(),
            vcn: el.iter().map(|e| e.mp_vcn).collect(),
            dip_kernel: el.iter().map(|e| e.dip_kernel).collect(),
            quad_kernel: el.iter().map(|e| e.quad_kernel).collect(),
            pairs,
        }
    }

    /// The electrostatic energy (`E_AES`) and the exchange-correlation energy (`E_AXC`) of the
    /// multipoles `m`.
    pub fn energy(&self, m: &Multipoles) -> (f64, f64) {
        let mut aes = 0.0;
        for p in &self.pairs {
            let (ed, eqq) = pair_terms(p, m);
            aes += p.f3 * ed + p.f5 * eqq;
        }
        let mut axc = 0.0;
        for i in 0..m.charge.len() {
            let d = m.dipole[i];
            let q = m.quadrupole[i];
            axc += self.dip_kernel[i] * dot(d, d)
                + self.quad_kernel[i] * (0..6).map(|c| QUAD_WEIGHT[c] * q[c] * q[c]).sum::<f64>();
        }
        (aes, axc)
    }

    /// The derivatives of `E_AES + E_AXC` in the multipoles `m`.
    pub fn potential(&self, m: &Multipoles) -> MultipolePotential {
        let n = m.charge.len();
        let mut vs = vec![0.0; n];
        let mut vd = vec![[0.0; 3]; n];
        let mut vq = vec![[0.0; 6]; n];
        for p in &self.pairs {
            let (i, j, r) = (p.i, p.j, p.r);
            let r2 = dot(r, r);
            let rr: [f64; 6] = std::array::from_fn(|c| {
                let (a, b) = QUAD_AXES[c];
                QUAD_WEIGHT[c] * r[a] * r[b]
            });
            let (di, dj) = (m.dipole[i], m.dipole[j]);
            let (qi, qj) = (m.quadrupole[i], m.quadrupole[j]);
            let (dir, djr) = (dot(di, r), dot(dj, r));
            let qrr_i: f64 = (0..6).map(|c| qi[c] * rr[c]).sum();
            let qrr_j: f64 = (0..6).map(|c| qj[c] * rr[c]).sum();
            vs[i] += -p.f3 * djr + p.f5 * qrr_j;
            vs[j] += p.f3 * dir + p.f5 * qrr_i;
            for k in 0..3 {
                vd[i][k] += p.f3 * m.charge[j] * r[k] + p.f5 * (dj[k] * r2 - 3.0 * r[k] * djr);
                vd[j][k] += -p.f3 * m.charge[i] * r[k] + p.f5 * (di[k] * r2 - 3.0 * r[k] * dir);
            }
            for c in 0..6 {
                vq[i][c] += p.f5 * m.charge[j] * rr[c];
                vq[j][c] += p.f5 * m.charge[i] * rr[c];
            }
        }
        for i in 0..n {
            for (v, d) in vd[i].iter_mut().zip(m.dipole[i]) {
                *v += 2.0 * self.dip_kernel[i] * d;
            }
            for c in 0..6 {
                vq[i][c] += 2.0 * self.quad_kernel[i] * QUAD_WEIGHT[c] * m.quadrupole[i][c];
            }
        }
        MultipolePotential {
            charge: vs,
            dipole: vd,
            quadrupole: vq,
        }
    }

    /// The gradient of `E_AES` at fixed multipoles `m` (added to `grad`, flat 3N), and its
    /// derivatives in the coordination numbers through the radii (added to `de_dcn`).
    pub fn gradient(&self, m: &Multipoles, grad: &mut [f64], de_dcn: &mut [f64]) {
        for p in &self.pairs {
            let (i, j, r) = (p.i, p.j, p.r);
            let dist = dot(r, r).sqrt();
            let (ed, eqq) = pair_terms(p, m);
            let (qa, qb) = (m.charge[i], m.charge[j]);
            let (di, dj) = (m.dipole[i], m.dipole[j]);
            let (dir, djr) = (dot(di, r), dot(dj, r));
            // `Theta r` of the full matrices of both quadrupoles, weighted by the charges.
            let theta_r = |q: &[f64; 6]| -> [f64; 3] {
                [
                    q[0] * r[0] + q[1] * r[1] + q[3] * r[2],
                    q[1] * r[0] + q[2] * r[1] + q[4] * r[2],
                    q[3] * r[0] + q[4] * r[1] + q[5] * r[2],
                ]
            };
            let (ti, tj) = (theta_r(&m.quadrupole[i]), theta_r(&m.quadrupole[j]));
            let dd = dot(di, dj);
            let radial = (p.df3_dr * ed + p.df5_dr * eqq) / dist;
            let mut g = [0.0; 3];
            for k in 0..3 {
                g[k] = p.f3 * (qb * di[k] - qa * dj[k])
                    + p.f5
                        * (2.0 * (qb * ti[k] + qa * tj[k]) + 2.0 * dd * r[k]
                            - 3.0 * djr * di[k]
                            - 3.0 * dir * dj[k])
                    + radial * r[k];
            }
            // r = R_j - R_i.
            for k in 0..3 {
                grad[3 * j + k] += g[k];
                grad[3 * i + k] -= g[k];
            }
            let de_drad = 0.5 * (p.df3_drad * ed + p.df5_drad * eqq);
            de_dcn[i] += de_drad * self.dradius[i];
            de_dcn[j] += de_drad * self.dradius[j];
        }
    }

    /// The second derivatives of `E_AES + E_AXC` in the atomic multipoles (it is quadratic in
    /// them), in the order of the atomic multipoles of the analytic Hessian: the charges (`n`),
    /// the dipoles (`3 n`), the packed quadrupoles (`6 n`).
    pub fn kernel(&self) -> Mat<f64> {
        let n = self.radius.len();
        let mut k = Mat::<f64>::zeros(10 * n, 10 * n);
        let (dip, quad) = (
            |a: usize, c: usize| n + 3 * a + c,
            |a: usize, c: usize| 4 * n + 6 * a + c,
        );
        let put = |k: &mut Mat<f64>, r: usize, c: usize, v: f64| {
            k[(r, c)] += v;
            k[(c, r)] += v;
        };
        for p in &self.pairs {
            let (i, j, r) = (p.i, p.j, p.r);
            let r2 = dot(r, r);
            for a in 0..3 {
                put(&mut k, j, dip(i, a), p.f3 * r[a]);
                put(&mut k, i, dip(j, a), -p.f3 * r[a]);
                for b in 0..3 {
                    let delta = if a == b { r2 } else { 0.0 };
                    put(
                        &mut k,
                        dip(i, a),
                        dip(j, b),
                        p.f5 * (delta - 3.0 * r[a] * r[b]),
                    );
                }
            }
            for c in 0..6 {
                let (a, b) = QUAD_AXES[c];
                let rr = p.f5 * QUAD_WEIGHT[c] * r[a] * r[b];
                put(&mut k, j, quad(i, c), rr);
                put(&mut k, i, quad(j, c), rr);
            }
        }
        for a in 0..n {
            for c in 0..3 {
                k[(dip(a, c), dip(a, c))] += 2.0 * self.dip_kernel[a];
            }
            for c in 0..6 {
                k[(quad(a, c), quad(a, c))] += 2.0 * self.quad_kernel[a] * QUAD_WEIGHT[c];
            }
        }
        k
    }

    /// The second derivatives of `E_AES` at fixed multipoles `m` with the coordination numbers
    /// `cn` of the radii: in the positions directly (added to `h`), through the coordination
    /// numbers (added to `terms`), and of its potentials in the multipoles (the rows of the
    /// atomic multipoles of [`Self::kernel`]): in the positions directly (added to `u`,
    /// `10 n x 3 n`) and in the coordination numbers (added to `uc`, `10 n x n`). Forward
    /// automatic differentiation pair by pair, in the separation `R_j - R_i` and the two
    /// coordination numbers.
    pub fn second_derivatives(
        &self,
        m: &Multipoles,
        cn: &[f64],
        h: &mut Mat<f64>,
        terms: &mut CnTerms,
        u: &mut Mat<f64>,
        uc: &mut Mat<f64>,
    ) {
        let n = cn.len();
        let parts = super::chunked(self.pairs.len(), |range| {
            range
                .map(|k| self.pair_second(k, m, cn))
                .collect::<Vec<_>>()
        });
        for s in parts.into_iter().flatten() {
            let (i, j) = (s.i, s.j);
            let block: [[f64; 3]; 3] =
                std::array::from_fn(|a| std::array::from_fn(|b| s.hess[a][b]));
            add_pair(h, j, i, &block);
            for k in 0..3 {
                for (slot, atom) in [(3, i), (4, j)] {
                    terms.xc[(3 * j + k, atom)] += s.hess[k][slot];
                    terms.xc[(3 * i + k, atom)] -= s.hess[k][slot];
                }
            }
            for (sa, a) in [(3, i), (4, j)] {
                terms.c[a] += s.grad[sa];
                for (sb, b) in [(3, i), (4, j)] {
                    terms.cc[(a, b)] += s.hess[sa][sb];
                }
            }
            // The rows of the twenty potentials of the pair.
            let row = |o: usize| -> usize {
                match o {
                    0 => i,
                    1 => j,
                    2..=4 => n + 3 * i + (o - 2),
                    5..=7 => n + 3 * j + (o - 5),
                    8..=13 => 4 * n + 6 * i + (o - 8),
                    _ => 4 * n + 6 * j + (o - 14),
                }
            };
            for o in 0..PAIR_POTENTIALS {
                let r = row(o);
                for k in 0..3 {
                    u[(r, 3 * j + k)] += s.jac[o][k];
                    u[(r, 3 * i + k)] -= s.jac[o][k];
                }
                uc[(r, i)] += s.jac[o][3];
                uc[(r, j)] += s.jac[o][4];
            }
        }
    }

    /// The derivatives of the pair `k` in `(R_j - R_i, CN_i, CN_j)` at fixed multipoles.
    fn pair_second(&self, k: usize, m: &Multipoles, cn: &[f64]) -> PairSecond {
        let p = &self.pairs[k];
        let (i, j) = (p.i, p.j);
        let (mi, mj) = (Moments::of(m, i), Moments::of(m, j));
        let (ri, rj) = ((self.rad0[i], self.vcn[i]), (self.rad0[j], self.vcn[j]));
        let x0 = [p.r[0], p.r[1], p.r[2], cn[i], cn[j]];
        let (_, g, hh) = eval_value_grad_hessian(&x0, None, |v: &[HyperDual]| {
            let r0 = (radius_of(ri, v[3]) + radius_of(rj, v[4])) * HyperDual::from_f64(0.5);
            pair_energy([v[0], v[1], v[2]], r0, &mi, &mj)
        });
        let (_, jac) = eval_vector_and_jacobian(&x0, PAIR_POTENTIALS, |v, out| {
            let r0 = (radius_of(ri, v[3]) + radius_of(rj, v[4])) * Dual::from_f64(0.5);
            pair_potentials([v[0], v[1], v[2]], r0, &mi, &mj, out);
        });
        PairSecond {
            i,
            j,
            grad: std::array::from_fn(|a| g[a]),
            hess: std::array::from_fn(|a| std::array::from_fn(|b| hh[(a, b)])),
            jac: std::array::from_fn(|o| std::array::from_fn(|a| jac[(o, a)])),
        }
    }
}

/// The potentials of one pair: of the charges of `i` and `j`, of their dipoles, and of their
/// quadrupoles.
const PAIR_POTENTIALS: usize = 20;

/// The derivatives of one pair of [`Aes::second_derivatives`] in `(R_j - R_i, CN_i, CN_j)`.
struct PairSecond {
    i: usize,
    j: usize,
    grad: [f64; 5],
    hess: [[f64; 5]; 5],
    jac: [[f64; 5]; PAIR_POTENTIALS],
}

/// The multipoles of one atom.
#[derive(Debug, Clone, Copy)]
struct Moments {
    q: f64,
    d: [f64; 3],
    t: [f64; 6],
}

impl Moments {
    fn of(m: &Multipoles, a: usize) -> Self {
        Self {
            q: m.charge[a],
            d: m.dipole[a],
            t: m.quadrupole[a],
        }
    }
}

/// The multipole radius `R0 + (5 - R0) / (1 + exp(-4 (CN - N - 1.2)))` of an element
/// `(R0, N)` at the coordination number `cn`.
fn radius_of<T: Scalar>(element: (f64, f64), cn: T) -> T {
    let (rad0, vcn) = element;
    let t = cn - T::from_f64(vcn + AES_CN_SHIFT);
    T::from_f64(rad0)
        + T::from_f64(AES_RMAX - rad0) / (T::one() + (-(T::from_f64(AES_CN_EXP) * t)).exp())
}

/// `sum_c w_c Theta_c r_a r_b` (the full contraction `Theta : r r`).
fn contract_rr<T: Scalar>(t: &[f64; 6], r: [T; 3]) -> T {
    let mut s = T::zero();
    for c in 0..6 {
        let (a, b) = QUAD_AXES[c];
        s += T::from_f64(QUAD_WEIGHT[c] * t[c]) * r[a] * r[b];
    }
    s
}

/// The damped kernels `f3`, `f5` at the separation `r` and the radius `r0` of the pair.
fn kernels<T: Scalar>(r: [T; 3], r0: T) -> (T, T, T) {
    let dist = T::norm3(r);
    let one = T::one();
    let six = T::from_f64(6.0);
    let ratio = r0 / dist;
    let f3 = one / ((one + six * ratio.powf(AES_DAMP3)) * dist.powi(3));
    let f5 = one / ((one + six * ratio.powf(AES_DAMP5)) * dist.powi(5));
    (f3, f5, T::dot3(r, r))
}

/// The energy of one pair as in [`Aes::energy`] (`r = R_j - R_i`).
fn pair_energy<T: Scalar>(r: [T; 3], r0: T, mi: &Moments, mj: &Moments) -> T {
    let (f3, f5, r2) = kernels(r, r0);
    let c = |v: f64| T::from_f64(v);
    let lift = |d: [f64; 3]| [c(d[0]), c(d[1]), c(d[2])];
    let (di, dj) = (lift(mi.d), lift(mj.d));
    let (dir, djr) = (T::dot3(di, r), T::dot3(dj, r));
    let ed = c(mj.q) * dir - c(mi.q) * djr;
    let eqq =
        c(mj.q) * contract_rr(&mi.t, r) + c(mi.q) * contract_rr(&mj.t, r) + r2 * c(dot(mi.d, mj.d))
            - c(3.0) * dir * djr;
    f3 * ed + f5 * eqq
}

/// The derivatives of [`pair_energy`] in the multipoles of the pair, as in [`Aes::potential`]:
/// the charge of `i`, of `j`, the dipole of `i`, of `j`, the quadrupole of `i`, of `j`.
fn pair_potentials<T: Scalar>(r: [T; 3], r0: T, mi: &Moments, mj: &Moments, out: &mut [T]) {
    let (f3, f5, r2) = kernels(r, r0);
    let c = |v: f64| T::from_f64(v);
    let lift = |d: [f64; 3]| [c(d[0]), c(d[1]), c(d[2])];
    let (di, dj) = (lift(mi.d), lift(mj.d));
    let (dir, djr) = (T::dot3(di, r), T::dot3(dj, r));
    out[0] = -f3 * djr + f5 * contract_rr(&mj.t, r);
    out[1] = f3 * dir + f5 * contract_rr(&mi.t, r);
    for k in 0..3 {
        out[2 + k] = f3 * c(mj.q) * r[k] + f5 * (dj[k] * r2 - c(3.0) * r[k] * djr);
        out[5 + k] = -f3 * c(mi.q) * r[k] + f5 * (di[k] * r2 - c(3.0) * r[k] * dir);
    }
    for cc in 0..6 {
        let (a, b) = QUAD_AXES[cc];
        let rr = c(QUAD_WEIGHT[cc]) * r[a] * r[b];
        out[8 + cc] = f5 * c(mj.q) * rr;
        out[14 + cc] = f5 * c(mi.q) * rr;
    }
}

/// The terms of `f3` and of `f5` of a pair: `q_j mu_i . r - q_i mu_j . r` and
/// `q_j Theta_i : r r + q_i Theta_j : r r + |r|^2 mu_i . mu_j - 3 (mu_i . r)(mu_j . r)`.
fn pair_terms(p: &Pair, m: &Multipoles) -> (f64, f64) {
    let (i, j, r) = (p.i, p.j, p.r);
    let (di, dj) = (m.dipole[i], m.dipole[j]);
    let (qi, qj) = (m.quadrupole[i], m.quadrupole[j]);
    let mut qrr_i = 0.0;
    let mut qrr_j = 0.0;
    for c in 0..6 {
        let (a, b) = QUAD_AXES[c];
        let w = QUAD_WEIGHT[c] * r[a] * r[b];
        qrr_i += qi[c] * w;
        qrr_j += qj[c] * w;
    }
    let ed = m.charge[j] * dot(di, r) - m.charge[i] * dot(dj, r);
    let eqq = m.charge[j] * qrr_i + m.charge[i] * qrr_j + dot(r, r) * dot(di, dj)
        - 3.0 * dot(di, r) * dot(dj, r);
    (ed, eqq)
}
