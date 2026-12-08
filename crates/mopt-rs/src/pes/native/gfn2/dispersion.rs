//! The self-consistent D4 dispersion of GFN2-xTB (C. Bannwarth, S. Ehlert, S. Grimme,
//! J. Chem. Theory Comput. 2019, 15, 1652, DOI 10.1021/acs.jctc.8b01176; DFT-D4:
//! E. Caldeweyher, S. Ehlert, A. Hansen, H. Neugebauer, S. Spicher, C. Bannwarth, S. Grimme,
//! J. Chem. Phys. 2019, 150, 154122).
//!
//! - Two-body: `E2 = -sum_(A<B) C6_AB(CN, q) (s6 / (r^6 + R0^6) + s8 3 Q_A Q_B / (r^8 +
//!   R0^8))`, `R0 = a1 sqrt(3 Q_A Q_B) + a2` (s6 = 1, s8 = 2.7, a1 = 0.52, a2 = 5 Bohr), with
//!   the C6 coefficients of mopt-rs's D4 model ([`crate::pes::dispersion::d4`]) at the
//!   covalent coordination numbers and at the Mulliken charges `q` of the SCC, whose
//!   reference systems carry GFN2-xTB's own charges (xtb `refq`, `refh`). The energy enters
//!   the SCC: its derivatives in the charges are a potential of the atoms.
//! - Three-body: the Axilrod-Teller-Muto term at zero charges with s9 = 5 and the zero damping
//!   `1 / (1 + 6 (R0_AB R0_AC R0_BC / (r_AB r_AC r_BC))^(16/3))`.
//!
//! Pairs within 50 Bohr, triples with every side within 25 Bohr, coordination numbers within
//! 25 Bohr (tblite's cutoffs). The gradient at fixed charges is analytic (the coordination
//! numbers included); the response of the charges is not needed, the energy being variational
//! in them.
//!
//! xtb: `src/disp/dftd4.F90` (`newD4Model` with `p_refq_gfn2xtb`, `edisp_scc`, `disppot`,
//! `d4_gradient`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Mat;

use super::hamiltonian::{diff, dot};
use super::hessian::{add_pair, radial, CnTerms};
use super::params::{
    D4_A1, D4_A2, D4_ALP, D4_CN_CUTOFF, D4_CUTOFF, D4_REF_H_GFN2, D4_REF_Q_GFN2, D4_S6, D4_S8,
    D4_S9, D4_THREE_BODY_CUTOFF,
};
use crate::error::MoptResult;
use crate::math::ad::{eval_value_grad_hessian, HyperDual, Scalar};
use crate::pes::dispersion::d4::{covalent_coordination, C6Second, D4Model};

/// One pair of atoms within the cutoff: `(i, j)`, `j < i`, `d = R_i - R_j`, the damping of the
/// two-body term and its derivative in the distance.
#[derive(Debug, Clone, Copy)]
struct Pair {
    i: usize,
    j: usize,
    d: [f64; 3],
    damp: f64,
    ddamp: f64,
}

/// The self-consistent D4 dispersion of a structure.
#[derive(Debug, Clone)]
pub struct SelfConsistentD4 {
    model: D4Model,
    cn: Vec<f64>,
    cn_pairs: Vec<(usize, usize, [f64; 3])>,
    pairs: Vec<Pair>,
}

impl SelfConsistentD4 {
    /// The dispersion of the atoms `z` at `x` (Bohr).
    pub fn new(z: &[u8], x: &[[f64; 3]]) -> MoptResult<Self> {
        let model = D4Model::with_reference_charges(z, &D4_REF_Q_GFN2, &D4_REF_H_GFN2)?;
        let (cn, cn_pairs) = covalent_coordination(z, x, D4_CN_CUTOFF)?;
        let n = x.len();
        let mut pairs = Vec::new();
        for i in 0..n {
            for j in 0..i {
                let d = diff(x, i, j);
                let r2 = dot(d, d);
                if r2 > D4_CUTOFF * D4_CUTOFF {
                    continue;
                }
                let r = r2.sqrt();
                let rr = 3.0 * model.q4(i) * model.q4(j);
                let r0 = D4_A1 * rr.sqrt() + D4_A2;
                let (r6, r8) = (r2 * r2 * r2, r2 * r2 * r2 * r2);
                let (t6, t8) = (1.0 / (r6 + r0.powi(6)), 1.0 / (r8 + r0.powi(8)));
                let damp = D4_S6 * t6 + D4_S8 * rr * t8;
                let ddamp =
                    -6.0 * D4_S6 * r.powi(5) * t6 * t6 - 8.0 * D4_S8 * rr * r.powi(7) * t8 * t8;
                pairs.push(Pair {
                    i,
                    j,
                    d,
                    damp,
                    ddamp,
                });
            }
        }
        Ok(Self {
            model,
            cn,
            cn_pairs,
            pairs,
        })
    }

    /// The two-body energy at the atomic charges `q` and its derivatives in them.
    pub fn energy_potential(&self, q: &[f64]) -> (f64, Vec<f64>) {
        let n = q.len();
        let c6 = self.model.c6(&self.cn, q);
        let mut energy = 0.0;
        let mut v = vec![0.0; n];
        for p in &self.pairs {
            let c = c6[p.i * n + p.j];
            energy -= c[0] * p.damp;
            v[p.i] -= c[3] * p.damp;
            v[p.j] -= c[4] * p.damp;
        }
        (energy, v)
    }

    /// The gradient of the two-body energy at fixed charges `q` (added to `grad`, flat 3N).
    pub fn gradient(&self, q: &[f64], grad: &mut [f64]) {
        let n = q.len();
        let c6 = self.model.c6(&self.cn, q);
        let mut de_dcn = vec![0.0; n];
        for p in &self.pairs {
            let c = c6[p.i * n + p.j];
            let r = dot(p.d, p.d).sqrt();
            let f = -c[0] * p.ddamp / r;
            for k in 0..3 {
                grad[3 * p.i + k] += f * p.d[k];
                grad[3 * p.j + k] -= f * p.d[k];
            }
            de_dcn[p.i] -= c[1] * p.damp;
            de_dcn[p.j] -= c[2] * p.damp;
        }
        self.contract(&de_dcn, grad);
    }

    /// The three-body energy at zero charges of the atoms at `x`; its gradient is added to
    /// `grad`.
    pub fn three_body(&self, x: &[[f64; 3]], grad: &mut [f64]) -> f64 {
        let n = x.len();
        let c6 = self.model.c6(&self.cn, &vec![0.0; n]);
        let r0: Vec<f64> = (0..n * n)
            .map(|k| {
                let (a, b) = (k / n, k % n);
                D4_A1 * (3.0 * self.model.q4(a) * self.model.q4(b)).sqrt() + D4_A2
            })
            .collect();
        let cut2 = D4_THREE_BODY_CUTOFF * D4_THREE_BODY_CUTOFF;
        let alp3 = D4_ALP / 3.0;
        // The triples `k < j < i` in fixed chunks of `i`, run in parallel and added up in their
        // order.
        let parts = super::chunked(n, |rows| {
            let mut energy = 0.0;
            let mut grad = vec![0.0; 3 * n];
            let mut de_dcn = vec![0.0; n];
            for i in rows {
                self.triples_of(
                    i,
                    x,
                    &c6,
                    &r0,
                    cut2,
                    alp3,
                    &mut energy,
                    &mut grad,
                    &mut de_dcn,
                );
            }
            (energy, grad, de_dcn)
        });
        let mut energy = 0.0;
        let mut de_dcn = vec![0.0; n];
        for (e, g, dc) in parts {
            energy += e;
            for (a, b) in grad.iter_mut().zip(&g) {
                *a += b;
            }
            for (a, b) in de_dcn.iter_mut().zip(&dc) {
                *a += b;
            }
        }
        self.contract(&de_dcn, grad);
        energy
    }

    /// The three-body terms of the triples `k < j < i` of the atom `i`, added to `energy`,
    /// `grad` and `de_dcn`.
    #[allow(clippy::too_many_arguments)]
    fn triples_of(
        &self,
        i: usize,
        x: &[[f64; 3]],
        c6: &[[f64; 5]],
        r0: &[f64],
        cut2: f64,
        alp3: f64,
        energy: &mut f64,
        grad: &mut [f64],
        de_dcn: &mut [f64],
    ) {
        let n = x.len();
        for j in 0..i {
            let dij = diff(x, i, j);
            let a = dot(dij, dij);
            if a > cut2 {
                continue;
            }
            for k in 0..j {
                let dik = diff(x, i, k);
                let djk = diff(x, j, k);
                let (b, c) = (dot(dik, dik), dot(djk, djk));
                if b > cut2 || c > cut2 {
                    continue;
                }
                let (cij, cik, cjk) = (c6[i * n + j], c6[i * n + k], c6[j * n + k]);
                let prod = cij[0] * cik[0] * cjk[0];
                let s = prod.abs().sqrt();
                let r0p = r0[i * n + j] * r0[i * n + k] * r0[j * n + k];
                let r2 = a * b * c;
                let r1 = r2.sqrt();
                let r3 = r2 * r1;
                let r5 = r3 * r2;
                let u = 6.0 * (r0p / r1).powf(alp3);
                let fd = 1.0 / (1.0 + u);
                // N = (a + c - b)(a - c + b)(c + b - a) with a = r_ij^2, b = r_ik^2,
                // c = r_jk^2 (8 r^6 cos(i) cos(j) cos(k) up to the ordering).
                let (p1, p2, p3) = (a + c - b, a - c + b, c + b - a);
                let nn = p1 * p2 * p3;
                let ang = 0.375 * nn / r5 + 1.0 / r3;
                let l = ang * fd;
                *energy += D4_S9 * s * l;
                // dL/da etc.: R2 = a b c, so dR2/da = R2 / a.
                let dn = [
                    p2 * p3 + p1 * p3 - p1 * p2,
                    -p2 * p3 + p1 * p3 + p1 * p2,
                    p2 * p3 - p1 * p3 + p1 * p2,
                ];
                let sides = [a, b, c];
                let mut dl = [0.0; 3];
                for (m, &side) in sides.iter().enumerate() {
                    let dang = 0.375 * dn[m] / r5 - 0.9375 * nn / (r5 * side) - 1.5 / (r3 * side);
                    let dfd = fd * fd * alp3 * 0.5 * u / side;
                    dl[m] = D4_S9 * s * (dang * fd + ang * dfd);
                }
                for q in 0..3 {
                    let (gi, gj, gk) = (
                        2.0 * (dl[0] * dij[q] + dl[1] * dik[q]),
                        2.0 * (-dl[0] * dij[q] + dl[2] * djk[q]),
                        2.0 * (-dl[1] * dik[q] - dl[2] * djk[q]),
                    );
                    grad[3 * i + q] += gi;
                    grad[3 * j + q] += gj;
                    grad[3 * k + q] += gk;
                }
                if prod != 0.0 {
                    // d sqrt|P| / d C6_ab = sqrt|P| / (2 C6_ab).
                    let w = D4_S9 * l * 0.5 * s;
                    let (wij, wik, wjk) = (w / cij[0], w / cik[0], w / cjk[0]);
                    de_dcn[i] += wij * cij[1] + wik * cik[1];
                    de_dcn[j] += wij * cij[2] + wjk * cjk[1];
                    de_dcn[k] += wik * cik[2] + wjk * cjk[2];
                }
            }
        }
    }

    fn contract(&self, de_dcn: &[f64], grad: &mut [f64]) {
        for &(i, j, g) in &self.cn_pairs {
            let w = de_dcn[i] + de_dcn[j];
            for k in 0..3 {
                grad[3 * i + k] += w * g[k];
                grad[3 * j + k] -= w * g[k];
            }
        }
    }

    /// The damping of the two-body term of the pair `(i, j)` at the distance `r`, with its
    /// first and second derivatives in `r`.
    fn damping(&self, i: usize, j: usize, r: f64) -> (f64, f64, f64) {
        let rr = 3.0 * self.model.q4(i) * self.model.q4(j);
        let r0 = D4_A1 * rr.sqrt() + D4_A2;
        let r2 = r * r;
        let (r4, r6) = (r2 * r2, r2 * r2 * r2);
        let r8 = r4 * r4;
        let (t6, t8) = (1.0 / (r6 + r0.powi(6)), 1.0 / (r8 + r0.powi(8)));
        let g = D4_S6 * t6 + D4_S8 * rr * t8;
        let g1 = -6.0 * D4_S6 * r.powi(5) * t6 * t6 - 8.0 * D4_S8 * rr * r.powi(7) * t8 * t8;
        let g2 = D4_S6 * (-30.0 * r4 * t6 * t6 + 72.0 * r.powi(10) * t6.powi(3))
            + D4_S8 * rr * (-56.0 * r6 * t8 * t8 + 128.0 * r.powi(14) * t8.powi(3));
        (g, g1, g2)
    }

    /// The second derivatives of the two-body energy at the atomic charges `q`: in the
    /// positions directly (added to `h`) and through the D4 coordination numbers (added to
    /// `terms`); of the atomic potentials (its derivatives in the charges, the rows `0..n` of
    /// `u` and `uc`) in the positions directly (`u`) and in the coordination numbers (`uc`); and
    /// in the charges (added to the block `0..n` of `k`).
    pub fn second_derivatives(
        &self,
        q: &[f64],
        h: &mut Mat<f64>,
        terms: &mut CnTerms,
        u: &mut Mat<f64>,
        uc: &mut Mat<f64>,
        k: &mut Mat<f64>,
    ) {
        let n = q.len();
        let c6 = self.model.c6_second(&self.cn, q);
        for p in &self.pairs {
            let (i, j, d) = (p.i, p.j, p.d);
            // The pairs `lo < hi` with the variables (CN_lo, CN_hi, q_lo, q_hi); here j < i.
            let s = &c6[j * n + i];
            let cn_of = |a: usize| usize::from(a == i);
            let q_of = |a: usize| 2 + usize::from(a == i);
            let r = dot(d, d).sqrt();
            let (g, g1, g2) = self.damping(i, j, r);
            add_pair(h, i, j, &radial(d, -s.c6 * g1, -s.c6 * g2));
            let unit = d.map(|v| v / r);
            for a in [i, j] {
                let dc = s.d[cn_of(a)];
                let dq = s.d[q_of(a)];
                for c in 0..3 {
                    terms.xc[(3 * i + c, a)] -= dc * g1 * unit[c];
                    terms.xc[(3 * j + c, a)] += dc * g1 * unit[c];
                    // The potential of `a`, `-dC6/dq_a g`.
                    u[(a, 3 * i + c)] -= dq * g1 * unit[c];
                    u[(a, 3 * j + c)] += dq * g1 * unit[c];
                }
                terms.c[a] -= dc * g;
                for b in [i, j] {
                    terms.cc[(a, b)] -= s.dd[cn_of(a)][cn_of(b)] * g;
                    k[(a, b)] -= s.dd[q_of(a)][q_of(b)] * g;
                    uc[(a, b)] -= s.dd[q_of(a)][cn_of(b)] * g;
                }
            }
        }
    }

    /// The second derivatives of the three-body energy at zero charges of the atoms at `x`: in
    /// the positions directly (added to `h`) and through the D4 coordination numbers (added to
    /// `terms`). The angular factor by forward automatic differentiation in the squared sides
    /// of each triple.
    pub fn three_body_second(&self, x: &[[f64; 3]], h: &mut Mat<f64>, terms: &mut CnTerms) {
        use rayon::prelude::*;
        let n = x.len();
        let c6 = self.model.c6_second(&self.cn, &vec![0.0; n]);
        let r0: Vec<f64> = (0..n * n)
            .map(|k| {
                let (a, b) = (k / n, k % n);
                D4_A1 * (3.0 * self.model.q4(a) * self.model.q4(b)).sqrt() + D4_A2
            })
            .collect();
        let ctx = TripleContext {
            x,
            c6: &c6,
            r0: &r0,
            cut2: D4_THREE_BODY_CUTOFF * D4_THREE_BODY_CUTOFF,
            alp3: D4_ALP / 3.0,
        };
        // Groups of the first atom with about equal numbers of triples (those up to `i` grow
        // as `i^3`), in parallel, each into its own matrices, added in their order: the
        // partition depends on the number of atoms alone.
        let bounds: Vec<usize> = (0..=TRIPLE_GROUPS)
            .map(|g| {
                let share = (g as f64 / TRIPLE_GROUPS as f64).cbrt();
                ((n as f64 * share).round() as usize).min(n)
            })
            .collect();
        let parts: Vec<(Mat<f64>, CnTerms)> = (0..TRIPLE_GROUPS)
            .into_par_iter()
            .map(|g| {
                let mut hp = Mat::<f64>::zeros(3 * n, 3 * n);
                let mut tp = CnTerms::new(n);
                for i in bounds[g]..bounds[g + 1].max(bounds[g]) {
                    ctx.triples_second(i, &mut hp, &mut tp);
                }
                (hp, tp)
            })
            .collect();
        for (hp, tp) in parts {
            *h += &hp;
            terms.add(&tp);
        }
    }
}

/// The groups of the parallel loop over the triples of the three-body Hessian.
const TRIPLE_GROUPS: usize = 8;

/// What the triples of the three-body Hessian share.
struct TripleContext<'a> {
    x: &'a [[f64; 3]],
    c6: &'a [C6Second],
    r0: &'a [f64],
    cut2: f64,
    alp3: f64,
}

impl TripleContext<'_> {
    /// `C6_ab` with its first and second derivatives in `(CN_a, CN_b)`.
    fn pair(&self, a: usize, b: usize) -> (f64, [f64; 2], [[f64; 2]; 2]) {
        let n = self.x.len();
        if a < b {
            let s = &self.c6[a * n + b];
            (
                s.c6,
                [s.d[0], s.d[1]],
                [[s.dd[0][0], s.dd[0][1]], [s.dd[1][0], s.dd[1][1]]],
            )
        } else {
            let s = &self.c6[b * n + a];
            (
                s.c6,
                [s.d[1], s.d[0]],
                [[s.dd[1][1], s.dd[1][0]], [s.dd[0][1], s.dd[0][0]]],
            )
        }
    }

    /// The triples `k < j < i` of the atom `i`.
    fn triples_second(&self, i: usize, h: &mut Mat<f64>, terms: &mut CnTerms) {
        let (x, n) = (self.x, self.x.len());
        for j in 0..i {
            let dij = diff(x, i, j);
            let a = dot(dij, dij);
            if a > self.cut2 {
                continue;
            }
            for k in 0..j {
                let dik = diff(x, i, k);
                let djk = diff(x, j, k);
                let (b, c) = (dot(dik, dik), dot(djk, djk));
                if b > self.cut2 || c > self.cut2 {
                    continue;
                }
                let pairs = [self.pair(i, j), self.pair(i, k), self.pair(j, k)];
                let prod = pairs[0].0 * pairs[1].0 * pairs[2].0;
                let s = prod.abs().sqrt();
                let r0p = self.r0[i * n + j] * self.r0[i * n + k] * self.r0[j * n + k];
                let alp3 = self.alp3;
                let (l, lg, lh) = eval_value_grad_hessian(&[a, b, c], None, |v: &[HyperDual]| {
                    angular(v[0], v[1], v[2], r0p, alp3)
                });
                // The gradients and Hessians of the squared sides in the coordinates of the
                // triple (i, j, k): the sides join the local atoms (0, 1), (0, 2), (1, 2).
                const ENDS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
                let vecs = [dij, dik, djk];
                let mut grads = [[0.0; 9]; 3];
                for (m, &(p, q)) in ENDS.iter().enumerate() {
                    for c in 0..3 {
                        grads[m][3 * p + c] = 2.0 * vecs[m][c];
                        grads[m][3 * q + c] = -2.0 * vecs[m][c];
                    }
                }
                let atoms = [i, j, k];
                let e = D4_S9 * s;
                let mut block = [[0.0; 9]; 9];
                for (m, gm) in grads.iter().enumerate() {
                    for (ll, gl) in grads.iter().enumerate() {
                        let f = e * lh[(m, ll)];
                        for al in 0..9 {
                            for be in 0..9 {
                                block[al][be] += f * gm[al] * gl[be];
                            }
                        }
                    }
                    let (p, q) = ENDS[m];
                    let f = 2.0 * e * lg[m];
                    for c in 0..3 {
                        block[3 * p + c][3 * p + c] += f;
                        block[3 * q + c][3 * q + c] += f;
                        block[3 * p + c][3 * q + c] -= f;
                        block[3 * q + c][3 * p + c] -= f;
                    }
                }
                for al in 0..9 {
                    let ra = 3 * atoms[al / 3] + al % 3;
                    for be in 0..9 {
                        h[(ra, 3 * atoms[be / 3] + be % 3)] += block[al][be];
                    }
                }
                if pairs.iter().any(|p| p.0 <= 0.0) {
                    continue;
                }
                // The coordination numbers through sqrt(C_ij C_ik C_jk): the derivatives of
                // each C6 in the coordination numbers of the local atoms.
                let mut d1 = [[0.0; 3]; 3];
                let mut d2 = [[[0.0; 3]; 3]; 3];
                for (m, &(p, q)) in ENDS.iter().enumerate() {
                    let (_, g, gg) = pairs[m];
                    d1[m][p] = g[0];
                    d1[m][q] = g[1];
                    d2[m][p][p] = gg[0][0];
                    d2[m][p][q] = gg[0][1];
                    d2[m][q][p] = gg[1][0];
                    d2[m][q][q] = gg[1][1];
                }
                let ds: [f64; 3] = std::array::from_fn(|aa| {
                    0.5 * s * (0..3).map(|m| d1[m][aa] / pairs[m].0).sum::<f64>()
                });
                let mut dl = [0.0; 9];
                for (m, gm) in grads.iter().enumerate() {
                    for al in 0..9 {
                        dl[al] += lg[m] * gm[al];
                    }
                }
                for aa in 0..3 {
                    terms.c[atoms[aa]] += D4_S9 * l * ds[aa];
                    for al in 0..9 {
                        let ra = 3 * atoms[al / 3] + al % 3;
                        terms.xc[(ra, atoms[aa])] += D4_S9 * dl[al] * ds[aa];
                    }
                    for bb in 0..3 {
                        let mut d2s = ds[aa] * ds[bb] / s;
                        for m in 0..3 {
                            let cm = pairs[m].0;
                            d2s +=
                                0.5 * s * (d2[m][aa][bb] / cm - d1[m][aa] * d1[m][bb] / (cm * cm));
                        }
                        terms.cc[(atoms[aa], atoms[bb])] += D4_S9 * l * d2s;
                    }
                }
            }
        }
    }
}

/// The angular factor with its damping of [`SelfConsistentD4::three_body`] in the squared
/// sides `a`, `b`, `c` (`r0p` the product of the cutoff radii, `alp3` the exponent).
fn angular<T: Scalar>(a: T, b: T, c: T, r0p: f64, alp3: f64) -> T {
    let r2 = a * b * c;
    let r1 = r2.sqrt();
    let r3 = r2 * r1;
    let r5 = r3 * r2;
    let u = T::from_f64(6.0) * (T::from_f64(r0p) / r1).powf(alp3);
    let fd = T::one() / (T::one() + u);
    let (p1, p2, p3) = (a + c - b, a - c + b, c + b - a);
    let ang = T::from_f64(0.375) * p1 * p2 * p3 / r5 + T::one() / r3;
    ang * fd
}
