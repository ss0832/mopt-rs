//! revD4 dispersion of g-xTB 2.0.1 (spec §4.15, v1.1 §4.15).
//!
//! C6 model (gxtb-rs 0.5.2 `formula/d4srev/model.rs`, `integrals/aux_build.rs`
//! `build_d4_reference_tables_for_with_alpha_mode`): revD4 CN ([`super::cn::CnKind::RevD4`]),
//! pair-specific Gaussian weights `G_r(A; B) = sum_{g=1..ngw_r} exp(-g wf_AB (CN_A - CN_r)^2) /
//! N_A(B)` (`d4_weight_factors` of the pair, 6 where not positive; centres `d4srev_refcovcn`;
//! `ngw_r = n (n + 1)/2` with `n` the number of references whose rounded `d4srev_refcn` is that
//! of `r`, plus one for 0, as dftd4; normalized with a log-sum-exp shift, which is exact),
//! hydrogen-subtracted reference polarizabilities
//! `alpha_r = max(0, ascale_r [alphaiw_r - hcount_r sscale_s secaiw_s zeta_s])`,
//! `zeta_s = n_s(gxtbh_r) / n_s(0)` with the charge function of element `s` = `refsys_r` (zero
//! polarizability where `refsys_r = 0`), Casimir-Polder `C6ref = 3/pi int alpha alpha` by the
//! trapezoid rule on `d4_freq` (interval by interval, as gxtb-rs
//! `d4_dynamic_polarizability_integral`), and the charge scaling of every reference
//! `n_Z(q) / n_Z(qref_r)` (`qref` = `d4srev_gxtbq`) with `n_Z(q) = a + b tanh(c q + d)`
//! (`d4_tanh_params` as `(a, b, c, d)`). The numerator does not depend on the reference, so
//! `C6_AB(q) = n_A(q_A) n_B(q_B) K_AB` with the geometry-only
//! `K_AB = sum_ab G_a(A; B)/n_A(qref_a) G_b(B; A)/n_B(qref_b) C6ref_ab`.
//!
//! Screened rational damping (`a1 = 0`; `damping_energy.rs` `d4_screened_damping`):
//! `rho_AB = sqrt(3 r4r2_A r4r2_B)`, `reff_AB = a2 1/2 [1 + erf(-a3 (R - a4 rho_AB))]`.
//!
//! - **Two-body** (Mulliken charges of the SCF, a [`PopulationTerm`];
//!   `d4srev_pairwise_scf_energy_potential`): `E2 = -sum_{A<B} C6_AB(q) s6 / (R + reff_AB)^6`
//!   (s8 = 0). gxtb-rs has no cutoff for molecules (the skeleton's 50 Bohr is its periodic
//!   cutoff), so neither has this term. gxtb-rs skips reference pairs with
//!   `|W_a W_b| < 1e-7` (`GWCUT`); this term keeps them (smooth in `q` and `R`; the omitted
//!   contributions are below `1e-7 C6ref / reff^6 ~ 1e-11` Eh per pair).
//! - **Three-body** (once per structure, `q = 0`, geometry only; `d4_xtb_atm_energy_gradient`):
//!   `E3 = sum_{A<B<C} s9 sqrt(C6_AB C6_AC C6_BC) prod_pairs (R/(R + reff))^3 (3 cos a cos b
//!   cos c + 1) / (R_AB R_AC R_BC)^3 cut`, `C6 = n_A(0) n_B(0) K_AB`, program cutoff 25 Bohr on
//!   every edge (hard in gxtb-rs; here the switch of [`super::cn`] on each edge).
//!
//! The skeleton's QUESTION on reusing [`crate::pes::dispersion::d4`]: not reused. Its model is
//! dftd4's (exponential charge zeta, a fixed weight factor 6, its own EN-weighted CN, rational
//! BJ damping); revD4 differs in exactly those parts and in its reference CNs and charges
//! (`d4srev_refcovcn`, `_refcn`, `_gxtbq`, `_gxtbh`, revised against dftd4), so only the
//! polarizability tables and the frequency grid are shared, and they are read here from
//! [`super::params`] (bit-identical to gxtb-rs). The parts this module needs (pair-specific
//! weights generic over the scalar for the CN derivatives, the tanh charge scaling) are short
//! and written here.
//!
//! Reference keys: `d4srev` (two-body; gxtb-rs CLI `charge.d4`), `dispersion` (three-body).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over references, frequencies and local variables read clearer here.
#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::ops::Range;

use faer::Mat;

use super::cn::{self, CnKind, CUTOFF_WIDTH};
use super::coulomb::{add_atom_potential, pair_vector, shell_ranges, PopulationTerm};
use super::density::{Populations, Potentials};
use super::params::GxtbParams;
use super::scalar::GxtbScalar;
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{eval_value_grad_hessian, Dual, HyperDual, Scalar};
use crate::math::linalg::mul;
use crate::pes::native::switching::switch_off;

/// `s6`.
pub const S6: f64 = 1.0;
/// `s9`.
pub const S9: f64 = 1.826410691;
/// `a2` (Bohr).
pub const A2: f64 = 8.5302496868;
/// `a3`.
pub const A3: f64 = 0.5395219242;
/// `a4`.
pub const A4: f64 = 0.654;
/// Steepness of the revD4 CN (also in [`super::cn::CnKind::RevD4`]).
pub const CN_STEEPNESS: f64 = 7.5;
/// Program cutoff of the two-body term (Bohr; periodic systems only in gxtb-rs, unused here).
pub const TWO_BODY_CUTOFF: f64 = 50.0;
/// Program cutoff of the three-body term (Bohr), on every edge of a triple.
pub const THREE_BODY_CUTOFF: f64 = 25.0;
/// The weight factor where the table has none (gxtb-rs `pair_width_factor`).
const DEFAULT_WEIGHT_FACTOR: f64 = 6.0;
/// Pairs closer than this (Bohr) are coincident atoms and skipped.
const MIN_DISTANCE: f64 = 1e-12;

/// One reference of an element.
#[derive(Debug, Clone)]
struct Reference {
    /// Centre of its Gaussians (`refcovcn`).
    cn: f64,
    /// Number of Gaussians.
    ngw: usize,
    /// `1 / n_Z(qref_r)`.
    inv_n: f64,
}

/// The references of an element and their pairwise C6 with every other element.
#[derive(Debug, Clone)]
struct Element {
    refs: Vec<Reference>,
    alpha: Vec<Vec<f64>>,
}

/// `n_Z(q) = a + b tanh(c q + d)`.
fn charge_scale<T: GxtbScalar>(t: &[f64; 4], q: T) -> T {
    T::from_f64(t[0]) + T::from_f64(t[1]) * (T::from_f64(t[3]) + T::from_f64(t[2]) * q).tanh()
}

/// `d n_Z / dq`.
fn charge_scale_derivative<T: GxtbScalar>(t: &[f64; 4], q: T) -> T {
    let th = (T::from_f64(t[3]) + T::from_f64(t[2]) * q).tanh();
    T::from_f64(t[1] * t[2]) * (T::one() - th * th)
}

impl Element {
    fn new(params: &GxtbParams, z: u8) -> MoptResult<Self> {
        let tanh = params.d4_tanh(z);
        let count = params.d4_reference_count(z);
        let data: Vec<[f64; 7]> = (0..count).map(|r| params.d4_reference(z, r)).collect();
        // dftd4's number of Gaussians from the rounded reference CNs.
        let bucket = |x: f64| (x.round().max(0.0) as usize).min(19);
        let mut counts = [0usize; 20];
        counts[0] = 1;
        for d in &data {
            counts[bucket(d[1])] += 1;
        }
        let mut refs = Vec::with_capacity(count);
        let mut alpha = Vec::with_capacity(count);
        for (r, d) in data.iter().enumerate() {
            let m = counts[bucket(d[1])];
            refs.push(Reference {
                cn: d[0],
                ngw: m * (m + 1) / 2,
                inv_n: 1.0 / charge_scale(&tanh, d[2]),
            });
            let system = d[6] as usize;
            let raw = params.d4_alpha(z, r);
            let a = if system == 0 {
                vec![0.0; raw.len()]
            } else {
                let (sec, sscale) = params.d4_secondary(system);
                let ts =
                    params.d4_tanh(u8::try_from(system).map_err(|_| {
                        MoptError::calc(format!("revD4: secondary system {system}"))
                    })?);
                let zeta = charge_scale(&ts, d[3]) / charge_scale(&ts, 0.0);
                raw.iter()
                    .zip(sec)
                    .map(|(&x, &s)| (d[5] * (x - d[4] * sscale * s * zeta)).max(0.0))
                    .collect()
            };
            alpha.push(a);
        }
        Ok(Self { refs, alpha })
    }

    /// The normalized Gaussian weights `G_r` at `cn` with the weight factor `wf`, each divided
    /// by `n_Z(qref_r)`.
    fn weights<T: GxtbScalar>(&self, wf: f64, cn: T) -> Vec<T> {
        let x = cn.val();
        let mut emin = f64::INFINITY;
        for r in &self.refs {
            for g in 1..=r.ngw {
                emin = emin.min(g as f64 * wf * (x - r.cn) * (x - r.cn));
            }
        }
        let p: Vec<T> = self
            .refs
            .iter()
            .map(|r| {
                let d = cn - T::from_f64(r.cn);
                let mut acc = T::zero();
                for g in 1..=r.ngw {
                    acc += (T::from_f64(emin) - T::from_f64(g as f64 * wf) * d * d).exp();
                }
                acc
            })
            .collect();
        let mut norm = T::zero();
        for &v in &p {
            norm += v;
        }
        p.iter()
            .zip(&self.refs)
            .map(|(&v, r)| v / norm * T::from_f64(r.inv_n))
            .collect()
    }
}

/// `3/pi int alpha_a alpha_b` (trapezoid, interval by interval).
fn casimir_polder(freq: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for k in 0..freq.len() - 1 {
        s += 0.5 * (freq[k + 1] - freq[k]) * (a[k] * b[k] + a[k + 1] * b[k + 1]);
    }
    3.0 / PI * s
}

/// The C6 model of a structure: the elements and the reference C6 of every element pair.
struct Model {
    elements: BTreeMap<u8, Element>,
    c6ref: BTreeMap<(u8, u8), Mat<f64>>,
}

impl Model {
    fn new(params: &GxtbParams, numbers: &[u8]) -> MoptResult<Self> {
        let mut elements = BTreeMap::new();
        for &z in numbers {
            GxtbParams::check_element(z)?;
            if let std::collections::btree_map::Entry::Vacant(e) = elements.entry(z) {
                e.insert(Element::new(params, z)?);
            }
        }
        let freq = params.d4_frequencies();
        let mut c6ref = BTreeMap::new();
        for (&za, ea) in &elements {
            for (&zb, eb) in &elements {
                c6ref.insert(
                    (za, zb),
                    Mat::from_fn(ea.refs.len(), eb.refs.len(), |i, j| {
                        casimir_polder(freq, &ea.alpha[i], &eb.alpha[j])
                    }),
                );
            }
        }
        Ok(Self { elements, c6ref })
    }

    /// `K_AB(CN_A, CN_B)` of elements `za`, `zb` (generic for the CN derivatives).
    fn pair<T: GxtbScalar>(&self, params: &GxtbParams, za: u8, zb: u8, cna: T, cnb: T) -> T {
        let (Some(ea), Some(eb), Some(c6)) = (
            self.elements.get(&za),
            self.elements.get(&zb),
            self.c6ref.get(&(za, zb)),
        ) else {
            return T::zero();
        };
        let wf = |a: u8, b: u8| {
            let w = params.d4_weight_factor(a, b);
            if w.is_finite() && w > 0.0 {
                w
            } else {
                DEFAULT_WEIGHT_FACTOR
            }
        };
        let wa = ea.weights(wf(za, zb), cna);
        let wb = eb.weights(wf(zb, za), cnb);
        let mut k = T::zero();
        for (i, &x) in wa.iter().enumerate() {
            let mut row = T::zero();
            for (j, &y) in wb.iter().enumerate() {
                row += y * T::from_f64(c6[(i, j)]);
            }
            k += x * row;
        }
        k
    }
}

/// The screened damping radius `reff` of a pair (generic for derivatives).
pub fn damping_radius<T: GxtbScalar>(r: T, rho: f64) -> T {
    T::from_f64(0.5 * A2) * (T::one() + (-(T::from_f64(A3) * (r - T::from_f64(A4 * rho)))).erf())
}

/// `s6 / (R + reff)^6`.
fn two_body_damping<T: GxtbScalar>(r: T, rho: f64) -> T {
    let x = r + damping_radius(r, rho);
    let x2 = x * x;
    T::from_f64(S6) / (x2 * x2 * x2)
}

/// `rho_AB = sqrt(3 r4r2_A r4r2_B)`.
fn damping_rho(params: &GxtbParams, za: u8, zb: u8) -> f64 {
    (3.0 * params.d4_r4r2(za) * params.d4_r4r2(zb)).sqrt()
}

/// The three-body energy of a triple at positions `x` (`A`, `B`, `C`) with the C6 of the
/// pairs `(AB, AC, BC)` and their `rho`.
fn triple_energy<T: GxtbScalar>(x: [[T; 3]; 3], c6: [T; 3], rho: [f64; 3]) -> T {
    let r2 = |a: usize, b: usize| {
        let d = [x[a][0] - x[b][0], x[a][1] - x[b][1], x[a][2] - x[b][2]];
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    };
    let edges = [r2(0, 1), r2(0, 2), r2(1, 2)];
    triple_of_edges(
        edges,
        std::array::from_fn(|e| edge_damping(edges[e], rho[e])),
        c6,
    )
}

/// The three-body damping of one edge (with the cutoff switch) from its squared length.
fn edge_damping<T: GxtbScalar>(r2: T, rho: f64) -> T {
    let r = r2.sqrt();
    let f = r / (r + damping_radius(r, rho));
    f * f * f * switch_off(r, THREE_BODY_CUTOFF, THREE_BODY_CUTOFF + CUTOFF_WIDTH)
}

/// The three-body energy of a triple from its edges `(AB, AC, BC)`: their squared lengths,
/// dampings ([`edge_damping`]) and C6.
fn triple_of_edges<T: GxtbScalar>(r2: [T; 3], damp: [T; 3], c6: [T; 3]) -> T {
    let [r2ab, r2ac, r2bc] = r2;
    let damp = damp[0] * damp[1] * damp[2];
    let rrr2 = r2ab * r2bc * r2ac;
    let rrr3 = rrr2.sqrt() * rrr2;
    let ang =
        T::from_f64(0.375) * (r2ab + r2bc - r2ac) * (r2ab - r2bc + r2ac) * (-r2ab + r2bc + r2ac)
            / (rrr2 * rrr3)
            + T::one() / rrr3;
    T::from_f64(S9) * (c6[0] * c6[1] * c6[2]).sqrt() * damp * ang
}

/// The derivatives of [`triple_of_edges`] with respect to the squared lengths of the edges
/// (`slope` the derivatives of their dampings included) and to their C6 (positive).
fn triple_slopes(
    r2: [f64; 3],
    damp: [f64; 3],
    slope: [f64; 3],
    c6: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let [x, y, z] = r2;
    let (u, v, w) = (x + z - y, x - z + y, y + z - x);
    let uvw = u * v * w;
    let d_uvw = [
        v * w + u * w - u * v,
        u * w + u * v - v * w,
        v * w + u * v - u * w,
    ];
    let p = x * y * z;
    let a3 = 1.0 / (p * p.sqrt());
    let a5 = 0.375 * a3 / p;
    let ang = a5 * uvw + a3;
    let c9 = S9 * (c6[0] * c6[1] * c6[2]).sqrt();
    let product = damp[0] * damp[1] * damp[2];
    let energy = c9 * product * ang;
    let others = [damp[1] * damp[2], damp[0] * damp[2], damp[0] * damp[1]];
    let d_r2 = std::array::from_fn(|e| {
        let d_ang = a5 * d_uvw[e] - (2.5 * a5 * uvw + 1.5 * a3) / r2[e];
        c9 * (slope[e] * others[e] * ang + product * d_ang)
    });
    (d_r2, c6.map(|c| 0.5 * energy / c))
}

/// `|R_A - R_B|^2`.
fn squared_distance(coords: &[[f64; 3]], a: usize, b: usize) -> f64 {
    let d = [
        coords[a][0] - coords[b][0],
        coords[a][1] - coords[b][1],
        coords[a][2] - coords[b][2],
    ];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

/// The triples `A < B < C` whose three edges are inside the three-body range.
fn triples(coords: &[[f64; 3]]) -> Vec<[usize; 3]> {
    let n = coords.len();
    let near = |a: usize, b: usize| {
        let r = pair_vector(coords, a, b).1;
        r > MIN_DISTANCE && r < THREE_BODY_CUTOFF + CUTOFF_WIDTH
    };
    let mut out = Vec::new();
    for a in 0..n {
        for b in a + 1..n {
            if !near(a, b) {
                continue;
            }
            for c in b + 1..n {
                if near(a, c) && near(b, c) {
                    out.push([a, b, c]);
                }
            }
        }
    }
    out
}

/// The revD4 model of one structure.
#[derive(Debug, Clone, PartialEq)]
pub struct RevD4 {
    /// `K_AB s6 / (R + reff)^6` (`N x N`, symmetric, zero diagonal): the two-body
    /// energy is `-sum_{A<B} n_A(q_A) n_B(q_B) pair_AB`.
    pub pair: Mat<f64>,
    /// `(a, b, c, d)` of the charge function per atom.
    pub tanh: Vec<[f64; 4]>,
    /// The three-body energy (Hartree).
    pub three_body: f64,
    /// The shells of every atom (the potential of `q_A` goes to each).
    pub atom_shells: Vec<Range<usize>>,
}

/// The pieces of the model of a structure that the derivatives need.
struct Setup {
    model: Model,
    cn: Vec<f64>,
    jacobian: cn::CnJacobian,
    tanh: Vec<[f64; 4]>,
}

impl Setup {
    fn new(params: &GxtbParams, numbers: &[u8], coords: &[[f64; 3]]) -> MoptResult<Self> {
        if numbers.len() != coords.len() {
            return Err(MoptError::calc(
                "revD4: atoms and coordinates differ in number".to_string(),
            ));
        }
        let (cn, jacobian) = cn::with_jacobian(CnKind::RevD4, params, numbers, coords)?;
        Ok(Self {
            model: Model::new(params, numbers)?,
            cn,
            jacobian,
            tanh: numbers.iter().map(|&z| params.d4_tanh(z)).collect(),
        })
    }

    /// The three-body C6 `n_A(0) n_B(0) K_AB` of a pair with its CN derivatives: value,
    /// `(d/dCN_A, d/dCN_B)`, the 2 x 2 second derivatives.
    fn neutral_c6(
        &self,
        params: &GxtbParams,
        numbers: &[u8],
        a: usize,
        b: usize,
    ) -> (f64, [f64; 2], [[f64; 2]; 2]) {
        let scale = charge_scale(&self.tanh[a], 0.0) * charge_scale(&self.tanh[b], 0.0);
        let (v, g, h) = eval_value_grad_hessian(&[self.cn[a], self.cn[b]], None, |x| {
            HyperDual::constant(scale) * self.model.pair(params, numbers[a], numbers[b], x[0], x[1])
        });
        (
            v,
            [g[0], g[1]],
            [[h[(0, 0)], h[(0, 1)]], [h[(1, 0)], h[(1, 1)]]],
        )
    }
}

/// Sum `local` (gradient and Hessian over local variables) into the global gradient over
/// positions and CNs (`4N`: `3N` positions, then `N` CNs) and Hessian.
fn scatter(
    index: &[usize],
    g: &faer::Col<f64>,
    h: &Mat<f64>,
    grad: &mut [f64],
    hess: &mut Mat<f64>,
) {
    for (i, &gi) in index.iter().enumerate() {
        grad[gi] += g[i];
        for (j, &gj) in index.iter().enumerate() {
            hess[(gi, gj)] += h[(i, j)];
        }
    }
}

impl RevD4 {
    /// Build from the coordinates (revD4 CN inside).
    ///
    /// Test: E2 at gxtb-rs's densities against its `charge.d4` and E3 against its
    /// `dispersion` of nine molecules (1e-9 Eh).
    pub fn new(params: &GxtbParams, numbers: &[u8], coords: &[[f64; 3]]) -> MoptResult<Self> {
        let setup = Setup::new(params, numbers, coords)?;
        let n = numbers.len();
        let mut pair = Mat::zeros(n, n);
        // The three-body pair data (upper triangle): C6 at q = 0, squared length, damping.
        let zero = Mat::<f64>::zeros(n, n);
        let (mut c6, mut r2, mut damp) = (zero.clone(), zero.clone(), zero);
        let n0: Vec<f64> = setup.tanh.iter().map(|t| charge_scale(t, 0.0)).collect();
        for a in 0..n {
            for b in a + 1..n {
                let (_, r) = pair_vector(coords, a, b);
                if r <= MIN_DISTANCE {
                    continue;
                }
                let k = setup
                    .model
                    .pair(params, numbers[a], numbers[b], setup.cn[a], setup.cn[b]);
                let rho = damping_rho(params, numbers[a], numbers[b]);
                let v = k * two_body_damping(r, rho);
                pair[(a, b)] = v;
                pair[(b, a)] = v;
                c6[(a, b)] = n0[a] * n0[b] * k;
                r2[(a, b)] = squared_distance(coords, a, b);
                damp[(a, b)] = edge_damping(r2[(a, b)], rho);
            }
        }
        let mut three_body = 0.0;
        for [a, b, c] in triples(coords) {
            let edges = [(a, b), (a, c), (b, c)];
            let w = edges.map(|e| c6[e]);
            if w[0] * w[1] * w[2] > 0.0 {
                three_body += triple_of_edges(edges.map(|e| r2[e]), edges.map(|e| damp[e]), w);
            }
        }
        Ok(Self {
            pair,
            tanh: setup.tanh,
            three_body,
            atom_shells: shell_ranges(params, numbers)?,
        })
    }

    /// The gradient of both terms over the positions and the revD4 CNs at fixed atomic charges
    /// `q` (`4N`). Every pair is evaluated once (`K_AB` with its CN derivatives, the two-body
    /// damping, the three-body damping); the triples only combine pair data and add to
    /// `dE3/d(R_AB^2)` and `dE3/dC6_AB`, which are chained at the end (linear in the triples
    /// with a small prefactor; differentiating every triple by itself cost more than all other
    /// parts of the gradient together).
    fn local_gradient(
        params: &GxtbParams,
        setup: &Setup,
        numbers: &[u8],
        coords: &[[f64; 3]],
        q: &[f64],
    ) -> Vec<f64> {
        let n = numbers.len();
        let mut grad = vec![0.0; 4 * n];
        let nq: Vec<f64> = (0..n).map(|a| charge_scale(&setup.tanh[a], q[a])).collect();
        let n0: Vec<f64> = setup.tanh.iter().map(|t| charge_scale(t, 0.0)).collect();
        // Upper triangles: K_AB and dK/dCN_A, dK/dCN_B; squared length, three-body damping and
        // its derivative; dE3/d(R^2) and dE3/dC6.
        let zero = Mat::<f64>::zeros(n, n);
        let (mut k, mut ka, mut kb) = (zero.clone(), zero.clone(), zero.clone());
        let (mut r2, mut damp, mut slope) = (zero.clone(), zero.clone(), zero.clone());
        let (mut d_r2, mut d_c6) = (zero.clone(), zero);
        for a in 0..n {
            for b in a + 1..n {
                let (_, r) = pair_vector(coords, a, b);
                if r <= MIN_DISTANCE {
                    continue;
                }
                let (za, zb) = (numbers[a], numbers[b]);
                let (cna, cnb) = (setup.cn[a], setup.cn[b]);
                let da = setup
                    .model
                    .pair(params, za, zb, Dual::variable(cna), Dual::constant(cnb));
                let db = setup
                    .model
                    .pair(params, za, zb, Dual::constant(cna), Dual::variable(cnb));
                k[(a, b)] = da.re;
                ka[(a, b)] = da.eps;
                kb[(a, b)] = db.eps;
                let rho = damping_rho(params, za, zb);
                let w = -nq[a] * nq[b];
                let f = two_body_damping(Dual::variable(r), rho);
                for x in 0..3 {
                    let g = w * da.re * f.eps * (coords[a][x] - coords[b][x]) / r;
                    grad[3 * a + x] += g;
                    grad[3 * b + x] -= g;
                }
                grad[3 * n + a] += w * da.eps * f.re;
                grad[3 * n + b] += w * db.eps * f.re;
                r2[(a, b)] = squared_distance(coords, a, b);
                let e = edge_damping(Dual::variable(r2[(a, b)]), rho);
                damp[(a, b)] = e.re;
                slope[(a, b)] = e.eps;
            }
        }
        for [a, b, c] in triples(coords) {
            let edges = [(a, b), (a, c), (b, c)];
            let w = edges.map(|(p, s)| n0[p] * n0[s] * k[(p, s)]);
            if w[0] * w[1] * w[2] <= 0.0 {
                continue;
            }
            let (dr, dw) = triple_slopes(
                edges.map(|e| r2[e]),
                edges.map(|e| damp[e]),
                edges.map(|e| slope[e]),
                w,
            );
            for (i, &e) in edges.iter().enumerate() {
                d_r2[e] += dr[i];
                d_c6[e] += dw[i];
            }
        }
        for a in 0..n {
            for b in a + 1..n {
                for x in 0..3 {
                    let g = 2.0 * d_r2[(a, b)] * (coords[a][x] - coords[b][x]);
                    grad[3 * a + x] += g;
                    grad[3 * b + x] -= g;
                }
                let w = d_c6[(a, b)] * n0[a] * n0[b];
                grad[3 * n + a] += w * ka[(a, b)];
                grad[3 * n + b] += w * kb[(a, b)];
            }
        }
        grad
    }

    /// The gradient (that of [`Self::local_gradient`]) and Hessian of both terms over the
    /// positions and the revD4 CNs at fixed atomic charges `q` (`4N`; local AD per pair and
    /// triple).
    fn local_derivatives(
        params: &GxtbParams,
        setup: &Setup,
        numbers: &[u8],
        coords: &[[f64; 3]],
        q: &[f64],
    ) -> (Vec<f64>, Mat<f64>) {
        let n = numbers.len();
        let mut grad = vec![0.0; 4 * n];
        let mut hess = Mat::zeros(4 * n, 4 * n);
        let nq: Vec<f64> = (0..n).map(|a| charge_scale(&setup.tanh[a], q[a])).collect();
        // Two-body: positions of A and B, CN_A, CN_B.
        for a in 0..n {
            for b in a + 1..n {
                let (_, r) = pair_vector(coords, a, b);
                if r <= MIN_DISTANCE {
                    continue;
                }
                let rho = damping_rho(params, numbers[a], numbers[b]);
                let w = -nq[a] * nq[b];
                let x = [
                    coords[a][0],
                    coords[a][1],
                    coords[a][2],
                    coords[b][0],
                    coords[b][1],
                    coords[b][2],
                    setup.cn[a],
                    setup.cn[b],
                ];
                let index = [
                    3 * a,
                    3 * a + 1,
                    3 * a + 2,
                    3 * b,
                    3 * b + 1,
                    3 * b + 2,
                    3 * n + a,
                    3 * n + b,
                ];
                let (_, g, h) = eval_value_grad_hessian(&x, None, |v| {
                    let d = [v[0] - v[3], v[1] - v[4], v[2] - v[5]];
                    let rr = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    HyperDual::constant(w)
                        * setup.model.pair(params, numbers[a], numbers[b], v[6], v[7])
                        * two_body_damping(rr, rho)
                });
                scatter(&index, &g, &h, &mut grad, &mut hess);
            }
        }
        // Three-body: positions of A, B, C and the C6 of the three pairs, chained to the CNs.
        let mut c6 = BTreeMap::new();
        for [a, b, c] in triples(coords) {
            for (p, s) in [(a, b), (a, c), (b, c)] {
                c6.entry((p, s))
                    .or_insert_with(|| setup.neutral_c6(params, numbers, p, s));
            }
            let pairs = [(a, b), (a, c), (b, c)];
            let w: Vec<(f64, [f64; 2], [[f64; 2]; 2])> = pairs.iter().map(|k| c6[k]).collect();
            if w[0].0 * w[1].0 * w[2].0 <= 0.0 {
                continue;
            }
            let rho = pairs.map(|(p, s)| damping_rho(params, numbers[p], numbers[s]));
            let atoms = [a, b, c];
            let mut x = [0.0; 12];
            for (i, &t) in atoms.iter().enumerate() {
                x[3 * i..3 * i + 3].copy_from_slice(&coords[t]);
            }
            for e in 0..3 {
                x[9 + e] = w[e].0;
            }
            // Local position indices; the C6 of pair e depends on the CNs of its two atoms.
            let pos: Vec<usize> = atoms
                .iter()
                .flat_map(|&t| [3 * t, 3 * t + 1, 3 * t + 2])
                .collect();
            let cn_of = |e: usize| [3 * n + pairs[e].0, 3 * n + pairs[e].1];
            let (_, g, h) = eval_value_grad_hessian(&x, None, |v| {
                triple_energy(
                    [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]],
                    [v[9], v[10], v[11]],
                    rho,
                )
            });
            for i in 0..9 {
                grad[pos[i]] += g[i];
                for j in 0..9 {
                    hess[(pos[i], pos[j])] += h[(i, j)];
                }
            }
            for e in 0..3 {
                let ce = cn_of(e);
                for p in 0..2 {
                    grad[ce[p]] += g[9 + e] * w[e].1[p];
                    for i in 0..9 {
                        let v = h[(i, 9 + e)] * w[e].1[p];
                        hess[(pos[i], ce[p])] += v;
                        hess[(ce[p], pos[i])] += v;
                    }
                    for s in 0..2 {
                        hess[(ce[p], ce[s])] += g[9 + e] * w[e].2[p][s];
                    }
                }
                for f in 0..3 {
                    let cf = cn_of(f);
                    for p in 0..2 {
                        for s in 0..2 {
                            hess[(ce[p], cf[s])] += h[(9 + e, 9 + f)] * w[e].1[p] * w[f].1[s];
                        }
                    }
                }
            }
        }
        (grad, hess)
    }

    /// `dE/dR` of the two-body term at fixed atomic charges `q` (through `K_AB`, its weights
    /// and revD4 CN, the damping) plus the gradient of the three-body term.
    ///
    /// Test: central differences of `E2(q) + E3` with the model rebuilt at displaced
    /// geometries (1e-7), inside the three-body switch as well.
    pub fn geometry_gradient(
        &self,
        params: &GxtbParams,
        numbers: &[u8],
        coords: &[[f64; 3]],
        q: &[f64],
    ) -> MoptResult<Vec<[f64; 3]>> {
        let setup = Setup::new(params, numbers, coords)?;
        check_charges(numbers, q)?;
        let n = numbers.len();
        let g = Self::local_gradient(params, &setup, numbers, coords, q);
        let mut out: Vec<[f64; 3]> = (0..n)
            .map(|a| [g[3 * a], g[3 * a + 1], g[3 * a + 2]])
            .collect();
        setup.jacobian.contract(&g[3 * n..], &mut out);
        Ok(out)
    }

    /// The `3N x 3N` second derivatives of both terms at fixed `q` (local AD per pair and
    /// triple; the CN chain by [`super::cn::contract_second`]):
    /// `H = E_RR + E_RC J + (E_RC J)^T + J^T E_CC J + sum_A dE/dCN_A d^2 CN_A`.
    ///
    /// Test: against central differences of [`Self::geometry_gradient`] (1e-6).
    pub fn geometry_hessian(
        &self,
        params: &GxtbParams,
        numbers: &[u8],
        coords: &[[f64; 3]],
        q: &[f64],
    ) -> MoptResult<Mat<f64>> {
        let setup = Setup::new(params, numbers, coords)?;
        check_charges(numbers, q)?;
        let n = numbers.len();
        let m = 3 * n;
        let (g, h) = Self::local_derivatives(params, &setup, numbers, coords, q);
        // J (N x 3N): dCN/dR.
        let mut j = Mat::<f64>::zeros(n, m);
        for x in 0..m {
            let col = setup.jacobian.column(x / 3, x % 3, n);
            for a in 0..n {
                j[(a, x)] = col[a];
            }
        }
        let rr = h.as_ref().submatrix(0, 0, m, m).to_owned();
        let rc = h.as_ref().submatrix(0, m, m, n).to_owned();
        let cc = h.as_ref().submatrix(m, m, n, n).to_owned();
        let rcj = &rc * &j;
        let mut out = &rr + &rcj;
        out += rcj.transpose();
        out += j.transpose() * (&cc * &j);
        out += cn::contract_second(CnKind::RevD4, params, numbers, coords, &g[m..])?;
        // Exactly symmetric.
        let sym = Mat::from_fn(m, m, |a, b| 0.5 * (out[(a, b)] + out[(b, a)]));
        Ok(sym)
    }
}

/// One pair of the Hessian over edges: everything that depends on the two atoms alone.
#[derive(Debug, Clone, Copy, Default)]
struct Edge {
    /// `n_A(0) n_B(0) K_AB` and its CN derivatives (first, second).
    c6: f64,
    d: [f64; 2],
    dd: [[f64; 2]; 2],
    /// `|R_AB|^2`.
    r2: f64,
    /// The three-body damping and its derivatives in `|R_AB|^2`.
    damp: [f64; 3],
    /// Accumulated `dE3/d|R|^2`, `dE3/dC6`.
    g: [f64; 2],
}

impl RevD4 {
    /// [`Self::geometry_hessian`] with the triples over their edges (the squared lengths and the
    /// C6 of the three pairs: 21 hyper-dual passes without roots or error functions per triple
    /// instead of 78 with them) and the two-body pairs over `(R, CN_A, CN_B)`. The same numbers
    /// to rounding, some forty times faster for large molecules.
    ///
    /// Test: against [`Self::geometry_hessian`] (1e-12 relative), inside the switch too.
    pub fn explicit_hessian(
        &self,
        params: &GxtbParams,
        numbers: &[u8],
        coords: &[[f64; 3]],
        q: &[f64],
    ) -> MoptResult<Mat<f64>> {
        let setup = Setup::new(params, numbers, coords)?;
        check_charges(numbers, q)?;
        let n = numbers.len();
        let m = 3 * n;
        // Positions (3N) and CNs (N).
        let mut h = Mat::<f64>::zeros(4 * n, 4 * n);
        let mut de_dcn = vec![0.0; n];
        let nq: Vec<f64> = (0..n).map(|a| charge_scale(&setup.tanh[a], q[a])).collect();
        let n0: Vec<f64> = setup.tanh.iter().map(|t| charge_scale(t, 0.0)).collect();
        let mut edges = vec![Edge::default(); n * n];
        for a in 0..n {
            for b in a + 1..n {
                let (d, r) = pair_vector(coords, a, b);
                if r <= MIN_DISTANCE {
                    continue;
                }
                let (za, zb) = (numbers[a], numbers[b]);
                let rho = damping_rho(params, za, zb);
                let (k, kg, kh) = eval_value_grad_hessian(&[setup.cn[a], setup.cn[b]], None, |x| {
                    setup.model.pair(params, za, zb, x[0], x[1])
                });
                let w = -nq[a] * nq[b];
                let one = HyperDual {
                    f0: r,
                    f1: 1.0,
                    f2: 1.0,
                    f12: 0.0,
                };
                let f = two_body_damping(one, rho);
                let u = [d[0] / r, d[1] / r, d[2] / r];
                let (d1, d2) = (w * k * f.f1, w * k * f.f12);
                let cn = [m + a, m + b];
                for i in 0..3 {
                    for j in 0..3 {
                        let uu = u[i.min(j)] * u[i.max(j)];
                        let delta = if i == j { 1.0 } else { 0.0 };
                        let v = d2 * uu + d1 / r * (delta - uu);
                        h[(3 * a + i, 3 * a + j)] += v;
                        h[(3 * b + i, 3 * b + j)] += v;
                        h[(3 * a + i, 3 * b + j)] -= v;
                        h[(3 * b + i, 3 * a + j)] -= v;
                    }
                    for p in 0..2 {
                        let v = w * kg[p] * f.f1 * u[i];
                        for (atom, sign) in [(a, 1.0), (b, -1.0)] {
                            h[(3 * atom + i, cn[p])] += sign * v;
                            h[(cn[p], 3 * atom + i)] += sign * v;
                        }
                    }
                }
                for p in 0..2 {
                    de_dcn[[a, b][p]] += w * kg[p] * f.f0;
                    for s in 0..2 {
                        h[(cn[p], cn[s])] += w * kh[(p, s)] * f.f0;
                    }
                }
                let r2 = squared_distance(coords, a, b);
                let e = edge_damping(
                    HyperDual {
                        f0: r2,
                        f1: 1.0,
                        f2: 1.0,
                        f12: 0.0,
                    },
                    rho,
                );
                let c = n0[a] * n0[b];
                edges[a * n + b] = Edge {
                    c6: c * k,
                    d: [c * kg[0], c * kg[1]],
                    dd: [
                        [c * kh[(0, 0)], c * kh[(0, 1)]],
                        [c * kh[(1, 0)], c * kh[(1, 1)]],
                    ],
                    r2,
                    damp: [e.f0, e.f1, e.f12],
                    g: [0.0; 2],
                };
            }
        }
        for [a, b, c] in triples(coords) {
            let pairs = [(a, b), (a, c), (b, c)];
            let e = pairs.map(|(p, s)| edges[p * n + s]);
            if e[0].c6 * e[1].c6 * e[2].c6 <= 0.0 {
                continue;
            }
            // Over (r2_0, r2_1, r2_2, c6_0, c6_1, c6_2).
            let mut g = [0.0; 6];
            let mut l = [[0.0; 6]; 6];
            for v in 0..6 {
                for w in v..6 {
                    let x = |k: usize, value: f64| HyperDual {
                        f0: value,
                        f1: if k == v { 1.0 } else { 0.0 },
                        f2: if k == w { 1.0 } else { 0.0 },
                        f12: 0.0,
                    };
                    let r2 = std::array::from_fn(|k| x(k, e[k].r2));
                    let damp = std::array::from_fn(|k| {
                        let (s, t) = (x(k, 0.0).f1, x(k, 0.0).f2);
                        HyperDual {
                            f0: e[k].damp[0],
                            f1: e[k].damp[1] * s,
                            f2: e[k].damp[1] * t,
                            f12: e[k].damp[2] * s * t,
                        }
                    });
                    let c6 = std::array::from_fn(|k| x(3 + k, e[k].c6));
                    let y = triple_of_edges(r2, damp, c6);
                    g[v] = y.f1;
                    l[v][w] = y.f12;
                    l[w][v] = y.f12;
                }
            }
            // The Jacobian of the six to the positions and CNs of the three atoms.
            let mut jac = [[0.0; 12]; 6];
            let ends = [(0, 1), (0, 2), (1, 2)];
            for (k, &(p, s)) in ends.iter().enumerate() {
                for x in 0..3 {
                    let d = 2.0 * (coords[pairs[k].0][x] - coords[pairs[k].1][x]);
                    jac[k][4 * p + x] = d;
                    jac[k][4 * s + x] = -d;
                }
                jac[3 + k][4 * p + 3] = e[k].d[0];
                jac[3 + k][4 * s + 3] = e[k].d[1];
                let edge = &mut edges[pairs[k].0 * n + pairs[k].1];
                edge.g[0] += g[k];
                edge.g[1] += g[3 + k];
            }
            let mut lj = [[0.0; 12]; 6];
            for v in 0..6 {
                for w in 0..6 {
                    for x in 0..12 {
                        lj[v][x] += l[v][w] * jac[w][x];
                    }
                }
            }
            let place = |x: usize| {
                let atom = [a, b, c][x / 4];
                if x % 4 < 3 {
                    3 * atom + x % 4
                } else {
                    m + atom
                }
            };
            for x in 0..12 {
                for y in 0..12 {
                    let mut v = 0.0;
                    for k in 0..6 {
                        v += jac[k][x] * lj[k][y];
                    }
                    h[(place(x), place(y))] += v;
                }
            }
        }
        for a in 0..n {
            for b in a + 1..n {
                let e = &edges[a * n + b];
                for x in 0..3 {
                    let v = 2.0 * e.g[0];
                    h[(3 * a + x, 3 * a + x)] += v;
                    h[(3 * b + x, 3 * b + x)] += v;
                    h[(3 * a + x, 3 * b + x)] -= v;
                    h[(3 * b + x, 3 * a + x)] -= v;
                }
                let cn = [m + a, m + b];
                for p in 0..2 {
                    de_dcn[[a, b][p]] += e.g[1] * e.d[p];
                    for s in 0..2 {
                        h[(cn[p], cn[s])] += e.g[1] * e.dd[p][s];
                    }
                }
            }
        }
        // H = E_RR + E_RC J + (E_RC J)^T + J^T E_CC J + sum dE/dCN d^2 CN.
        let j = setup.jacobian.dense(n);
        let rc = h.as_ref().submatrix(0, m, m, n);
        let cc = h.as_ref().submatrix(m, m, n, n);
        let rcj = mul(rc, j.as_ref());
        let jcj = mul(j.transpose(), mul(cc, j.as_ref()).as_ref());
        let second = cn::contract_second(CnKind::RevD4, params, numbers, coords, &de_dcn)?;
        let full = Mat::from_fn(m, m, |x, y| {
            h[(x, y)] + rcj[(x, y)] + rcj[(y, x)] + jcj[(x, y)] + second[(x, y)]
        });
        Ok(Mat::from_fn(m, m, |x, y| {
            0.5 * (full[(x, y)] + full[(y, x)])
        }))
    }
}

/// The two-body pair factors `K_AB s6 / (R + reff)^6` ([`RevD4::pair`]) as functions of the
/// positions, through `R` and the revD4 CNs: their first derivatives.
#[derive(Debug, Clone)]
pub struct PairSlopes {
    /// `(A, B, e, d/dR, d/dCN_A, d/dCN_B)` of the pairs `A < B`, `e = (R_A - R_B)/R`.
    pairs: Vec<(usize, usize, [f64; 3], f64, f64, f64)>,
    /// `dCN/dR` (`N x 3N`).
    cn_jacobian: Mat<f64>,
}

impl PairSlopes {
    /// Build from the coordinates.
    pub fn new(params: &GxtbParams, numbers: &[u8], coords: &[[f64; 3]]) -> MoptResult<Self> {
        let setup = Setup::new(params, numbers, coords)?;
        let n = numbers.len();
        let mut pairs = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                let (d, r) = pair_vector(coords, a, b);
                if r <= MIN_DISTANCE {
                    continue;
                }
                let rho = damping_rho(params, numbers[a], numbers[b]);
                let x = [r, setup.cn[a], setup.cn[b]];
                let (_, g) = crate::math::ad::eval_value_and_gradient(&x, |v| {
                    setup.model.pair(params, numbers[a], numbers[b], v[1], v[2])
                        * two_body_damping(v[0], rho)
                });
                pairs.push((a, b, [d[0] / r, d[1] / r, d[2] / r], g[0], g[1], g[2]));
            }
        }
        let cn_jacobian = setup.jacobian.dense(n);
        Ok(Self { pairs, cn_jacobian })
    }

    /// The change of the pair factors along the displacement `u` (`3N`): `(A, B, d pair_AB)`.
    pub fn along(&self, u: &[f64]) -> Vec<(usize, usize, f64)> {
        let n = self.cn_jacobian.nrows();
        let dcn: Vec<f64> = (0..n)
            .map(|a| (0..3 * n).map(|x| self.cn_jacobian[(a, x)] * u[x]).sum())
            .collect();
        self.pairs
            .iter()
            .map(|&(a, b, e, dr, ca, cb)| {
                let r: f64 = (0..3).map(|k| e[k] * (u[3 * a + k] - u[3 * b + k])).sum();
                (a, b, dr * r + ca * dcn[a] + cb * dcn[b])
            })
            .collect()
    }

    /// `sum_{A<B} w(A, B) d pair_AB/dR` added to `out` (`3N`).
    pub fn contract(&self, w: impl Fn(usize, usize) -> f64, out: &mut [f64]) {
        let n = self.cn_jacobian.nrows();
        let mut de_dcn = vec![0.0; n];
        for &(a, b, e, dr, ca, cb) in &self.pairs {
            let f = w(a, b);
            for k in 0..3 {
                out[3 * a + k] += f * dr * e[k];
                out[3 * b + k] -= f * dr * e[k];
            }
            de_dcn[a] += f * ca;
            de_dcn[b] += f * cb;
        }
        for (x, o) in out.iter_mut().enumerate() {
            for (a, d) in de_dcn.iter().enumerate() {
                *o += d * self.cn_jacobian[(a, x)];
            }
        }
    }
}

impl RevD4 {
    /// `n_A(q_A)` and `dn_A/dq_A` at charges `q` (generic for their changes).
    pub fn charge_scales<T: GxtbScalar>(&self, q: &[T]) -> Vec<(T, T)> {
        self.tanh
            .iter()
            .zip(q)
            .map(|(t, &x)| (charge_scale(t, x), charge_scale_derivative(t, x)))
            .collect()
    }
}

/// The energy of both terms (two-body at the charges `q`, three-body at zero charges) with
/// positions and charges variable together; the revD4 CNs are formed inside.
pub fn energy<T: GxtbScalar>(
    params: &GxtbParams,
    numbers: &[u8],
    coords: &[[T; 3]],
    q: &[T],
) -> MoptResult<T> {
    let n = numbers.len();
    if coords.len() != n || q.len() != n {
        return Err(MoptError::calc(
            "revD4: atoms, coordinates and charges differ in number".to_string(),
        ));
    }
    let model = Model::new(params, numbers)?;
    let real: Vec<[f64; 3]> = coords.iter().map(|x| x.map(Scalar::val)).collect();
    let cn = cn::coordination_numbers_of(CnKind::RevD4, params, numbers, coords)?;
    let tanh: Vec<[f64; 4]> = numbers.iter().map(|&z| params.d4_tanh(z)).collect();
    let mut e = T::zero();
    let mut k = BTreeMap::new();
    for a in 0..n {
        for b in a + 1..n {
            let d: [T; 3] = std::array::from_fn(|x| coords[a][x] - coords[b][x]);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2.val().sqrt() <= MIN_DISTANCE {
                continue;
            }
            let kab = model.pair(params, numbers[a], numbers[b], cn[a], cn[b]);
            k.insert((a, b), kab);
            let rho = damping_rho(params, numbers[a], numbers[b]);
            e -= charge_scale(&tanh[a], q[a])
                * charge_scale(&tanh[b], q[b])
                * kab
                * two_body_damping(r2.sqrt(), rho);
        }
    }
    let neutral: Vec<f64> = tanh.iter().map(|t| charge_scale(t, 0.0)).collect();
    for [a, b, c] in triples(&real) {
        let pairs = [(a, b), (a, c), (b, c)];
        let c6 = pairs.map(|(x, y)| {
            T::from_f64(neutral[x] * neutral[y]) * k.get(&(x, y)).copied().unwrap_or_else(T::zero)
        });
        if c6[0].val() * c6[1].val() * c6[2].val() <= 0.0 {
            continue;
        }
        let rho = pairs.map(|(x, y)| damping_rho(params, numbers[x], numbers[y]));
        e += triple_energy([coords[a], coords[b], coords[c]], c6, rho);
    }
    Ok(e)
}

fn check_charges(numbers: &[u8], q: &[f64]) -> MoptResult<()> {
    if q.len() != numbers.len() {
        return Err(MoptError::calc(format!(
            "revD4: {} charges for {} atoms",
            q.len(),
            numbers.len()
        )));
    }
    Ok(())
}

impl PopulationTerm for RevD4 {
    fn label(&self) -> &'static str {
        "dispersion_sc"
    }

    fn energy<T: GxtbScalar>(&self, pop: &Populations<T>) -> T {
        let n = self.tanh.len();
        let s: Vec<T> = (0..n)
            .map(|a| charge_scale(&self.tanh[a], pop.atomic_charges[a]))
            .collect();
        let mut e = T::zero();
        for a in 0..n {
            for b in a + 1..n {
                e -= s[a] * s[b] * T::from_f64(self.pair[(a, b)]);
            }
        }
        e
    }

    fn add_potentials<T: GxtbScalar>(&self, pop: &Populations<T>, out: &mut Potentials<T>) {
        let n = self.tanh.len();
        let s: Vec<T> = (0..n)
            .map(|a| charge_scale(&self.tanh[a], pop.atomic_charges[a]))
            .collect();
        for a in 0..n {
            let mut v = T::zero();
            for b in 0..n {
                if b != a {
                    v += s[b] * T::from_f64(self.pair[(a, b)]);
                }
            }
            let ds = charge_scale_derivative(&self.tanh[a], pop.atomic_charges[a]);
            add_atom_potential(out, &self.atom_shells, a, -(ds * v));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::density::tests::{check_potentials, closed_shell_fixtures};
    use super::*;

    fn params() -> &'static GxtbParams {
        GxtbParams::get().unwrap()
    }

    /// The two-body energy with gxtb-rs's screening of reference pairs (`|W_a W_b| < 1e-7`
    /// skipped, `W_r = G_r n(q)/n(qref_r)`; `formula/d4srev/scf_energy.rs` `GWCUT`), which
    /// this module leaves out (it is not smooth): the test shows that the screening is the
    /// whole difference to gxtb-rs.
    fn screened_two_body(p: &GxtbParams, z: &[u8], x: &[[f64; 3]], q: &[f64]) -> f64 {
        let setup = Setup::new(p, z, x).unwrap();
        let n = z.len();
        let mut e = 0.0;
        for a in 0..n {
            for b in a + 1..n {
                let (ea, eb) = (&setup.model.elements[&z[a]], &setup.model.elements[&z[b]]);
                let c6 = &setup.model.c6ref[&(z[a], z[b])];
                let wf = |i: u8, j: u8| p.d4_weight_factor(i, j);
                let wa: Vec<f64> = ea
                    .weights(wf(z[a], z[b]), setup.cn[a])
                    .iter()
                    .map(|w| w * charge_scale(&setup.tanh[a], q[a]))
                    .collect();
                let wb: Vec<f64> = eb
                    .weights(wf(z[b], z[a]), setup.cn[b])
                    .iter()
                    .map(|w| w * charge_scale(&setup.tanh[b], q[b]))
                    .collect();
                let mut k = 0.0;
                for (i, u) in wa.iter().enumerate() {
                    for (j, v) in wb.iter().enumerate() {
                        if (u * v).abs() >= 1e-7 {
                            k += u * v * c6[(i, j)];
                        }
                    }
                }
                let r = pair_vector(x, a, b).1;
                e -= k * two_body_damping(r, damping_rho(p, z[a], z[b]));
            }
        }
        e
    }

    #[test]
    fn the_dispersion_energies_are_those_of_gxtb_rs() {
        let mut worst = [0.0_f64; 3];
        for f in closed_shell_fixtures(&[]) {
            let term = RevD4::new(params(), &f.s.numbers, &f.s.coords).unwrap();
            let pop = f.populations("energy_density");
            let e2 = term.energy(&pop);
            let reference = f.step_term("charge.d4");
            let d2 = (e2 - reference).abs();
            let screened =
                screened_two_body(params(), &f.s.numbers, &f.s.coords, &pop.atomic_charges);
            let ds = (screened - reference).abs();
            let d3 = (term.three_body - f.breakdown("dispersion")).abs();
            println!(
                "{}: E2 {e2:.12} ({d2:.1e}; screened as gxtb-rs {ds:.1e}) E3 {:.15} ({d3:.1e})",
                f.name(),
                term.three_body
            );
            worst[0] = worst[0].max(d2);
            worst[1] = worst[1].max(ds);
            worst[2] = worst[2].max(d3);
            let l = f.layout();
            assert!(check_potentials(&term, &l, &pop) <= 1e-11, "{}", f.name());
        }
        println!("largest deviations (E2 smooth, E2 screened, E3): {worst:?}");
        // The smooth E2 differs from gxtb-rs by its screening only (benzene 1.1e-9).
        assert!(
            worst[0] <= 2e-9 && worst[1] <= 1e-11 && worst[2] <= 1e-12,
            "{worst:?}"
        );
    }

    /// A distorted molecule with a fourth atom near the three-body cutoff of two edges.
    fn switch_molecule() -> (Vec<u8>, Vec<[f64; 3]>) {
        (
            vec![8, 1, 1, 6, 17],
            vec![
                [0.0, 0.0, 0.0],
                [1.8, 0.1, 0.0],
                [-0.5, 1.7, 0.2],
                [2.9, 2.6, -1.4],
                [25.3, 0.4, 0.3],
            ],
        )
    }

    /// [`RevD4::explicit_hessian`] is [`RevD4::geometry_hessian`] (1e-12 relative), inside the
    /// switch of the three-body term as well.
    #[test]
    fn the_hessian_over_edges_is_the_hessian() {
        let mut worst = 0.0_f64;
        let mut cases = vec![switch_molecule()];
        cases.extend(
            closed_shell_fixtures(&["benzene", "Ni(CO)4", "CeF4"])
                .into_iter()
                .map(|f| (f.s.numbers.clone(), f.s.coords.clone())),
        );
        for (z, x) in cases {
            let term = RevD4::new(params(), &z, &x).unwrap();
            let q: Vec<f64> = (0..z.len()).map(|a| 0.1 * a as f64 - 0.2).collect();
            let a = term.geometry_hessian(params(), &z, &x, &q).unwrap();
            let b = term.explicit_hessian(params(), &z, &x, &q).unwrap();
            let mut scale = 0.0_f64;
            let mut dev = 0.0_f64;
            for j in 0..a.ncols() {
                for i in 0..a.nrows() {
                    scale = scale.max(a[(i, j)].abs());
                    dev = dev.max((a[(i, j)] - b[(i, j)]).abs());
                }
            }
            println!(
                "revD4 Hessian of {} atoms: {dev:.1e} of {scale:.1e}",
                z.len()
            );
            worst = worst.max(dev / scale);
        }
        assert!(worst <= 1e-12, "{worst:e}");
    }

    fn total(p: &GxtbParams, z: &[u8], x: &[[f64; 3]], q: &[f64]) -> f64 {
        let d = RevD4::new(p, z, x).unwrap();
        let n = z.len();
        let mut e = d.three_body;
        for a in 0..n {
            for b in a + 1..n {
                e -= charge_scale(&d.tanh[a], q[a])
                    * charge_scale(&d.tanh[b], q[b])
                    * d.pair[(a, b)];
            }
        }
        e
    }

    #[test]
    fn the_dispersion_gradient_and_hessian_are_those_of_the_energy() {
        let p = params();
        let mut systems: Vec<(Vec<u8>, Vec<[f64; 3]>)> = closed_shell_fixtures(&["H2O", "Ni(CO)4"])
            .into_iter()
            .map(|f| (f.s.numbers.clone(), f.s.coords.clone()))
            .collect();
        systems.push(switch_molecule());
        for (z, x) in systems {
            let q: Vec<f64> = (0..z.len()).map(|a| 0.1 * ((a % 3) as f64 - 1.0)).collect();
            let d = RevD4::new(p, &z, &x).unwrap();
            // The pair-table gradient is the AD gradient per pair and triple; E3 the sum of
            // the triples one by one.
            let setup = Setup::new(p, &z, &x).unwrap();
            let fast = RevD4::local_gradient(p, &setup, &z, &x, &q);
            let (ad, _) = RevD4::local_derivatives(p, &setup, &z, &x, &q);
            let size = ad.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let apart = fast
                .iter()
                .zip(&ad)
                .fold(0.0_f64, |m, (u, v)| m.max((u - v).abs()));
            let c6 = |a: usize, b: usize| setup.neutral_c6(p, &z, a, b).0;
            let e3: f64 = triples(&x)
                .iter()
                .map(|&[a, b, c]| {
                    let rho = |s: usize, t: usize| damping_rho(p, z[s], z[t]);
                    triple_energy(
                        [x[a], x[b], x[c]],
                        [c6(a, b), c6(a, c), c6(b, c)],
                        [rho(a, b), rho(a, c), rho(b, c)],
                    )
                })
                .sum();
            println!(
                "{z:?}: pair tables vs AD {apart:.1e} of {size:.1e}, E3 {:.1e} of {e3:.1e}",
                (e3 - d.three_body).abs()
            );
            assert!(apart <= 1e-13 * size.max(1e-3), "{apart:e}");
            assert!((e3 - d.three_body).abs() <= 1e-18, "{e3:e}");
            let g = d.geometry_gradient(p, &z, &x, &q).unwrap();
            let hess = d.geometry_hessian(p, &z, &x, &q).unwrap();
            let h = 1e-4;
            let (mut wg, mut wh) = (0.0_f64, 0.0_f64);
            for a in 0..z.len() {
                for k in 0..3 {
                    let mut xp = x.clone();
                    let mut xm = x.clone();
                    xp[a][k] += h;
                    xm[a][k] -= h;
                    let fd = (total(p, &z, &xp, &q) - total(p, &z, &xm, &q)) / (2.0 * h);
                    wg = wg.max((fd - g[a][k]).abs());
                    let gp = d.geometry_gradient(p, &z, &xp, &q).unwrap();
                    let gm = d.geometry_gradient(p, &z, &xm, &q).unwrap();
                    for b in 0..z.len() {
                        for l in 0..3 {
                            let fd = (gp[b][l] - gm[b][l]) / (2.0 * h);
                            wh = wh.max((fd - hess[(3 * b + l, 3 * a + k)]).abs());
                        }
                    }
                }
            }
            println!("{z:?}: revD4 gradient {wg:.1e}, Hessian {wh:.1e}");
            assert!(wg <= 1e-7 && wh <= 1e-6, "{wg:e} {wh:e}");
        }
    }
}
