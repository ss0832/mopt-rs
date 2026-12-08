//! The repulsion of GFN2-xTB (C. Bannwarth, S. Ehlert, S. Grimme, J. Chem. Theory Comput.
//! 2019, 15, 1652, DOI 10.1021/acs.jctc.8b01176):
//! `E = sum_(A<B) Y_A Y_B exp(-sqrt(alpha_A alpha_B) R^k) / R`, `k = 1.5`, and `k = 1` between
//! two atoms of H and He (xtb `src/xtb/repulsion.F90`, `kExp`, `kExpLight`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Mat;

use super::hamiltonian::{diff, dot};
use super::hessian::{add_pair, radial};
use super::params::{Gfn2Element, REP_KEXP, REP_KEXP_LIGHT};

/// The exponent of the distance of the pair of elements `a`, `b`.
fn exponent(a: &Gfn2Element, b: &Gfn2Element) -> f64 {
    if a.z > 2 || b.z > 2 {
        REP_KEXP
    } else {
        REP_KEXP_LIGHT
    }
}

/// Repulsion energy; its gradient is added to `grad` (flat, 3N).
pub fn repulsion(el: &[&Gfn2Element], x: &[[f64; 3]], grad: &mut [f64]) -> f64 {
    let mut energy = 0.0;
    for i in 0..x.len() {
        for j in 0..i {
            let alpha = (el[i].rep_alpha * el[j].rep_alpha).sqrt();
            let zz = el[i].rep_zeff * el[j].rep_zeff;
            let kexp = exponent(el[i], el[j]);
            let d = diff(x, i, j);
            let r2 = dot(d, d);
            let r = r2.sqrt();
            let rk = r.powf(kexp);
            let e = zz * (-alpha * rk).exp() / r;
            energy += e;
            let f = -(alpha * rk * kexp + 1.0) * e / r2;
            for k in 0..3 {
                grad[3 * i + k] += f * d[k];
                grad[3 * j + k] -= f * d[k];
            }
        }
    }
    energy
}

/// The Hessian of the repulsion, added to `h`: pair by pair, `E(r)` with `E' = -E (k u + 1) / r`
/// and `E'' = E ((k u + 1)^2 - k^2 u + k u + 1) / r^2`, `u = alpha r^k`.
pub fn repulsion_hessian(el: &[&Gfn2Element], x: &[[f64; 3]], h: &mut Mat<f64>) {
    for i in 0..x.len() {
        for j in 0..i {
            let alpha = (el[i].rep_alpha * el[j].rep_alpha).sqrt();
            let zz = el[i].rep_zeff * el[j].rep_zeff;
            let kexp = exponent(el[i], el[j]);
            let d = diff(x, i, j);
            let r = dot(d, d).sqrt();
            let u = alpha * r.powf(kexp);
            let e = zz * (-u).exp() / r;
            let ku1 = kexp * u + 1.0;
            let f1 = -e * ku1 / r;
            let f2 = e * (ku1 * ku1 - kexp * kexp * u + ku1) / (r * r);
            add_pair(h, i, j, &radial(d, f1, f2));
        }
    }
}
