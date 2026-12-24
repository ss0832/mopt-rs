//! The self-consistent repulsion of g-xTB 2.0.1 (spec §4.4).
//!
//! `E_rep = sum_{A<B} z_A z_B G_AB`, with the geometry factor
//! `G_AB = [k_s exp(-k_a alpha_AB (R + R0_AB)^2) + exp(-alpha_AB (R + R0_AB)^(3/2))]
//! [1 + k1_AB/R + kpen_AB (Rbar/R)^2 + k3 (Rbar/R)^3 + k4 (Rbar/R)^4] cut(R)`
//! and the charges of the **SCF** (Mulliken atomic charges): `z_A = zeff_A (1 - kq_A q_A)`.
//!
//! - `alpha_A = pa_rep_alpha (1 + pa_rep_cn f(CN_A))` (g-xTB CN, [`super::basis::smooth_sqrt`]),
//!   `alpha_AB = alpha_A alpha_B / (alpha_A + alpha_B)`; `R0_AB = sqrt(roff_A roff_B)`;
//!   `k1_AB = 1/2 (k1_A + k1_B)` (the term is `k1_AB / R`, not scaled by a radius);
//!   `kpen_AB = 1/2 (kpen_A + kpen_B)` with `kpen` = [`KPEN_LIGHT`] (Z <= 2) or
//!   [`KPEN_HEAVY`]; `Rbar = 1/2 (s_A + s_B) R^D3_AB` (Bohr) the shared vdW pair radius;
//!   `cut` the smooth switch replacing the program's hard cutoff of [`CUTOFF`] Bohr
//!   ([`crate::pes::native::switching::switch_off`] over [`super::cn::CUTOFF_WIDTH`]; at 50 Bohr
//!   `G` underflows, so the switch changes nothing but the smoothness).
//!
//! gxtb-rs 0.5.2 `formula/repulsion.rs` (`pair_kernel_value`, `repulsion_scaled_zeff`,
//! `repulsion_scaled_alpha`, `RepulsionPair::reference_radius`); the charges enter every SCF
//! iteration (`integrals/charge_stage.rs`, `include_repulsion_scc_feedback`). The skeleton's
//! 25 Bohr cutoff is gxtb-rs's 50 (`CalculationOptions::repulsion_cutoff_bohr`).
//!
//! It is a [`PopulationTerm`] (its potential `dE/dq_A` enters the Fock matrix every
//! iteration); `G_AB` is a pair function over [`GxtbScalar`] for its geometry derivatives.
//! Reference key: `repulsion` (gxtb-rs CLI `charge.repulsion`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over atom pairs read clearer here.
#![allow(clippy::needless_range_loop)]

use std::ops::Range;

use faer::Mat;

use super::basis::smooth_sqrt;
use super::cn::CUTOFF_WIDTH;
use super::coulomb::{add_atom_potential, pair_vector, shell_ranges, PopulationTerm};
use super::density::{Populations, Potentials};
use super::params::GxtbParams;
use super::scalar::{dual_partials, GxtbScalar};
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{eval_value_and_gradient, Dual, Scalar};
use crate::pes::native::switching::switch_off;

/// `k_s` of the Gaussian part.
pub const KS: f64 = 0.0046511298;
/// `k_a` of the Gaussian part.
pub const KA: f64 = 0.73;
/// `k3`.
pub const K3: f64 = 0.011095539524126988;
/// `k4`.
pub const K4: f64 = 0.011607795128002491;
/// `kpen` for Z <= 2.
pub const KPEN_LIGHT: f64 = 0.012098131381864387;
/// `kpen` for Z > 2.
pub const KPEN_HEAVY: f64 = 0.008544252691968662;
/// Program cutoff (Bohr; gxtb-rs `repulsion_cutoff_bohr`).
pub const CUTOFF: f64 = 50.0;

/// Pairs closer than this (Bohr) are coincident atoms and skipped.
const MIN_DISTANCE: f64 = 1e-14;

/// The repulsion of one structure.
#[derive(Debug, Clone, PartialEq)]
pub struct Repulsion {
    /// `G_AB` (`N x N`, symmetric, zero diagonal).
    pub pair: Mat<f64>,
    /// `zeff_A`.
    pub zeff: Vec<f64>,
    /// `kq_A`.
    pub kq: Vec<f64>,
    /// The shells of every atom (the potential of `q_A` goes to each).
    pub atom_shells: Vec<Range<usize>>,
}

/// The geometry factor of one pair, generic for its derivatives (`r` the distance,
/// `alpha_ab`, `r0`, `k1`, `kpen`, `rbar` as above; the CN enters through `alpha_ab`), without
/// the cutoff switch. In the order of operations of gxtb-rs `pair_kernel_value`.
pub fn pair_factor<T: GxtbScalar>(r: T, alpha_ab: T, r0: f64, k1: f64, kpen: f64, rbar: f64) -> T {
    let c = T::from_f64;
    let t = c(rbar) / r;
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t2 * t2;
    let poly = T::one() + c(k1) / r + c(kpen) * t2 + c(K3) * t3 + c(K4) * t4;
    let base = r + c(r0);
    let e1 = (-(alpha_ab * base.powf(1.5))).exp();
    let e2 = (-(c(KA) * alpha_ab * base * base)).exp();
    poly * (e1 + c(KS) * e2)
}

/// The constants of one pair: `(r0, k1, kpen, rbar)`.
fn pair_constants(params: &GxtbParams, za: u8, zb: u8) -> (f64, f64, f64, f64) {
    let (a, b) = (params.repulsion(za), params.repulsion(zb));
    let kpen = |z: u8| {
        if params.element(z) <= 2 {
            KPEN_LIGHT
        } else {
            KPEN_HEAVY
        }
    };
    (
        (a[1] * b[1]).max(0.0).sqrt(),
        0.5 * (a[5] + b[5]),
        0.5 * (kpen(za) + kpen(zb)),
        0.5 * (params.rvdw_scale(za) + params.rvdw_scale(zb)) * params.d3_pair_radius(za, zb),
    )
}

/// `alpha_A(CN)`.
fn alpha<T: GxtbScalar>(params: &GxtbParams, z: u8, cn: T) -> T {
    let p = params.repulsion(z);
    T::from_f64(p[0]) * (T::one() + T::from_f64(p[3]) * smooth_sqrt(cn))
}

/// `G_AB` with the cutoff switch, as a function of the distance and the two exponents.
fn pair_energy_factor<T: GxtbScalar>(r: T, alpha_a: T, alpha_b: T, k: (f64, f64, f64, f64)) -> T {
    if r.val() >= CUTOFF + CUTOFF_WIDTH {
        return T::zero();
    }
    let ab = alpha_a * alpha_b / (alpha_a + alpha_b);
    pair_factor(r, ab, k.0, k.1, k.2, k.3) * switch_off(r, CUTOFF, CUTOFF + CUTOFF_WIDTH)
}

fn check(numbers: &[u8], coords: &[[f64; 3]], cn: &[f64]) -> MoptResult<()> {
    if coords.len() != numbers.len() || cn.len() != numbers.len() {
        return Err(MoptError::calc(
            "g-xTB repulsion: atoms, coordinates and CNs differ in number".to_string(),
        ));
    }
    Ok(())
}

impl Repulsion {
    /// Build from the coordinates and the g-xTB CN.
    ///
    /// Test: energy at gxtb-rs's densities of nine molecules against its `charge.repulsion`
    /// (1e-9 Eh).
    pub fn new(
        params: &GxtbParams,
        numbers: &[u8],
        coords: &[[f64; 3]],
        cn: &[f64],
    ) -> MoptResult<Self> {
        check(numbers, coords, cn)?;
        let n = numbers.len();
        let al: Vec<f64> = numbers
            .iter()
            .zip(cn)
            .map(|(&z, &x)| alpha(params, z, x))
            .collect();
        let mut pair = Mat::zeros(n, n);
        for a in 0..n {
            for b in a + 1..n {
                let (_, r) = pair_vector(coords, a, b);
                if r <= MIN_DISTANCE {
                    continue;
                }
                let g = pair_energy_factor(
                    r,
                    al[a],
                    al[b],
                    pair_constants(params, numbers[a], numbers[b]),
                );
                pair[(a, b)] = g;
                pair[(b, a)] = g;
            }
        }
        Ok(Self {
            pair,
            zeff: numbers.iter().map(|&z| params.repulsion(z)[2]).collect(),
            kq: numbers.iter().map(|&z| params.repulsion(z)[4]).collect(),
            atom_shells: shell_ranges(params, numbers)?,
        })
    }

    /// `dE/dR` (explicit) and `dE/dCN` at fixed atomic charges `q`.
    ///
    /// Test: central differences of the energy rebuilt at displaced geometries (CN fixed) and
    /// CNs (geometry fixed), inside the cutoff switch as well (1e-7).
    pub fn geometry_gradient(
        &self,
        params: &GxtbParams,
        numbers: &[u8],
        coords: &[[f64; 3]],
        cn: &[f64],
        q: &[f64],
    ) -> MoptResult<(Vec<[f64; 3]>, Vec<f64>)> {
        check(numbers, coords, cn)?;
        let n = numbers.len();
        let z: Vec<f64> = (0..n)
            .map(|a| self.zeff[a] * (1.0 - self.kq[a] * q[a]))
            .collect();
        let al: Vec<Dual> = numbers
            .iter()
            .zip(cn)
            .map(|(&zz, &x)| alpha(params, zz, Dual::variable(x)))
            .collect();
        let mut grad = vec![[0.0; 3]; n];
        let mut de_dcn = vec![0.0; n];
        for a in 0..n {
            for b in a + 1..n {
                let (d, r) = pair_vector(coords, a, b);
                if r <= MIN_DISTANCE || r >= CUTOFF + CUTOFF_WIDTH {
                    continue;
                }
                let k = pair_constants(params, numbers[a], numbers[b]);
                let (_, g) = eval_value_and_gradient(&[r, al[a].re, al[b].re], |v| {
                    Dual::constant(z[a] * z[b]) * pair_energy_factor(v[0], v[1], v[2], k)
                });
                for x in 0..3 {
                    grad[a][x] += g[0] * d[x] / r;
                    grad[b][x] -= g[0] * d[x] / r;
                }
                de_dcn[a] += g[1] * al[a].eps;
                de_dcn[b] += g[2] * al[b].eps;
            }
        }
        Ok((grad, de_dcn))
    }
}

impl PopulationTerm for Repulsion {
    fn label(&self) -> &'static str {
        "repulsion"
    }

    fn energy<T: GxtbScalar>(&self, pop: &Populations<T>) -> T {
        let n = self.zeff.len();
        let z: Vec<T> = (0..n)
            .map(|a| {
                T::from_f64(self.zeff[a])
                    * (T::one() - T::from_f64(self.kq[a]) * pop.atomic_charges[a])
            })
            .collect();
        let mut e = T::zero();
        for a in 0..n {
            for b in a + 1..n {
                e += z[a] * z[b] * T::from_f64(self.pair[(a, b)]);
            }
        }
        e
    }

    fn add_potentials<T: GxtbScalar>(&self, pop: &Populations<T>, out: &mut Potentials<T>) {
        let n = self.zeff.len();
        let z: Vec<T> = (0..n)
            .map(|a| {
                T::from_f64(self.zeff[a])
                    * (T::one() - T::from_f64(self.kq[a]) * pop.atomic_charges[a])
            })
            .collect();
        for a in 0..n {
            let mut v = T::zero();
            for b in 0..n {
                if b != a {
                    v += z[b] * T::from_f64(self.pair[(a, b)]);
                }
            }
            add_atom_potential(
                out,
                &self.atom_shells,
                a,
                T::from_f64(-self.zeff[a] * self.kq[a]) * v,
            );
        }
    }
}

/// The first derivatives of the repulsion over positions, g-xTB CNs and atomic charges.
#[derive(Debug, Clone)]
pub struct RepulsionDerivatives {
    /// `dE/dq_A`.
    pub potential: Vec<Dual>,
    /// `dE/dR_A` at fixed CN and charges.
    pub positions: Vec<[Dual; 3]>,
    /// `dE/dCN_A`.
    pub de_dcn: Vec<Dual>,
}

/// The first derivatives of the repulsion and their change along a joint change of positions,
/// g-xTB CNs and atomic charges (the dual parts; per pair three hyper-dual passes of `G_AB`).
///
/// Test: the values against [`Repulsion::geometry_gradient`], the dual parts against central
/// differences (1e-8).
pub fn derivatives(
    params: &GxtbParams,
    numbers: &[u8],
    coords: &[[Dual; 3]],
    cn: &[Dual],
    q: &[Dual],
) -> RepulsionDerivatives {
    derivatives_along(params, numbers, coords, cn, q, &vec![0.0; numbers.len()])
}

/// [`derivatives`] with the effective nuclear charges changing by `dzeff` along the dual parts as
/// well.
///
/// Test: [`super::cap_response`].
pub(super) fn derivatives_along(
    params: &GxtbParams,
    numbers: &[u8],
    coords: &[[Dual; 3]],
    cn: &[Dual],
    q: &[Dual],
    dzeff: &[f64],
) -> RepulsionDerivatives {
    let n = numbers.len();
    let zero = Dual::constant(0.0);
    let z: Vec<(Dual, Dual)> = (0..n)
        .map(|a| {
            let p = params.repulsion(numbers[a]);
            let zeff = Dual {
                re: p[2],
                eps: dzeff[a],
            };
            (
                zeff * (Dual::constant(1.0) - Dual::constant(p[4]) * q[a]),
                -(zeff * Dual::constant(p[4])),
            )
        })
        .collect();
    let al: Vec<(Dual, Dual)> = (0..n)
        .map(|a| {
            let (v, g) = dual_partials([cn[a]], |x| alpha(params, numbers[a], x[0]));
            (v, g[0])
        })
        .collect();
    let mut out = RepulsionDerivatives {
        potential: vec![zero; n],
        positions: vec![[zero; 3]; n],
        de_dcn: vec![zero; n],
    };
    for a in 0..n {
        for b in a + 1..n {
            let d: [Dual; 3] = std::array::from_fn(|k| coords[a][k] - coords[b][k]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r.re <= MIN_DISTANCE || r.re >= CUTOFF + CUTOFF_WIDTH {
                continue;
            }
            let k = pair_constants(params, numbers[a], numbers[b]);
            let (g, s) = dual_partials([r, al[a].0, al[b].0], |x| {
                pair_energy_factor(x[0], x[1], x[2], k)
            });
            let w = z[a].0 * z[b].0;
            let f = w * s[0] / r;
            for x in 0..3 {
                out.positions[a][x] += f * d[x];
                out.positions[b][x] -= f * d[x];
            }
            out.de_dcn[a] += w * s[1] * al[a].1;
            out.de_dcn[b] += w * s[2] * al[b].1;
            out.potential[a] += z[a].1 * z[b].0 * g;
            out.potential[b] += z[b].1 * z[a].0 * g;
        }
    }
    out
}

/// The repulsion energy with positions, g-xTB CNs and atomic charges variable together.
pub fn energy<T: GxtbScalar>(
    params: &GxtbParams,
    numbers: &[u8],
    coords: &[[T; 3]],
    cn: &[T],
    q: &[T],
) -> T {
    let n = numbers.len();
    let z: Vec<T> = (0..n)
        .map(|a| {
            let p = params.repulsion(numbers[a]);
            T::from_f64(p[2]) * (T::one() - T::from_f64(p[4]) * q[a])
        })
        .collect();
    let al: Vec<T> = (0..n).map(|a| alpha(params, numbers[a], cn[a])).collect();
    let mut e = T::zero();
    for a in 0..n {
        for b in a + 1..n {
            let d: [T; 3] = std::array::from_fn(|k| coords[a][k] - coords[b][k]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r.val() <= MIN_DISTANCE {
                continue;
            }
            let k = pair_constants(params, numbers[a], numbers[b]);
            e += z[a] * z[b] * pair_energy_factor(r, al[a], al[b], k);
        }
    }
    e
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::cn::{coordination_numbers, CnKind};
    use super::super::density::tests::{check_potentials, closed_shell_fixtures};
    use super::*;

    fn params() -> &'static GxtbParams {
        GxtbParams::get().unwrap()
    }

    #[test]
    fn the_repulsion_energy_is_that_of_gxtb_rs() {
        let mut worst = 0.0_f64;
        for f in closed_shell_fixtures(&[]) {
            let term = Repulsion::new(params(), &f.s.numbers, &f.s.coords, &f.cn).unwrap();
            let pop = f.populations("energy_density");
            let e = term.energy(&pop);
            let dev = (e - f.step_term("charge.repulsion")).abs();
            println!("{}: repulsion {e:.12} {dev:.1e}", f.name());
            worst = worst.max(dev);
            let l = f.layout();
            assert!(check_potentials(&term, &l, &pop) <= 1e-11, "{}", f.name());
        }
        println!("largest repulsion deviation {worst:.1e}");
        assert!(worst <= 1e-9, "{worst:e}");
    }

    /// Against central differences, including a pair inside the cutoff switch (a heavy pair
    /// stretched to 50.4 Bohr, scaled so that `G` is not zero there).
    #[test]
    fn the_repulsion_gradient_is_that_of_the_energy() {
        let p = params();
        let mut systems: Vec<(Vec<u8>, Vec<[f64; 3]>, Vec<f64>)> =
            closed_shell_fixtures(&["H2O", "Ni(CO)4"])
                .into_iter()
                .map(|f| {
                    let q = f.populations("energy_density").atomic_charges;
                    (f.s.numbers.clone(), f.s.coords.clone(), q)
                })
                .collect();
        systems.push((
            vec![55, 55],
            vec![[0.0; 3], [0.3, 0.2, 50.4]],
            vec![0.1, -0.1],
        ));
        for (numbers, coords, q) in systems {
            let cn = coordination_numbers(CnKind::Gxtb, p, &numbers, &coords).unwrap();
            let energy = |x: &[[f64; 3]], cn: &[f64]| {
                let r = Repulsion::new(p, &numbers, x, cn).unwrap();
                let n = numbers.len();
                let mut e = 0.0;
                for a in 0..n {
                    for b in a + 1..n {
                        e += r.zeff[a]
                            * (1.0 - r.kq[a] * q[a])
                            * r.zeff[b]
                            * (1.0 - r.kq[b] * q[b])
                            * r.pair[(a, b)];
                    }
                }
                e
            };
            let term = Repulsion::new(p, &numbers, &coords, &cn).unwrap();
            let (g, gc) = term
                .geometry_gradient(p, &numbers, &coords, &cn, &q)
                .unwrap();
            let h = 1e-4;
            let mut worst = 0.0_f64;
            let scale = g
                .iter()
                .flatten()
                .fold(0.0_f64, |m, x| m.max(x.abs()))
                .max(1e-300);
            for a in 0..numbers.len() {
                for k in 0..3 {
                    let mut xp = coords.clone();
                    let mut xm = coords.clone();
                    xp[a][k] += h;
                    xm[a][k] -= h;
                    let fd = (energy(&xp, &cn) - energy(&xm, &cn)) / (2.0 * h);
                    worst = worst.max((fd - g[a][k]).abs() / scale.max(1.0));
                }
                let mut cp = cn.clone();
                let mut cm = cn.clone();
                cp[a] += h;
                cm[a] -= h;
                let fd = (energy(&coords, &cp) - energy(&coords, &cm)) / (2.0 * h);
                worst = worst.max((fd - gc[a]).abs());
            }
            println!("{numbers:?}: repulsion gradient deviation {worst:.1e} (scale {scale:.1e})");
            assert!(worst <= 1e-7, "{worst:e}");
        }
    }
}
