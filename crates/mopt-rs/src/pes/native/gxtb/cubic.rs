//! Analytic third derivatives of the energy along displacement patterns (2n+1 rule; the
//! counterpart of gxtb-rs 0.5.2 `response/cubic_force.rs`, `response/third_derivative.rs`).
//!
//! The energy is `f(R, t)` with `t` the parameters of the occupied orbitals, stationary in `t`
//! at every structure. Along `R + e1 a + e2 b + e3 c` with the first-order responses
//! `t = e1 t_a + e2 t_b + e3 t_c` (one coupled-perturbed solution per pattern, [`super::hessian`])
//! the coefficient of `e1 e2 e3` of `f` over the jets of [`super::jet`] is the third derivative:
//! the second-order responses meet `f_tt t_c + f_tR c = 0` and the third-order ones `f_t = 0`
//! (gxtb-rs assembles the same sum term by term; here the energy functional is evaluated once
//! per triple over jets, so that every intermediate takes part exactly and the same code serves
//! R, U, RO and G).
//!
//! **Parametrization** (any smooth one with the right first order will do): per channel
//! `Y = C_occ + dC_occ`, `P = w Y (Y^dagger S' Y)^-1 Y^dagger` (the projector on the span of `Y` in
//! the metric of the displaced structure); RO: the alpha projector on the closed and open
//! columns, the beta one on the closed columns, whose span the alpha one contains along the whole
//! path. At a finite electronic temperature (R, U, G) the parameters are the density matrix `G`
//! itself in the basis `C (C^dagger S' C)^-1/2` (any Hermitian matrix of the right trace) and the
//! free energy has the entropy `kT tr s(G)`, whose third derivative along the path is a sum over
//! second divided differences of the Fermi function ([`thermal`]; gxtb-rs
//! `response/thermal_nuclear.rs`).
//!
//! **Every term over jets**: the four CNs, the EEQ-BC charges
//! ([`super::eeqbc::EeqbcSolution::charges_along`]), `q_eff` and the contraction coefficients, all
//! integrals ([`super::integrals::block_of`]), H0 blocks, anisotropy, ACP, the populations, the
//! population terms ([`super::coulomb::energy`], [`super::repulsion::energy`],
//! [`super::dispersion::energy`]) and exchange.
//!
//! **Cost.** Per pattern one coupled-perturbed solution; per triple one evaluation of the energy
//! over jets (27 multiplications per product): the integrals dominate. The triples run in
//! parallel.
//!
//! The coefficient of `e1 e2` is the second derivative along two patterns, an independent
//! evaluation of the Hessian that the tests compare with [`super::hessian`].
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over AOs, shells and atoms read clearer here.
#![allow(clippy::needless_range_loop)]

use faer::{c64, Mat};
use rayon::prelude::*;

use super::basis::{self, aos_of, primitive_norm, BasisKind, QeffWeights};
use super::cn::{self, CnKind};
use super::coulomb::{self, PopulationTerm};
use super::density::{scf_metric, Populations};
use super::dispersion;
use super::eeqbc::EeqbcSetup;
use super::exchange;
use super::functional::Functional;
use super::geometry::GeometryLayer;
use super::h0;
use super::hessian::Derivatives;
use super::integrals::{self, PairOperators, VariableShell};
use super::jet::{Jet3, JetMat, JET, TOP};
use super::metric_tangent::MetricTangent;
use super::params::GxtbParams;
use super::repulsion;
use super::response::{
    second_difference, KeptResponse, OccupiedOrbitals, OccupiedSet, Starts, ThermalOrbitals,
};
use super::scf::ScfSolution;
use super::tangent::ChargeForm;
use crate::error::{MoptError, MoptResult};
use crate::math::ad::Scalar;

/// The first-order data of one pattern.
struct Pattern {
    displacement: Vec<f64>,
    occupied: OccupiedSet,
}

/// The geometry layer of one path, over jets (what does not depend on the density).
struct Layer {
    coords: Vec<[Jet3; 3]>,
    cn: Vec<Jet3>,
    scf: Vec<VariableShell<Jet3>>,
    h0: Vec<VariableShell<Jet3>>,
    /// `S'` (with the shift of the metric).
    metric: JetMat<f64>,
    dipole: Vec<JetMat<f64>>,
    quadrupole: Vec<JetMat<f64>>,
}

/// The spin-summed density, the magnetization densities and the exchange components of a
/// path.
struct Density {
    total: JetMat<f64>,
    magnetization: Vec<JetMat<f64>>,
    /// `(weight, X)`.
    components: Vec<(f64, JetMat<f64>)>,
    /// `-TS` (zero at integer occupations).
    entropy: Jet3,
}

fn c(v: f64) -> Jet3 {
    Jet3::from_f64(v)
}

fn variable_shells(
    params: &GxtbParams,
    geom: &GeometryLayer,
    kind: BasisKind,
    q: &[Jet3],
    cn_basis: &[Jet3],
) -> MoptResult<Vec<VariableShell<Jet3>>> {
    let layout = &geom.layout;
    layout
        .shells
        .iter()
        .map(|s| {
            let z = layout.numbers[s.atom];
            let w = QeffWeights::of(params, z, kind);
            let q_eff = basis::effective_charge(&w, q[s.atom], cn_basis[s.atom]);
            let prim = params.qvszp_primitives(z, s.local);
            let scale = match kind {
                BasisKind::Scf => 1.0,
                BasisKind::H0 => params.h0_exponent_scale(z, s.local),
            };
            let exponents: Vec<f64> = prim.exponents.iter().map(|a| a * scale).collect();
            let coefficients =
                basis::normalized_coefficients(s.l, &exponents, prim.c0, prim.c1, q_eff)?
                    .into_iter()
                    .zip(&exponents)
                    .map(|(x, &a)| x * c(primitive_norm(s.l, a)))
                    .collect();
            Ok(VariableShell {
                l: s.l,
                exponents,
                coefficients,
            })
        })
        .collect()
}

fn difference(x: &[[Jet3; 3]], a: usize, b: usize) -> [Jet3; 3] {
    std::array::from_fn(|k| x[b][k] - x[a][k])
}

impl Layer {
    fn new(
        params: &GxtbParams,
        setup: &EeqbcSetup,
        geom: &GeometryLayer,
        u: [&[f64]; 3],
    ) -> MoptResult<Self> {
        let layout = &geom.layout;
        let n = layout.n_ao();
        let coords: Vec<[Jet3; 3]> = geom
            .coords
            .iter()
            .enumerate()
            .map(|(a, x)| {
                std::array::from_fn(|k| {
                    Jet3::linear(x[k], [u[0][3 * a + k], u[1][3 * a + k], u[2][3 * a + k]])
                })
            })
            .collect();
        let numbers = &geom.numbers;
        let cn = cn::coordination_numbers_of(CnKind::Gxtb, params, numbers, &coords)?;
        let cn_basis = cn::coordination_numbers_of(CnKind::Basis, params, numbers, &coords)?;
        let q = geom.eeqbc.charges_along(params, setup, &coords)?;
        let scf = variable_shells(params, geom, BasisKind::Scf, &q, &cn_basis)?;
        let h0 = variable_shells(params, geom, BasisKind::H0, &q, &cn_basis)?;
        let ns = layout.n_shells();
        let pairs: Vec<(usize, usize)> =
            (0..ns).flat_map(|i| (0..ns).map(move |j| (i, j))).collect();
        let blocks: Vec<Vec<Jet3>> = pairs
            .par_iter()
            .map(|&(i, j)| {
                let (a, b) = (layout.shells[i].atom, layout.shells[j].atom);
                let d = if a == b {
                    [c(0.0); 3]
                } else {
                    difference(&coords, a, b)
                };
                integrals::block_of(&scf[i], &scf[j], d, PairOperators::Moments)
            })
            .collect();
        let empty = || JetMat::<f64>::of(n, n, |_, _| c(0.0));
        let mut raw: Vec<JetMat<f64>> = (0..10).map(|_| empty()).collect();
        for (&(i, j), block) in pairs.iter().zip(&blocks) {
            let (si, sj) = (&layout.shells[i], &layout.shells[j]);
            let (na, nb) = (aos_of(si.l), aos_of(sj.l));
            for ma in 0..na {
                for mb in 0..nb {
                    let at = |o: usize| block[(o * na + ma) * nb + mb];
                    let half = c(0.5) * (at(4) + at(6) + at(9));
                    let t = c(1.5);
                    let values = [
                        at(0),
                        at(1),
                        at(2),
                        at(3),
                        t * at(4) - half,
                        t * at(5),
                        t * at(6) - half,
                        t * at(7),
                        t * at(8),
                        t * at(9) - half,
                    ];
                    let (mu, nu) = (si.first_ao + ma, sj.first_ao + mb);
                    for (m, v) in raw.iter_mut().zip(values) {
                        for (s, x) in v.0.into_iter().enumerate() {
                            m.c[s][(mu, nu)] = x;
                        }
                    }
                }
            }
        }
        let quadrupole = raw.split_off(4);
        let dipole = raw.split_off(1);
        let overlap = &raw[0];
        let symmetric = JetMat::of(n, n, |i, j| c(0.5) * (overlap.at(i, j) + overlap.at(j, i)));
        let mut metric = match &geom.metric_floor {
            Some(f) => floored(&symmetric, &MetricTangent::new(f)),
            None => symmetric,
        };
        metric.c[0] = scf_metric(&geom.integrals.overlap);
        Ok(Self {
            coords,
            cn,
            scf,
            h0,
            metric,
            dipole,
            quadrupole,
        })
    }
}

/// The floored metric of an overlap over jets (its value is set by the caller).
fn floored(s: &JetMat<f64>, f: &MetricTangent) -> JetMat<f64> {
    let x = &s.c;
    let mut out: Vec<Mat<f64>> = x.iter().map(|m| f.first(m)).collect();
    for (k, i, j) in [(3, 1, 2), (5, 1, 4), (6, 2, 4)] {
        out[k] += &f.second(&x[i], &x[j]);
    }
    for (i, j) in [(1, 6), (2, 5), (4, 3)] {
        out[TOP] += &f.second(&x[i], &x[j]);
    }
    out[TOP] += &f.third(&x[1], &x[2], &x[4]);
    JetMat { c: out }
}

/// `w Y (Y^dagger S Y)^-1 Y^dagger` of `Y = c + sum_i e_i d_i`.
fn projector<E: super::response::Field>(
    occupied: [&OccupiedOrbitals<E>; 3],
    s: &JetMat<E>,
) -> JetMat<E> {
    let y = JetMat::linear(
        &occupied[0].coefficients,
        [
            &occupied[0].change,
            &occupied[1].change,
            &occupied[2].change,
        ],
    );
    let yh = y.adjoint();
    let o = yh.mul(&s.mul(&y));
    let w = occupied[0].weight;
    let p = y.mul(&o.inverse_near_identity()).mul(&yh);
    let zero = JetMat::from_fn(p.c[0].nrows(), p.c[0].ncols(), |_, _, _| E::new(0.0, 0.0));
    zero.plus(&p, w)
}

/// `w L G L^dagger` of `G = f + sum_i e_i dG_i` with `L = C (C^dagger S C)^-1/2`, and the jet of
/// `-TS = w kT tr s(G)`, `s(x) = x ln x + (1 - x) ln(1 - x)`: with `kT s'(f) = mu - e` its
/// derivatives along the path are `-sum_p (e_p - mu) dG_pp`, `sum_pq L_pq g_pq g_qp` and `sum_pqr
/// f[e_p, e_q, e_r] (g_pq g'_qr g''_rp + g_pq g''_qr g'_rp)` with the slopes `g` of the patterns
/// and the second divided differences of the Fermi function.
fn thermal<E: super::response::Field>(
    o: [&ThermalOrbitals<E>; 3],
    s: &JetMat<E>,
) -> (JetMat<E>, Jet3) {
    let x = o[0];
    let m = x.coefficients.ncols();
    let zero = E::new(0.0, 0.0);
    let constant = JetMat::from_fn(x.coefficients.nrows(), m, |k, i, j| {
        if k == 0 {
            x.coefficients[(i, j)]
        } else {
            zero
        }
    });
    let diagonal = Mat::from_fn(m, m, |i, j| {
        E::new(if i == j { x.occupations[i] } else { 0.0 }, 0.0)
    });
    let g = JetMat::linear(&diagonal, [&o[0].change, &o[1].change, &o[2].change]);
    let overlap = constant.adjoint().mul(&s.mul(&constant));
    let l = constant.mul(&overlap.inverse_sqrt_near_identity());
    let p = l.mul(&g).mul(&l.adjoint());
    let empty = JetMat::from_fn(p.c[0].nrows(), p.c[0].ncols(), |_, _, _| zero);
    let p = empty.plus(&p, x.weight);
    let mut t = [0.0; JET];
    if !x.mu.is_finite() {
        // An empty or a full channel.
        return (p, Jet3(t));
    }
    for i in 0..m {
        let f = x.occupations[i];
        let plogp = |y: f64| if y > 0.0 { y * y.ln() } else { 0.0 };
        t[0] += x.kt * (plogp(f) + plogp(1.0 - f));
        for k in 0..3 {
            t[1 << k] -= (x.energies[i] - x.mu) * o[k].change[(i, i)].re();
        }
        for j in 0..m {
            for (k, n) in [(0, 1), (0, 2), (1, 2)] {
                // L g_pq g_qp = -dG_pq g_qp.
                let (u, v) = (o[k].change[(i, j)], o[n].slope[(j, i)]);
                t[(1 << k) | (1 << n)] -= u.re() * v.re() - u.im() * v.im();
            }
        }
    }
    // A_pq (B_qr C_rp + C_qr B_rp): no factorization, m^3 terms.
    let product = |u: (f64, f64), v: (f64, f64)| (u.0 * v.0 - u.1 * v.1, u.0 * v.1 + u.1 * v.0);
    let at = |k: usize, i: usize, j: usize| (o[k].slope[(i, j)].re(), o[k].slope[(i, j)].im());
    for i in 0..m {
        for j in 0..m {
            let a = at(0, i, j);
            for r in 0..m {
                let f =
                    second_difference([x.energies[i], x.energies[j], x.energies[r]], x.mu, x.kt);
                let (y, z) = (
                    product(at(1, j, r), at(2, r, i)),
                    product(at(2, j, r), at(1, r, i)),
                );
                t[TOP] += f * product(a, (y.0 + z.0, y.1 + z.1)).0;
            }
        }
    }
    (p, Jet3(t.map(|v| v * x.weight)))
}

fn path_error() -> MoptError {
    MoptError::calc("g-xTB third derivatives: patterns of different references".to_string())
}

impl Density {
    fn new(patterns: [&Pattern; 3], s: &JetMat<f64>) -> MoptResult<Self> {
        let n = s.c[0].nrows();
        let zero = c(0.0);
        match patterns.map(|p| &p.occupied) {
            [OccupiedSet::Real(a), OccupiedSet::Real(b), OccupiedSet::Real(d)] => {
                if a.len() != b.len() || a.len() != d.len() {
                    return Err(path_error());
                }
                let p = (0..a.len())
                    .map(|k| projector([&a[k], &b[k], &d[k]], s))
                    .collect();
                Self::of_channels(p, zero)
            }
            [OccupiedSet::ThermalReal(a), OccupiedSet::ThermalReal(b), OccupiedSet::ThermalReal(d)] =>
            {
                if a.len() != b.len() || a.len() != d.len() {
                    return Err(path_error());
                }
                let mut entropy = zero;
                let mut p = Vec::new();
                for k in 0..a.len() {
                    let (pk, t) = thermal([&a[k], &b[k], &d[k]], s);
                    entropy += t;
                    p.push(pk);
                }
                Self::of_channels(p, entropy)
            }
            [OccupiedSet::Complex(a), OccupiedSet::Complex(b), OccupiedSet::Complex(d)] => Ok(
                Self::of_spinors(&projector([a, b, d], &doubled(s)), n, zero),
            ),
            [OccupiedSet::ThermalComplex(a), OccupiedSet::ThermalComplex(b), OccupiedSet::ThermalComplex(d)] =>
            {
                let (p, entropy) = thermal([a, b, d], &doubled(s));
                Ok(Self::of_spinors(&p, n, entropy))
            }
            _ => Err(path_error()),
        }
    }

    /// The density of one (R) or two (U, RO) real channels.
    fn of_channels(mut p: Vec<JetMat<f64>>, entropy: Jet3) -> MoptResult<Self> {
        match p.len() {
            1 => {
                let p = p.remove(0);
                Ok(Self {
                    total: p.clone(),
                    magnetization: Vec::new(),
                    components: vec![(1.0, p)],
                    entropy,
                })
            }
            2 => {
                let beta = p.remove(1);
                let alpha = p.remove(0);
                let n = alpha.c[0].nrows();
                let empty = || JetMat::of(n, n, |_, _| c(0.0));
                Ok(Self {
                    total: alpha.plus(&beta, 1.0),
                    magnetization: vec![empty(), empty(), alpha.plus(&beta, -1.0)],
                    components: vec![(2.0, alpha), (2.0, beta)],
                    entropy,
                })
            }
            _ => Err(path_error()),
        }
    }

    /// The density of a spinor matrix (`2n x 2n`).
    fn of_spinors(p: &JetMat<c64>, n: usize, entropy: Jet3) -> Self {
        let part = |i0: usize, j0: usize, im: bool| {
            JetMat::<f64>::from_fn(n, n, |k, i, j| {
                let x = p.c[k][(i0 * n + i, j0 * n + j)];
                if im {
                    x.im
                } else {
                    x.re
                }
            })
        };
        let (aa, bb, ab) = (part(0, 0, false), part(1, 1, false), part(0, 1, false));
        let ab_im = part(0, 1, true);
        let sym = |m: &JetMat<f64>, f: f64| {
            JetMat::<f64>::from_fn(n, n, |k, i, j| f * (m.c[k][(i, j)] + m.c[k][(j, i)]))
        };
        Self {
            total: aa.plus(&bb, 1.0),
            magnetization: vec![sym(&ab, 1.0), sym(&ab_im, -1.0), aa.plus(&bb, -1.0)],
            components: vec![
                (2.0, aa),
                (2.0, part(0, 0, true)),
                (2.0, bb),
                (2.0, part(1, 1, true)),
                (4.0, ab),
                (4.0, ab_im),
            ],
            entropy,
        }
    }
}

/// `1 (x) S` on both spins.
fn doubled(s: &JetMat<f64>) -> JetMat<c64> {
    let n = s.c[0].nrows();
    JetMat::<c64>::from_fn(2 * n, 2 * n, |k, i, j| {
        let v = if i / n == j / n {
            s.c[k][(i % n, j % n)]
        } else {
            0.0
        };
        c64::new(v, 0.0)
    })
}

/// The Mulliken populations of a path ([`super::density::mulliken`] over jets).
fn populations(geom: &GeometryLayer, layer: &Layer, p: &Density) -> Populations<Jet3> {
    let layout = &geom.layout;
    let (n, ns, na) = (layout.n_ao(), layout.n_shells(), layout.n_atoms());
    let shell = |x: &JetMat<f64>| {
        let mut out = vec![c(0.0); ns];
        for nu in 0..n {
            for mu in 0..n {
                out[layout.ao_shell[mu]] += x.at(mu, nu) * layer.metric.at(nu, mu);
            }
        }
        out
    };
    let moment = |op: &JetMat<f64>| {
        let mut out = vec![c(0.0); na];
        for nu in 0..n {
            for mu in 0..n {
                out[layout.ao_atom(mu)] -= p.total.at(mu, nu) * op.at(mu, nu);
            }
        }
        out
    };
    let shell_charges: Vec<Jet3> = shell(&p.total)
        .into_iter()
        .zip(&geom.reference_occupations)
        .map(|(x, &n0)| c(n0) - x)
        .collect();
    let atomic_charges = layout
        .atom_shells
        .iter()
        .map(|r| {
            let mut q = c(0.0);
            for s in r.clone() {
                q += shell_charges[s];
            }
            q
        })
        .collect();
    let m: Vec<Vec<Jet3>> = p.magnetization.iter().map(shell).collect();
    let d: Vec<Vec<Jet3>> = layer.dipole.iter().map(moment).collect();
    let q: Vec<Vec<Jet3>> = layer.quadrupole.iter().map(moment).collect();
    Populations {
        shell_charges,
        atomic_charges,
        shell_magnetization: (0..ns)
            .map(|s| std::array::from_fn(|k| m.get(k).map_or_else(|| c(0.0), |v| v[s])))
            .collect(),
        dipoles: (0..na).map(|a| std::array::from_fn(|k| d[k][a])).collect(),
        quadrupoles: (0..na).map(|a| std::array::from_fn(|k| q[k][a])).collect(),
    }
}

/// `Tr(H P)` of a path.
fn one_electron(
    params: &GxtbParams,
    geom: &GeometryLayer,
    layer: &Layer,
    p: &Density,
    pop: &Populations<Jet3>,
) -> Jet3 {
    let layout = &geom.layout;
    let n = layout.n_ao();
    let se: Vec<Jet3> = layout
        .shells
        .iter()
        .map(|s| {
            let z = layout.numbers[s.atom];
            c(params.h0_selfenergy(z, s.local))
                - c(params.h0_selfenergy_cn(z, s.local)) * layer.cn[s.atom]
        })
        .collect();
    let mut e = c(0.0);
    for mu in 0..n {
        e += se[layout.ao_shell[mu]] * p.total.at(mu, mu);
    }
    let shells = &layout.shells;
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|i| (i + 1..shells.len()).map(move |j| (i, j)))
        .filter(|&(i, j)| shells[i].atom != shells[j].atom)
        .collect();
    let parts: Vec<Jet3> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let d = difference(&layer.coords, shells[i].atom, shells[j].atom);
            let s = integrals::block_of(&layer.h0[i], &layer.h0[j], d, PairOperators::Overlap);
            let block = h0::H0Pair::new(params, layout, i, j).block(d, se[i], se[j], &s);
            let mut it = block.into_iter();
            let mut x = c(0.0);
            for mu in shells[i].aos() {
                for nu in shells[j].aos() {
                    let h = it.next().unwrap_or_else(|| c(0.0));
                    x += h * (p.total.at(mu, nu) + p.total.at(nu, mu));
                }
            }
            x
        })
        .collect();
    for x in parts {
        e += x;
    }
    // Delta H_aniso: sum_A a_A . d_A (the dipoles of the populations).
    let na = layout.n_atoms();
    for a in 0..na {
        for b in 0..na {
            if a == b {
                continue;
            }
            let (s, rbar) =
                h0::anisotropy_pair_parameters(params, layout.numbers[a], layout.numbers[b]);
            let v = h0::anisotropy_pair(difference(&layer.coords, a, b), s, rbar);
            for k in 0..3 {
                e += v[k] * pop.dipoles[a][k];
            }
        }
    }
    // ACP: sum_c w_c (S_pv^T P S_pv)_cc.
    let projectors = &geom.one_electron.projectors;
    let ncols = integrals::projector_columns(projectors);
    let blocks: Vec<Vec<Vec<Jet3>>> = projectors
        .par_iter()
        .map(|pr| {
            let bra = VariableShell {
                l: pr.l,
                exponents: vec![pr.exponent],
                coefficients: vec![c(primitive_norm(pr.l, pr.exponent))],
            };
            shells
                .iter()
                .enumerate()
                .map(|(j, sh)| {
                    let d = if sh.atom == pr.atom {
                        [c(0.0); 3]
                    } else {
                        difference(&layer.coords, pr.atom, sh.atom)
                    };
                    integrals::block_of(&bra, &layer.scf[j], d, PairOperators::Overlap)
                })
                .collect()
        })
        .collect();
    let mut spv = vec![c(0.0); n * ncols];
    let mut weight = vec![0.0; ncols];
    for (pr, row) in projectors.iter().zip(&blocks) {
        let na = aos_of(pr.l);
        for ma in 0..na {
            weight[pr.first + ma] = pr.weight;
        }
        for (sh, block) in shells.iter().zip(row) {
            let nb = aos_of(sh.l);
            for ma in 0..na {
                for mb in 0..nb {
                    spv[(pr.first + ma) * n + sh.first_ao + mb] = block[ma * nb + mb];
                }
            }
        }
    }
    let spv = JetMat::of(n, ncols, |mu, k| spv[k * n + mu]);
    let ps = p.total.mul(&spv);
    for k in 0..ncols {
        let mut x = c(0.0);
        for mu in 0..n {
            x += spv.at(mu, k) * ps.at(mu, k);
        }
        e += c(weight[k]) * x;
    }
    e
}

/// The exchange energy of a path ([`super::exchange`] over jets).
fn exchange_energy(
    params: &GxtbParams,
    geom: &GeometryLayer,
    layer: &Layer,
    p: &Density,
    q: &[Jet3],
) -> Jet3 {
    let layout = &geom.layout;
    let n = layout.n_ao();
    let kernels = &geom.exchange;
    let (mfx, bond) = exchange::kernels_of(params, layout, kernels, &layer.coords);
    let atom: Vec<usize> = (0..n).map(|u| layout.ao_atom(u)).collect();
    let sh = &layout.ao_shell;
    let mut e = c(0.0);
    let mut lam: Vec<Vec<Jet3>> = kernels
        .onsite
        .iter()
        .map(|m| vec![c(0.0); m.nrows() * m.ncols()])
        .collect();
    let mut ri = vec![c(0.0); layout.n_shells()];
    for (weight, x) in &p.components {
        let m = layer.metric.mul(x);
        let nn = x.mul(&layer.metric);
        let d = m.mul(&layer.metric);
        for v in 0..n {
            for u in 0..n {
                let nm = nn.at(u, v) * m.at(u, v);
                let xd = x.at(u, v) * d.at(u, v);
                e -= c(0.125 * weight) * mfx[sh[v]][sh[u]] * (xd + nm);
                if atom[u] != atom[v] {
                    e += c(0.5 * weight) * bond[atom[v]][atom[u]] * nm;
                }
            }
        }
        for (y, z) in [(x, &d), (&nn, &m)] {
            for (at, aos) in layout.atom_aos.iter().enumerate() {
                let s0 = layout.atom_shells[at].start;
                let w = kernels.onsite[at].nrows();
                for u in aos.clone() {
                    let a = sh[u];
                    for v in aos.clone() {
                        let b = sh[v];
                        let cell = (b - s0) * w + (a - s0);
                        if a == b && u != v {
                            let f = 0.5 * (layout.shells[a].l * (layout.shells[a].l + 1)) as f64;
                            ri[a] -= c(0.125 * weight)
                                * y.at(u, v)
                                * (c(f + 2.0) * z.at(v, u) - c(2.0) * z.at(u, v));
                        } else {
                            lam[at][cell] -= c(0.0625 * weight) * y.at(u, v) * z.at(v, u);
                        }
                        lam[at][cell] -= c(0.0625 * weight) * y.at(u, u) * z.at(v, v);
                    }
                    ri[a] += c(0.25 * weight) * y.at(u, u) * z.at(u, u);
                }
            }
        }
    }
    let k = &kernels.charge_scaling;
    for (at, r) in layout.atom_shells.iter().enumerate() {
        let l0 = &kernels.onsite[at];
        let w = l0.nrows();
        let value = |i: usize, j: usize| {
            let (a, b) = (r.start + i, r.start + j);
            c(l0[(i, j)]) * (c(1.0) - c(0.5) * (c(k[a]) * q[a] + c(k[b]) * q[b]))
        };
        for i in 0..w {
            for j in 0..w {
                e += lam[at][j * w + i] * value(i, j);
            }
            let a = r.start + i;
            let l = layout.shells[a].l;
            e += ri[a] * value(i, i) * c(1.0 / (2.0 * (2 * l + 1) as f64));
        }
    }
    e
}

/// The energy (without the constant increments) over jets along three patterns.
fn energy(
    params: &GxtbParams,
    setup: &EeqbcSetup,
    geom: &GeometryLayer,
    patterns: [&Pattern; 3],
) -> MoptResult<Jet3> {
    let layer = Layer::new(
        params,
        setup,
        geom,
        patterns.map(|p| p.displacement.as_slice()),
    )?;
    let density = Density::new(patterns, &layer.metric)?;
    let pop = populations(geom, &layer, &density);
    let mut e = density.entropy;
    e += one_electron(params, geom, &layer, &density, &pop);
    e += coulomb::energy(params, &geom.layout, &layer.coords, &layer.cn, &pop)?;
    e += geom.spin.energy(&pop);
    e += repulsion::energy(
        params,
        &geom.numbers,
        &layer.coords,
        &layer.cn,
        &pop.atomic_charges,
    );
    e += dispersion::energy(params, &geom.numbers, &layer.coords, &pop.atomic_charges)?;
    e += exchange_energy(params, geom, &layer, &density, &pop.shell_charges);
    Ok(e)
}

/// The pattern `u` with its response (from `starts`), and the CG iterations it took.
fn pattern(
    derivatives: &Derivatives<'_>,
    u: &[f64],
    starts: Option<&Starts<'_>>,
) -> MoptResult<(Pattern, usize)> {
    let (t, first) = derivatives.first_order(u, starts)?;
    let iterations = first.iterations;
    Ok((
        Pattern {
            displacement: u.to_vec(),
            occupied: derivatives
                .response()
                .occupied(&first, &t.integrals.overlap)?,
        },
        iterations,
    ))
}

/// The energy over jets along three patterns: the value (without the increments), the first
/// derivatives (`e_i`), the second (`e_i e_j`) and the third (`e1 e2 e3`).
pub fn energy_jet(
    params: &GxtbParams,
    setup: &EeqbcSetup,
    functional: &Functional<'_>,
    solution: &ScfSolution,
    temperature: f64,
    patterns: [&[f64]; 3],
) -> MoptResult<Jet3> {
    let form = ChargeForm::of(functional.geom.n_atoms());
    let d = Derivatives::new(params, setup, functional, solution, temperature, form)?;
    let p = [
        pattern(&d, patterns[0], None)?.0,
        pattern(&d, patterns[1], None)?.0,
        pattern(&d, patterns[2], None)?.0,
    ];
    energy(params, setup, functional.geom, [&p[0], &p[1], &p[2]])
}

/// `sum_ijk d^3E/dx_i dx_j dx_k u_a,i u_b,j u_c,k` for every triple `(a, b, c)` of indices into
/// `patterns` (Hartree per unit cubed), `solution` a converged SCF at the electronic temperature
/// `temperature` (K; at `T > 0` the derivatives of the free energy).
///
/// Tests: the second-order coefficients of the jets against the Hessian (1e-9), the third
/// against central differences of the analytic Hessian along random patterns (1e-6 relative), R,
/// U, RO and G, three EEQ-BC models; against the wheel (`gxtb_rs`, 1e-5 relative).
pub fn cubic_contractions(
    params: &GxtbParams,
    setup: &EeqbcSetup,
    functional: &Functional<'_>,
    solution: &ScfSolution,
    temperature: f64,
    patterns: &[Vec<f64>],
    triples: &[[usize; 3]],
) -> MoptResult<Vec<f64>> {
    Ok(cubic_contractions_from(
        params,
        setup,
        functional,
        solution,
        temperature,
        patterns,
        triples,
        None,
        ChargeForm::of(functional.geom.n_atoms()),
    )?
    .0)
}

/// [`cubic_contractions`] with the coupled-perturbed equations started from the response `kept`
/// of a Hessian (of this structure, or of another one) and the derivatives of the charges in the
/// form `form`, and the CG iterations of all patterns.
#[allow(clippy::too_many_arguments)]
pub fn cubic_contractions_from(
    params: &GxtbParams,
    setup: &EeqbcSetup,
    functional: &Functional<'_>,
    solution: &ScfSolution,
    temperature: f64,
    patterns: &[Vec<f64>],
    triples: &[[usize; 3]],
    kept: Option<&KeptResponse>,
    form: ChargeForm,
) -> MoptResult<(Vec<f64>, usize)> {
    let geom = functional.geom;
    if patterns.iter().any(|p| p.len() != 3 * geom.n_atoms())
        || triples.iter().flatten().any(|&k| k >= patterns.len())
    {
        return Err(MoptError::calc(format!(
            "g-xTB third derivatives: patterns of other lengths than 3N = {} or a triple beyond \
             the {} patterns",
            3 * geom.n_atoms(),
            patterns.len()
        )));
    }
    let derivatives = Derivatives::new(params, setup, functional, solution, temperature, form)?;
    let used: Vec<bool> = (0..patterns.len())
        .map(|k| triples.iter().flatten().any(|&t| t == k))
        .collect();
    let starts = kept
        .and_then(|k| derivatives.response().starts(k))
        .filter(|s| s.len() == 3 * geom.n_atoms());
    let prepared: Vec<Option<(Pattern, usize)>> = patterns
        .par_iter()
        .zip(&used)
        .map(|(u, &needed)| {
            needed
                .then(|| pattern(&derivatives, u, starts.as_ref()))
                .transpose()
        })
        .collect::<MoptResult<_>>()?;
    let iterations = prepared.iter().flatten().map(|p| p.1).sum();
    let values = triples
        .par_iter()
        .map(|t| {
            let [Some(a), Some(b), Some(d)] = t.map(|k| prepared[k].as_ref().map(|p| &p.0)) else {
                return Err(path_error());
            };
            let e = energy(params, setup, geom, [a, b, d])?.0[TOP];
            if e.is_finite() {
                Ok(e)
            } else {
                Err(MoptError::calc(
                    "g-xTB: a third derivative is not finite".to_string(),
                ))
            }
        })
        .collect::<MoptResult<_>>()?;
    Ok((values, iterations))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::super::density::tests::Rng;
    use super::super::geometry::tests::{setup_of, system};
    use super::super::hessian::hessian;
    use super::super::integrals::tests::params;
    use super::super::metric_floor::TAU;
    use super::super::options::Reference;
    use super::super::scf::gates::{geometry_of, golden};
    use super::super::scf::{self, ElectronCount, Guess, ScfSettings};
    use super::super::spin::SpinTexture;
    use super::*;
    use crate::core_infra::json::JsonValue;

    struct Run {
        layer: GeometryLayer,
        setup: EeqbcSetup,
        solution: ScfSolution,
        temperature: f64,
    }

    impl Run {
        fn new(
            numbers: &[u8],
            coords: &[[f64; 3]],
            multiplicity: u32,
            setup: &EeqbcSetup,
            reference: Reference,
            temperature: f64,
            guess: Guess,
            tau: f64,
        ) -> Self {
            let p = params();
            let sys = system(numbers, coords, 0, multiplicity);
            let layer = GeometryLayer::build_with_floor(p, &sys, setup, tau).unwrap();
            let electrons = ElectronCount::of_structure(p, &layer.layout, sys.spin_charge).unwrap();
            let settings = ScfSettings {
                accuracy: 1e-8,
                temperature,
                ..ScfSettings::default()
            };
            let solution = scf::solve(
                &Functional { geom: &layer },
                reference,
                electrons,
                &settings,
                guess,
                false,
            )
            .unwrap();
            Self {
                layer,
                setup: setup.clone(),
                solution,
                temperature,
            }
        }

        fn hessian(&self) -> Mat<f64> {
            hessian(
                params(),
                &self.setup,
                &Functional { geom: &self.layer },
                &self.solution,
                self.temperature,
            )
            .unwrap()
            .matrix
        }
    }

    /// Numbers in scientific notation.
    fn sci(v: &[f64]) -> String {
        v.iter()
            .map(|x| format!("{x:.1e}"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    fn find(file: &str, key: &str, name: &str) -> (Vec<u8>, Vec<[f64; 3]>) {
        let doc = golden(file);
        let list = doc.get(key).and_then(JsonValue::as_array).unwrap();
        geometry_of(
            list.iter()
                .find(|v| v.get("name").and_then(JsonValue::as_str) == Some(name))
                .unwrap_or_else(|| panic!("no {name}")),
        )
    }

    fn quadratic(h: &Mat<f64>, a: &[f64], b: &[f64]) -> f64 {
        let mut s = 0.0;
        for j in 0..b.len() {
            for i in 0..a.len() {
                s += a[i] * h[(i, j)] * b[j];
            }
        }
        s
    }

    /// The energy, first and second derivatives of the jets against the functional, the
    /// gradient and the Hessian, and the third against central differences of the Hessian, for
    /// one molecule and reference along random patterns.
    fn gate(
        name: &str,
        mol: &(Vec<u8>, Vec<[f64; 3]>),
        multiplicity: u32,
        reference: Reference,
        model: &str,
        temperature: f64,
        floor: Option<f64>,
    ) -> [f64; 4] {
        let p = params();
        let (numbers, coords) = mol;
        let sys = system(numbers, coords, 0, multiplicity);
        let setup = setup_of(model, &sys);
        // `floor`: in units of the smallest eigenvalue of the overlap.
        let tau = match floor {
            None => TAU,
            Some(f) => {
                let plain = GeometryLayer::build_with_floor(p, &sys, &setup, 0.0).unwrap();
                let (l, _) =
                    crate::math::linalg::symmetric_eigen(&plain.integrals.overlap).unwrap();
                f * l.iter().copied().fold(f64::INFINITY, f64::min)
            }
        };
        let guess = if reference == Reference::Generalized {
            let mut t = SpinTexture::collinear(numbers.len());
            if numbers.len() == 2 {
                t.directions[1] = [0.0, -1.0, 0.0];
            } else if numbers.iter().all(|&z| z == 1) {
                for (k, d) in t.directions.iter_mut().enumerate() {
                    let a = (120.0 * k as f64).to_radians();
                    *d = [a.sin(), 0.0, a.cos()];
                }
            }
            Guess::Texture(t)
        } else {
            Guess::Eeqbc
        };
        let run = Run::new(
            numbers,
            coords,
            multiplicity,
            &setup,
            reference,
            temperature,
            guess,
            tau,
        );
        assert_eq!(run.layer.metric_floor.is_some(), floor.is_some());
        let m = 3 * numbers.len();
        let mut rng = Rng(5);
        let patterns: Vec<Vec<f64>> = (0..3)
            .map(|_| (0..m).map(|_| rng.next()).collect())
            .collect();
        let functional = Functional { geom: &run.layer };
        let e = energy_jet(
            p,
            &setup,
            &functional,
            &run.solution,
            temperature,
            [&patterns[0], &patterns[1], &patterns[2]],
        )
        .unwrap();
        let value = run.solution.energies.total() - run.layer.increments;
        let g = super::super::gradient::gradient(p, &setup, &functional, &run.solution).unwrap();
        let h = run.hessian();
        let mut dev = [(e.0[0] - value).abs(), 0.0, 0.0, 0.0];
        for (k, u) in patterns.iter().enumerate() {
            let an: f64 = u.iter().zip(&g).map(|(x, y)| x * y).sum();
            dev[1] = f64::max(dev[1], (e.0[1 << k] - an).abs());
        }
        for (s, i, j) in [(3, 0, 1), (5, 0, 2), (6, 1, 2)] {
            let an = quadratic(&h, &patterns[i], &patterns[j]);
            dev[2] = f64::max(dev[2], (e.0[s] - an).abs());
        }
        // Differences of the Hessian along the third pattern (Richardson).
        let at = |t: f64| {
            let x: Vec<[f64; 3]> = coords
                .iter()
                .enumerate()
                .map(|(a, v)| std::array::from_fn(|k| v[k] + t * patterns[2][3 * a + k]))
                .collect();
            let r = Run::new(
                numbers,
                &x,
                multiplicity,
                &setup,
                reference,
                temperature,
                Guess::Previous(run.solution.state()),
                tau,
            );
            quadratic(&r.hessian(), &patterns[0], &patterns[1])
        };
        let step = 2e-3;
        let coarse = (at(step) - at(-step)) / (2.0 * step);
        let fine = (at(0.5 * step) - at(-0.5 * step)) / step;
        let fd = (4.0 * fine - coarse) / 3.0;
        dev[3] = (e.0[TOP] - fd).abs() / fd.abs().max(1e-3);
        println!(
            "{name} {} {model} T = {temperature}: energy {:.1e}, gradient {:.1e}, Hessian {:.1e}, third {:.8e} \
             against {fd:.8e} ({:.1e} relative)",
            reference.letter(),
            dev[0],
            dev[1],
            dev[2],
            e.0[TOP],
            dev[3]
        );
        dev
    }

    fn scan(cases: &[(&str, &(Vec<u8>, Vec<[f64; 3]>), u32, Reference, &str, f64)]) {
        let mut worst = [0.0_f64; 4];
        for &(name, mol, multiplicity, reference, model, t) in cases {
            let d = gate(name, mol, multiplicity, reference, model, t, None);
            for (w, x) in worst.iter_mut().zip(d) {
                *w = w.max(x);
            }
        }
        println!("worst (energy, gradient, Hessian, third): {}", sci(&worst));
        assert!(
            worst[0] <= 1e-9 && worst[1] <= 1e-9 && worst[2] <= 1e-9 && worst[3] <= 1e-6,
            "{worst:?}"
        );
    }

    /// Every reference in every EEQ-BC model, at 0 K.
    #[test]
    fn third_derivatives_of_every_reference_and_model() {
        let water = find("intermediates", "cases", "H2O");
        let ch2 = find("U", "cases", "CH2_triplet");
        let o2 = find("U", "cases", "O2_triplet");
        let mut cases = Vec::new();
        for model in ["switching", "fragment", "original"] {
            cases.push(("H2O", &water, 1, Reference::Restricted, model, 0.0));
            for reference in [
                Reference::Unrestricted,
                Reference::RestrictedOpen,
                Reference::Generalized,
            ] {
                cases.push(("CH2", &ch2, 3, reference, model, 0.0));
            }
        }
        for reference in [
            Reference::Unrestricted,
            Reference::RestrictedOpen,
            Reference::Generalized,
        ] {
            cases.push(("O2", &o2, 3, reference, "switching", 0.0));
        }
        scan(&cases);
    }

    /// A non-collinear G solution, third-row and d elements.
    #[test]
    fn third_derivatives_of_heavier_and_noncollinear_cases() {
        let h3 = find("G", "cases", "H3_triangle_120");
        let ph3 = find("intermediates", "cases", "PH3");
        let ni = find("intermediates", "cases", "Ni(CO)4");
        scan(&[
            ("H3", &h3, 4, Reference::Generalized, "switching", 0.0),
            ("PH3", &ph3, 1, Reference::Restricted, "original", 0.0),
            ("Ni(CO)4", &ni, 1, Reference::Restricted, "switching", 0.0),
        ]);
    }

    /// The third derivatives of gxtb-rs along the stored patterns (R and U, `original` EEQ-BC,
    /// 1e-5 relative to the largest value of the molecule; a record whose energy differs by more
    /// than 1e-6 Eh from ours belongs to another SCF solution and is printed only).
    #[test]
    fn third_derivatives_against_gxtb_rs() {
        let p = params();
        let doc = golden("cubic");
        let mut worst = 0.0_f64;
        for v in doc.get("cases").and_then(JsonValue::as_array).unwrap() {
            let text = |k: &str| v.get(k).and_then(JsonValue::as_str).unwrap();
            let number = |k: &str| v.get(k).and_then(JsonValue::as_f64).unwrap();
            let (numbers, coords) = geometry_of(v);
            let (charge, multiplicity) = (number("charge") as i32, number("multiplicity") as u32);
            let reference = if text("reference_kind") == "R" {
                Reference::Restricted
            } else {
                Reference::Unrestricted
            };
            let sys = system(&numbers, &coords, charge, multiplicity);
            let setup = setup_of("original", &sys);
            let layer = GeometryLayer::build(p, &sys, &setup).unwrap();
            let electrons = ElectronCount::of_structure(p, &layer.layout, sys.spin_charge).unwrap();
            let settings = ScfSettings {
                accuracy: 1e-8,
                ..ScfSettings::default()
            };
            let functional = Functional { geom: &layer };
            let solution = scf::solve(
                &functional,
                reference,
                electrons,
                &settings,
                Guess::Eeqbc,
                false,
            )
            .unwrap();
            let rows = |key: &str| -> Vec<Vec<f64>> {
                v.get(key)
                    .and_then(JsonValue::as_array)
                    .unwrap()
                    .iter()
                    .map(|r| {
                        r.as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_f64().unwrap())
                            .collect()
                    })
                    .collect()
            };
            let triples: Vec<[usize; 3]> = rows("triples")
                .iter()
                .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
                .collect();
            let expected = super::super::cn::tests::numbers_of(v, "values");
            let ours = cubic_contractions(
                p,
                &setup,
                &functional,
                &solution,
                0.0,
                &rows("patterns"),
                &triples,
            )
            .unwrap();
            let scale = expected.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let dev = ours
                .iter()
                .zip(&expected)
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
                / scale;
            let de = solution.energies.total() - number("energy");
            println!(
                "{:<14} {}: {dev:.2e} relative (energy difference {de:+.1e})",
                text("name"),
                text("reference_kind")
            );
            if de.abs() <= 1e-6 {
                worst = worst.max(dev);
            }
        }
        println!("largest deviation from gxtb-rs: {worst:.2e}");
        assert!(worst <= 1e-5, "{worst:e}");
    }

    /// Where the floor of the metric acts (above the smallest eigenvalue of an ordinary
    /// structure): R, U, RO and G, and the free energy at a finite temperature.
    #[test]
    fn third_derivatives_through_the_metric_floor() {
        let water = find("intermediates", "cases", "H2O");
        let ch2 = find("U", "cases", "CH2_triplet");
        let mut worst = [0.0_f64; 4];
        for (name, mol, multiplicity, reference, t, floor) in [
            ("H2O", &water, 1, Reference::Restricted, 0.0, 0.7),
            ("H2O", &water, 1, Reference::Restricted, 0.0, 1.5),
            ("H2O", &water, 1, Reference::Restricted, 20000.0, 0.7),
            ("CH2", &ch2, 3, Reference::Unrestricted, 0.0, 0.7),
            ("CH2", &ch2, 3, Reference::RestrictedOpen, 0.0, 0.7),
            ("CH2", &ch2, 3, Reference::Generalized, 0.0, 0.7),
        ] {
            let d = gate(
                name,
                mol,
                multiplicity,
                reference,
                "switching",
                t,
                Some(floor),
            );
            for (w, x) in worst.iter_mut().zip(d) {
                *w = w.max(x);
            }
        }
        println!("worst (energy, gradient, Hessian, third): {}", sci(&worst));
        assert!(
            worst[0] <= 1e-9 && worst[1] <= 1e-9 && worst[2] <= 1e-9 && worst[3] <= 1e-6,
            "{worst:?}"
        );
    }

    /// The free energy at a finite electronic temperature.
    #[test]
    fn third_derivatives_at_a_finite_temperature() {
        let water = find("intermediates", "cases", "H2O");
        let o2 = find("U", "cases", "O2_triplet");
        scan(&[
            (
                "H2O",
                &water,
                1,
                Reference::Restricted,
                "switching",
                20000.0,
            ),
            ("O2", &o2, 3, Reference::Unrestricted, "switching", 8000.0),
            ("O2", &o2, 3, Reference::Unrestricted, "switching", 300.0),
        ]);
    }
}
