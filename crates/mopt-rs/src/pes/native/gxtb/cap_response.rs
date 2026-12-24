//! The derivatives of an SCF solution with respect to the parameters of model substituents
//! ([`super::caps`]), for the fit of a model ligand.
//!
//! A parameter `p` changes the one-electron matrix (`H^p`: the self-energies, the scales of the
//! diatomic frame, the weights of the atomic correction potentials) and two population terms (the
//! first-order potential, the repulsion); the overlap, the basis functions and every CN stay. At
//! a fixed structure therefore
//!
//! - `dE/dp = Tr(P H^p) + E^p(q)`: the SCF energy is stationary, no response is needed;
//! - `F^(p) = H^p + S o V^p` is the right-hand side of the coupled-perturbed equations
//!   ([`super::response`]) with `S^p = 0`; `dP/dp`, the charges and the orbital energies `de_i/dp =
//!   (C^dagger dF C)_ii` follow from the same solution;
//! - `dg/dp`, the change of the gradient, is the second part of a row of the Hessian
//!   (`sum dW/dp . dI/dx`, [`super::hessian`]) with the response to `p`, plus the gradient of `dE/dp`
//!   at the fixed density. With it an optimized structure moves by `dx*/dp = -H^+ dg/dp`.
//!
//! Orbital energies: R, U and G the canonical ones; RO those of [`super::orbitals`] (the diagonal
//! blocks of the mean Fock matrix). The derivative of one of several degenerate levels is not
//! defined; the mean over the group is, and equals the mean of the numbers here.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over AOs, shells and atoms read clearer here.
#![allow(clippy::needless_range_loop)]

use faer::{c64, Mat};

use super::basis::BasisLayout;
use super::caps::{kind_of, CapParameter};
use super::coulomb::{self, PopulationTerm};
use super::density::{fock_of_potentials, population_change, Potentials, SpinFock};
use super::exchange::ExchangeWeights;
use super::functional::trace_product;
use super::geometry::{GeometryLayer, GeometryWeights};
use super::h0::{self, H0Pair};
use super::hessian::Derivatives;
use super::integrals::IntegralWeights;
use super::params::GxtbParams;
use super::repulsion;
use super::response::FirstOrder;
use super::scf::ScfOrbitals;
use crate::error::{MoptError, MoptResult};
use crate::math::ad::Dual;
use crate::math::linalg::{mul, symmetric_eigen};

/// The derivatives of a solution with respect to one parameter of one kind of model substituent.
#[derive(Debug, Clone)]
pub struct CapDerivative {
    /// `dE/dp` at the fixed structure.
    pub energy: f64,
    /// `de_i/dp` of the orbital energies in their order: R and RO one set, U alpha and beta, G the
    /// spinors.
    pub orbital_energies: Vec<Vec<f64>>,
    /// `dq/dp` of the Mulliken charges.
    pub charges: Vec<f64>,
    /// `dg/dp` of the gradient at the fixed structure (`3N`, Hartree/Bohr).
    pub gradient: Vec<f64>,
}

/// How a shell pair of H0 changes with a parameter: the constants and self-energies of the block
/// that is its derivative, and whether the self-energies are those of the atoms (their CN
/// dependence then counts).
fn pair_direction(
    params: &GxtbParams,
    layout: &BasisLayout,
    self_energies: &[f64],
    (kind, p): (usize, CapParameter),
    (a, b): (usize, usize),
) -> Option<(H0Pair, [f64; 2], bool)> {
    let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
    let (za, zb) = (layout.numbers[sa.atom], layout.numbers[sb.atom]);
    let of = |z: u8| kind_of(z) == Some(kind);
    if !of(za) && !of(zb) {
        return None;
    }
    let pair = H0Pair::new(params, layout, a, b);
    let one = |z: u8| if of(z) { 1.0 } else { 0.0 };
    let channel = match p {
        CapParameter::Level => return Some((pair, [one(za), one(zb)], false)),
        CapParameter::Sigma => 0,
        CapParameter::Pi => 1,
        _ => return None,
    };
    // The blocks with an f shell are not scaled.
    if pair.la > 2 || pair.lb > 2 {
        return None;
    }
    let (ka, kb) = (
        params.h0_diatomic_scales(za)[channel],
        params.h0_diatomic_scales(zb)[channel],
    );
    let sum = ka + kb;
    if sum.abs() < 1e-300 {
        return None;
    }
    // d/dp of 2 ka kb / (ka + kb) with k = p k0 for the model substituents.
    let factor = params.caps().kinds().get(kind)?.get(p);
    let slope = 2.0 * (one(za) * ka * kb * kb + one(zb) * kb * ka * ka) / (sum * sum * factor);
    let mut scales = [0.0; 3];
    scales[channel] = slope;
    Some((
        H0Pair { scales, ..pair },
        [self_energies[a], self_energies[b]],
        true,
    ))
}

/// The weights of the projectors of `H^p` (per column of the projector overlap).
fn column_direction(geom: &GeometryLayer, kind: usize, p: CapParameter) -> Option<Vec<f64>> {
    let CapParameter::Acp(k) = p else {
        return None;
    };
    let projectors = &geom.one_electron.projectors;
    let mut out = vec![0.0; geom.one_electron.projector_overlap.ncols()];
    let mut before = (usize::MAX, 0);
    for q in projectors {
        // The number of the projector within its atom.
        let number = if q.atom == before.0 { before.1 + 1 } else { 0 };
        before = (q.atom, number);
        if number == k && kind_of(geom.numbers[q.atom]) == Some(kind) {
            for x in &mut out[q.first..q.first + 2 * q.l + 1] {
                *x = 1.0;
            }
        }
    }
    Some(out)
}

/// `H^p`: the derivative of the one-electron matrix.
///
/// Test: central differences of the matrix of the layer rebuilt with changed parameters.
pub fn one_electron_derivative(
    params: &GxtbParams,
    geom: &GeometryLayer,
    kind: usize,
    p: CapParameter,
) -> Mat<f64> {
    let layout = &geom.layout;
    let n = layout.n_ao();
    let mut out = Mat::<f64>::zeros(n, n);
    if p == CapParameter::Level {
        for mu in 0..n {
            if kind_of(geom.numbers[layout.ao_atom(mu)]) == Some(kind) {
                out[(mu, mu)] = 1.0;
            }
        }
    }
    for (a, b) in h0::offsite_pairs(layout) {
        let se = &geom.one_electron.self_energies;
        let Some((pair, se, _)) = pair_direction(params, layout, se, (kind, p), (a, b)) else {
            continue;
        };
        let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
        let block = pair.block(
            h0::delta(&geom.coords, sa.atom, sb.atom),
            se[0],
            se[1],
            &h0::block_of(&geom.h0_overlap, layout, a, b),
        );
        let mut it = block.into_iter();
        for mu in sa.aos() {
            for nu in sb.aos() {
                let v = it.next().unwrap_or(0.0);
                out[(mu, nu)] = v;
                out[(nu, mu)] = v;
            }
        }
    }
    if let Some(w) = column_direction(geom, kind, p) {
        let spv = &geom.one_electron.projector_overlap;
        for (c, _) in w.iter().enumerate().filter(|(_, &x)| x != 0.0) {
            for nu in 0..n {
                for mu in 0..n {
                    out[(mu, nu)] += spv[(mu, c)] * spv[(nu, c)];
                }
            }
        }
    }
    out
}

/// The change of the population terms with a parameter at fixed populations and geometry.
struct TermDirection {
    energy: f64,
    potentials: Potentials<f64>,
    positions: Vec<[f64; 3]>,
    de_dcn: Vec<f64>,
}

fn term_direction(
    derivatives: &Derivatives<'_>,
    params: &GxtbParams,
    kind: usize,
    p: CapParameter,
) -> MoptResult<TermDirection> {
    let geom = derivatives.functional().geom;
    let layout = &geom.layout;
    let pop = &derivatives.solution().evaluation.populations;
    let n = layout.n_atoms();
    let mut out = TermDirection {
        energy: 0.0,
        potentials: Potentials::zeros(layout),
        positions: vec![[0.0; 3]; n],
        de_dcn: vec![0.0; n],
    };
    let of = |a: usize| kind_of(geom.numbers[a]) == Some(kind);
    match p {
        CapParameter::Potential => {
            let (term, de_dcn) =
                coulomb::FirstOrder::shift_derivative(params, layout, &geom.cn, pop, |s| {
                    of(layout.shells[s].atom)
                })?;
            out.energy = term.energy(pop);
            term.add_potentials(pop, &mut out.potentials);
            out.de_dcn = de_dcn;
        }
        CapParameter::Repulsion => {
            let dzeff: Vec<f64> = (0..n)
                .map(|a| {
                    if of(a) {
                        geom.repulsion.zeff[a] / params.cap_value(geom.numbers[a], p)
                    } else {
                        0.0
                    }
                })
                .collect();
            let constant = |v: &[f64]| v.iter().map(|&x| Dual::constant(x)).collect::<Vec<_>>();
            let coords: Vec<[Dual; 3]> =
                geom.coords.iter().map(|x| x.map(Dual::constant)).collect();
            let d = repulsion::derivatives_along(
                params,
                &geom.numbers,
                &coords,
                &constant(&geom.cn),
                &constant(&pop.atomic_charges),
                &dzeff,
            );
            let rep = &geom.repulsion;
            let factor = |a: usize| 1.0 - rep.kq[a] * pop.atomic_charges[a];
            for a in 0..n {
                for b in 0..n {
                    if a != b {
                        out.energy +=
                            dzeff[a] * factor(a) * rep.zeff[b] * factor(b) * rep.pair[(a, b)];
                    }
                }
                coulomb::add_atom_potential(
                    &mut out.potentials,
                    &layout.atom_shells,
                    a,
                    d.potential[a].eps,
                );
                out.positions[a] = d.positions[a].map(|x| x.eps);
                out.de_dcn[a] = d.de_dcn[a].eps;
            }
        }
        _ => {}
    }
    Ok(out)
}

/// The gradient of `Tr(P H^p) + E^p(q)` at fixed density and populations.
fn explicit_gradient(
    derivatives: &Derivatives<'_>,
    params: &GxtbParams,
    setup: &super::eeqbc::EeqbcSetup,
    (kind, p): (usize, CapParameter),
    terms: TermDirection,
    total: &Mat<f64>,
) -> MoptResult<Vec<f64>> {
    let geom = derivatives.functional().geom;
    let layout = &geom.layout;
    let (n, na, ns) = (layout.n_ao(), layout.n_atoms(), layout.n_shells());
    let spv = &geom.one_electron.projector_overlap;
    let mut weights = GeometryWeights {
        integrals: IntegralWeights::zeros(n, spv.ncols()),
        de_dcn: terms.de_dcn,
        explicit: terms.positions,
        exchange: ExchangeWeights {
            overlap: Mat::zeros(n, n),
            mfx_kernel: Mat::zeros(ns, ns),
            bond_order_kernel: Mat::zeros(na, na),
        },
    };
    let se = &geom.one_electron.self_energies;
    for (a, b) in h0::offsite_pairs(layout) {
        let Some((pair, own, of_atoms)) = pair_direction(params, layout, se, (kind, p), (a, b))
        else {
            continue;
        };
        let part = h0::pair_weight(
            &pair,
            layout,
            &geom.coords,
            own,
            &geom.h0_overlap,
            total,
            (a, b),
        );
        let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
        let mut it = part.block.iter();
        for mu in sa.aos() {
            for nu in sb.aos() {
                weights.integrals.h0_overlap[(mu, nu)] = it.next().copied().unwrap_or(0.0);
            }
        }
        for s in [sa, sb] {
            if of_atoms {
                weights.de_dcn[s.atom] -=
                    part.dse * params.h0_selfenergy_cn(layout.numbers[s.atom], s.local);
            }
        }
        for k in 0..3 {
            weights.explicit[sb.atom][k] += part.grad[k];
            weights.explicit[sa.atom][k] -= part.grad[k];
        }
    }
    if let Some(w) = column_direction(geom, kind, p) {
        let ps = mul(total.as_ref(), spv.as_ref());
        for (c, x) in w.iter().enumerate() {
            for mu in 0..n {
                weights.integrals.projector_overlap[(mu, c)] = 2.0 * x * ps[(mu, c)];
            }
        }
    }
    Ok(geom.gradient(params, setup, &weights)?.concat())
}

/// `(C^T F C)_ii`.
fn expectation(c: &Mat<f64>, f: &Mat<f64>) -> Vec<f64> {
    let fc = mul(f.as_ref(), c.as_ref());
    (0..c.ncols())
        .map(|i| (0..c.nrows()).map(|m| c[(m, i)] * fc[(m, i)]).sum())
        .collect()
}

/// The change of the orbital energies for the total change of the Fock matrix.
fn orbital_energy_change(
    derivatives: &Derivatives<'_>,
    first: &FirstOrder,
) -> MoptResult<Vec<Vec<f64>>> {
    let mismatch = || MoptError::calc("g-xTB: the Fock change is of another reference");
    Ok(match (&derivatives.solution().orbitals, &first.fock) {
        (ScfOrbitals::Restricted { coefficients, .. }, SpinFock::Restricted(f)) => {
            vec![expectation(coefficients, f)]
        }
        (ScfOrbitals::Unrestricted { coefficients, .. }, SpinFock::Collinear { alpha, beta }) => {
            vec![
                expectation(&coefficients[0], alpha),
                expectation(&coefficients[1], beta),
            ]
        }
        (
            ScfOrbitals::RestrictedOpen {
                coefficients: c,
                closed,
                open,
                fock_mo,
            },
            SpinFock::Collinear { alpha, beta },
        ) => {
            let k = derivatives
                .response()
                .open_shell_rotation(&first.amplitudes)
                .ok_or_else(mismatch)?;
            let m = c.ncols();
            // dF~ = C^T dF C + F~ K - K F~, the orbitals C exp(K).
            let change = |f: &Mat<f64>, f_mo: &Mat<f64>| {
                let ct = c.transpose().to_owned();
                let direct = mul(mul(ct.as_ref(), f.as_ref()).as_ref(), c.as_ref());
                let fk = mul(f_mo.as_ref(), k.as_ref());
                let kf = mul(k.as_ref(), f_mo.as_ref());
                direct + fk - kf
            };
            let (da, db) = (change(alpha, &fock_mo[0]), change(beta, &fock_mo[1]));
            let mean = |x: &Mat<f64>, y: &Mat<f64>, i: usize, j: usize| {
                0.25 * (x[(i, j)] + y[(i, j)] + x[(j, i)] + y[(j, i)])
            };
            let mut out = vec![0.0; m];
            for range in [0..*closed, *closed..closed + open, closed + open..m] {
                let (b, at) = (range.len(), range.start);
                if b == 0 {
                    continue;
                }
                let block =
                    Mat::from_fn(b, b, |i, j| mean(&fock_mo[0], &fock_mo[1], at + i, at + j));
                let (_, v) = symmetric_eigen(&block)?;
                let slope = Mat::from_fn(b, b, |i, j| mean(&da, &db, at + i, at + j));
                out[range].copy_from_slice(&expectation(&v, &slope));
            }
            vec![out]
        }
        (
            ScfOrbitals::General {
                coefficients: c, ..
            },
            SpinFock::General { aa, ab, bb },
        ) => {
            let n = aa.nrows();
            let f = Mat::<c64>::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
                (true, true) => aa[(i, j)],
                (true, false) => ab[(i, j - n)],
                (false, true) => ab[(j, i - n)].conj(),
                (false, false) => bb[(i - n, j - n)],
            });
            vec![(0..c.ncols())
                .map(|k| {
                    let mut e = 0.0;
                    for j in 0..2 * n {
                        let mut v = c64::new(0.0, 0.0);
                        for i in 0..2 * n {
                            v += c[(i, k)].conj() * f[(i, j)];
                        }
                        e += (v * c[(j, k)]).re;
                    }
                    e
                })
                .collect()]
        }
        _ => return Err(mismatch()),
    })
}

/// The derivatives of the solution of `derivatives` with respect to the parameter `p` of the model
/// substituents of the kind `kind`.
///
/// Tests: energy, orbital energies, charges and gradient against central differences of SCF
/// solutions with changed parameters, for every parameter with R, U, RO and G.
pub fn derivative(
    derivatives: &Derivatives<'_>,
    params: &GxtbParams,
    setup: &super::eeqbc::EeqbcSetup,
    kind: usize,
    p: CapParameter,
) -> MoptResult<CapDerivative> {
    let geom = derivatives.functional().geom;
    let solution = derivatives.solution();
    let total = solution.density.total();
    let slope = one_electron_derivative(params, geom, kind, p);
    let terms = term_direction(derivatives, params, kind, p)?;
    let energy = trace_product(&slope, &total) + terms.energy;
    let mut fock = fock_of_potentials(geom, &terms.potentials, solution.density.kind())?;
    fock.add_charge_channel(&slope);
    let n = geom.n_ao();
    let first = derivatives
        .response()
        .first_order(&fock, &Mat::zeros(n, n), None)?;
    let still = derivatives.layer().along(&vec![0.0; 3 * geom.n_atoms()])?;
    let weights = derivatives.weights_change_with(&still, &first, Some(&terms.potentials))?;
    let mut gradient = derivatives.layer().contract(&weights)?;
    let explicit = explicit_gradient(derivatives, params, setup, (kind, p), terms, &total)?;
    for (g, x) in gradient.iter_mut().zip(explicit) {
        *g += x;
    }
    Ok(CapDerivative {
        energy,
        orbital_energies: orbital_energy_change(derivatives, &first)?,
        charges: population_change(geom, &first.density)?.atomic_charges,
        gradient,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::super::caps::{Cap, Caps};
    use super::super::functional::Functional;
    use super::super::geometry::tests::{setup_of, system};
    use super::super::gradient;
    use super::super::options::Reference;
    use super::super::scf::{self, ElectronCount, Guess, ScfSettings, ScfSolution};
    use super::super::spin::SpinTexture;
    use super::super::tangent::ChargeForm;
    use super::*;
    use crate::domain::MolecularSystem;

    /// The molecule of the tests: a bent NiPH3-like fragment without symmetry (Bohr). Atoms 3 and
    /// 4 are one kind of model substituent, atom 5 another one.
    fn molecule(charge: i32, multiplicity: u32) -> MolecularSystem {
        system(
            &[28, 15, 1, 1, 1],
            &[
                [0.0, 0.1, -0.05],
                [0.0, 0.0, 4.1],
                [2.4, 0.2, 5.3],
                [-1.3, 2.1, 5.2],
                [-1.2, -2.2, 5.0],
            ],
            charge,
            multiplicity,
        )
    }

    /// Parameters off their neutral values, one of them changed by `h`.
    fn caps(change: Option<(usize, CapParameter, f64)>) -> GxtbParams {
        let mut a = Cap::neutral("A", 1).unwrap();
        let mut b = Cap::neutral("B", 1).unwrap();
        for (p, x, y) in [
            (CapParameter::Level, -0.02, 0.01),
            (CapParameter::Potential, 0.015, -0.01),
            (CapParameter::Sigma, 0.9, 1.1),
            (CapParameter::Pi, 1.1, 0.95),
            (CapParameter::Acp(0), 0.03, -0.02),
            (CapParameter::Acp(1), -0.02, 0.03),
            (CapParameter::Acp(2), 0.01, 0.0),
            (CapParameter::Acp(3), 0.01, 0.02),
            (CapParameter::Repulsion, 1.2, 0.9),
        ] {
            a.set(p, x).unwrap();
            b.set(p, y).unwrap();
        }
        let mut out = Caps::none();
        out.add(a, &[2, 3]).unwrap();
        out.add(b, &[4]).unwrap();
        if let Some((kind, p, h)) = change {
            let c = out.kind_mut(kind).unwrap();
            c.set(p, c.get(p) + h).unwrap();
        }
        GxtbParams::with_caps(out).unwrap()
    }

    struct Point {
        params: GxtbParams,
        layer: GeometryLayer,
        solution: ScfSolution,
    }

    fn solve(
        params: GxtbParams,
        sys: &MolecularSystem,
        setup: &super::super::eeqbc::EeqbcSetup,
        reference: Reference,
        guess: Guess,
    ) -> Point {
        let layer = GeometryLayer::build(&params, sys, setup).unwrap();
        let electrons =
            ElectronCount::of_structure(&params, &layer.layout, sys.spin_charge).unwrap();
        let settings = ScfSettings {
            accuracy: 1e-8,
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
        Point {
            params,
            layer,
            solution,
        }
    }

    /// Energy, orbital energies, charges and gradient in a row.
    fn numbers(point: &Point, setup: &super::super::eeqbc::EeqbcSetup) -> Vec<f64> {
        let s = &point.solution;
        let orbitals = super::super::orbitals::orbitals_of_solution(&point.layer, s, 0).unwrap();
        let mut out = vec![s.energies.total()];
        if let Some(g) = &orbitals.spinors {
            out.extend(&g.energies);
        } else {
            out.extend(&orbitals.alpha.energies);
            if s.reference == Reference::Unrestricted {
                out.extend(&orbitals.beta.as_ref().unwrap().energies);
            }
        }
        out.extend(&s.evaluation.populations.atomic_charges);
        out.extend(
            gradient::gradient(&point.params, setup, &Functional { geom: &point.layer }, s)
                .unwrap(),
        );
        out
    }

    fn check(reference: Reference, charge: i32, multiplicity: u32) {
        let sys = molecule(charge, multiplicity);
        let setup = setup_of("switching", &sys);
        let guess = if reference == Reference::Generalized {
            Guess::Texture(SpinTexture::collinear(sys.n_atoms()))
        } else {
            Guess::Eeqbc
        };
        let point = solve(caps(None), &sys, &setup, reference, guess);
        let functional = Functional { geom: &point.layer };
        let derivatives = Derivatives::new(
            &point.params,
            &setup,
            &functional,
            &point.solution,
            0.0,
            ChargeForm::Stored,
        )
        .unwrap();
        for kind in 0..2 {
            for p in CapParameter::ALL {
                let d = derivative(&derivatives, &point.params, &setup, kind, p).unwrap();
                let mut analytic = vec![d.energy];
                analytic.extend(d.orbital_energies.concat());
                analytic.extend(d.charges);
                analytic.extend(d.gradient);
                let at = |h: f64| {
                    let guess = Guess::Previous(point.solution.state());
                    let q = solve(caps(Some((kind, p, h))), &sys, &setup, reference, guess);
                    numbers(&q, &setup)
                };
                let h = 1e-3;
                let (p1, m1, p2, m2) = (at(h), at(-h), at(0.5 * h), at(-0.5 * h));
                assert_eq!(analytic.len(), p1.len());
                let mut worst = (0.0_f64, 0);
                for i in 0..analytic.len() {
                    let coarse = (p1[i] - m1[i]) / (2.0 * h);
                    let fine = (p2[i] - m2[i]) / h;
                    let fd = (4.0 * fine - coarse) / 3.0;
                    let e = (analytic[i] - fd).abs();
                    if e > worst.0 {
                        worst = (e, i);
                    }
                }
                let size = analytic.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                println!(
                    "{} kind {kind} {}: largest deviation {:.1e} (number {}), largest value {size:.1e}",
                    reference.letter(),
                    p.name(),
                    worst.0,
                    worst.1
                );
                assert!(
                    worst.0 < 1e-7,
                    "{} {}: {worst:?}",
                    reference.letter(),
                    p.name()
                );
            }
        }
    }

    #[test]
    fn restricted_derivatives_are_those_of_solutions() {
        check(Reference::Restricted, 0, 1);
    }

    #[test]
    fn unrestricted_derivatives_are_those_of_solutions() {
        check(Reference::Unrestricted, 1, 2);
    }

    #[test]
    fn open_shell_derivatives_are_those_of_solutions() {
        check(Reference::RestrictedOpen, 1, 2);
    }

    #[test]
    fn generalized_derivatives_are_those_of_solutions() {
        check(Reference::Generalized, 1, 2);
    }

    #[test]
    fn neutral_model_substituents_are_hydrogen() {
        let sys = molecule(0, 1);
        let setup = setup_of("switching", &sys);
        let mut c = Caps::none();
        c.add(Cap::neutral("H", 1).unwrap(), &[2, 3, 4]).unwrap();
        let run = |p: GxtbParams| {
            let q = solve(p, &sys, &setup, Reference::Restricted, Guess::Eeqbc);
            numbers(&q, &setup)
        };
        let own = run(GxtbParams::with_caps(c).unwrap());
        assert_eq!(own, run(GxtbParams::get().unwrap().clone()));
    }

    #[test]
    fn the_atoms_of_model_substituents_are_checked() {
        let mut c = Caps::none();
        c.add(Cap::neutral("H", 1).unwrap(), &[1]).unwrap();
        assert_eq!(
            c.numbers(&[6, 1]).unwrap(),
            vec![6, super::super::caps::FIRST_KIND]
        );
        assert!(c.numbers(&[6, 9]).is_err());
        assert!(c.numbers(&[6]).is_err());
        assert!(c.add(Cap::neutral("X", 1).unwrap(), &[1]).is_err());
        assert!(Cap::neutral("X", 104).is_err());
        assert!(Cap::neutral("X", 1)
            .unwrap()
            .set(CapParameter::Sigma, 0.0)
            .is_err());
        assert!(CapParameter::named("level").is_ok());
        assert!(CapParameter::named("mass").is_err());
    }
}
