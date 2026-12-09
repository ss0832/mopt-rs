//! The analytic gradient of a converged SCF (spec §4.18, v1.1 §4.18).
//!
//! The Fock blocks are the exact derivative of the energy and the SCF solution is stationary,
//! so no response is needed:
//!
//! `dE/dR = dE/dR|_P - Tr(W dS/dR)`, with `dE/dR|_P` the derivative of every geometry-layer
//! intermediate at fixed density ([`super::geometry::GeometryLayer::gradient`] with the
//! weights collected here), including the non-variational chain `q_eff -> EEQ-BC charges ->
//! R` (adjoint, [`super::eeqbc`]) and `q_eff -> basis CN -> R`; `dS/dR` the total derivative of
//! the overlap (centres and contraction) and `W` the energy-weighted density.
//!
//! **The energy-weighted density** ([`energy_weighted_density`]) is the Lagrange multiplier of
//! the orthonormality `C^dagger S' C = 1` (`S'` the metric [`super::density::scf_metric`], the
//! overlap). With the orbitals `C` of the solution, the occupations `n^s` of every channel
//! and the Fock blocks `F^s` of the evaluation at the solution's density (`F~^s = C^dagger F^s
//! C`), one formula serves every reference:
//!
//! `W = C 1/2 (eps + eps^dagger) C^dagger`, `eps = sum_s F~^s diag(n^s)`,
//!
//! - R: `n` in `{0, 2}` (the total density), so `W = C diag(n eps) C^T` at stationarity;
//! - U: the sum over both spins;
//! - RO: one set of orbitals with `n^a` (closed and open) and `n^b` (closed): the spec's
//!   `W = C 1/2 (eps + eps^T) C^T`, `eps = sum_s F~^s f^s`;
//! - G: the spinor matrices (`F~ = C^dagger F C`, `F = [[F^aa, F^ab], [F^ba, F^bb]]`), and
//!   `W = Re (W^aa + W^bb)` (metric `1 (x) S'`, so only the spin trace meets `dS`).
//!
//! Derivation: under a displacement the orbitals change by `dC = C (-1/2 X + K)` with
//! `X = C^dagger (1 (x) dS) C` and `K` anti-Hermitian; the `K` part of `dE` is the orbital
//! gradient (zero at stationarity, also for the redundant pairs), the rest is `-Re Tr(eps X)`.
//! The Fock blocks of the evaluation (not the eigenvalues of the last input Fock matrix of the
//! mixer) make `W` the multiplier of the density whose energy is differentiated, for every
//! reference alike. At a finite electronic temperature the same with the Fermi occupations
//! (the free energy is stationary in them, spec §4.17.1; gxtb-rs
//! `hessian/energy_response.rs` `hessian_energy_weighted_density` rebuilds `W` from the final
//! Fock matrix in the same way, `fermi_energy_weighted_density` at `kT > 0`).
//!
//! **The weights** ([`weights`], [`fixed_density_weights`]) of the intermediates at a fixed
//! density `P` (gxtb-rs `calculator/assembly.rs` assembles the same pieces;
//! `calculator/gradient_response.rs` `add_mulliken_shell_overlap_response_gradient`,
//! `add_aes_atomic_multipole_response_gradient`, `add_variational_overlap_response_gradient`):
//!
//! - the population terms through the populations' dependence on the integrals at fixed `P`
//!   (the potentials `v`, `w`, `u`, `U` of [`super::density::Potentials`], the exchange shell
//!   potential included): `q_s = n0_s - sum_{mu in s, nu} P_mu,nu S'_nu,mu` gives the overlap
//!   weight `-v_s(mu) P_mu,nu` of `S'_nu,mu`, the magnetization `+w_s(mu) rho_mu,nu`, the
//!   atomic dipoles and quadrupoles `-u_A(mu) P_mu,nu` of `D_mu,nu` and `Q_mu,nu`;
//! - the explicit geometry dependence of the population terms at fixed populations:
//!   [`super::coulomb::geometry_gradient`] (E(1)-E(4), AES: positions and `dE/dCN`),
//!   [`super::repulsion::Repulsion::geometry_gradient`], [`super::dispersion::RevD4::geometry_gradient`]
//!   (two- and three-body; the three-body energy does not depend on the density);
//! - `Tr(H P)`: [`super::h0::one_electron_weights`] (H0-basis overlap, dipole, projector
//!   overlap, `dE/dCN` of the self-energies, pair polynomials, diatomic frame, anisotropy);
//! - exchange: [`super::exchange::weights`] (`dE/dS'` at fixed `P` and shell charges, the
//!   kernel weights for [`super::exchange::kernel_gradient`]);
//! - `-W` on the SCF overlap ([`weights`] only).
//!
//! The spin polarization and the fourth order have no geometry dependence of their own; the
//! increments none at all.
//!
//! **Testing hooks.** [`fixed_density_weights`] takes a selection of [`TermGroup`]s, so that the
//! gradient of each group at a fixed density can be compared with differences of its energy
//! ([`group_energy`] of [`super::functional::Functional::term_energies`]) and an error located.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over AOs read clearer here.
#![allow(clippy::needless_range_loop)]

use faer::linalg::matmul::matmul;
use faer::{c64, Accum, Mat, MatRef};

use super::coulomb::{self, PopulationTerm};
use super::density::{populations, Populations, Potentials, SpinDensity, SpinFock};
use super::eeqbc::EeqbcSetup;
use super::exchange::{self, ExchangeWeights};
use super::functional::{Functional, TermEnergies};
use super::geometry::{GeometryLayer, GeometryWeights};
use super::h0;
use super::integrals::{projector_columns, IntegralWeights};
use super::params::GxtbParams;
use super::scf::{ScfOrbitals, ScfSolution};
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::{mul, par_for};

/// The groups of energy terms whose gradients at a fixed density can be taken alone.
///
/// The Coulomb terms (E(1)-E(4), AES) are one group because their explicit geometry
/// derivative is one piece ([`super::coulomb::geometry_gradient`]); `Dispersion` holds the
/// revD4 two-body term and the density-independent three-body term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TermGroup {
    /// `Tr(H P)`, `H = H0 + Delta H_aniso + H_ACP`.
    OneElectron,
    /// E(1), E(2), E(3), E(4), AES.
    Coulomb,
    /// Spin polarization.
    Spin,
    /// MFX, bond order, onsite exchange.
    Exchange,
    /// Repulsion.
    Repulsion,
    /// revD4 two-body and three-body.
    Dispersion,
}

impl TermGroup {
    /// Every group: together the whole energy (the increments are constants).
    pub const ALL: [Self; 6] = [
        Self::OneElectron,
        Self::Coulomb,
        Self::Spin,
        Self::Exchange,
        Self::Repulsion,
        Self::Dispersion,
    ];
}

/// The energy of group `group` among the terms `e`.
pub fn group_energy(e: &TermEnergies, group: TermGroup) -> f64 {
    match group {
        TermGroup::OneElectron => e.h0 + e.anisotropy + e.acp,
        TermGroup::Coulomb => {
            e.first_order + e.second_order + e.third_order + e.fourth_order + e.aes
        }
        TermGroup::Spin => e.spin,
        TermGroup::Exchange => e.exchange(),
        TermGroup::Repulsion => e.repulsion,
        TermGroup::Dispersion => e.dispersion_two_body + e.dispersion_three_body,
    }
}

/// `a b` of complex matrices (split by the sizes alone, [`par_for`]: the result does not depend
/// on the thread count).
fn cmul(a: MatRef<'_, c64>, b: MatRef<'_, c64>) -> Mat<c64> {
    let mut out = Mat::<c64>::zeros(a.nrows(), b.ncols());
    matmul(
        out.as_mut(),
        Accum::Replace,
        a,
        b,
        c64::new(1.0, 0.0),
        par_for(4 * a.nrows() * a.ncols() * b.ncols()),
    );
    out
}

fn adjoint(a: &Mat<c64>) -> Mat<c64> {
    Mat::from_fn(a.ncols(), a.nrows(), |i, j| a[(j, i)].conj())
}

fn symmetrized(a: &Mat<f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| 0.5 * (a[(i, j)] + a[(j, i)]))
}

fn shape_error(what: &str) -> MoptError {
    MoptError::calc(format!(
        "g-xTB energy-weighted density: {what} do not fit the orbitals"
    ))
}

/// `C 1/2 (eps + eps^T) C^T`, `eps = sum_s (C^T F^s C) diag(n^s)` of real orbitals `c`.
fn real_weighted(c: &Mat<f64>, channels: &[(&Mat<f64>, &[f64])]) -> MoptResult<Mat<f64>> {
    let (n, m) = (c.nrows(), c.ncols());
    let mut eps = Mat::<f64>::zeros(m, m);
    for (f, occ) in channels {
        if occ.len() != m || f.nrows() != n || f.ncols() != n {
            return Err(shape_error("the occupations or Fock blocks"));
        }
        let ft = mul(mul(c.transpose(), f.as_ref()).as_ref(), c.as_ref());
        for j in 0..m {
            for i in 0..m {
                // The symmetric part of F~ diag(n) (F~ symmetric).
                eps[(i, j)] += 0.5 * (ft[(i, j)] + ft[(j, i)]) * 0.5 * (occ[i] + occ[j]);
            }
        }
    }
    let w = mul(mul(c.as_ref(), eps.as_ref()).as_ref(), c.transpose());
    Ok(symmetrized(&w))
}

/// The spin trace `Re (W^aa + W^bb)` of `C 1/2 (eps + eps^dagger) C^dagger` of spinors `c`
/// (`2n x m`, rows alpha AOs then beta AOs).
fn general_weighted(
    c: &Mat<c64>,
    occ: &[f64],
    aa: &Mat<c64>,
    ab: &Mat<c64>,
    bb: &Mat<c64>,
) -> MoptResult<Mat<f64>> {
    let (rows, m) = (c.nrows(), c.ncols());
    let n = aa.nrows();
    if rows != 2 * n || occ.len() != m || ab.nrows() != n || bb.nrows() != n {
        return Err(shape_error("the occupations or spinor Fock blocks"));
    }
    let f = Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => aa[(i, j)],
        (true, false) => ab[(i, j - n)],
        (false, true) => ab[(j, i - n)].conj(),
        (false, false) => bb[(i - n, j - n)],
    });
    let ct = adjoint(c);
    let ft = cmul(cmul(ct.as_ref(), f.as_ref()).as_ref(), c.as_ref());
    // The Hermitian part of F~ diag(n) (F~ Hermitian).
    let eps = Mat::from_fn(m, m, |i, j| {
        (ft[(i, j)] + ft[(j, i)].conj()) * (0.25 * (occ[i] + occ[j]))
    });
    let w = cmul(cmul(c.as_ref(), eps.as_ref()).as_ref(), ct.as_ref());
    let trace = Mat::from_fn(n, n, |i, j| w[(i, j)].re + w[(n + i, n + j)].re);
    Ok(symmetrized(&trace))
}

/// The spin-traced energy-weighted density `W` (`n_ao x n_ao`, symmetric) of `orbitals` with
/// the Fock blocks `fock` of the evaluation at their density (module documentation).
///
/// Test: `Tr(W S')` equals `sum_s Tr(F~^s diag(n^s))`, which is `sum_i n_i eps_i` (R, U, G at
/// stationarity) and `Tr(eps)` for RO; the whole gradient against differences of the energy.
pub fn energy_weighted_density(orbitals: &ScfOrbitals, fock: &SpinFock) -> MoptResult<Mat<f64>> {
    match (orbitals, fock) {
        (
            ScfOrbitals::Restricted {
                coefficients,
                occupations,
                ..
            },
            SpinFock::Restricted(f),
        ) => real_weighted(coefficients, &[(f, occupations.as_slice())]),
        (
            ScfOrbitals::Unrestricted {
                coefficients,
                occupations,
                ..
            },
            SpinFock::Collinear { alpha, beta },
        ) => {
            let mut w = real_weighted(&coefficients[0], &[(alpha, occupations[0].as_slice())])?;
            w += &real_weighted(&coefficients[1], &[(beta, occupations[1].as_slice())])?;
            Ok(w)
        }
        (
            ScfOrbitals::RestrictedOpen {
                coefficients,
                closed,
                open,
                ..
            },
            SpinFock::Collinear { alpha, beta },
        ) => {
            let m = coefficients.ncols();
            let na: Vec<f64> = (0..m)
                .map(|i| if i < closed + open { 1.0 } else { 0.0 })
                .collect();
            let nb: Vec<f64> = (0..m)
                .map(|i| if i < *closed { 1.0 } else { 0.0 })
                .collect();
            real_weighted(
                coefficients,
                &[(alpha, na.as_slice()), (beta, nb.as_slice())],
            )
        }
        (
            ScfOrbitals::General {
                coefficients,
                occupations,
                ..
            },
            SpinFock::General { aa, ab, bb },
        ) => general_weighted(coefficients, occupations, aa, ab, bb),
        _ => Err(MoptError::calc(
            "g-xTB energy-weighted density: the Fock blocks belong to another reference"
                .to_string(),
        )),
    }
}

/// The real parts `(rho_x, rho_y, rho_z)` of the magnetization densities of `density`
/// (`None` for R), in the convention of [`super::density::mulliken`].
fn magnetization_densities(density: &SpinDensity) -> Option<[Mat<f64>; 3]> {
    let n = density.n_ao();
    match density {
        SpinDensity::Restricted(_) => None,
        SpinDensity::Collinear { alpha, beta } => Some([
            Mat::zeros(n, n),
            Mat::zeros(n, n),
            Mat::from_fn(n, n, |i, j| alpha[(i, j)] - beta[(i, j)]),
        ]),
        SpinDensity::General { aa, ab, bb } => Some([
            Mat::from_fn(n, n, |i, j| ab[(i, j)].re + ab[(j, i)].re),
            Mat::from_fn(n, n, |i, j| -ab[(i, j)].im - ab[(j, i)].im),
            Mat::from_fn(n, n, |i, j| aa[(i, j)].re - bb[(i, j)].re),
        ]),
    }
}

/// Add the weights of the integrals through the populations of `density` (`total` its
/// charge channel) under the potentials `pot`: the adjoint of [`super::density::mulliken`]
/// with respect to the metric and the moment integrals at fixed density.
fn add_population_weights(
    geom: &GeometryLayer,
    density: &SpinDensity,
    total: &Mat<f64>,
    pot: &Potentials<f64>,
    out: &mut IntegralWeights,
) {
    let layout = &geom.layout;
    let n = layout.n_ao();
    // q_s = n0_s - sum_{mu in s, nu} P_mu,nu S'_nu,mu.
    let v: Vec<f64> = layout.ao_shell.iter().map(|&s| pot.shell[s]).collect();
    for j in 0..n {
        for i in 0..n {
            out.overlap[(i, j)] -= v[j] * total[(j, i)];
        }
    }
    // m_s,k = sum_{mu in s, nu} rho_k,mu,nu S'_nu,mu.
    if let Some(rho) = magnetization_densities(density) {
        for (k, r) in rho.iter().enumerate() {
            let w: Vec<f64> = layout
                .ao_shell
                .iter()
                .map(|&s| pot.magnetization[s][k])
                .collect();
            for j in 0..n {
                for i in 0..n {
                    out.overlap[(i, j)] += w[j] * r[(j, i)];
                }
            }
        }
    }
    // d_A = -sum_{mu in A, nu} P_mu,nu D_mu,nu, the quadrupoles alike.
    for mu in 0..n {
        let a = layout.ao_atom(mu);
        for nu in 0..n {
            let p = total[(mu, nu)];
            for k in 0..3 {
                out.dipole[k][(mu, nu)] -= pot.dipole[a][k] * p;
            }
            for c in 0..6 {
                out.quadrupole[c][(mu, nu)] -= pot.quadrupole[a][c] * p;
            }
        }
    }
}

/// The weights of the groups `groups` at `density` with its populations `pop` and the
/// potentials `pot` of exactly those groups (the exchange shell potential included where
/// `Exchange` is one of them).
fn collect(
    params: &GxtbParams,
    geom: &GeometryLayer,
    density: &SpinDensity,
    pop: &Populations<f64>,
    pot: &Potentials<f64>,
    groups: &[TermGroup],
) -> MoptResult<GeometryWeights> {
    let layout = &geom.layout;
    let (n, n_atoms) = (layout.n_ao(), layout.n_atoms());
    if density.n_ao() != n {
        return Err(MoptError::calc(format!(
            "g-xTB gradient: a density of {} AOs for a basis of {n}",
            density.n_ao()
        )));
    }
    let has = |g: TermGroup| groups.contains(&g);
    let mut ints = IntegralWeights::zeros(n, projector_columns(&geom.one_electron.projectors));
    let mut de_dcn = vec![0.0; n_atoms];
    let mut explicit = vec![[0.0; 3]; n_atoms];
    let add = |target: &mut [[f64; 3]], g: &[[f64; 3]]| {
        for (t, x) in target.iter_mut().zip(g) {
            for k in 0..3 {
                t[k] += x[k];
            }
        }
    };
    let total = density.total();
    add_population_weights(geom, density, &total, pot, &mut ints);
    if has(TermGroup::OneElectron) {
        let one = h0::one_electron_weights(
            params,
            layout,
            &geom.coords,
            &geom.cn,
            &geom.one_electron,
            &geom.h0_overlap,
            &geom.integrals.dipole,
            &total,
        )?;
        ints.h0_overlap += &one.h0_overlap;
        for k in 0..3 {
            ints.dipole[k] += &one.dipole[k];
        }
        ints.projector_overlap += &one.projector_overlap;
        for (d, x) in de_dcn.iter_mut().zip(&one.de_dcn) {
            *d += x;
        }
        add(&mut explicit, &one.positions);
    }
    if has(TermGroup::Coulomb) {
        let c = coulomb::geometry_gradient(params, layout, &geom.coords, &geom.cn, pop)?;
        for (d, x) in de_dcn.iter_mut().zip(&c.de_dcn) {
            *d += x;
        }
        add(&mut explicit, &c.positions);
    }
    if has(TermGroup::Repulsion) {
        let (g, d) = geom.repulsion.geometry_gradient(
            params,
            &geom.numbers,
            &geom.coords,
            &geom.cn,
            &pop.atomic_charges,
        )?;
        for (t, x) in de_dcn.iter_mut().zip(&d) {
            *t += x;
        }
        add(&mut explicit, &g);
    }
    if has(TermGroup::Dispersion) {
        let g = geom.dispersion.geometry_gradient(
            params,
            &geom.numbers,
            &geom.coords,
            &pop.atomic_charges,
        )?;
        add(&mut explicit, &g);
    }
    let exchange = if has(TermGroup::Exchange) {
        let w = exchange::weights(geom, density, &pop.shell_charges)?;
        ints.overlap += &w.overlap;
        w
    } else {
        ExchangeWeights {
            overlap: Mat::zeros(n, n),
            mfx_kernel: Mat::zeros(layout.n_shells(), layout.n_shells()),
            bond_order_kernel: Mat::zeros(n_atoms, n_atoms),
        }
    };
    Ok(GeometryWeights {
        integrals: ints,
        de_dcn,
        explicit,
        exchange,
    })
}

/// The weights of the groups `groups` of the energy at the fixed density `density` (no `-W`):
/// with [`GeometryLayer::gradient`] the derivative of `sum_g E_g[density; R]` with respect to
/// the positions at fixed AO density (testing hook, and the part of [`weights`] that does not
/// depend on the orbitals).
pub fn fixed_density_weights(
    params: &GxtbParams,
    geom: &GeometryLayer,
    density: &SpinDensity,
    groups: &[TermGroup],
) -> MoptResult<GeometryWeights> {
    let pop = populations(geom, density)?;
    let mut pot = Potentials::<f64>::zeros(&geom.layout);
    let has = |g: TermGroup| groups.contains(&g);
    if has(TermGroup::Coulomb) {
        geom.first_order.add_potentials(&pop, &mut pot);
        geom.second_order.add_potentials(&pop, &mut pot);
        geom.third_order.add_potentials(&pop, &mut pot);
        geom.fourth_order.add_potentials(&pop, &mut pot);
        geom.multipole.add_potentials(&pop, &mut pot);
    }
    if has(TermGroup::Spin) {
        geom.spin.add_potentials(&pop, &mut pot);
    }
    if has(TermGroup::Repulsion) {
        geom.repulsion.add_potentials(&pop, &mut pot);
    }
    if has(TermGroup::Dispersion) {
        geom.dispersion.add_potentials(&pop, &mut pot);
    }
    if has(TermGroup::Exchange) {
        let (_, _, vx) = exchange::exchange(geom, density, &pop.shell_charges)?;
        for (v, x) in pot.shell.iter_mut().zip(&vx) {
            *v += x;
        }
    }
    collect(params, geom, density, &pop, &pot, groups)
}

/// The weights of every geometry-layer intermediate at the converged density, the overlap
/// weight including `-W`.
pub fn weights(
    params: &GxtbParams,
    functional: &Functional<'_>,
    solution: &ScfSolution,
    w: &Mat<f64>,
) -> MoptResult<GeometryWeights> {
    let geom = functional.geom;
    let n = geom.n_ao();
    if w.nrows() != n || w.ncols() != n {
        return Err(MoptError::calc(format!(
            "g-xTB gradient: an energy-weighted density of {} x {} for {n} AOs",
            w.nrows(),
            w.ncols()
        )));
    }
    let evaluation = &solution.evaluation;
    let mut out = collect(
        params,
        geom,
        &solution.density,
        &evaluation.populations,
        &evaluation.potentials,
        &TermGroup::ALL,
    )?;
    out.integrals.overlap -= w;
    Ok(out)
}

/// The gradient (Hartree/Bohr, flat `3N`, atom by atom).
///
/// Tests: against gxtb-rs (`tests/golden/gxtb_{R,U,RO,G}.json`, 1e-9) and the official
/// program (`gxtb_official.json`, its `gradient_tight` 1e-9); against 5-point differences of the energy (h = 2e-3
/// Bohr, tight SCF, 1e-9) for water, O2 (U, RO, G), ions, \[CuCl4\]2- (d), CeF4 (f) and scalene
/// H3 (non-collinear G), with Fermi smearing for R and U, in all three EEQ-BC models; every
/// term group alone at a fixed density; translational and rotational invariance; 1, 4 and 16
/// threads; size consistency of CH2 + H2.
pub fn gradient(
    params: &GxtbParams,
    setup: &EeqbcSetup,
    functional: &Functional<'_>,
    solution: &ScfSolution,
) -> MoptResult<Vec<f64>> {
    let w = energy_weighted_density(&solution.orbitals, &solution.evaluation.fock)?;
    let weights = weights(params, functional, solution, &w)?;
    let per_atom = functional.geom.gradient(params, setup, &weights)?;
    Ok(per_atom.into_iter().flatten().collect())
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines
)]
mod tests {
    use super::super::calculator::GRADIENT_ACCURACY;
    use super::super::cn::tests::numbers_of;
    use super::super::density::scf_metric;
    use super::super::density::tests::{gxtb_rs_metric, Rng};
    use super::super::geometry::tests::{setup_of, system};
    use super::super::integrals::tests::params;
    use super::super::metric_floor::TAU;
    use super::super::options::Reference;
    use super::super::scf::gates::{geometry_of, golden};
    use super::super::scf::{self, ElectronCount, Guess, ScfSettings};
    use super::super::spin::SpinTexture;
    use super::*;
    use crate::core_infra::json::JsonValue;
    use crate::domain::{EvalRequest, MolecularSystem};
    use crate::math::linalg::DenseLu;
    use crate::pes::registry::{CalculatorOptions, CalculatorRegistry};

    fn items<'a>(doc: &'a JsonValue, key: &str) -> &'a [JsonValue] {
        doc.get(key).and_then(JsonValue::as_array).unwrap()
    }

    fn text<'a>(v: &'a JsonValue, key: &str) -> &'a str {
        v.get(key).and_then(JsonValue::as_str).unwrap_or("")
    }

    fn number(v: &JsonValue, key: &str) -> Option<f64> {
        v.get(key).and_then(JsonValue::as_f64)
    }

    /// A molecule: atomic numbers, Bohr coordinates, charge, multiplicity.
    #[derive(Clone)]
    struct Molecule {
        numbers: Vec<u8>,
        coords: Vec<[f64; 3]>,
        charge: i32,
        multiplicity: u32,
    }

    impl Molecule {
        /// A record of a golden file (`multiplicity`, `unpaired_electrons` or `uhf`).
        fn of(v: &JsonValue) -> Self {
            let (numbers, coords) = geometry_of(v);
            let multiplicity = number(v, "multiplicity")
                .map(|m| m as u32)
                .or_else(|| number(v, "unpaired_electrons").map(|u| u as u32 + 1))
                .or_else(|| number(v, "uhf").map(|u| u as u32 + 1))
                .unwrap_or(1);
            Self {
                numbers,
                coords,
                charge: number(v, "charge").unwrap_or(0.0) as i32,
                multiplicity,
            }
        }

        /// The record `name` of `gxtb_<file>.json` under `key`.
        fn find(file: &str, key: &str, name: &str) -> Self {
            let doc = golden(file);
            Self::of(
                items(&doc, key)
                    .iter()
                    .find(|c| text(c, "name") == name)
                    .unwrap_or_else(|| panic!("{file}: no {name}")),
            )
        }

        fn at(&self, coords: &[[f64; 3]]) -> MolecularSystem {
            system(&self.numbers, coords, self.charge, self.multiplicity)
        }

        fn system(&self) -> MolecularSystem {
            self.at(&self.coords)
        }

        /// Scalene H3 (sides 4.0, 4.4, 4.8 Bohr), a quartet.
        fn scalene_h3() -> Self {
            let (a, b, c) = (4.0_f64, 4.4_f64, 4.8_f64);
            let x = (a * a + c * c - b * b) / (2.0 * a);
            Self {
                numbers: vec![1; 3],
                coords: vec![
                    [0.0, 0.0, 0.0],
                    [a, 0.0, 0.0],
                    [x, (c * c - x * x).sqrt(), 0.0],
                ],
                charge: 0,
                multiplicity: 4,
            }
        }
    }

    /// The seeds of the G records: 0, 120, 240 degrees about y for the triangles, the second
    /// atom turned by 90 degrees about x for `O2_triplet_90`, else collinear.
    fn seed_of(name: &str, n: usize) -> SpinTexture {
        let mut t = SpinTexture::collinear(n);
        if name.contains("triangle_120") || name.contains("scalene_120") || name == "scalene" {
            for (k, d) in t.directions.iter_mut().enumerate() {
                let a = (120.0 * k as f64).to_radians();
                *d = [a.sin(), 0.0, a.cos()];
            }
        } else if name == "O2_triplet_90" {
            t.directions[1] = [0.0, -1.0, 0.0];
        }
        t
    }

    /// The `spin_texture` setting of a seed.
    fn texture_setting(t: &SpinTexture) -> String {
        t.directions
            .iter()
            .enumerate()
            .map(|(a, d)| format!("{}:{},{},{}", a + 1, d[0], d[1], d[2]))
            .collect::<Vec<_>>()
            .join("/")
    }

    fn settings(accuracy: f64) -> ScfSettings {
        ScfSettings {
            accuracy,
            ..ScfSettings::default()
        }
    }

    /// One structure: its layer, charge model and SCF.
    struct Run {
        layer: GeometryLayer,
        setup: EeqbcSetup,
        solution: ScfSolution,
        /// The floor of the metric ([`super::super::metric_floor`]).
        tau: f64,
    }

    impl Run {
        fn new(
            sys: &MolecularSystem,
            setup: &EeqbcSetup,
            reference: Reference,
            settings: &ScfSettings,
            guess: Guess,
        ) -> Self {
            Self::with_floor(sys, setup, reference, settings, guess, TAU)
        }

        fn with_floor(
            sys: &MolecularSystem,
            setup: &EeqbcSetup,
            reference: Reference,
            settings: &ScfSettings,
            guess: Guess,
            tau: f64,
        ) -> Self {
            let layer = GeometryLayer::build_with_floor(params(), sys, setup, tau).unwrap();
            Self {
                tau,
                ..Self::of_layer(layer, sys, setup, reference, settings, guess)
            }
        }

        fn of_layer(
            layer: GeometryLayer,
            sys: &MolecularSystem,
            setup: &EeqbcSetup,
            reference: Reference,
            settings: &ScfSettings,
            guess: Guess,
        ) -> Self {
            let electrons =
                ElectronCount::of_structure(params(), &layer.layout, sys.spin_charge).unwrap();
            let solution = scf::solve(
                &Functional { geom: &layer },
                reference,
                electrons,
                settings,
                guess,
                false,
            )
            .unwrap();
            Self {
                layer,
                setup: setup.clone(),
                solution,
                tau: TAU,
            }
        }

        /// The first SCF of a structure (G from `texture`).
        fn first(
            sys: &MolecularSystem,
            setup: &EeqbcSetup,
            reference: Reference,
            settings: &ScfSettings,
            texture: Option<SpinTexture>,
        ) -> Self {
            let guess = Self::start(sys, reference, texture);
            Self::new(sys, setup, reference, settings, guess)
        }

        fn start(
            sys: &MolecularSystem,
            reference: Reference,
            texture: Option<SpinTexture>,
        ) -> Guess {
            if reference == Reference::Generalized {
                Guess::Texture(texture.unwrap_or_else(|| SpinTexture::collinear(sys.n_atoms())))
            } else {
                Guess::Eeqbc
            }
        }

        /// [`Self::first`] as gxtb-rs computes it: `eeqbc=original` and its shift on the
        /// diagonal of the overlap ([`super::super::density::OVERLAP_SHIFT`]).
        fn as_gxtb_rs(
            sys: &MolecularSystem,
            reference: Reference,
            settings: &ScfSettings,
            texture: Option<SpinTexture>,
        ) -> Self {
            let setup = setup_of("original", sys);
            let mut layer = GeometryLayer::build(params(), sys, &setup).unwrap();
            layer.integrals.overlap = gxtb_rs_metric(&layer.integrals.overlap);
            let guess = Self::start(sys, reference, texture);
            Self::of_layer(layer, sys, &setup, reference, settings, guess)
        }

        fn analytic(&self) -> Vec<f64> {
            gradient(
                params(),
                &self.setup,
                &Functional { geom: &self.layer },
                &self.solution,
            )
            .unwrap()
        }

        fn energy(&self) -> f64 {
            self.solution.energies.total()
        }
    }

    fn max_dev(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    }

    /// The largest component of the net force `sum_A g_A` and of the torque `sum_A R_A x g_A`.
    fn invariances(coords: &[[f64; 3]], g: &[f64]) -> (f64, f64) {
        let (mut t, mut tau) = ([0.0_f64; 3], [0.0_f64; 3]);
        for (a, x) in coords.iter().enumerate() {
            let f = [g[3 * a], g[3 * a + 1], g[3 * a + 2]];
            for k in 0..3 {
                t[k] += f[k];
            }
            tau[0] += x[1] * f[2] - x[2] * f[1];
            tau[1] += x[2] * f[0] - x[0] * f[2];
            tau[2] += x[0] * f[1] - x[1] * f[0];
        }
        let m = |v: [f64; 3]| v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        (m(t), m(tau))
    }

    /// The step of the differences (Bohr): the total energies reach -3500 Eh ([CuCl4]2-), whose
    /// rounding (5e-13 Eh) makes 1e-10 Eh/Bohr at this step (5e-10 at 5e-4), while the
    /// truncation of the 5-point formula (`h^4 E^(5) / 30`) stays near 1e-11.
    const STEP: f64 = 2e-3;

    /// The limit of the differences and of the gradients of gxtb-rs (Eh/Bohr).
    const TIGHT: f64 = 1e-9;

    /// `d` without its rigid rotation (the projection on the three `R x e_k` about the centroid).
    fn without_rotation(coords: &[[f64; 3]], d: &[f64]) -> Vec<f64> {
        let n = coords.len() as f64;
        let c: [f64; 3] = std::array::from_fn(|k| coords.iter().map(|x| x[k]).sum::<f64>() / n);
        let mut modes: Vec<Vec<f64>> = Vec::new();
        for k in 0..3 {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            let mut m = vec![0.0; d.len()];
            for (a, x) in coords.iter().enumerate() {
                m[3 * a + i] = -(x[j] - c[j]);
                m[3 * a + j] = x[i] - c[i];
            }
            for other in &modes {
                let o: f64 = m.iter().zip(other).map(|(x, y)| x * y).sum();
                m.iter_mut().zip(other).for_each(|(x, y)| *x -= o * y);
            }
            let norm = m.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-6 {
                m.iter_mut().for_each(|x| *x /= norm);
                modes.push(m);
            }
        }
        let mut out = d.to_vec();
        for m in &modes {
            let o: f64 = out.iter().zip(m).map(|(x, y)| x * y).sum();
            out.iter_mut().zip(m).for_each(|(x, y)| *x -= o * y);
        }
        out
    }

    /// The 5-point central difference of `e` with step `h`.
    fn five_point(mut e: impl FnMut(f64) -> f64, h: f64) -> f64 {
        let (p1, m1, p2, m2) = (e(h), e(-h), e(2.0 * h), e(-2.0 * h));
        (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * h)
    }

    /// The 9-point central difference (`h^8 E^(9) / 630`) for steep energies.
    fn nine_point(mut e: impl FnMut(f64) -> f64, h: f64) -> f64 {
        [4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0]
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let t = (k + 1) as f64 * h;
                c * (e(t) - e(-t))
            })
            .sum::<f64>()
            / h
    }

    fn displaced(coords: &[[f64; 3]], direction: &[f64], t: f64) -> Vec<[f64; 3]> {
        coords
            .iter()
            .enumerate()
            .map(|(a, x)| std::array::from_fn(|k| x[k] + t * direction[3 * a + k]))
            .collect()
    }

    /// Directional 5-point differences (step `h`) of the energy of `center`'s solution branch
    /// (every displaced SCF from `center`'s state) along two random unit vectors, against the
    /// analytic gradient `g`: the largest deviation.
    fn directional_check(
        mol: &Molecule,
        center: &Run,
        reference: Reference,
        settings: &ScfSettings,
        g: &[f64],
        seed: u64,
        h: f64,
    ) -> f64 {
        let mut rng = Rng(seed);
        let mut worst = 0.0_f64;
        for _ in 0..2 {
            let mut d: Vec<f64> = (0..g.len()).map(|_| rng.next()).collect();
            let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            d.iter_mut().for_each(|x| *x /= norm);
            let energy = |t: f64| {
                Run::with_floor(
                    &mol.at(&displaced(&mol.coords, &d, t)),
                    &center.setup,
                    reference,
                    settings,
                    Guess::Previous(center.solution.state()),
                    center.tau,
                )
                .energy()
            };
            let fd = five_point(energy, h);
            let an: f64 = d.iter().zip(g).map(|(x, y)| x * y).sum();
            worst = worst.max((fd - an).abs());
        }
        worst
    }

    /// The energy of `center`'s occupied orbital spaces (R or U, integer occupations) carried to
    /// the structure `coords` without an SCF: `P^s = n C (C^T S' C)^-1 C^T` with the occupied
    /// coefficients `C` of `center` and the metric `S'` of `coords`. A projector moves by
    /// `dP = -P dS P` there, so that by the stationarity of `center` the derivative of this
    /// energy at `center` is the gradient of `center`'s solution (`W = P F P`), whatever other
    /// solutions the SCF has nearby.
    fn transported_energy(mol: &Molecule, center: &Run, coords: &[[f64; 3]]) -> f64 {
        let sys = mol.at(coords);
        let layer =
            GeometryLayer::build_with_floor(params(), &sys, &center.setup, center.tau).unwrap();
        let s = scf_metric(&layer.integrals.overlap);
        let projector = |c: &Mat<f64>, occ: &[f64]| -> Mat<f64> {
            let columns: Vec<usize> = (0..occ.len()).filter(|&i| occ[i] > 0.5).collect();
            let o = Mat::from_fn(c.nrows(), columns.len(), |i, j| c[(i, columns[j])]);
            let m = mul(mul(o.transpose(), s.as_ref()).as_ref(), o.as_ref());
            let x = DenseLu::new(m.as_ref()).unwrap().solve(o.transpose());
            symmetrized(&mul(o.as_ref(), x.as_ref()))
        };
        let density = match &center.solution.orbitals {
            ScfOrbitals::Restricted {
                coefficients,
                occupations,
                ..
            } => {
                let p = projector(coefficients, occupations);
                SpinDensity::Restricted(Mat::from_fn(p.nrows(), p.ncols(), |i, j| 2.0 * p[(i, j)]))
            }
            ScfOrbitals::Unrestricted {
                coefficients,
                occupations,
                ..
            } => SpinDensity::Collinear {
                alpha: projector(&coefficients[0], &occupations[0]),
                beta: projector(&coefficients[1], &occupations[1]),
            },
            _ => panic!("the transported check is for R and U"),
        };
        Functional { geom: &layer }
            .term_energies(&density)
            .unwrap()
            .total()
    }

    /// Every component of the analytic gradient `g` of `center`'s solution against 5-point
    /// differences ([`STEP`]) of [`transported_energy`]: the largest deviation.
    fn transported_check(mol: &Molecule, center: &Run, g: &[f64]) -> f64 {
        let mut worst = 0.0_f64;
        for (c, &an) in g.iter().enumerate() {
            let energy = |t: f64| {
                let mut x = mol.coords.clone();
                x[c / 3][c % 3] += t;
                transported_energy(mol, center, &x)
            };
            let fd = five_point(energy, STEP);
            worst = worst.max((fd - an).abs());
        }
        worst
    }

    /// `Tr(W S')` is `sum_s Tr(F~^s diag(n^s))`: the sum of the occupied orbital energies
    /// (R, U, G) and `Tr(eps)` of the stored ROKS Fock blocks (RO), at a tight SCF (1e-8); `W`
    /// is symmetric.
    #[test]
    fn the_energy_weighted_density_traces_to_the_orbital_energies() {
        let o2 = Molecule::find("U", "cases", "O2_triplet");
        let water = Molecule::find("intermediates", "cases", "H2O");
        let cases = [
            (&water, Reference::Restricted),
            (&o2, Reference::Unrestricted),
            (&o2, Reference::RestrictedOpen),
            (&o2, Reference::Generalized),
        ];
        for (mol, reference) in cases {
            let sys = mol.system();
            let run = Run::first(
                &sys,
                &setup_of("switching", &sys),
                reference,
                &settings(1e-6),
                Some(seed_of("O2_triplet_90", 2)),
            );
            let orbitals = &run.solution.orbitals;
            let w = energy_weighted_density(orbitals, &run.solution.evaluation.fock).unwrap();
            let s = scf_metric(&run.layer.integrals.overlap);
            let n = w.nrows();
            let mut trace = 0.0;
            let mut asymmetry = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    trace += w[(i, j)] * s[(j, i)];
                    asymmetry = asymmetry.max((w[(i, j)] - w[(j, i)]).abs());
                }
            }
            let expected: f64 = match orbitals {
                ScfOrbitals::Restricted {
                    energies,
                    occupations,
                    ..
                }
                | ScfOrbitals::General {
                    energies,
                    occupations,
                    ..
                } => energies.iter().zip(occupations).map(|(e, n)| e * n).sum(),
                ScfOrbitals::Unrestricted {
                    energies,
                    occupations,
                    ..
                } => (0..2)
                    .map(|s| {
                        energies[s]
                            .iter()
                            .zip(&occupations[s])
                            .map(|(e, n)| e * n)
                            .sum::<f64>()
                    })
                    .sum(),
                ScfOrbitals::RestrictedOpen {
                    closed,
                    open,
                    fock_mo,
                    ..
                } => {
                    (0..closed + open).map(|i| fock_mo[0][(i, i)]).sum::<f64>()
                        + (0..*closed).map(|i| fock_mo[1][(i, i)]).sum::<f64>()
                }
            };
            println!(
                "{:?}: Tr(W S') {trace:.12} expected {expected:.12} ({:.1e}), asymmetry {asymmetry:.1e}",
                reference,
                (trace - expected).abs()
            );
            assert!((trace - expected).abs() <= 1e-8 && asymmetry == 0.0);
        }
    }

    /// Every term group alone at a fixed density (the converged density of the structure)
    /// against 5-point differences of its energy at that AO density ([`STEP`], [`TIGHT`]),
    /// and the sum of the groups: R water, U [CuCl4]2-, G O2 with a canted spin (non-collinear
    /// density), R CeF4, in the three EEQ-BC models.
    #[test]
    fn each_term_group_alone_is_the_derivative_of_its_energy() {
        let cases = [
            (
                "H2O",
                Molecule::find("intermediates", "cases", "H2O"),
                Reference::Restricted,
                "switching",
            ),
            (
                "[CuCl4]2-",
                Molecule::find("official", "entries", "tetrachlorocuprate"),
                Reference::Unrestricted,
                "original",
            ),
            (
                "O2 (G, 90 degrees)",
                Molecule::find("G", "cases", "O2_triplet_90"),
                Reference::Generalized,
                "fragment",
            ),
            (
                "CeF4",
                Molecule::find("intermediates", "cases", "CeF4"),
                Reference::Restricted,
                "switching",
            ),
        ];
        let p = params();
        let mut worst = [0.0_f64; 7];
        for (name, mol, reference, model) in cases {
            let sys = mol.system();
            let setup = setup_of(model, &sys);
            let run = Run::first(
                &sys,
                &setup,
                reference,
                &settings(1e-3),
                Some(seed_of("O2_triplet_90", 2)),
            );
            let density = &run.solution.density;
            let analytic: Vec<Vec<f64>> = TermGroup::ALL
                .iter()
                .map(|&g| {
                    let w = fixed_density_weights(p, &run.layer, density, &[g]).unwrap();
                    run.layer
                        .gradient(p, &setup, &w)
                        .unwrap()
                        .into_iter()
                        .flatten()
                        .collect()
                })
                .collect();
            let all: Vec<f64> = {
                let w = fixed_density_weights(p, &run.layer, density, &TermGroup::ALL).unwrap();
                run.layer
                    .gradient(p, &setup, &w)
                    .unwrap()
                    .into_iter()
                    .flatten()
                    .collect()
            };
            let terms = |c: usize, t: f64| -> TermEnergies {
                let mut x = mol.coords.clone();
                x[c / 3][c % 3] += t;
                let layer = GeometryLayer::build(p, &mol.at(&x), &setup).unwrap();
                Functional { geom: &layer }.term_energies(density).unwrap()
            };
            let h = STEP;
            let mut dev = [0.0_f64; 7];
            for c in 0..3 * mol.numbers.len() {
                let e = [
                    terms(c, h),
                    terms(c, -h),
                    terms(c, 2.0 * h),
                    terms(c, -2.0 * h),
                ];
                let fd = |f: &dyn Fn(&TermEnergies) -> f64| {
                    (8.0 * (f(&e[0]) - f(&e[1])) - (f(&e[2]) - f(&e[3]))) / (12.0 * h)
                };
                for (k, &g) in TermGroup::ALL.iter().enumerate() {
                    dev[k] = dev[k].max((fd(&|t| group_energy(t, g)) - analytic[k][c]).abs());
                }
                dev[6] = dev[6].max((fd(&|t| t.total()) - all[c]).abs());
            }
            println!(
                "{name} ({model}): one-electron {:.1e}, Coulomb {:.1e}, spin {:.1e}, exchange \
                 {:.1e}, repulsion {:.1e}, dispersion {:.1e}, all {:.1e}",
                dev[0], dev[1], dev[2], dev[3], dev[4], dev[5], dev[6]
            );
            for k in 0..7 {
                worst[k] = worst[k].max(dev[k]);
            }
        }
        println!("largest deviations per group: {worst:?}");
        assert!(worst.iter().all(|&d| d <= TIGHT), "{worst:?}");
    }

    /// The 5-point differences ([`STEP`]) of the energy through the calculator `name`
    /// with the settings `extra` (accuracy 1e-6 added) against its analytic gradient at the
    /// molecule: the largest deviation. Every displaced SCF starts from the previous one's
    /// state (the calculator's warm start). The net force (1e-10) and torque (1e-9) are
    /// asserted.
    fn calculator_gate(label: &str, name: &str, mol: &Molecule, extra: &[(&str, &str)]) -> f64 {
        let mut opts = vec![("accuracy".to_string(), "1e-6".to_string())];
        opts.extend(
            extra
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string())),
        );
        let options = CalculatorOptions {
            extra: opts,
            ..CalculatorOptions::default()
        };
        let sys = mol.system();
        let calc = CalculatorRegistry::native()
            .create(name, &options, &sys)
            .unwrap();
        let out = calc.evaluate(&sys, &EvalRequest::ENERGY_GRAD).unwrap();
        let g: Vec<f64> = out.gradient_bohr.iter().copied().collect();
        let mut dev = 0.0_f64;
        for c in 0..g.len() {
            let energy = |t: f64| {
                let mut x = mol.coords.clone();
                x[c / 3][c % 3] += t;
                calc.evaluate(&mol.at(&x), &EvalRequest::ENERGY_ONLY)
                    .unwrap()
                    .energy
                    .value()
            };
            let fd = five_point(energy, STEP);
            dev = dev.max((fd - g[c]).abs());
        }
        let (t, tau) = invariances(&mol.coords, &g);
        println!(
            "{label:<34} {name:<7} {:<40} differences {dev:.1e}, net force {t:.1e}, torque \
             {tau:.1e}, |g| {:.3e}",
            extra
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" "),
            g.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
        );
        assert!(t <= 1e-10 && tau <= 1e-9, "{label}: {t:e} {tau:e}");
        dev
    }

    const MODELS: [&str; 3] = ["switching", "fragment", "original"];

    /// [`calculator_gate`] with a Fermi smearing of `kelvin`, which must matter (the free
    /// energy at least 1e-4 Eh below the energy at 0 K).
    fn fermi_gate(
        label: &str,
        name: &str,
        mol: &Molecule,
        extra: &[(&str, &str)],
        kelvin: &str,
    ) -> f64 {
        let energy = |extra: &[(&str, &str)]| {
            let options = CalculatorOptions {
                extra: extra
                    .iter()
                    .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                    .collect(),
                ..CalculatorOptions::default()
            };
            let sys = mol.system();
            CalculatorRegistry::native()
                .create(name, &options, &sys)
                .unwrap()
                .evaluate(&sys, &EvalRequest::ENERGY_ONLY)
                .unwrap()
                .energy
                .value()
        };
        let mut smeared = extra.to_vec();
        smeared.push(("etemp", kelvin));
        let lowering = energy(&smeared) - energy(extra);
        println!("{label}: the smearing of {kelvin} K lowers the energy by {lowering:+.3e} Eh");
        assert!(lowering < -1e-4, "{label}: {lowering:e}");
        calculator_gate(label, name, mol, &smeared)
    }

    /// S3 against differences: water (R, three models, and a Fermi smearing of 20000 K).
    #[test]
    fn s3_differences_water() {
        let water = Molecule::find("intermediates", "cases", "H2O");
        let mut worst = 0.0_f64;
        for model in MODELS {
            worst = worst.max(calculator_gate("H2O", "rgxtb", &water, &[("eeqbc", model)]));
        }
        worst = worst.max(fermi_gate("H2O (Fermi)", "rgxtb", &water, &[], "20000"));
        println!("largest deviation {worst:.1e}");
        assert!(worst <= TIGHT, "{worst:e}");
    }

    /// S3 against differences: triplet O2 with U, RO and G (a canted seed) in the three
    /// models, and U and G with a Fermi smearing of 20000 K.
    #[test]
    fn s3_differences_dioxygen() {
        let o2 = Molecule::find("U", "cases", "O2_triplet");
        let canted = texture_setting(&seed_of("O2_triplet_90", 2));
        let mut worst = 0.0_f64;
        for model in MODELS {
            for (name, extra) in [
                ("ugxtb", vec![("eeqbc", model)]),
                ("rogxtb", vec![("eeqbc", model)]),
                (
                    "ggxtb",
                    vec![("eeqbc", model), ("spin_texture", canted.as_str())],
                ),
            ] {
                worst = worst.max(calculator_gate("O2 triplet", name, &o2, &extra));
            }
        }
        worst = worst.max(fermi_gate("O2 triplet (Fermi)", "ugxtb", &o2, &[], "20000"));
        worst = worst.max(fermi_gate(
            "O2 triplet (Fermi)",
            "ggxtb",
            &o2,
            &[("spin_texture", canted.as_str())],
            "20000",
        ));
        println!("largest deviation {worst:.1e}");
        assert!(worst <= TIGHT, "{worst:e}");
    }

    /// S3 against differences: an anion (OH-, R) and a cation (H2O+; U, RO, G) in the three
    /// models.
    #[test]
    fn s3_differences_ions() {
        let anion = Molecule::find("R", "cases", "OH-");
        let cation = Molecule::find("U", "cases", "H2O+");
        let mut worst = 0.0_f64;
        for model in MODELS {
            worst = worst.max(calculator_gate("OH-", "rgxtb", &anion, &[("eeqbc", model)]));
            for name in ["ugxtb", "rogxtb", "ggxtb"] {
                worst = worst.max(calculator_gate("H2O+", name, &cation, &[("eeqbc", model)]));
            }
        }
        println!("largest deviation {worst:.1e}");
        assert!(worst <= TIGHT, "{worst:e}");
    }

    /// S3 against differences: d shells ([CuCl4]2-, U) and f shells (CeF4, R) in the three
    /// models; [CuCl4]2- with RO and G along two random directions (their SCFs take long).
    #[test]
    fn s3_differences_d_and_f_shells() {
        let cucl4 = Molecule::find("official", "entries", "tetrachlorocuprate");
        let cef4 = Molecule::find("intermediates", "cases", "CeF4");
        let mut worst = 0.0_f64;
        for model in MODELS {
            worst = worst.max(calculator_gate(
                "[CuCl4]2-",
                "ugxtb",
                &cucl4,
                &[("eeqbc", model)],
            ));
            worst = worst.max(calculator_gate("CeF4", "rgxtb", &cef4, &[("eeqbc", model)]));
        }
        let sys = cucl4.system();
        let s = settings(1e-6);
        for reference in [Reference::RestrictedOpen, Reference::Generalized] {
            let run = Run::first(&sys, &setup_of("switching", &sys), reference, &s, None);
            let g = run.analytic();
            let d = directional_check(&cucl4, &run, reference, &s, &g, 5, STEP);
            let (t, tau) = invariances(&cucl4.coords, &g);
            println!(
                "[CuCl4]2- {reference:?}: directional differences {d:.1e}, net force {t:.1e}, \
                 torque {tau:.1e}"
            );
            assert!(t <= 1e-10 && tau <= 1e-9, "{t:e} {tau:e}");
            worst = worst.max(d);
        }
        println!("largest deviation {worst:.1e}");
        assert!(worst <= TIGHT, "{worst:e}");
    }

    /// S3 against differences: the non-collinear G state of scalene H3 (4.0/4.4/4.8 Bohr,
    /// 120-degree seed) in the three models.
    #[test]
    fn s3_differences_noncollinear_h3() {
        let h3 = Molecule::scalene_h3();
        let seed = texture_setting(&seed_of("scalene", 3));
        let mut worst = 0.0_f64;
        for model in MODELS {
            worst = worst.max(calculator_gate(
                "H3 scalene (G)",
                "ggxtb",
                &h3,
                &[("eeqbc", model), ("spin_texture", seed.as_str())],
            ));
        }
        println!("largest deviation {worst:.1e}");
        assert!(worst <= TIGHT, "{worst:e}");
    }

    /// S3: R and U gradients against gxtb-rs (`gxtb_R.json`, `gxtb_U.json`; `eeqbc=original`,
    /// accuracy 1e-6), [`TIGHT`]; net force and torque of every case.
    #[test]
    fn s3_r_and_u_gradients_are_those_of_gxtb_rs() {
        let mut worst = 0.0_f64;
        let mut invariance = [0.0_f64; 2];
        for (file, reference) in [("R", Reference::Restricted), ("U", Reference::Unrestricted)] {
            let doc = golden(file);
            for c in items(&doc, "cases") {
                let mol = Molecule::of(c);
                let sys = mol.system();
                let run = Run::as_gxtb_rs(&sys, reference, &settings(1e-6), None);
                let g = run.analytic();
                let dev = max_dev(&g, &numbers_of(c, "gradient"));
                let de = (run.energy() - number(c, "energy").unwrap()).abs();
                let (t, tau) = invariances(&mol.coords, &g);
                println!(
                    "{file} {:<16} gradient {dev:.1e} (energy {de:.1e}), net force {t:.1e}, \
                     torque {tau:.1e}",
                    text(c, "name")
                );
                worst = worst.max(dev);
                invariance = [invariance[0].max(t), invariance[1].max(tau)];
            }
        }
        println!("largest deviation {worst:.1e}, invariances {invariance:?}");
        assert!(worst <= TIGHT, "{worst:e}");
        assert!(
            invariance[0] <= 1e-10 && invariance[1] <= 1e-9,
            "{invariance:?}"
        );
    }

    /// S3: RO and G gradients against gxtb-rs (`gxtb_RO.json`, `gxtb_G.json`), [`TIGHT`]; a record
    /// where we reach another (lower) SCF solution than gxtb-rs (Li3, WP6) is compared at our
    /// own solution (without gxtb-rs's shift) with directional differences of the energy
    /// ([`TIGHT`]).
    #[test]
    fn s3_ro_and_g_gradients_are_those_of_gxtb_rs() {
        let mut worst = 0.0_f64;
        let mut invariance = [0.0_f64; 2];
        for (file, reference) in [
            ("RO", Reference::RestrictedOpen),
            ("G", Reference::Generalized),
        ] {
            let doc = golden(file);
            for c in items(&doc, "cases") {
                let name = text(c, "name");
                let mol = Molecule::of(c);
                let sys = mol.system();
                let s = settings(1e-6);
                let seed = Some(seed_of(name, mol.numbers.len()));
                let mut run = Run::as_gxtb_rs(&sys, reference, &s, seed.clone());
                let de = run.energy() - number(c, "energy").unwrap();
                if de.abs() > 1e-8 {
                    run = Run::first(&sys, &setup_of("original", &sys), reference, &s, seed);
                }
                let g = run.analytic();
                let (t, tau) = invariances(&mol.coords, &g);
                let dev = if de.abs() > 1e-8 {
                    let d = directional_check(&mol, &run, reference, &s, &g, 7, STEP);
                    println!(
                        "{file} {name:<16} another SCF solution ({de:+.2e} Eh from gxtb-rs): \
                         directional differences {d:.1e}, net force {t:.1e}, torque {tau:.1e}"
                    );
                    d
                } else {
                    let d = max_dev(&g, &numbers_of(c, "gradient"));
                    println!(
                        "{file} {name:<16} gradient {d:.1e} (energy {:.1e}), net force {t:.1e}, \
                         torque {tau:.1e}",
                        de.abs()
                    );
                    d
                };
                worst = worst.max(dev);
                invariance = [invariance[0].max(t), invariance[1].max(tau)];
            }
        }
        println!("largest deviation {worst:.1e}, invariances {invariance:?}");
        assert!(worst <= TIGHT, "{worst:e}");
        assert!(
            invariance[0] <= 1e-10 && invariance[1] <= 1e-9,
            "{invariance:?}"
        );
    }

    /// The gradient of a tetrahedral XY4 (atom 0 the centre, the Y at `(+-d, +-d, +-d)`) in its
    /// symmetry parts: the totally symmetric outward force per axis, the e part as deviations
    /// of the three axes from it, and the largest remainder (t2 and the centre).
    fn tetrahedral_parts(coords: &[[f64; 3]], g: &[f64]) -> (f64, [f64; 3], f64) {
        let outward = |a: usize, k: usize| g[3 * a + k] * coords[a][k].signum();
        let axis: [f64; 3] =
            std::array::from_fn(|k| (1..5).map(|a| outward(a, k)).sum::<f64>() / 4.0);
        let a1 = axis.iter().sum::<f64>() / 3.0;
        let mut rest = g[..3].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for a in 1..5 {
            for (k, x) in axis.iter().enumerate() {
                rest = rest.max((outward(a, k) - x).abs());
            }
        }
        (a1, axis.map(|x| x - a1), rest)
    }

    /// S3: the official program's gradients (`gxtb_official.json`; `eeqbc=original`, accuracy
    /// 1e-6): the `gradient_tight` records 1e-9, the others (`--acc 1e-3`) 2e-8. Five of the
    /// `gradient_tight` records are above 1e-9 (1.1e-9 to 5.3e-9, allowed 6e-9) by the program's
    /// own SCF residual: its gradients have net torques of 1e-9 to 4e-8, which a stationary
    /// solution cannot have (ours: 1e-15 with the Newton method), and our mixer, stopped at the
    /// program's thresholds (accuracy 1e-4), is off by 2e-9 to 7e-9 for these molecules with
    /// torques of the same size, while at 1e-6 it agrees with the Newton method to 2e-10.
    /// Two records have more than one solution at their structure and are checked at the one
    /// we reach:
    ///
    /// - om20_VCO6: another SCF solution, 1.45e-4 Eh below the program's (WP6): differences of
    ///   the SCF energy along random directions (step 5e-4 Bohr: the state is nearly degenerate,
    ///   the truncation error at [`STEP`] is 3e-8) and [`transported_check`], [`TIGHT`].
    /// - A023_VCl4: an exact tetrahedron with one electron in the degenerate e orbitals, a
    ///   conical intersection (E x e). Every orientation of the electron has the same energy to
    ///   about the lowest orbital-Hessian eigenvalue (2.7e-7 Eh), and the gradient is the
    ///   totally symmetric part, common to all, plus an e part (the Jahn-Teller force) whose
    ///   direction is the orientation's: the program's, gxtb-rs's and our gradients differ by
    ///   5e-4 to 1e-3 at energies equal to 2e-7. Checked: the totally symmetric part against
    ///   the program's (2e-8), the size of the e part (5e-7: it depends on the
    ///   orientation in the order of the eigenvalue), and every component at our solution
    ///   against [`transported_check`] ([`TIGHT`]). Differences of the SCF energy do not exist
    ///   there: displaced by as little as 5e-5 Bohr to one side of the cone, the SCF (started
    ///   from our solution) turns the electron into another orientation, 6e-8 Eh below the
    ///   transported one (7e-7 at 5e-4 Bohr); the energy has a kink, and its central
    ///   differences are 6e-4 Eh/Bohr from either slope.
    #[test]
    fn s3_official_gradients() {
        /// Against the program at `--acc 1e-3` (the sets without `gradient_tight`).
        const OFFICIAL: f64 = 2e-8;
        /// The `gradient_tight` records (`--acc 1e-4`) above 1e-9 (the documentation above).
        const SCF_RESIDUAL: [&str; 5] = [
            "benzene",
            "mesyl_chloride",
            "cf3br-benzene",
            "cu-nh3-4",
            "caffeine",
        ];
        let doc = golden("official");
        let mut worst = [0.0_f64; 2];
        let mut jahn_teller = 0.0_f64;
        let mut invariance = [0.0_f64; 2];
        for e in items(&doc, "entries") {
            let name = text(e, "name");
            let mol = Molecule::of(e);
            let sys = mol.system();
            let rs = e.get("gxtb_rs_0_5_2").unwrap();
            let reference = Reference::parse(text(rs, "reference_kind")).unwrap();
            let s = settings(1e-6);
            let run = Run::first(&sys, &setup_of("original", &sys), reference, &s, None);
            let g = run.analytic();
            let de = run.energy() - number(e, "total_energy").unwrap();
            let (t, tau) = invariances(&mol.coords, &g);
            invariance = [invariance[0].max(t), invariance[1].max(tau)];
            let official = numbers_of(e, "gradient");
            let dev = max_dev(&g, &official);
            let rs_dev = number(rs, "gradient_max_difference").unwrap_or(0.0);
            match name {
                "om20_VCO6" => {
                    let scf = directional_check(&mol, &run, reference, &s, &g, 11, 5e-4);
                    let d = transported_check(&mol, &run, &g);
                    println!(
                        "{name:<22} another SCF solution ({de:+.2e} Eh from the program; gxtb-rs vs \
                         program {rs_dev:.1e}, ours {dev:.1e}): SCF differences {scf:.1e}, \
                         transported differences {d:.1e}, net force {t:.1e}, torque {tau:.1e}"
                    );
                    worst[1] = worst[1].max(d).max(scf);
                }
                "A023_VCl4" => {
                    let d = transported_check(&mol, &run, &g);
                    let (a1, te, rest) = tetrahedral_parts(&mol.coords, &g);
                    let (b1, tb, rest_b) = tetrahedral_parts(&mol.coords, &official);
                    let norm = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
                    println!(
                        "{name:<22} degenerate state ({de:+.2e} Eh from the program, lowest \
                         eigenvalue {:?}; gxtb-rs vs program {rs_dev:.1e}, ours {dev:.1e}): \
                         transported differences {d:.1e}, totally symmetric part {a1:.9} ({:.1e} \
                         from the program), e part {te:?} |e| {:.6e} (program {tb:?} {:.6e}), \
                         rest {rest:.1e} ({rest_b:.1e}), net force {t:.1e}, torque {tau:.1e}",
                        run.solution.report.lowest_eigenvalue,
                        (a1 - b1).abs(),
                        norm(te),
                        norm(tb)
                    );
                    worst[0] = worst[0].max((a1 - b1).abs()).max(rest).max(rest_b);
                    jahn_teller = (norm(te) - norm(tb)).abs();
                    worst[1] = worst[1].max(d);
                }
                _ => {
                    let apart: Vec<f64> = official.iter().zip(&g).map(|(x, y)| x - y).collect();
                    let turned = without_rotation(&mol.coords, &apart);
                    println!(
                        "{name:<22} gradient {dev:.1e} (energy {de:+.1e}; gxtb-rs vs program \
                         {rs_dev:.1e}; without its rigid rotation {:.1e}, torque of the program \
                         {:.1e}), net force {t:.1e}, torque {tau:.1e}",
                        turned.iter().fold(0.0_f64, |m, x| m.max(x.abs())),
                        invariances(&mol.coords, &official).1
                    );
                    let limit = match (text(e, "gradient_source"), SCF_RESIDUAL.contains(&name)) {
                        ("gradient_tight", false) => TIGHT,
                        ("gradient_tight", true) => 6e-9,
                        _ => OFFICIAL,
                    };
                    assert!(dev <= limit, "{name}: {dev:e} (limit {limit:e})");
                    worst[0] = worst[0].max(dev);
                }
            }
        }
        println!(
            "largest deviation: official {:.1e}, other solutions by differences {:.1e}; \
             invariances {invariance:?}",
            worst[0], worst[1]
        );
        assert!(worst[0] <= OFFICIAL && worst[1] <= TIGHT, "{worst:?}");
        assert!(jahn_teller <= 5e-7, "{jahn_teller:e}");
        assert!(
            invariance[0] <= 1e-10 && invariance[1] <= 1e-9,
            "{invariance:?}"
        );
    }

    /// H2 or C2H2 (linear, C-H 2.0 Bohr) with the distance `r` (Bohr) of the two heavy or only
    /// atoms.
    fn squeezed(name: &str, r: f64) -> Molecule {
        let (numbers, coords) = if name == "H2" {
            (vec![1, 1], vec![[0.0; 3], [0.02 * r, 0.3 * r, 0.95 * r]])
        } else {
            (
                vec![6, 6, 1, 1],
                vec![
                    [0.0; 3],
                    [0.0, 0.0, r],
                    [0.3, 0.1, -1.97],
                    [-0.2, 0.2, r + 1.98],
                ],
            )
        };
        Molecule {
            numbers,
            coords,
            charge: 0,
            multiplicity: 1,
        }
    }

    /// The floor of the metric changes nothing at ordinary structures: overlap, energy and
    /// gradient of every golden record (R, U, RO, G) and of the official set are the same bits
    /// with [`TAU`] and without a floor.
    #[test]
    fn the_metric_floor_leaves_the_reference_molecules_bit_for_bit() {
        let mut cases = Vec::new();
        for (file, reference) in [
            ("R", Reference::Restricted),
            ("U", Reference::Unrestricted),
            ("RO", Reference::RestrictedOpen),
            ("G", Reference::Generalized),
        ] {
            for c in items(&golden(file), "cases") {
                cases.push((text(c, "name").to_string(), Molecule::of(c), reference));
            }
        }
        for e in items(&golden("official"), "entries") {
            let rs = e.get("gxtb_rs_0_5_2").unwrap();
            let reference = Reference::parse(text(rs, "reference_kind")).unwrap();
            cases.push((text(e, "name").to_string(), Molecule::of(e), reference));
        }
        for (name, mol, reference) in &cases {
            let sys = mol.system();
            let setup = setup_of("switching", &sys);
            let of = |tau: f64| {
                let guess = Run::start(&sys, *reference, Some(seed_of(name, sys.n_atoms())));
                Run::with_floor(&sys, &setup, *reference, &settings(1.0), guess, tau)
            };
            let (with, without) = (of(TAU), of(0.0));
            assert!(with.layer.metric_floor.is_none(), "{name}");
            assert!(
                with.layer.integrals.overlap == without.layer.integrals.overlap,
                "{name}: overlap"
            );
            assert!(
                with.energy().to_bits() == without.energy().to_bits(),
                "{name}: energy"
            );
            let bits = |g: Vec<f64>| g.into_iter().map(f64::to_bits).collect::<Vec<_>>();
            assert!(
                bits(with.analytic()) == bits(without.analytic()),
                "{name}: gradient"
            );
        }
        println!("{} molecules: the same bits", cases.len());
    }

    /// Two atoms pushed together: H2 and the C-C distance of C2H2 from 0.1 to 1e-4 Angstrom
    /// (R, through the calculator). Down to 0.02 (H2) and 0.03 (C2H2) Angstrom the energy
    /// (1e5 Eh there) and the gradient are finite and the gradient is the derivative of the
    /// energy (9-point differences along the bond with a step of a hundredth of the distance,
    /// 1e-6 relative). Below, the rounding of the diverging repulsion ends the SCF: the
    /// evaluation is finite or fails with an error that names the two atoms and their distance.
    /// The floor of the metric acts below 4e-3 (H2) and 9e-3 (C2H2) Angstrom and is said.
    #[test]
    fn atoms_on_top_of_each_other_have_energies_or_an_error_that_names_them() {
        let mut counts = [0_usize; 2];
        for (name, pair, last) in [("H2", "H1 and H2", 0.02), ("C2H2", "C1 and C2", 0.03)] {
            for angstrom in [0.1, 0.05, 0.03, 0.02, 0.01, 3e-3, 1e-3, 1e-4] {
                let r = angstrom / 0.529_177_210_903;
                let mol = squeezed(name, r);
                let sys = mol.system();
                let calc = CalculatorRegistry::native()
                    .create("rgxtb", &CalculatorOptions::default(), &sys)
                    .unwrap();
                let out = calc.evaluate(&sys, &EvalRequest::ENERGY_GRAD);
                let notes = calc.take_notes().join("\n");
                let floored = notes.contains("floored");
                assert!(floored == (angstrom < 4e-3), "{name} {angstrom}: {notes}");
                assert!(!floored || notes.contains(pair), "{notes}");
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        println!("{name} {angstrom:.1e} A (floored: {floored}): {e}");
                        let e = e.to_string();
                        assert!(e.contains(pair) && e.contains("Angstrom apart"), "{e}");
                        assert!(angstrom < last, "{name} {angstrom}: {e}");
                        counts[1] += 1;
                        continue;
                    }
                };
                let g: Vec<f64> = out.gradient_bohr.iter().copied().collect();
                assert!(out.energy.value().is_finite() && g.iter().all(|v| v.is_finite()));
                let mut line = format!(
                    "{name} {angstrom:.1e} A (floored: {floored}): E {:.8e}",
                    out.energy.value()
                );
                if angstrom >= last {
                    let mut d = vec![0.0; g.len()];
                    for k in 0..3 {
                        let axis = (mol.coords[1][k] - mol.coords[0][k]) / r;
                        d[k] = -0.5 * axis;
                        d[3 + k] = 0.5 * axis;
                    }
                    let an: f64 = d.iter().zip(&g).map(|(x, y)| x * y).sum();
                    let energy = |t: f64| {
                        calc.evaluate(
                            &mol.at(&displaced(&mol.coords, &d, t)),
                            &EvalRequest::ENERGY_GRAD,
                        )
                        .unwrap()
                        .energy
                        .value()
                    };
                    let fd = nine_point(energy, 0.01 * r);
                    line += &format!(", dE/dr {an:.8e}, differences {fd:.8e}");
                    assert!(an < 0.0 && (an - fd).abs() <= 1e-6 * an.abs(), "{line}");
                }
                println!("{line}");
                counts[0] += 1;
            }
        }
        println!(
            "finite {}, errors that name the atoms {}",
            counts[0], counts[1]
        );
        assert!(counts[0] >= 7, "{counts:?}");
    }

    /// The Daleckii-Krein path: with a floor as large as the smallest overlap eigenvalue of the
    /// structure (so that it lies in the middle of the bend, where `f' = 1/2`), the gradient
    /// is the derivative of the energy to [`TIGHT`]: H2 at 0.1 and C2H2 with its bond at 0.3
    /// Angstrom (R), water at 60 % (R, and with a Fermi smearing), O2 at 60 % (U, RO, and G
    /// with a canted seed) and [CuCl4]2- at 60 % (U, d shells); the production floor does not
    /// act at any of them.
    #[test]
    fn the_gradient_through_the_metric_floor_is_the_derivative_of_the_energy() {
        let at = |mol: Molecule, scale: f64| Molecule {
            coords: mol.coords.iter().map(|x| x.map(|v| scale * v)).collect(),
            ..mol
        };
        let o2 = at(Molecule::find("U", "cases", "O2_triplet"), 0.6);
        let water = at(Molecule::find("intermediates", "cases", "H2O"), 0.6);
        let copper = at(
            Molecule::find("official", "entries", "tetrachlorocuprate"),
            0.6,
        );
        let r = 0.1 / 0.529_177_210_903;
        let warm = 20000.0;
        let cases = [
            ("H2 at 0.1 A", squeezed("H2", r), Reference::Restricted, 0.0),
            (
                "C2H2 at 0.3 A",
                squeezed("C2H2", 3.0 * r),
                Reference::Restricted,
                0.0,
            ),
            ("water at 60 %", water.clone(), Reference::Restricted, 0.0),
            ("water at 60 %, Fermi", water, Reference::Restricted, warm),
            ("O2 at 60 %, U", o2.clone(), Reference::Unrestricted, 0.0),
            ("O2 at 60 %, RO", o2.clone(), Reference::RestrictedOpen, 0.0),
            ("O2 at 60 %, G canted", o2, Reference::Generalized, 0.0),
            ("[CuCl4]2- at 60 %", copper, Reference::Unrestricted, 0.0),
        ];
        let mut worst = 0.0_f64;
        for (name, mol, reference, temperature) in cases {
            let sys = mol.system();
            let setup = setup_of("switching", &sys);
            let plain = GeometryLayer::build(params(), &sys, &setup).unwrap();
            assert!(plain.metric_floor.is_none(), "{name}");
            let (w, _) = crate::math::linalg::symmetric_eigen(&plain.integrals.overlap).unwrap();
            let tau = w.iter().fold(f64::INFINITY, |m, &v| m.min(v));
            let s = ScfSettings {
                temperature,
                ..settings(1e-6)
            };
            let guess = Run::start(
                &sys,
                reference,
                Some(seed_of("O2_triplet_90", sys.n_atoms())),
            );
            let run = Run::with_floor(&sys, &setup, reference, &s, guess, tau);
            let floor = run.layer.metric_floor.as_ref().unwrap();
            let low = floor.values.iter().filter(|&&l| l < 2.0 * tau).count();
            let g = run.analytic();
            // Every component against 9-point differences of the energy of the tracked solution
            // (R and U, no SCF at the displaced structures), RO, G and the smearing along random
            // directions with the SCF.
            let dev = if matches!(reference, Reference::Restricted | Reference::Unrestricted)
                && temperature == 0.0
            {
                let mut worst = 0.0_f64;
                for (c, &an) in g.iter().enumerate() {
                    let energy = |t: f64| {
                        let mut x = mol.coords.clone();
                        x[c / 3][c % 3] += t;
                        transported_energy(&mol, &run, &x)
                    };
                    worst = worst.max((nine_point(energy, 1e-3) - an).abs());
                }
                worst
            } else {
                directional_check(&mol, &run, reference, &s, &g, 3, 2.5e-4)
            };
            let scf = directional_check(&mol, &run, reference, &s, &g, 3, 2.5e-4);
            let (t, tau_r) = invariances(&mol.coords, &g);
            println!(
                "{name:<22} tau {tau:.3e} ({low} eigenvalues in the bend, f' = {:.2}): differences \
                 {dev:.1e} (SCF, 5-point: {scf:.1e}), |g| {:.2e}, net force {t:.1e}, torque {tau_r:.1e}",
                super::super::metric_floor::derivatives(floor.smallest(), tau)[1],
                g.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
            );
            assert!(t <= 1e-10 && tau_r <= 1e-9, "{name}: {t:e} {tau_r:e}");
            worst = worst.max(dev);
        }
        println!("largest deviation {worst:.1e}");
        assert!(worst <= TIGHT, "{worst:e}");
    }

    /// S8, a sample of `gxtb_charge_multiplicity.json` (charges -2 to +2, multiplicities 2 to 5;
    /// U, RO, G) and a high-spin metal chloride: the gradient at the solution we reach against
    /// directional differences ([`TIGHT`]).
    #[test]
    fn s8_gradients_of_charged_and_high_spin_systems() {
        let doc = golden("charge_multiplicity");
        let geometries = doc.get("geometries").unwrap();
        let mut cases: Vec<(String, Molecule, Reference)> = [
            ("H2O", -1, 2, Reference::Unrestricted),
            ("H2O", 2, 3, Reference::RestrictedOpen),
            ("H2O", 0, 5, Reference::Generalized),
            ("O2", -2, 3, Reference::RestrictedOpen),
            ("O2", 1, 4, Reference::Generalized),
            ("O2", 2, 5, Reference::Unrestricted),
            ("CH2", -1, 4, Reference::Unrestricted),
            ("CH2", 1, 2, Reference::RestrictedOpen),
        ]
        .into_iter()
        .map(|(system, charge, multiplicity, reference)| {
            let (numbers, coords) = geometry_of(geometries.get(system).unwrap());
            let mol = Molecule {
                numbers,
                coords,
                charge,
                multiplicity,
            };
            (
                format!("{system} {charge:+} {multiplicity}"),
                mol,
                reference,
            )
        })
        .collect();
        let mncl2 = Molecule::find("U", "cases", "MnCl2_sextet");
        cases.push(("MnCl2 0 6".to_string(), mncl2, Reference::RestrictedOpen));
        // The second-order method: a minimum, from which the SCFs of the displaced structures do
        // not fall (the mixer's U solution of H2O- is a saddle point).
        let s = ScfSettings {
            algorithm: scf::ScfAlgorithm::SecondOrder,
            ..settings(1e-6)
        };
        let mut worst = 0.0_f64;
        for (label, mol, reference) in cases {
            let sys = mol.system();
            let run = Run::first(&sys, &setup_of("switching", &sys), reference, &s, None);
            let g = run.analytic();
            let dev = directional_check(&mol, &run, reference, &s, &g, 13, 1e-3);
            let (t, tau) = invariances(&mol.coords, &g);
            println!(
                "{label:<12} {reference:?}: E {:.8}, differences {dev:.1e}, |g| {:.2e}, net force \
                 {t:.1e}, torque {tau:.1e}",
                run.energy(),
                g.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
            );
            assert!(t <= 1e-10 && tau <= 1e-9, "{label}: {t:e} {tau:e}");
            worst = worst.max(dev);
        }
        println!("largest deviation {worst:.1e}");
        assert!(worst <= TIGHT, "{worst:e}");
    }

    /// The same gradient for 1, 4 and 16 threads (1e-10): Ni(CO)4 (R) and O2 (G, canted).
    #[test]
    fn s3_the_gradient_does_not_depend_on_the_thread_count() {
        let cases = [
            (
                Molecule::find("intermediates", "cases", "Ni(CO)4"),
                Reference::Restricted,
            ),
            (
                Molecule::find("G", "cases", "O2_triplet_90"),
                Reference::Generalized,
            ),
        ];
        for (mol, reference) in cases {
            let sys = mol.system();
            let setup = setup_of("switching", &sys);
            let gradients: Vec<Vec<f64>> = [1, 4, 16]
                .iter()
                .map(|&threads| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap()
                        .install(|| {
                            Run::first(
                                &sys,
                                &setup,
                                reference,
                                &settings(1e-4),
                                Some(seed_of("O2_triplet_90", 2)),
                            )
                            .analytic()
                        })
                })
                .collect();
            let spread = gradients
                .iter()
                .map(|g| max_dev(g, &gradients[0]))
                .fold(0.0_f64, f64::max);
            println!(
                "{:?} ({} atoms): spread {spread:.1e}",
                reference,
                mol.numbers.len()
            );
            assert!(spread <= 1e-10, "{spread:e}");
        }
    }

    /// Size consistency of the gradient: CH2 + H2 at 50, 100 and 200 Bohr against CH2 and H2
    /// alone. With `switching` and `fragment` the EEQ-BC charges are those of the isolated
    /// molecules, so the two models give the same gradient of the pair (1e-9) and what is left
    /// is the physical interaction of the two molecules, the electrostatics of CH2's dipole
    /// with H2's atomic multipoles (AES, Coulomb), which decays at least as R^-3: 6e-8 at 50
    /// Bohr, below 1e-9 at 200 Bohr (asserted). The defect of `original` (a charge transfer of
    /// 0.06 e that does not decay) stays at every distance.
    #[test]
    fn s3_the_gradient_is_size_consistent() {
        let pair = |d: f64| Molecule {
            numbers: vec![6, 1, 1, 1, 1],
            coords: vec![
                [0.0, 0.0, 0.0],
                [1.630, 0.0, -1.320],
                [-1.630, 0.0, -1.320],
                [0.70, 0.10, d],
                [-0.70, 0.05, d + 0.10],
            ],
            charge: 0,
            multiplicity: 1,
        };
        let part = |both: &Molecule, r: std::ops::Range<usize>| Molecule {
            numbers: both.numbers[r.clone()].to_vec(),
            coords: both.coords[r].to_vec(),
            charge: 0,
            multiplicity: 1,
        };
        let gradient_of = |mol: &Molecule, model: &str| -> Vec<f64> {
            let options = CalculatorOptions {
                extra: vec![
                    ("eeqbc".to_string(), model.to_string()),
                    ("accuracy".to_string(), "1e-6".to_string()),
                ],
                ..CalculatorOptions::default()
            };
            let sys = mol.system();
            CalculatorRegistry::native()
                .create("rgxtb", &options, &sys)
                .unwrap()
                .evaluate(&sys, &EvalRequest::ENERGY_GRAD)
                .unwrap()
                .gradient_bohr
                .iter()
                .copied()
                .collect()
        };
        let distances = [50.0, 100.0, 200.0];
        let mut defects = [[0.0_f64; 3]; 3];
        for (i, &d) in distances.iter().enumerate() {
            let both = pair(d);
            let (ch2, h2) = (part(&both, 0..3), part(&both, 3..5));
            let mut pairs = Vec::new();
            for (m, model) in MODELS.iter().enumerate() {
                let alone: Vec<f64> = gradient_of(&ch2, model)
                    .into_iter()
                    .chain(gradient_of(&h2, model))
                    .collect();
                let g = gradient_of(&both, model);
                defects[m][i] = max_dev(&g, &alone);
                println!(
                    "CH2 + H2 at {d} Bohr ({model}): max |g - g(molecules alone)| {:.2e}",
                    defects[m][i]
                );
                pairs.push(g);
            }
            let models_apart = max_dev(&pairs[0], &pairs[1]);
            println!("  switching vs fragment at {d} Bohr: {models_apart:.1e}");
            assert!(models_apart <= 1e-9, "{d}: {models_apart:e}");
        }
        for m in 0..2 {
            let [near, _, far] = defects[m];
            assert!(
                far <= 1e-9 && near >= 64.0 * far,
                "{}: {near:e} {far:e}",
                MODELS[m]
            );
        }
        assert!(
            defects[2].iter().all(|&d| d > 1e-6),
            "the defect of original: {:?}",
            defects[2]
        );
    }

    /// The error of the gradient against the SCF accuracy (printed; the basis of
    /// [`GRADIENT_ACCURACY`]): R water, U O2, U [CuCl4]2-, R caffeine, G O2 (canted), at
    /// accuracy 1, 0.1, 0.01 and 0.001 against 1e-6, from the program's start; the gradient at
    /// [`GRADIENT_ACCURACY`] within 2e-7 Eh/Bohr.
    #[test]
    fn the_gradient_error_follows_the_scf_accuracy() {
        let cases = [
            (
                "H2O",
                Molecule::find("intermediates", "cases", "H2O"),
                Reference::Restricted,
            ),
            (
                "O2",
                Molecule::find("U", "cases", "O2_triplet"),
                Reference::Unrestricted,
            ),
            (
                "[CuCl4]2-",
                Molecule::find("official", "entries", "tetrachlorocuprate"),
                Reference::Unrestricted,
            ),
            (
                "caffeine",
                Molecule::find("official", "entries", "caffeine"),
                Reference::Restricted,
            ),
            (
                "O2 (G)",
                Molecule::find("G", "cases", "O2_triplet_90"),
                Reference::Generalized,
            ),
        ];
        let mut at_default = 0.0_f64;
        for (name, mol, reference) in cases {
            let sys = mol.system();
            let setup = setup_of("switching", &sys);
            let seed = Some(seed_of("O2_triplet_90", 2));
            let exact = Run::first(&sys, &setup, reference, &settings(1e-6), seed.clone());
            let g0 = exact.analytic();
            let mut line = format!("{name:<10}");
            for acc in [1.0, 0.1, 0.01, 1e-3] {
                let run = Run::first(&sys, &setup, reference, &settings(acc), seed.clone());
                let dev = max_dev(&run.analytic(), &g0);
                let de = (run.energy() - exact.energy()).abs();
                line += &format!(
                    "  acc {acc:.0e}: dg {dev:.1e} dE {de:.1e} it {}",
                    run.solution.iterations
                );
                if (acc - GRADIENT_ACCURACY).abs() < 1e-15 {
                    at_default = at_default.max(dev);
                }
            }
            println!("{line}");
        }
        println!("largest gradient error at accuracy {GRADIENT_ACCURACY:e}: {at_default:.1e}");
        assert!(at_default <= 2e-7, "{at_default:e}");
    }
}
