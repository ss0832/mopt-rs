//! The geometry layer: everything of one structure that does not depend on the density.
//!
//! Built once per structure, in this order ([`GeometryLayer::build`]):
//!
//! 1. the four CNs ([`super::cn`]);
//! 2. the EEQ-BC charges ([`super::eeqbc`]);
//! 3. the SCF and H0 q-vSZP bases at their effective charges ([`super::basis`]);
//! 4. the SCF-basis overlap, dipole and quadrupole integrals, the H0-basis overlap, the ACP
//!    projector overlap ([`super::integrals`]);
//! 5. `H = H0 + Delta H_aniso + H_ACP` ([`super::h0`]);
//! 6. the kernels and parameters of the population terms ([`super::coulomb`],
//!    [`super::spin`], [`super::repulsion`], [`super::dispersion`]) and of exchange
//!    ([`super::exchange`]);
//! 7. the density-independent energies: increments and revD4 three-body.
//!
//! **Derivatives.** The gradient needs `dE/dR` of the layer for fixed density-side weights:
//! [`GeometryLayer::gradient`] takes the weights of every intermediate ([`GeometryWeights`])
//! and runs the chains backwards: integrals -> (positions, q_eff, q_eff0) -> (EEQ-BC charges
//! by the adjoint, basis CN) -> positions; kernels and parameters -> (positions, g-xTB CN)
//! -> positions. The Hessian needs, per Cartesian displacement `x`, the tangent of every
//! intermediate ([`super::tangent`]; built from the analytic first derivatives and those of the
//! charges and CNs, kept as Jacobians or taken from the charge equations and pair lists,
//! [`super::tangent::ChargeForm`]) and the explicit second derivatives contracted with fixed
//! weights ([`GeometryLayer::explicit_hessian`]).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Mat;
use rayon::prelude::*;

use super::basis::{self, BasisKind, BasisLayout, QeffWeights, QvszpBasis};
use super::cn::{self, CnKind};
use super::coulomb::{pair_vector, FirstOrder, FourthOrder, Multipole, SecondOrder, ThirdOrder};
use super::dispersion::RevD4;
use super::eeqbc::{self, EeqbcSecond, EeqbcSetup, EeqbcSolution};
use super::exchange::{ExchangeKernels, ExchangeWeights, KernelSlopes};
use super::h0::{self, OneElectron};
use super::integrals::{self, IntegralWeights, MultipoleIntegrals};
use super::metric_floor::{self, MetricFloor};
use super::params::GxtbParams;
use super::repulsion::Repulsion;
use super::spin::SpinPolarization;
use super::tangent::{ChargeTangent, Charges, StoredCharges};
use crate::domain::MolecularSystem;
use crate::error::MoptResult;
use crate::math::ad::HyperDual;
use crate::math::linalg::mul;

/// The geometry layer of one structure.
#[derive(Debug, Clone)]
pub struct GeometryLayer {
    /// Atomic numbers.
    pub numbers: Vec<u8>,
    /// Coordinates (Bohr).
    pub coords: Vec<[f64; 3]>,
    /// Total charge.
    pub charge: i32,
    /// Atoms, shells, AOs.
    pub layout: BasisLayout,
    /// g-xTB CN.
    pub cn: Vec<f64>,
    /// Basis CN.
    pub cn_basis: Vec<f64>,
    /// EEQ-BC charges and what their derivatives need.
    pub eeqbc: EeqbcSolution,
    /// The SCF basis.
    pub scf_basis: QvszpBasis,
    /// The H0 basis.
    pub h0_basis: QvszpBasis,
    /// SCF-basis integrals. The overlap is the metric of the SCF: the overlap itself, or where
    /// [`Self::metric_floor`] acts its floored form `S'`.
    pub integrals: MultipoleIntegrals,
    /// The floor of the overlap's spectrum where it acts (two atoms nearly on top of each other;
    /// [`super::metric_floor`]), with the eigenpairs of the raw overlap.
    pub metric_floor: Option<MetricFloor>,
    /// H0-basis overlap.
    pub h0_overlap: Mat<f64>,
    /// `H` and its parts.
    pub one_electron: OneElectron,
    /// First order.
    pub first_order: FirstOrder,
    /// Second order.
    pub second_order: SecondOrder,
    /// Third order.
    pub third_order: ThirdOrder,
    /// Fourth order.
    pub fourth_order: FourthOrder,
    /// Anisotropic electrostatics.
    pub multipole: Multipole,
    /// Spin polarization.
    pub spin: SpinPolarization,
    /// Repulsion.
    pub repulsion: Repulsion,
    /// revD4 (two-body pair factors and the three-body energy).
    pub dispersion: RevD4,
    /// Exchange kernels.
    pub exchange: ExchangeKernels,
    /// Reference shell occupations `n0` per shell.
    pub reference_occupations: Vec<f64>,
    /// `sum_A increment` (Hartree).
    pub increments: f64,
}

impl GeometryLayer {
    /// Build the layer of `sys` with the charge model `setup`.
    pub fn build(
        params: &GxtbParams,
        sys: &MolecularSystem,
        setup: &EeqbcSetup,
    ) -> MoptResult<Self> {
        Self::build_with_floor(params, sys, setup, metric_floor::TAU)
    }

    /// [`Self::build`] with the floor `tau` of the overlap's spectrum ([`super::metric_floor`];
    /// the tests use larger ones than [`metric_floor::TAU`], 0 for none).
    pub fn build_with_floor(
        params: &GxtbParams,
        sys: &MolecularSystem,
        setup: &EeqbcSetup,
        tau: f64,
    ) -> MoptResult<Self> {
        let elements: Vec<u8> = sys.elements.iter().map(|e| e.atomic_number()).collect();
        let numbers = params.caps().numbers(&elements)?;
        let flat = sys.coords_flat_bohr();
        let coords: Vec<[f64; 3]> = (0..sys.n_atoms())
            .map(|a| [flat[3 * a], flat[3 * a + 1], flat[3 * a + 2]])
            .collect();
        let charge = sys.spin_charge.charge;
        let layout = BasisLayout::new(params, &numbers)?;
        let cn = cn::coordination_numbers(CnKind::Gxtb, params, &numbers, &coords)?;
        let cn_basis = cn::coordination_numbers(CnKind::Basis, params, &numbers, &coords)?;
        let eeqbc = eeqbc::solve(params, setup, &numbers, &coords, charge)?;
        let scf_basis = basis::build(params, &layout, BasisKind::Scf, &eeqbc.charges, &cn_basis)?;
        let h0_basis = basis::build(params, &layout, BasisKind::H0, &eeqbc.charges, &cn_basis)?;
        let mut ints = integrals::multipole_integrals(&layout, &scf_basis, &coords)?;
        let floor = MetricFloor::of(&ints.overlap, tau)?;
        if let Some(f) = &floor {
            ints.overlap = f.metric.clone();
        }
        let h0_overlap = integrals::overlap(&layout, &h0_basis, &coords)?;
        let projectors = h0::projectors(params, &numbers);
        let projector_overlap =
            integrals::projector_overlap(&layout, &scf_basis, &projectors, &coords)?;
        let one_electron = h0::one_electron(
            params,
            &layout,
            &coords,
            &cn,
            &h0_overlap,
            &ints.dipole,
            projector_overlap,
            projectors,
        )?;
        let second_order = SecondOrder::new(params, &layout, &coords, &cn)?;
        let third_order = ThirdOrder::new(params, &layout, &coords, &second_order)?;
        let reference_occupations = layout
            .shells
            .iter()
            .map(|s| params.reference_occupation(layout.numbers[s.atom], s.local))
            .collect();
        Ok(Self {
            first_order: FirstOrder::new(params, &layout, &cn)?,
            fourth_order: FourthOrder::new(params, &layout),
            multipole: Multipole::new(params, &numbers, &coords, &cn)?,
            spin: SpinPolarization::new(params, &layout),
            repulsion: Repulsion::new(params, &numbers, &coords, &cn)?,
            dispersion: RevD4::new(params, &numbers, &coords)?,
            exchange: ExchangeKernels::new(params, &layout, &coords)?,
            increments: numbers.iter().map(|&z| params.increment(z)).sum(),
            second_order,
            third_order,
            reference_occupations,
            one_electron,
            h0_overlap,
            integrals: ints,
            metric_floor: floor,
            scf_basis,
            h0_basis,
            eeqbc,
            cn,
            cn_basis,
            layout,
            charge,
            coords,
            numbers,
        })
    }

    /// Number of atoms.
    pub fn n_atoms(&self) -> usize {
        self.numbers.len()
    }

    /// Number of AOs.
    pub fn n_ao(&self) -> usize {
        self.layout.n_ao()
    }
}

/// The weights of the geometry-layer intermediates in a gradient, collected from the
/// converged density by [`super::gradient`] (`dE = sum W . dI` elementwise for every
/// integral, [`IntegralWeights`]).
#[derive(Debug, Clone, PartialEq)]
pub struct GeometryWeights {
    /// Weights of the integrals (the SCF overlap weight includes `-W`).
    pub integrals: IntegralWeights,
    /// `dE/dCN` (g-xTB CN) of every term at fixed populations and density.
    pub de_dcn: Vec<f64>,
    /// `dE/dR` already explicit (pair kernels of the population terms, polynomial and frame of
    /// H0, anisotropy vectors, repulsion, revD4).
    pub explicit: Vec<[f64; 3]>,
    /// The exchange kernel weights.
    pub exchange: ExchangeWeights,
}

impl GeometryLayer {
    /// The gradient (Hartree/Bohr, per atom) of an energy whose dependence on the layer is
    /// described by `weights`: integral derivatives, then `dE/dq_eff` -> `dE/dq` (EEQ-BC
    /// adjoint) and `dE/dCN_basis`, the CN chains, the exchange kernels.
    ///
    /// The chain, in order (gxtb-rs 0.5.2 `calculator/assembly.rs` assembles the same pieces):
    ///
    /// 1. where [`Self::metric_floor`] acts, the weight of the metric `S'` becomes the weight of
    ///    the overlap ([`MetricFloor::transform`]); then
    ///    [`integrals::contract_first`]: `dE/dR` of every integral at fixed effective charges
    ///    and `dE/dq_eff` of both bases (SCF-basis overlap, dipole, quadrupole, projector
    ///    overlap; H0-basis overlap);
    /// 2. `q_eff,A(q_A, CN^basis_A)` ([`super::basis::QvszpBasis`] `dqeff_dq`, `dqeff_dcn`):
    ///    `dE/dq_A` and `dE/dCN^basis_A` of both bases;
    /// 3. the EEQ-BC charges by the adjoint ([`EeqbcSolution::adjoint`],
    ///    [`EeqbcSolution::gradient`]; never a dense `dq/dR`), in the model of `setup`;
    /// 4. the basis CN and the g-xTB CN by their Jacobians ([`cn::CnJacobian::contract`]);
    /// 5. the exchange kernels ([`super::exchange::kernel_gradient`]; the overlap weight of the
    ///    exchange is part of `weights.integrals`, `weights.exchange.overlap` is not read);
    /// 6. `weights.explicit`.
    ///
    /// Test: with random weights, against 5-point differences of the same contraction with
    /// the layer rebuilt at displaced geometries (1e-9 relative), in all three EEQ-BC models.
    pub fn gradient(
        &self,
        params: &GxtbParams,
        setup: &EeqbcSetup,
        weights: &GeometryWeights,
    ) -> MoptResult<Vec<[f64; 3]>> {
        let n = self.n_atoms();
        if weights.de_dcn.len() != n || weights.explicit.len() != n {
            return Err(crate::error::MoptError::calc(format!(
                "g-xTB geometry gradient: weights of {} atoms for a structure of {n}",
                weights.de_dcn.len()
            )));
        }
        // The weights of the integrals; where the floor of the metric acts, the weight of S'
        // becomes the one of S ([`MetricFloor::transform`]).
        let raw = self.metric_floor.as_ref().map(|f| {
            let mut w = weights.integrals.clone();
            w.overlap = f.transform(&w.overlap);
            w
        });
        let ig = integrals::contract_first(
            &self.layout,
            &self.scf_basis,
            &self.h0_basis,
            &self.one_electron.projectors,
            &self.coords,
            raw.as_ref().unwrap_or(&weights.integrals),
        )?;
        let mut grad = ig.positions;
        let add = |grad: &mut [[f64; 3]], g: &[[f64; 3]]| {
            for (t, x) in grad.iter_mut().zip(g) {
                for k in 0..3 {
                    t[k] += x[k];
                }
            }
        };
        add(&mut grad, &weights.explicit);
        let (scf, h0) = (&self.scf_basis, &self.h0_basis);
        let de_dq: Vec<f64> = (0..n)
            .map(|a| ig.q_eff[a] * scf.dqeff_dq[a] + ig.q_eff_h0[a] * h0.dqeff_dq[a])
            .collect();
        let de_dcn_basis: Vec<f64> = (0..n)
            .map(|a| ig.q_eff[a] * scf.dqeff_dcn[a] + ig.q_eff_h0[a] * h0.dqeff_dcn[a])
            .collect();
        let adjoint = self.eeqbc.adjoint(&de_dq)?;
        let gq = self
            .eeqbc
            .gradient(params, setup, &self.numbers, &self.coords, &adjoint)?;
        add(&mut grad, &gq);
        let (_, basis_jacobian) =
            cn::with_jacobian(CnKind::Basis, params, &self.numbers, &self.coords)?;
        basis_jacobian.contract(&de_dcn_basis, &mut grad);
        let (_, gxtb_jacobian) =
            cn::with_jacobian(CnKind::Gxtb, params, &self.numbers, &self.coords)?;
        gxtb_jacobian.contract(&weights.de_dcn, &mut grad);
        let gx = super::exchange::kernel_gradient(
            params,
            &self.layout,
            &self.coords,
            &weights.exchange,
        )?;
        add(&mut grad, &gx);
        Ok(grad)
    }
}

/// Coordinates per block of the explicit Hessian in the adjoint form.
const BLOCK: usize = 24;

/// The energy as a function of the charges and CNs through the effective charges.
struct EffectiveCurvature {
    /// The second derivatives in `(q, q)`, `(q, CN)`, `(CN, CN)`, per atom.
    second: Vec<[f64; 3]>,
    /// `dE/dq`, `dE/dCN_basis`.
    de_dq: Vec<f64>,
    de_dcn_basis: Vec<f64>,
}

impl GeometryLayer {
    /// The explicit second derivatives of the layer contracted with fixed `weights` (`3N x 3N`):
    /// `sum W . d^2 I / dR dR` of the integrals ([`integrals::contract_second`], chained with the
    /// changes of `q_eff`), of `q_eff` itself (its second derivatives in the EEQ-BC charge and the
    /// basis CN, the second derivatives of the charges and of the basis CN), of the g-xTB CN and
    /// of the exchange kernels (`G'' u u^T + G'/R (1 - u u^T)`). Where a floor of the metric acts,
    /// its own curvature is not in it ([`super::tangent::LayerDerivatives::metric_curvature`]).
    ///
    /// With stored `charges` the part that goes through charges and CNs is a product with their
    /// Jacobians ([`EeqbcSolution::contract_second`] for the second derivatives of the charges). In
    /// the adjoint form its columns are made in blocks of `BLOCK` coordinates, in parallel: the
    /// changes of the charges, CNs and effective charges along the block (one solve of the charge
    /// equations), the product with the second derivatives over the local variables of the atoms,
    /// and the adjoint of the changes (one solve,
    /// [`super::eeqbc::EeqbcDerivatives::second`]).
    ///
    /// With a `density` `P` the one-electron part of `weights` must be that of `Tr(H P)`
    /// ([`h0::one_electron_weights`]); it is then replaced by the whole second derivative of
    /// `Tr(H P)` at fixed `P` ([`h0::one_electron_hessian`]: H0, the anisotropy and the ACP are
    /// not linear in the integrals).
    ///
    /// Test: against central differences of [`Self::gradient`] at fixed weights (without a
    /// density) and of the gradient of `Tr(H P)` at fixed `P` (with it), 1e-7, in the three
    /// EEQ-BC models.
    pub fn explicit_hessian(
        &self,
        params: &GxtbParams,
        setup: &EeqbcSetup,
        weights: &GeometryWeights,
        density: Option<&Mat<f64>>,
        charges: &Charges<'_>,
        kernels: &KernelSlopes,
    ) -> MoptResult<Mat<f64>> {
        let m = 3 * self.n_atoms();
        // The weight of the overlap from that of the metric, as in [`Self::gradient`].
        let mut raw = weights.integrals.clone();
        if let Some(f) = &self.metric_floor {
            raw.overlap = f.transform(&weights.integrals.overlap);
        }
        let ig = integrals::contract_first(
            &self.layout,
            &self.scf_basis,
            &self.h0_basis,
            &self.one_electron.projectors,
            &self.coords,
            &raw,
        )?;
        let local = self.local_hessian(params, raw, density)?;
        let curvature = self.q_eff_curvature(params, &ig.q_eff, &ig.q_eff_h0);
        let mut out = match charges {
            Charges::Stored(s) => self.explicit_stored(params, setup, local, &curvature, s)?,
            Charges::Adjoint(t) => self.explicit_adjoint(local, &curvature, t)?,
        };
        for (kind, w) in [
            (CnKind::Basis, &curvature.de_dcn_basis),
            (CnKind::Gxtb, &weights.de_dcn),
        ] {
            out += cn::contract_second(kind, params, &self.numbers, &self.coords, w)?;
        }
        self.add_kernel_hessian(&weights.exchange, kernels, &mut out);
        Ok(Mat::from_fn(m, m, |i, j| 0.5 * (out[(i, j)] + out[(j, i)])))
    }

    /// The part of [`Self::explicit_hessian`] that goes through the charges and CNs (`local` over
    /// the local variables, `curvature` of the effective charges), with their Jacobians `s`.
    fn explicit_stored(
        &self,
        params: &GxtbParams,
        setup: &EeqbcSetup,
        local: Mat<f64>,
        curvature: &EffectiveCurvature,
        s: &StoredCharges,
    ) -> MoptResult<Mat<f64>> {
        const NV: usize = h0::ONE_ELECTRON_VARIABLES;
        let (na, m) = (self.n_atoms(), 3 * self.n_atoms());
        let mut out = {
            let jacobian = Mat::from_fn(NV * na, m, |row, x| {
                let (a, v) = (row / NV, row % NV);
                match v {
                    0..=2 => f64::from(u8::from(x == 3 * a + v)),
                    3 => s.cn[(a, x)],
                    4 => s.q_eff[(a, x)],
                    _ => s.q_eff_h0[(a, x)],
                }
            });
            mul(
                jacobian.transpose(),
                mul(local.as_ref(), jacobian.as_ref()).as_ref(),
            )
        };
        drop(local);
        let (dq, dc) = (s.eeqbc.charges(), &s.cn_basis);
        let second = &curvature.second;
        let left = Mat::from_fn(na, m, |a, x| {
            second[a][0] * dq[(a, x)] + second[a][1] * dc[(a, x)]
        });
        let right = Mat::from_fn(na, m, |a, x| {
            second[a][1] * dq[(a, x)] + second[a][2] * dc[(a, x)]
        });
        out += mul(dq.transpose(), left.as_ref());
        out += mul(dc.transpose(), right.as_ref());
        let adjoint = self.eeqbc.adjoint(&curvature.de_dq)?;
        out += self.eeqbc.contract_second(
            params,
            setup,
            &self.numbers,
            &self.coords,
            &adjoint,
            &s.eeqbc,
        )?;
        Ok(out)
    }

    /// The same without the Jacobians.
    fn explicit_adjoint(
        &self,
        local: Mat<f64>,
        curvature: &EffectiveCurvature,
        charges: &ChargeTangent<'_>,
    ) -> MoptResult<Mat<f64>> {
        let m = 3 * self.n_atoms();
        let second = charges.eeqbc.second_of(&curvature.de_dq)?;
        let blocks: Vec<Mat<f64>> = (0..m.div_ceil(BLOCK))
            .into_par_iter()
            .map(|k| {
                let first = k * BLOCK;
                let u = Mat::from_fn(BLOCK.min(m - first), m, |j, x| {
                    f64::from(u8::from(x == first + j))
                });
                self.explicit_columns(&u, &local, curvature, charges, &second)
            })
            .collect::<MoptResult<_>>()?;
        drop(local);
        Ok(Mat::from_fn(m, m, |x, y| blocks[y / BLOCK][(y % BLOCK, x)]))
    }

    /// The columns of [`Self::explicit_adjoint`] along the rows of `u`.
    fn explicit_columns(
        &self,
        u: &Mat<f64>,
        local: &Mat<f64>,
        curvature: &EffectiveCurvature,
        charges: &ChargeTangent<'_>,
        second: &EeqbcSecond,
    ) -> MoptResult<Mat<f64>> {
        const NV: usize = h0::ONE_ELECTRON_VARIABLES;
        let (na, m) = (self.n_atoms(), u.nrows());
        let along = charges.along(u)?;
        // The changes of the local variables and the product with their second derivatives.
        let change = Mat::from_fn(NV * na, m, |r, j| {
            let (a, v) = (r / NV, r % NV);
            match v {
                0..=2 => u[(j, 3 * a + v)],
                3 => along.cn[(j, a)],
                4 => along.q_eff[(j, a)],
                _ => along.q_eff_h0[(j, a)],
            }
        });
        let x = mul(local.as_ref(), change.as_ref());
        let part = |v: usize| Mat::from_fn(m, na, |j, a| x[(NV * a + v, j)]);
        let (mut weights, mut cn_basis) = charges.weights(&part(4), &part(5));
        let (mut out, y) = charges.eeqbc.second(second, u, &along.eeqbc);
        for a in 0..na {
            for k in 0..3 {
                for j in 0..m {
                    out[(j, 3 * a + k)] += x[(NV * a + k, j)];
                }
            }
            let [qq, qc, cc] = curvature.second[a];
            for j in 0..m {
                let (dq, dc) = (along.eeqbc.z[(j, a)], along.cn_basis[(j, a)]);
                weights[(j, a)] += qq * dq + qc * dc;
                cn_basis[(j, a)] += qc * dq + cc * dc;
            }
        }
        weights -= &y;
        charges.contract(&part(3), &cn_basis, &weights, &mut out)?;
        Ok(out)
    }

    /// The second derivatives of the integrals (and, with a `density`, of `Tr(H P)`) over the
    /// local variables (x, y, z, CN, q_eff, q_eff0) of every atom.
    fn local_hessian(
        &self,
        params: &GxtbParams,
        mut linear: IntegralWeights,
        density: Option<&Mat<f64>>,
    ) -> MoptResult<Mat<f64>> {
        const NV: usize = h0::ONE_ELECTRON_VARIABLES;
        let na = self.n_atoms();
        let mut local = Mat::<f64>::zeros(NV * na, NV * na);
        if let Some(p) = density {
            let dipole = &self.integrals.dipole;
            let one = h0::one_electron_weights(
                params,
                &self.layout,
                &self.coords,
                &self.cn,
                &self.one_electron,
                &self.h0_overlap,
                dipole,
                p,
            )?;
            for k in 0..3 {
                linear.dipole[k] -= &one.dipole[k];
            }
            linear.h0_overlap -= &one.h0_overlap;
            linear.projector_overlap -= &one.projector_overlap;
            local += h0::one_electron_hessian(
                params,
                &self.layout,
                &self.coords,
                &self.cn,
                &self.scf_basis,
                &self.h0_basis,
                &self.one_electron,
                &self.h0_overlap,
                dipole,
                p,
            )?;
        }
        let second = integrals::contract_second(
            &self.layout,
            &self.scf_basis,
            &self.h0_basis,
            &self.one_electron.projectors,
            &self.coords,
            &linear,
        )?;
        let place = [0, 1, 2, 4, 5];
        let lv = integrals::LOCAL_VARIABLES;
        for a in 0..na {
            for (u, &pu) in place.iter().enumerate() {
                for b in 0..na {
                    for (v, &pv) in place.iter().enumerate() {
                        local[(NV * a + pu, NV * b + pv)] += second[(lv * a + u, lv * b + v)];
                    }
                }
            }
        }
        Ok(local)
    }

    /// The derivatives of `q_eff(q, CN_basis)` of the two bases in its own two variables, for the
    /// derivatives `e`, `e0` of the energy with respect to the effective charges.
    fn q_eff_curvature(&self, params: &GxtbParams, e: &[f64], e0: &[f64]) -> EffectiveCurvature {
        let na = self.n_atoms();
        let mut de_dq = vec![0.0; na];
        let mut de_dcn = vec![0.0; na];
        let mut curvature = vec![[0.0; 3]; na];
        for (kind, e, b) in [
            (BasisKind::Scf, e, &self.scf_basis),
            (BasisKind::H0, e0, &self.h0_basis),
        ] {
            for a in 0..na {
                let w = QeffWeights::of(params, self.numbers[a], kind);
                // The second derivative along the directions (q, CN) = (s0, s2) and (s1, s3).
                let second = |s: [f64; 4]| {
                    let x = |f0, f1, f2| HyperDual {
                        f0,
                        f1,
                        f2,
                        f12: 0.0,
                    };
                    basis::effective_charge(
                        &w,
                        x(self.eeqbc.charges[a], s[0], s[1]),
                        x(self.cn_basis[a], s[2], s[3]),
                    )
                    .f12
                };
                curvature[a][0] += e[a] * second([1.0, 1.0, 0.0, 0.0]);
                curvature[a][1] += e[a] * second([1.0, 0.0, 0.0, 1.0]);
                curvature[a][2] += e[a] * second([0.0, 0.0, 1.0, 1.0]);
                de_dq[a] += e[a] * b.dqeff_dq[a];
                de_dcn[a] += e[a] * b.dqeff_dcn[a];
            }
        }
        EffectiveCurvature {
            second: curvature,
            de_dq,
            de_dcn_basis: de_dcn,
        }
    }

    /// Add the second derivatives of the exchange kernels at fixed weights.
    fn add_kernel_hessian(&self, w: &ExchangeWeights, slopes: &KernelSlopes, out: &mut Mat<f64>) {
        let na = self.n_atoms();
        let mut d = [Mat::<f64>::zeros(na, na), Mat::<f64>::zeros(na, na)];
        for (k, dk) in d.iter_mut().enumerate() {
            for (j, sj) in self.layout.shells.iter().enumerate() {
                for (i, si) in self.layout.shells.iter().enumerate() {
                    dk[(si.atom, sj.atom)] += w.mfx_kernel[(i, j)] * slopes.mfx[k][(i, j)];
                }
            }
            for a in 0..na {
                for b in 0..na {
                    dk[(a, b)] += w.bond_order_kernel[(a, b)] * slopes.bond_order[k][(a, b)];
                }
            }
        }
        for a in 0..na {
            for b in 0..na {
                if a == b {
                    continue;
                }
                let (x, r) = pair_vector(&self.coords, a, b);
                let u = [x[0] / r, x[1] / r, x[2] / r];
                let (d1, d2) = (d[0][(a, b)] / r, d[1][(a, b)]);
                for i in 0..3 {
                    for j in 0..3 {
                        let uu = u[i.min(j)] * u[i.max(j)];
                        let h = d2 * uu + d1 * (f64::from(u8::from(i == j)) - uu);
                        out[(3 * a + i, 3 * a + j)] += h;
                        out[(3 * b + i, 3 * b + j)] += h;
                        out[(3 * a + i, 3 * b + j)] -= h;
                        out[(3 * b + i, 3 * a + j)] -= h;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::needless_range_loop)]
pub(crate) mod tests {
    use super::super::density::tests::Rng;
    use super::super::integrals::tests::params;
    use super::super::options::GxtbOptions;
    use super::*;
    use crate::domain::{positions, Bohr, Element, SpinCharge};
    use crate::pes::registry::CalculatorOptions;

    /// The structure `numbers` at `coords` (Bohr).
    pub(crate) fn system(
        numbers: &[u8],
        coords: &[[f64; 3]],
        charge: i32,
        multiplicity: u32,
    ) -> MolecularSystem {
        let elements: Vec<Element> = numbers
            .iter()
            .map(|&z| Element::from_atomic_number(z).unwrap())
            .collect();
        MolecularSystem::new(
            elements,
            &positions::<Bohr>(coords),
            SpinCharge {
                charge,
                multiplicity,
            },
            None,
        )
        .unwrap()
    }

    /// The charge model `model` (`switching`, `fragment`, `original`) for a run starting at
    /// `sys`, as the calculator makes it.
    pub(crate) fn setup_of(model: &str, sys: &MolecularSystem) -> EeqbcSetup {
        let options = CalculatorOptions {
            extra: vec![("eeqbc".to_string(), model.to_string())],
            ..CalculatorOptions::default()
        };
        GxtbOptions::parse("gxtb", &options)
            .unwrap()
            .eeqbc_setup(sys)
            .unwrap()
    }

    fn random(rng: &mut Rng, rows: usize, cols: usize) -> Mat<f64> {
        Mat::from_fn(rows, cols, |_, _| rng.next())
    }

    fn dot(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        let mut s = 0.0;
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                s += a[(i, j)] * b[(i, j)];
            }
        }
        s
    }

    /// `L(R) = sum W . I(R) + de_dcn . CN(R) + W_x . kernels(R) + explicit . R`, the linear
    /// functional whose gradient [`GeometryLayer::gradient`] is.
    fn contraction(layer: &GeometryLayer, w: &GeometryWeights) -> f64 {
        let ints = &layer.integrals;
        let mut s = dot(&w.integrals.overlap, &ints.overlap);
        for k in 0..3 {
            s += dot(&w.integrals.dipole[k], &ints.dipole[k]);
        }
        for c in 0..6 {
            s += dot(&w.integrals.quadrupole[c], &ints.quadrupole[c]);
        }
        s += dot(&w.integrals.h0_overlap, &layer.h0_overlap);
        s += dot(
            &w.integrals.projector_overlap,
            &layer.one_electron.projector_overlap,
        );
        s += w
            .de_dcn
            .iter()
            .zip(&layer.cn)
            .map(|(a, b)| a * b)
            .sum::<f64>();
        s += dot(&w.exchange.mfx_kernel, &layer.exchange.mfx);
        s += dot(&w.exchange.bond_order_kernel, &layer.exchange.bond_order);
        for (e, x) in w.explicit.iter().zip(&layer.coords) {
            s += e[0] * x[0] + e[1] * x[1] + e[2] * x[2];
        }
        s
    }

    /// The layer gradient with random weights against 5-point differences of the contraction
    /// with the layer rebuilt at displaced geometries (1e-9 relative), in all three EEQ-BC
    /// models; water with an ACP, and CH2 + H2 at 15 Bohr, inside the switching interval of
    /// the `switching` model.
    #[test]
    fn the_layer_gradient_is_the_derivative_of_the_weighted_intermediates() {
        let p = params();
        let water: (Vec<u8>, Vec<[f64; 3]>) = (
            vec![8, 1, 1],
            vec![[0.0, 0.0, 0.2], [1.43, 0.1, -0.9], [-1.5, -0.05, -0.85]],
        );
        let ch2_h2: (Vec<u8>, Vec<[f64; 3]>) = (
            vec![6, 1, 1, 1, 1],
            vec![
                [0.0, 0.0, 0.0],
                [1.63, 0.0, -1.32],
                [-1.63, 0.0, -1.32],
                [0.70, 0.10, 15.0],
                [-0.70, 0.05, 15.1],
            ],
        );
        let mut rng = Rng(0x9e37_79b9);
        let mut worst = 0.0_f64;
        for (name, (numbers, coords)) in [("water", water), ("CH2 + H2 at 15 Bohr", ch2_h2)] {
            let sys0 = system(&numbers, &coords, 0, 1);
            for model in ["switching", "fragment", "original"] {
                let setup = setup_of(model, &sys0);
                let layer = GeometryLayer::build(p, &sys0, &setup).unwrap();
                let (n, na, ns) = (layer.n_ao(), layer.n_atoms(), layer.layout.n_shells());
                let ncols = layer.one_electron.projector_overlap.ncols();
                let w = GeometryWeights {
                    integrals: IntegralWeights {
                        overlap: random(&mut rng, n, n),
                        dipole: std::array::from_fn(|_| random(&mut rng, n, n)),
                        quadrupole: std::array::from_fn(|_| random(&mut rng, n, n)),
                        h0_overlap: random(&mut rng, n, n),
                        projector_overlap: random(&mut rng, n, ncols),
                    },
                    de_dcn: (0..na).map(|_| rng.next()).collect(),
                    explicit: (0..na)
                        .map(|_| [rng.next(), rng.next(), rng.next()])
                        .collect(),
                    exchange: ExchangeWeights {
                        overlap: Mat::zeros(n, n),
                        mfx_kernel: random(&mut rng, ns, ns),
                        bond_order_kernel: random(&mut rng, na, na),
                    },
                };
                let g = layer.gradient(p, &setup, &w).unwrap();
                let value = |a: usize, k: usize, t: f64| {
                    let mut x = coords.clone();
                    x[a][k] += t;
                    let layer =
                        GeometryLayer::build(p, &system(&numbers, &x, 0, 1), &setup).unwrap();
                    contraction(&layer, &w)
                };
                let h = 2e-3;
                let scale = g.iter().flatten().fold(1.0_f64, |m, v| m.max(v.abs()));
                let mut dev = 0.0_f64;
                for a in 0..na {
                    for k in 0..3 {
                        let fd = (8.0 * (value(a, k, h) - value(a, k, -h))
                            - (value(a, k, 2.0 * h) - value(a, k, -2.0 * h)))
                            / (12.0 * h);
                        dev = dev.max((fd - g[a][k]).abs() / scale);
                    }
                }
                println!(
                    "{name} ({model}): layer gradient deviation {dev:.1e} (scale {scale:.1e})"
                );
                worst = worst.max(dev);
            }
        }
        assert!(worst <= 1e-9, "{worst:e}");
    }
}
