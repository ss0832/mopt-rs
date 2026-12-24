//! Infrared intensities of the normal modes in the double-harmonic approximation.
//!
//! The derivative of the dipole moment in the coordinates of the atoms (the atomic polar
//! tensor) comes from central differences: the dipole moment of the electron density
//! ([`crate::workflow::descriptors_extended::dipole_moment`]) at the structures with one
//! coordinate displaced by [`DIPOLE_STEP`] either way, `6N` calculations of the density. With
//! `L_k` the displacements of mode `k` in the coordinates (its mass-weighted vector over the
//! square roots of the masses), its integrated intensity is
//!
//! ```text
//! A_k = N_A / (12 eps0 c^2) |sum_i (d mu / d x_i) L_ik|^2
//! ```
//!
//! in km/mol. The tensors of all atoms add up to the charge of the molecule times the unit
//! matrix (translational invariance); [`DipoleDerivatives::charge_error`] is the largest
//! deviation, a measure of the noise of the differences.
//!
//! The moment is that of the ground state in the gas phase, whatever the surface of the
//! Hessian; overtones, combination bands and the anharmonicity of the moment are left out.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use super::NormalModes;
use crate::domain::MolecularSystem;
use crate::error::{MoptError, MoptResult};
use crate::pes::Calculator;
use crate::workflow::descriptors_extended::dipole_moment;

/// Displacement of a coordinate in the differences of the dipole moment (Bohr).
pub const DIPOLE_STEP: f64 = 0.01;

/// Intensity (km/mol) of a mode along which the dipole moment changes by one elementary charge
/// per square root of an atomic mass unit: `N_A e^2 / (12 eps0 c^2 u)` with CODATA 2018.
pub const KM_PER_MOL: f64 = 974.880_111_8;

/// The derivatives of the dipole moment in the coordinates of the atoms.
#[derive(Debug, Clone, PartialEq)]
pub struct DipoleDerivatives {
    /// `d mu / d x_i` (elementary charges), one vector per coordinate.
    pub rows: Vec<[f64; 3]>,
    /// Largest deviation of the sum over the atoms from the charge of the molecule times the
    /// unit matrix.
    pub charge_error: f64,
}

/// Refuse a calculation whose dipole moment cannot be had: a periodic cell, or a calculator
/// without the Gaussian basis of its orbitals.
pub fn check_dipole(calc: &dyn Calculator, sys: &MolecularSystem) -> MoptResult<()> {
    let why = if sys.has_pbc() {
        "a periodic cell has no dipole moment"
    } else if !calc.orbital_basis() {
        "this method gives no electron density in a Gaussian basis (the built-in g-xTB, GFN0-, \
         GFN1- and GFN2-xTB do)"
    } else {
        return Ok(());
    };
    Err(MoptError::unsupported(format!(
        "-ir: no infrared intensities: {why}"
    )))
}

/// The derivatives of the dipole moment of `sys` with the density of `calc`.
pub fn dipole_derivatives(
    calc: &dyn Calculator,
    sys: &MolecularSystem,
) -> MoptResult<DipoleDerivatives> {
    check_dipole(calc, sys)?;
    let x = sys.coords_flat_bohr();
    // One origin for all: the moment of an ion depends on it, its derivatives then do not.
    let moment = |i: usize, step: f64| -> MoptResult<[f64; 3]> {
        crate::core_infra::interrupt::check()?;
        let mut moved = x.clone();
        moved[i] += step;
        let moved = sys.with_flat_coords_bohr(&moved)?;
        let orbitals = calc.orbitals(&moved)?.ok_or_else(|| {
            MoptError::unsupported("-ir: the calculator hands out no orbitals of this structure")
        })?;
        dipole_moment(&orbitals, &moved, [0.0; 3])
            .map_err(|why| MoptError::unsupported(format!("-ir: no dipole moment: {why}")))
    };
    let mut rows = Vec::with_capacity(x.nrows());
    for i in 0..x.nrows() {
        let (up, down) = (moment(i, DIPOLE_STEP)?, moment(i, -DIPOLE_STEP)?);
        rows.push(std::array::from_fn(|k| {
            (up[k] - down[k]) / (2.0 * DIPOLE_STEP)
        }));
    }
    let charge = f64::from(sys.spin_charge.charge);
    let mut charge_error = 0.0_f64;
    for a in 0..3 {
        for k in 0..3 {
            let sum: f64 = rows.iter().skip(a).step_by(3).map(|r| r[k]).sum();
            let want = if a == k { charge } else { 0.0 };
            charge_error = charge_error.max((sum - want).abs());
        }
    }
    Ok(DipoleDerivatives { rows, charge_error })
}

/// The integrated intensities (km/mol) of all `modes`, in their order.
pub fn infrared_intensities(derivatives: &DipoleDerivatives, modes: &NormalModes) -> Vec<f64> {
    modes
        .displacements
        .iter()
        .map(|d| {
            let along = |k: usize| -> f64 {
                derivatives
                    .rows
                    .iter()
                    .enumerate()
                    .map(|(i, r)| r[k] * d[i])
                    .sum()
            };
            KM_PER_MOL * (0..3).map(|k| along(k).powi(2)).sum::<f64>()
        })
        .collect()
}
