//! g-xTB 2.0.1 (preliminary) for molecules, built into mopt-rs: energies, analytic gradients
//! and analytic Hessians with four references of the wavefunction.
//!
//! **Provenance.** New code after gxtb-rs 0.5.2 (GPL-3.0), the primary reference for the terms,
//! the references of the wavefunction and their derivatives; the axtb specification of g-xTB 2.0.1
//! (`axtb-0.2.0/docs/gxtb-v2.0.1-spec.md`, a delta to `gxtb-v1.1-spec.md`; "spec §x" below refers
//! to the 2.0.1 document, "v1.1 §x" to the other) where gxtb-rs has none (the mixer of the
//! official program, for instance); the parameters are those of axtb 0.2.0
//! (`crates/gxtb/tests/reference_v2/params/*.json`, read bit-exactly from the 2.0.1 program), held
//! in `crate::parameters::gxtb` and read through [`params`]. No code of axtb (LGPL) or gxtb-rs is
//! copied; axtb's source code was not read.
//!
//! **Method.** `E = E_incr + E_ATM + E_el`, with the self-consistent electronic energy
//! `E_el = Tr(H P) + E(1) + E(2) + E(3) + E(4) + E_AES + E_spin + E_x + E_bo + E_ons + E_rep +
//! E_disp,2b` (spec §1.3; `H = H0 + ΔH_aniso + H_ACP`). The q-vSZP basis contracts with the
//! EEQ-BC charges, which are not variational; the repulsion and the revD4 two-body term take
//! the Mulliken charges of the SCF. The Fock matrices are the exact derivatives of `E_el`
//! (spec §4.16).
//!
//! **References** ([`options::Reference`]):
//!
//! - **R** (`rgxtb`): restricted closed shell, `P^αα = P^ββ = P/2`, `P^αβ = 0`. An open shell is
//!   refused with a message that names U, RO and G.
//! - **U** (`ugxtb`): unrestricted, two real spin blocks; any multiplicity, and a broken-symmetry
//!   singlet on request.
//! - **RO** (`rogxtb`): restricted open shell (high-spin ROKS): one set of real orbitals with
//!   per-spin occupations; the energy is the U functional at the ROKS densities.
//! - **G** (`ggxtb`): generalized, non-collinear two-component spinors without spin-orbit
//!   coupling, all spin blocks (`P^αβ` complex); the shell magnetizations are vectors. The SCF
//!   starts from the previous density (branch continuity); every converged SCF reports the
//!   atomic magnetization vectors as notes of the run ([`density::magnetization_report`]).
//!
//! `gxtb` takes the reference from `-calc_opt reference=r|u|ro|g` (default: R for singlets, U
//! otherwise; U for singlets too with `-u`).
//!
//! **EEQ-BC** ([`eeqbc`]). The charges of the basis contraction come from `K z = r` in one of
//! three models (`-calc_opt eeqbc=switching|fragment|original`):
//!
//! - `switching` (default): a size-consistent EEQ-BC whose charge transfer runs only over a
//!   switched capacitance graph; with it this calculator is **"g-xTB 2.0.1 with
//!   size-consistent EEQ-BC"**, not the official program: energies of connected molecules
//!   differ from the program's by the finite stiffness `eeqbc_s` (default 1e6) only, those of
//!   separated fragments are sums of the fragments' energies;
//! - `fragment`: one charge constraint per fragment (as in GFN-FF), fragments from the bonds
//!   of the first structure (frozen) or given;
//! - `original`: the official 2.0.1 model, one constraint for the whole system.
//!
//! **Differentiation.** Written once, differentiated exactly:
//!
//! - *Hand-derived* (analytic): the Gaussian integrals and their first and second derivatives
//!   with respect to the centres and the contraction (Obara-Saika recurrences, [`integrals`]),
//!   the bilinear density-matrix terms (Tr(HP), exchange; their linearization is exact by
//!   construction, [`exchange`]), the energy-weighted density and the response equations
//!   ([`gradient`], [`response`], [`hessian`]), the implicit derivatives of the EEQ-BC charges
//!   (adjoint form, [`eeqbc`]).
//! - *Automatic* (forward mode, [`scalar::GxtbScalar`] over `f64`, `Dual`, `HyperDual`): every
//!   pair or atom function of the geometry layer (coordination numbers, pair kernels, distance
//!   polynomials, diatomic-frame projectors, q_eff, repulsion, revD4, anisotropy vectors) by
//!   local AD over the few coordinates it depends on, and the population terms (E(1)-E(4),
//!   AES, spin, repulsion, revD4 two-body as functions of the Mulliken populations), whose
//!   potentials are hand-written and whose kernel-vector products `dV/dq · δq` come from one
//!   pass of the potential with dual numbers ([`functional::Functional::fock_response`]).
//!   Faer matrices cannot hold dual numbers (and would double the cost of every product), so
//!   the AO-matrix layer is linearized by hand where it is linear or bilinear in `P`.
//!
//! No finite differences in production paths. Tests compare every term with the per-term
//! reference energies at the program's own density (axtb `reference_v2/*/density.json`,
//! `tests/golden/gxtb_*.json`) and every derivative with finite differences of the energy.
//!
//! **Index conventions** are defined once in [`basis`]: atoms in input order, shells atom by
//! atom in q-vSZP order, spherical AOs shell by shell with `m = -l..l` (tblite order).
//! Hartree and Bohr throughout.
//!
//! Molecules only: no periodic cells, solvation, point charges, external fields or additional
//! fitted corrections.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Skeleton: the stubs take their arguments without using them. Removed when the bodies are
// filled in.
#![allow(unused_variables)]

pub mod basis;
pub mod calculator;
pub mod cap_response;
pub mod caps;
pub mod cn;
pub mod coulomb;
pub mod cubic;
pub mod density;
pub mod dispersion;
pub mod eda;
pub mod eeqbc;
pub mod exchange;
pub mod exchange_tangent;
pub mod functional;
pub mod geometry;
pub mod gradient;
pub mod h0;
pub mod hessian;
pub mod integrals;
pub mod jet;
pub mod metric_floor;
pub mod metric_tangent;
pub mod options;
pub mod orbitals;
pub mod params;
pub mod repulsion;
pub mod response;
pub mod scalar;
pub mod scf;
pub mod spin;
pub mod spin_search;
pub mod stability;
pub mod tangent;

#[cfg(test)]
mod charge_model_tests;

pub use calculator::{eeqbc_charges, Gxtb, GxtbElectronic};
pub use options::{GxtbOptions, Reference};

use crate::error::MoptError;
use crate::math::ad::Scalar;

/// The registry names of the calculator: the reference from the settings, then the four with
/// the reference fixed by the name.
pub const NAMES: [&str; 5] = ["gxtb", "rgxtb", "ugxtb", "rogxtb", "ggxtb"];

/// The error of a part that is not written yet.
pub(crate) fn not_implemented(what: &str) -> MoptError {
    MoptError::unsupported(format!("g-xTB: not implemented yet: {what}"))
}

/// The value of a scalar kernel that is not written yet (`NaN`, so that any result built on
/// it fails the finiteness check of every evaluation).
pub(crate) fn stub<T: Scalar>() -> T {
    T::from_f64(f64::NAN)
}
