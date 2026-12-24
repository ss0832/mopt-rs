//! The q-vSZP basis of g-xTB 2.0.1 and the index conventions of the whole module.
//!
//! **Index conventions (used by every other module).**
//!
//! - Atoms `A = 0..N` in the order of the structure.
//! - Shells: atom by atom, within an atom in q-vSZP order (`pa_nshell(Z)` shells,
//!   `qvszp.ang_shell`; in every element shell `s` has `l = s`); the global shell index runs
//!   over all atoms ([`BasisLayout::shells`]). `ps_*` parameter arrays are indexed by the shell
//!   within its atom ([`Shell::local`]).
//! - AOs: spherical (real solid harmonics), shell by shell, `2l + 1` per shell, ordered
//!   `m = -l, ..., l`, normalized, with the polynomials (and signs) of gxtb-rs 0.5.2
//!   (`formula/diatomic.rs` `real_spherical_polynomials`, tblite's order):
//!   p = (y, z, x); d = (xy, yz, 2z^2 - x^2 - y^2, xz, x^2 - y^2); f = (3x^2 y - y^3, xyz,
//!   4yz^2 - x^2 y - y^3, 2z^3 - 3x^2 z - 3y^2 z, 4xz^2 - x^3 - xy^2, x^2 z - y^2 z,
//!   x^3 - 3xy^2). The same layout as gxtb-rs's `ao_shell` / `shell_atoms` maps (checked
//!   against the wheel in the tests); the p order is also visible in gxtb-rs's water overlap
//!   (the AO after the s shares nothing with H atoms in the xz plane).
//! - Matrices of AOs are `n_ao x n_ao` faer matrices; per-shell quantities are `Vec<f64>` of
//!   length `n_shells`; per-atom quantities of length `N`; Cartesian vectors `[f64; 3]`
//!   (x, y, z); traceless quadrupoles `[f64; 6]` in the order (xx, xy, yy, xz, yz, zz)
//!   (v1.1 §4.9).
//! - Units: Bohr, Bohr^-2 for exponents, Hartree.
//!
//! **Effective charge** (spec §4.2, v1.1 §4.2; gxtb-rs `formula/qvszp.rs`): with the EEQ-BC
//! charge `q_A` and the basis CN `CN_A` ([`super::cn::CnKind::Basis`]),
//!
//! `q_eff,A = k0 (q_A - k1 q_A^2) + k3 CN_A q_A + k2 f(CN_A)`, `f(CN) = sqrt(CN + 1e-12) - 1e-6`,
//!
//! with `(k0, k1, k2, k3)` = `qvszp.k0..k3` for the SCF basis, and for the H0 basis `k0, k2,
//! k3` multiplied by `pa_h0_qvszp_k{0,2,3}_scal` (k1 unscaled) and the exponents by
//! `ps_h0_qvszp_exp_scal` (gxtb-rs `integrals/basis.rs` `build_shell_basis`; its SCF basis
//! uses the unscaled weights, `use_h0_scaled_qvszp_basis_response = false`).
//!
//! **Contraction**: `phi = N_c sum_i (c0_i + c1_i q_eff) N_l(alpha_i) r^l Y_lm exp(-alpha_i r^2)`,
//! `N_l(alpha) = (2 alpha/pi)^(3/4) (4 alpha)^(l/2) / sqrt((2l - 1)!!)` the primitive norm and
//! `N_c = (raw^T M raw)^(-1/2)` the norm of the contracted function, `M_ij = (2 sqrt(alpha_i
//! alpha_j) / (alpha_i + alpha_j))^(l + 3/2)` the overlap of the normalized primitives (gxtb-rs
//! `primitive_metric`: the mean over the Cartesian components of normalized Cartesian
//! primitives, which is this for every component). `N_c raw_i` are gxtb-rs's `coeff` (the
//! Molden coefficients of its `write_molden`); [`Contraction::coefficients`] carry `N_l` in
//! addition.
//!
//! Reference: q-vSZP, Müller, Hansen, Grimme, J. Chem. Phys. 2023, 159, 164108,
//! doi:10.1063/5.0172373.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::ops::Range;

use super::params::GxtbParams;
use super::scalar::GxtbScalar;
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{Dual, HyperDual};

/// Highest angular momentum of g-xTB (f).
pub const MAX_L: usize = 3;

/// Regularization of the smoothed square root `f(CN) = sqrt(CN + EPS) - SHIFT` (spec §2).
pub const SQRT_EPS: f64 = 1e-12;
/// Shift of the smoothed square root.
pub const SQRT_SHIFT: f64 = 1e-6;

/// Below this `raw^T M raw` a contraction is refused (gxtb-rs `qvszp_metric_norm`).
const MIN_NORM2: f64 = 1e-28;

/// Spherical AOs of a shell of angular momentum `l`.
pub const fn aos_of(l: usize) -> usize {
    2 * l + 1
}

/// One shell of the basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shell {
    /// The atom it belongs to.
    pub atom: usize,
    /// Its index within the atom (the index of the `ps_*` arrays).
    pub local: usize,
    /// Angular momentum.
    pub l: usize,
    /// Its first AO.
    pub first_ao: usize,
}

impl Shell {
    /// The AOs of the shell.
    pub fn aos(&self) -> Range<usize> {
        self.first_ao..self.first_ao + aos_of(self.l)
    }
}

/// Atoms, shells and AOs of a structure: the same for the SCF basis and the H0 basis.
#[derive(Debug, Clone, PartialEq)]
pub struct BasisLayout {
    /// Atomic numbers of the atoms.
    pub numbers: Vec<u8>,
    /// All shells, atom by atom.
    pub shells: Vec<Shell>,
    /// The shells of every atom (global shell indices).
    pub atom_shells: Vec<Range<usize>>,
    /// The AOs of every atom.
    pub atom_aos: Vec<Range<usize>>,
    /// For every AO its shell.
    pub ao_shell: Vec<usize>,
}

impl BasisLayout {
    /// The layout of atoms with atomic numbers `numbers`.
    pub fn new(params: &GxtbParams, numbers: &[u8]) -> MoptResult<Self> {
        let mut shells = Vec::new();
        let mut atom_shells = Vec::with_capacity(numbers.len());
        let mut atom_aos = Vec::with_capacity(numbers.len());
        let mut ao_shell = Vec::new();
        let mut ao = 0;
        for (atom, &z) in numbers.iter().enumerate() {
            GxtbParams::check_element(z)?;
            let first_shell = shells.len();
            let first_ao = ao;
            for local in 0..params.n_shells(z) {
                let l = params.shell_l(z, local);
                shells.push(Shell {
                    atom,
                    local,
                    l,
                    first_ao: ao,
                });
                for _ in 0..aos_of(l) {
                    ao_shell.push(shells.len() - 1);
                }
                ao += aos_of(l);
            }
            atom_shells.push(first_shell..shells.len());
            atom_aos.push(first_ao..ao);
        }
        Ok(Self {
            numbers: numbers.to_vec(),
            shells,
            atom_shells,
            atom_aos,
            ao_shell,
        })
    }

    /// Number of atoms.
    pub fn n_atoms(&self) -> usize {
        self.numbers.len()
    }

    /// Number of shells.
    pub fn n_shells(&self) -> usize {
        self.shells.len()
    }

    /// Number of AOs.
    pub fn n_ao(&self) -> usize {
        self.ao_shell.len()
    }

    /// The atom of an AO.
    pub fn ao_atom(&self, ao: usize) -> usize {
        self.shells[self.ao_shell[ao]].atom
    }
}

/// Which of the two q-vSZP bases (spec §4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BasisKind {
    /// The SCF basis: overlap, multipoles, ACP projector overlaps.
    Scf,
    /// The H0 basis: scaled exponents and effective-charge weights; only its overlap is used,
    /// for the off-diagonal H0.
    H0,
}

/// Weights of the effective charge of one atom: `q_eff = k0 (q - k1 q^2) + k2 f(CN) + k3 q CN`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QeffWeights {
    /// `k0`.
    pub k0: f64,
    /// `k1`.
    pub k1: f64,
    /// `k2`.
    pub k2: f64,
    /// `k3`.
    pub k3: f64,
}

impl QeffWeights {
    /// The weights of atom `z` in basis `kind` (`qvszp.k0..k3`, for H0 scaled by
    /// `pa_h0_qvszp_k{0,2,3}_scal`).
    pub fn of(params: &GxtbParams, z: u8, kind: BasisKind) -> Self {
        let [k0, k1, k2, k3] = params.qvszp_qeff_weights(z);
        match kind {
            BasisKind::Scf => Self { k0, k1, k2, k3 },
            BasisKind::H0 => {
                let [s0, s2, s3] = params.h0_qeff_scales(z);
                Self {
                    k0: k0 * s0,
                    k1,
                    k2: k2 * s2,
                    k3: k3 * s3,
                }
            }
        }
    }
}

/// `f(CN) = sqrt(CN + 1e-12) - 1e-6`, the smoothed square root of spec §2 (used for q_eff,
/// the repulsion exponents, `mu^(1)`, `U^(2)` and the AES dipole scale). For `CN + 1e-12 <= 0`
/// (no physical CN) the constant `-1e-6`, as gxtb-rs `qvszp_cn_channel`.
pub fn smooth_sqrt<T: GxtbScalar>(cn: T) -> T {
    let shifted = cn + T::from_f64(SQRT_EPS);
    if shifted.val() > 0.0 {
        shifted.sqrt() - T::from_f64(SQRT_SHIFT)
    } else {
        T::from_f64(-SQRT_SHIFT)
    }
}

/// The effective charge of one atom (spec §4.2) from its EEQ-BC charge `q` and basis CN `cn`;
/// generic so that `dq_eff/dq`, `dq_eff/dCN` and the second derivatives come from AD. In the
/// order of operations of gxtb-rs `qvszp_qeff_value`:
/// `(k0 (q - (k1 q) q) + (k3 cn) q) + k2 f(cn)`.
///
/// Test: q_eff against gxtb-rs's (`basis_qeff` of the CLI) to 1e-15.
pub fn effective_charge<T: GxtbScalar>(w: &QeffWeights, q: T, cn: T) -> T {
    let k = T::from_f64;
    (k(w.k0) * (q - k(w.k1) * q * q) + k(w.k3) * cn * q) + k(w.k2) * smooth_sqrt(cn)
}

/// The norm `N_l(alpha) = (2 alpha/pi)^(3/4) (4 alpha)^(l/2) / sqrt((2l - 1)!!)` of the
/// primitive `x^l exp(-alpha r^2)`.
pub fn primitive_norm(l: usize, alpha: f64) -> f64 {
    let double_factorial: [f64; 5] = [1.0, 1.0, 3.0, 15.0, 105.0];
    (2.0 * alpha / std::f64::consts::PI).powf(0.75) * (4.0 * alpha).powf(0.5 * l as f64)
        / double_factorial[l.min(4)].sqrt()
}

/// The normalized coefficients `N_c (c0_i + c1_i q_eff)` over normalized primitives of
/// angular momentum `l` and exponents `exponents` (gxtb-rs `coeff`), generic over the scalar.
pub fn normalized_coefficients<T: GxtbScalar>(
    l: usize,
    exponents: &[f64],
    c0: &[f64],
    c1: &[f64],
    q_eff: T,
) -> MoptResult<Vec<T>> {
    let n = exponents.len();
    if c0.len() != n || c1.len() != n {
        return Err(MoptError::calc(format!(
            "q-vSZP: {n} exponents, {} and {} coefficients",
            c0.len(),
            c1.len()
        )));
    }
    let raw: Vec<T> = c0
        .iter()
        .zip(c1)
        .map(|(&a, &b)| T::from_f64(a) + T::from_f64(b) * q_eff)
        .collect();
    let power = l as f64 + 1.5;
    let mut norm2 = T::zero();
    for (&ai, &ri) in exponents.iter().zip(&raw) {
        let mut row = T::zero();
        for (&aj, &rj) in exponents.iter().zip(&raw) {
            let m = (2.0 * (ai * aj).sqrt() / (ai + aj)).powf(power);
            row += T::from_f64(m) * rj;
        }
        norm2 += ri * row;
    }
    if norm2.val().is_nan() || norm2.val() <= MIN_NORM2 {
        return Err(MoptError::calc(format!(
            "q-vSZP: contraction norm^2 {} too small",
            norm2.val()
        )));
    }
    let inv = T::one() / norm2.sqrt();
    Ok(raw.into_iter().map(|c| c * inv).collect())
}

/// One contracted shell at a given effective charge: normalized coefficients of its
/// primitives (primitive norms included) and their first and second derivatives with respect
/// to `q_eff` (the normalization `N_c` depends on `q_eff`).
#[derive(Debug, Clone, PartialEq)]
pub struct Contraction {
    /// Angular momentum.
    pub l: usize,
    /// Exponents (Bohr^-2), already scaled for the H0 basis.
    pub exponents: Vec<f64>,
    /// Coefficients `N_c (c0_i + c1_i q_eff) N_l(alpha_i)`.
    pub coefficients: Vec<f64>,
    /// `d coefficients / d q_eff`.
    pub d_qeff: Vec<f64>,
    /// `d^2 coefficients / d q_eff^2`.
    pub d2_qeff: Vec<f64>,
}

/// Contract shell `shell` of element `z` in basis `kind` at `q_eff` (value and derivatives
/// from one hyper-dual pass of [`normalized_coefficients`]).
///
/// Test: `coefficients / N_l` against gxtb-rs's Molden coefficients (SCF basis) and against the
/// generator's implementation of the formula (H0 basis); derivatives against central
/// differences.
pub fn contract(
    params: &GxtbParams,
    z: u8,
    shell: usize,
    kind: BasisKind,
    q_eff: f64,
) -> MoptResult<Contraction> {
    GxtbParams::check_element(z)?;
    if shell >= params.n_shells(z) {
        return Err(MoptError::calc(format!(
            "q-vSZP: Z = {z} has no shell {shell}"
        )));
    }
    let l = params.shell_l(z, shell);
    let prim = params.qvszp_primitives(z, shell);
    let exponents: Vec<f64> = match kind {
        BasisKind::Scf => prim.exponents.to_vec(),
        BasisKind::H0 => {
            let scale = params.h0_exponent_scale(z, shell);
            prim.exponents.iter().map(|a| a * scale).collect()
        }
    };
    let c = normalized_coefficients(
        l,
        &exponents,
        prim.c0,
        prim.c1,
        HyperDual {
            f0: q_eff,
            f1: 1.0,
            f2: 1.0,
            f12: 0.0,
        },
    )?;
    let norms: Vec<f64> = exponents.iter().map(|&a| primitive_norm(l, a)).collect();
    Ok(Contraction {
        l,
        coefficients: c.iter().zip(&norms).map(|(c, n)| c.f0 * n).collect(),
        d_qeff: c.iter().zip(&norms).map(|(c, n)| c.f1 * n).collect(),
        d2_qeff: c.iter().zip(&norms).map(|(c, n)| c.f12 * n).collect(),
        exponents,
    })
}

/// A q-vSZP basis of a structure: layout, contracted shells and effective charges.
#[derive(Debug, Clone, PartialEq)]
pub struct QvszpBasis {
    /// Which basis.
    pub kind: BasisKind,
    /// The contracted shells in global shell order.
    pub shells: Vec<Contraction>,
    /// Effective charges per atom.
    pub q_eff: Vec<f64>,
    /// `d q_eff,A / d q_A` per atom.
    pub dqeff_dq: Vec<f64>,
    /// `d q_eff,A / d CN_A` per atom (basis CN).
    pub dqeff_dcn: Vec<f64>,
}

/// Build basis `kind` of `layout` from the EEQ-BC charges `charges` and basis CNs `cn_basis`
/// (both per atom).
pub fn build(
    params: &GxtbParams,
    layout: &BasisLayout,
    kind: BasisKind,
    charges: &[f64],
    cn_basis: &[f64],
) -> MoptResult<QvszpBasis> {
    let n = layout.n_atoms();
    if charges.len() != n || cn_basis.len() != n {
        return Err(MoptError::calc(format!(
            "q-vSZP basis: {} charges and {} CNs for {n} atoms",
            charges.len(),
            cn_basis.len()
        )));
    }
    let mut q_eff = Vec::with_capacity(n);
    let mut dqeff_dq = Vec::with_capacity(n);
    let mut dqeff_dcn = Vec::with_capacity(n);
    for (a, &z) in layout.numbers.iter().enumerate() {
        let w = QeffWeights::of(params, z, kind);
        let (q, cn) = (charges[a], cn_basis[a]);
        q_eff.push(effective_charge(&w, q, cn));
        dqeff_dq.push(effective_charge(&w, Dual::variable(q), Dual::constant(cn)).eps);
        dqeff_dcn.push(effective_charge(&w, Dual::constant(q), Dual::variable(cn)).eps);
    }
    let shells = layout
        .shells
        .iter()
        .map(|s| contract(params, layout.numbers[s.atom], s.local, kind, q_eff[s.atom]))
        .collect::<MoptResult<_>>()?;
    Ok(QvszpBasis {
        kind,
        shells,
        q_eff,
        dqeff_dq,
        dqeff_dcn,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::needless_range_loop)]
mod tests {
    use super::super::cn::tests::{geometry, intermediates, numbers_of};
    use super::super::cn::{coordination_numbers, CnKind};
    use super::*;
    use crate::core_infra::json::JsonValue;

    fn params() -> &'static GxtbParams {
        GxtbParams::get().unwrap()
    }

    #[test]
    fn the_smoothed_square_root_and_its_derivatives() {
        for cn in [0.0, 1e-8, 3.2] {
            let x: f64 = cn + 1e-12;
            assert_eq!(smooth_sqrt(cn), x.sqrt() - 1e-6);
            let d = smooth_sqrt(Dual::variable(cn));
            assert!((d.eps - 0.5 / x.sqrt()).abs() <= 1e-15 * d.eps);
            let h = smooth_sqrt(HyperDual {
                f0: cn,
                f1: 1.0,
                f2: 1.0,
                f12: 0.0,
            });
            assert!((h.f12 + 0.25 / (x * x.sqrt())).abs() <= 1e-14 * h.f12.abs());
        }
        assert_eq!(smooth_sqrt(-1.0), -1e-6);
        assert_eq!(smooth_sqrt(Dual::variable(-1.0)).eps, 0.0);
    }

    #[test]
    fn the_effective_charge_and_its_derivatives() {
        let w = QeffWeights {
            k0: 0.8,
            k1: 0.2,
            k2: 0.1,
            k3: 0.05,
        };
        let (q, cn) = (0.3, 1.7);
        let expected =
            0.8 * (q - 0.2 * q * q) + 0.1 * ((cn + 1e-12_f64).sqrt() - 1e-6) + 0.05 * cn * q;
        assert!((effective_charge(&w, q, cn) - expected).abs() < 1e-15);
        let dq = effective_charge(&w, Dual::variable(q), Dual::constant(cn)).eps;
        let dcn = effective_charge(&w, Dual::constant(q), Dual::variable(cn)).eps;
        assert!((dq - (0.8 * (1.0 - 0.4 * q) + 0.05 * cn)).abs() < 1e-15);
        assert!((dcn - (0.05 / (cn + 1e-12_f64).sqrt() + 0.05 * q)).abs() < 1e-15);
        // The water values of gxtb-rs `formula/qvszp.rs` (its `get_qeff` trace test).
        let o = QeffWeights {
            k0: 1.0,
            k1: 0.0118176989,
            k2: 0.3137107221,
            k3: 0.1795566137,
        };
        let h = QeffWeights {
            k0: 1.0,
            k1: 0.2272460655,
            k2: 0.4237989919,
            k3: -0.1482235383,
        };
        assert!(
            (effective_charge(&o, -0.3334185522771, 1.04173250620674) + 0.07690875892375694).abs()
                < 5e-12
        );
        assert!(
            (effective_charge(&h, 0.16670927613855, 0.520866253103371) - 0.45338274732884165).abs()
                < 5e-12
        );
        assert_eq!(QeffWeights::of(params(), 8, BasisKind::Scf), o);
    }

    #[test]
    fn contractions_are_normalized_and_their_derivatives_are_exact() {
        let p = params();
        for (z, shell) in [(1, 0), (6, 1), (8, 0), (15, 2), (26, 2), (58, 3), (92, 3)] {
            for kind in [BasisKind::Scf, BasisKind::H0] {
                let q = -0.37;
                let c = contract(p, z, shell, kind, q).unwrap();
                let l = c.l;
                let n = c.exponents.len();
                // Unit self-overlap of the contracted function.
                let mut s = 0.0;
                for i in 0..n {
                    for j in 0..n {
                        let (a, b) = (c.exponents[i], c.exponents[j]);
                        let m = (2.0 * (a * b).sqrt() / (a + b)).powf(l as f64 + 1.5);
                        s += c.coefficients[i] / primitive_norm(l, a) * m * c.coefficients[j]
                            / primitive_norm(l, b);
                    }
                }
                assert!((s - 1.0).abs() < 1e-14, "{z} {shell}: {s}");
                // Derivatives against central differences (relative 1e-8).
                let h = 1e-4;
                let cp = contract(p, z, shell, kind, q + h).unwrap();
                let cm = contract(p, z, shell, kind, q - h).unwrap();
                let c0 = &c.coefficients;
                let scale = c0.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                for i in 0..n {
                    let d1 = (cp.coefficients[i] - cm.coefficients[i]) / (2.0 * h);
                    let d2 = (cp.coefficients[i] - 2.0 * c0[i] + cm.coefficients[i]) / (h * h);
                    assert!((d1 - c.d_qeff[i]).abs() <= 1e-8 * scale, "{z} {shell} {i}");
                    assert!((d2 - c.d2_qeff[i]).abs() <= 1e-6 * scale, "{z} {shell} {i}");
                    let fd1 = (cp.d_qeff[i] - cm.d_qeff[i]) / (2.0 * h);
                    assert!(
                        (fd1 - c.d2_qeff[i]).abs() <= 1e-8 * scale,
                        "{z} {shell} {i}"
                    );
                }
                if kind == BasisKind::H0 {
                    let scf = contract(p, z, shell, BasisKind::Scf, q).unwrap();
                    let scale = p.h0_exponent_scale(z, shell);
                    for (a, b) in c.exponents.iter().zip(&scf.exponents) {
                        assert_eq!(*a, b * scale);
                    }
                }
            }
        }
        assert!(contract(p, 1, 1, BasisKind::Scf, 0.0).is_err());
    }

    #[test]
    fn build_gives_the_effective_charges_and_their_derivatives() {
        let p = params();
        let layout = BasisLayout::new(p, &[8, 1, 1]).unwrap();
        let (q, cn) = ([-0.32, 0.17, 0.15], [0.86, 0.43, 0.42]);
        for kind in [BasisKind::Scf, BasisKind::H0] {
            let b = build(p, &layout, kind, &q, &cn).unwrap();
            assert_eq!(b.shells.len(), layout.n_shells());
            for a in 0..3 {
                let w = QeffWeights::of(p, layout.numbers[a], kind);
                let h = 1e-6;
                let fq = (effective_charge(&w, q[a] + h, cn[a])
                    - effective_charge(&w, q[a] - h, cn[a]))
                    / (2.0 * h);
                let fc = (effective_charge(&w, q[a], cn[a] + h)
                    - effective_charge(&w, q[a], cn[a] - h))
                    / (2.0 * h);
                assert!((fq - b.dqeff_dq[a]).abs() < 1e-8);
                assert!((fc - b.dqeff_dcn[a]).abs() < 1e-8);
            }
            for (s, c) in layout.shells.iter().zip(&b.shells) {
                assert_eq!(
                    *c,
                    contract(p, layout.numbers[s.atom], s.local, kind, b.q_eff[s.atom]).unwrap()
                );
            }
        }
        assert!(build(p, &layout, BasisKind::Scf, &q[..2], &cn).is_err());
    }

    fn usizes(v: &JsonValue, key: &str) -> Vec<usize> {
        numbers_of(v, key).iter().map(|&x| x as usize).collect()
    }

    /// Layouts against the wheel (`electronic_structure` maps) for the molecules of
    /// `gxtb_R.json` that the generator ran, and every molecule of `gxtb_R.json` against its
    /// shell-to-atom map.
    #[test]
    fn the_layouts_are_those_of_gxtb_rs() {
        let p = params();
        for case in intermediates() {
            let (z, _) = geometry(&case);
            let layout = BasisLayout::new(p, &z).unwrap();
            let maps = case.get("layout").unwrap();
            assert_eq!(
                Some(layout.n_ao()),
                maps.get("n_ao").and_then(JsonValue::as_usize)
            );
            assert_eq!(layout.ao_shell, usizes(maps, "ao_shell"));
            let atoms: Vec<usize> = layout.shells.iter().map(|s| s.atom).collect();
            assert_eq!(atoms, usizes(maps, "shell_atoms"));
            let ls: Vec<usize> = layout.shells.iter().map(|s| s.l).collect();
            assert_eq!(ls, usizes(maps, "shell_l"));
        }
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/golden/gxtb_R.json"
        );
        let doc = JsonValue::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
        let cases = doc.get("cases").and_then(JsonValue::as_array).unwrap();
        assert!(cases.len() >= 19);
        for case in cases {
            let z: Vec<u8> = numbers_of(case, "numbers")
                .iter()
                .map(|&x| x as u8)
                .collect();
            let layout = BasisLayout::new(p, &z).unwrap();
            let atoms: Vec<usize> = layout.shells.iter().map(|s| s.atom).collect();
            assert_eq!(atoms, usizes(case, "shell_atoms"));
        }
    }

    /// q_eff against gxtb-rs's (CLI `basis_qeff` from its own `basis_q_input`,
    /// `basis_cn_input`); the SCF-basis coefficients against gxtb-rs's Molden file; the
    /// H0-basis q_eff and coefficients against the generator's implementation of the formula.
    #[test]
    fn effective_charges_and_coefficients_are_those_of_gxtb_rs() {
        let p = params();
        for case in intermediates() {
            let name = case
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap()
                .to_string();
            let (z, x) = geometry(&case);
            let layout = BasisLayout::new(p, &z).unwrap();
            let q = numbers_of(&case, "eeqbc_charges");
            let cn = coordination_numbers(CnKind::Basis, p, &z, &x).unwrap();
            let scf = build(p, &layout, BasisKind::Scf, &q, &cn).unwrap();
            for (a, b) in scf.q_eff.iter().zip(numbers_of(&case, "qeff")) {
                assert!((a - b).abs() <= 1e-15 * b.abs().max(1.0), "{name}: {a} {b}");
            }
            let h0 = build(p, &layout, BasisKind::H0, &q, &cn).unwrap();
            let formula = case.get("formula").unwrap();
            for (a, b) in h0.q_eff.iter().zip(numbers_of(formula, "qeff_h0")) {
                assert!((a - b).abs() <= 1e-15 * b.abs().max(1.0), "{name}: {a} {b}");
            }
            for (basis, key) in [(&scf, "molden_shells"), (&h0, "h0_shells_formula")] {
                let shells = case.get(key).and_then(JsonValue::as_array).unwrap();
                assert_eq!(shells.len(), layout.n_shells());
                for (c, reference) in basis.shells.iter().zip(shells) {
                    let exps = numbers_of(reference, "exponents");
                    let coefs = numbers_of(reference, "coefficients");
                    assert_eq!(c.exponents.len(), exps.len());
                    for i in 0..exps.len() {
                        assert!(
                            (c.exponents[i] - exps[i]).abs() <= 1e-15 * exps[i],
                            "{name}"
                        );
                        let mine = c.coefficients[i] / primitive_norm(c.l, c.exponents[i]);
                        assert!(
                            (mine - coefs[i]).abs() <= 1e-13,
                            "{name} {key}: {mine} {}",
                            coefs[i]
                        );
                    }
                }
            }
        }
    }
}
