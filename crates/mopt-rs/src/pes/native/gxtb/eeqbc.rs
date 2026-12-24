//! EEQ-BC charges (spec §4.1, v1.1 §4.1) in three models, with implicit derivatives in
//! adjoint form.
//!
//! The charges feed only the q-vSZP effective charges and the SCF guess; they are not
//! variational, so their geometry derivatives enter the gradient through the chain
//! `E -> q_eff -> q -> R` ([`EeqbcSolution::adjoint`], [`EeqbcSolution::gradient`]).
//!
//! **Common quantities** (gxtb-rs 0.5.2 `formula/eeqbc.rs`: `eeqbc_cn_qloc`,
//! `eeqbc_capacitance`, `assemble_eeqbc_system`, `eeqbc_rhs_precursor`, `apply_capacitance`,
//! `cpair`, `screened_coulomb_value`; element data as `integrals/state_generation.rs`
//! `eeqbc2025_basis_input`; distances in Bohr):
//!
//! - `CN_A` = EEQ-BC CN ([`super::cn::CnKind::Eeqbc`], the count `n_AB` of `erf_count`);
//!   `q^loc_A = sum_{B != A} (EN_B - EN_A) n_AB + qbar_A`, `EN = PAULING_EN / 3.98`
//!   (`eeqbc_en_normalized`, `formula/eeqbc_data.rs`), with `qbar_A = Q/N` (`original`),
//!   `Q_f/N_f` of the atom's fragment (`fragment`), `q0_A` (`switching`);
//! - `R^vdW_AB = R^D3_AB(Angstrom) (s_A + s_B) / 2` with `s` = `eeqbc_rvdw_scale`: gxtb-rs
//!   `eeqbc_vdw_rad_pair` returns the Angstrom number of the packed D3 table (its two unit
//!   conversions cancel), which the formula below then uses as a length in Bohr, as the
//!   program does ([`pair_vdw_radius`]);
//! - `c_AB = sqrt(cap_A cap_B) 1/2 [1 + erf(-0.75 (R_AB - R^vdW_AB) / R^vdW_AB)]`;
//!   `C` the capacitance Laplacian, `C_AB = -c_AB`, `C_AA = sum_B c_AB`;
//! - `x_A = -chi_A + kcnchi_A CN_A + kqchi_A q^loc_A`, `rhs = C x`, applied through pair
//!   differences `(C x)_A = sum_B c_AB (x_A - x_B)` (the program subtracts `chi` of the first
//!   atom first, which `C` removes);
//! - `w_A = rad_A (1 - 0.3 CN_A / CNavg_A^0.75)`;
//! - `Gamma_AB = erf(R_AB sqrt(s_AB)) / R_AB`, `s_AB = 1 / (w_A^2 + w_B^2)` (the even series
//!   of `erf(sqrt x)/sqrt x` below `x = R^2 s = 0.01`), `Gamma_AA = eta_A + sqrt(2/pi)/w_A`;
//! - `A = C o Gamma + I` (elementwise product; symmetric).
//!
//! **Models**, `K z = r`, `q = z[0..N]`:
//!
//! - [`EeqbcModel::Original`] (official 2.0.1): `K = [[A, 1], [1^T, 0]]`, `r = (C x, Q)`.
//! - [`EeqbcModel::Fragment`] (as GFN-FF): `K = [[A, E], [E^T, 0]]`, `E` the `N x F`
//!   membership matrix of the fragments ([`Fragments`]), `r = (C x, Q_1, ..., Q_F)`. The
//!   stationarity conditions of the official Lagrangian with one multiplier per fragment
//!   instead of one: every fragment carries `Q_f` exactly. With one fragment it is
//!   `original` bit for bit.
//! - [`EeqbcModel::Switching`] (default): `K = [[A, I], [I, -s L]]` (symmetric, `2N`),
//!   `r = (C x, q0)`, `sum q0 = Q`, `q0_A = Q_f/N_f` with fragment charges, else `Q/N`;
//!   `L_AB = -l_AB`, `L_AA = sum_B l_AB` the switched capacitance Laplacian,
//!   `l_AB = c_AB sw(R_AB)`, `sw` = [`crate::pes::native::switching::switch_off`] (C-infinity)
//!   from [`SWITCH_ON`] to [`SWITCH_OFF`] times `R^vdW_AB`.
//!
//! *Derivation of `switching`.* The first block row `A q + lambda = C x` is the official
//!   stationarity condition with one potential `lambda_A` per atom instead of one per system;
//!   the second, `q = q0 + s L lambda`, lets charge flow from `q0` only along the edges of
//!   the switched graph, with conductance `s l_AB` (a split-charge model with bond hardness
//!   `1/(s l_AB)`). Since `1_g^T L = 0` for every connected component `g` of that graph,
//!   `sum_{A in g} q_A = sum_{A in g} q0_A` exactly, for every `s`. For `s -> inf` with `q`
//!   bounded, `L lambda = (q - q0)/s -> 0`, so `lambda` is constant on every component; on a
//!   connected molecule `lambda = mu 1` and the equations are those of `original` (the error
//!   is `O(1/s)`). The sign matters: with `+s L` the matrix `I + s A L` of the eliminated
//!   system has a zero eigenvalue for some `s l_AB` along a dissociation coordinate (a pole
//!   of the charges); with `-s L`, `K` is a symmetric saddle-point matrix whose `q` block is
//!   positive definite and whose `lambda` block is negative semi-definite, nonsingular for
//!   every geometry.
//!
//! *The switch.* `L = C` alone (no switch) never disconnects: `s c_AB` exceeds 1 up to
//! about 6 `R^vdW` and is never exactly zero, so CH2 + H2 still exchanged charge at 25 Bohr.
//! `sw` is 1 up to [`SWITCH_ON`] `R^vdW` (4: bonds, contacts and hydrogen bonds, up to about
//! 2 `R^vdW`, lie far inside; there `s c_AB >= 1e3` and the switch would not matter anyway)
//! and exactly 0 from [`SWITCH_OFF`] `R^vdW` (8). 8 is the smallest integer at which every
//! coupling that the switch does not remove, `c_AB` in `A` and in `C x` and the CN count in
//! `CN` and `q^loc`, is below `1e-12` for every pair of elements (a test checks the 5356
//! pairs): beyond it the charges of separated fragments are those of the isolated
//! fragments to `1e-12`, in `switching` (with `q0 = Q_f/N_f`, or neutral fragments of a
//! neutral system) and in `fragment` alike. The official couplings themselves are not
//! switched: `switching` differs from `original` by the finite `s` only.
//!
//! Charged systems: without fragment charges `q0 = Q/N`, and a disconnected component gets
//! `N_g Q/N`; exact size consistency of a charged system needs `eeqbc_fragment_charges`.
//!
//! **Solution.** One LU factorization of `K` ([`crate::math::linalg::DenseLu`], `K` is
//! indefinite) and two steps of iterative refinement. The refinement computes the residual
//! of the second block row of `switching` through pair differences,
//! `(s L lambda)_A = sum_B s l_AB (lambda_A - lambda_B)`: the plain product of the factorized
//! rows loses the exact null space of `L`, which costs `eps s |lambda|` in the charges
//! (1e-10 at `s = 1e6`); with the refinement they are accurate to round-off at any `s`.
//! For the same reason `c_AB` is evaluated as `erfc` of the negated argument instead of the
//! program's `1 + erf`, whose cancellation in the tail (relative error 3e-9 at 6 `R^vdW`)
//! `s` turns into noise of the charges inside the switching interval.
//!
//! **Derivatives** (implicit; `a`, `b` Cartesian coordinates):
//! `z_a = K^-1 (r_a - K_a z)`, `z_ab = K^-1 (r_ab - K_ab z - K_a z_b - K_b z_a)`.
//! The gradient never forms `dq/dR`: with `g = dE/dq`, solve `K (u, v) = (g, 0)` once
//! ([`EeqbcSolution::adjoint`]; `K` is symmetric), then `dE/dR_a = (u, v) . (r_a - K_a z)`,
//! which is the partial derivative of
//!
//! `F(R) = u^T C x - u^T A q + s v^T L lambda`
//!
//! at fixed `u, v, q, lambda` ([`EeqbcSolution::gradient`], `O(N^2)` time beyond the
//! factorization, `O(N)` extra memory). `F` is a sum of pair functions
//! `Phi_p(R_AB, w_A, w_B, x_A, x_B)` with `w`, `x` linear in `CN` and `q^loc`, which are
//! pair sums of the count; its first and second partial derivatives come from the closed
//! forms of the pair kernels (`c`, `Gamma` in `(R, w_A, w_B)` as gxtb-rs
//! `screened_coulomb_derivatives`, the count from [`super::cn::count_derivatives`], the
//! switch by hyper-dual numbers). The Hessian contraction is `d^2 F / dR dR - M - M^T` with
//! `M_ab = (u, v) . K_a z_b`, in two forms ([`super::tangent::ChargeForm`]), never `d^2 q / dR^2`:
//!
//! - stored: the Jacobian of the full solution `z` ([`EeqbcSolution::jacobian`], `len(z) x 3N`, one
//!   solve with `3N` right-hand sides) and dense products of `N x 3N` and `3N x 3N` matrices
//!   ([`EeqbcSolution::contract_second`]);
//! - adjoint ([`EeqbcDerivatives`]), without `dq/dR`: one list of pair coefficients, per
//!   displacement (or block of displacements) one solve for the tangent `z_a`
//!   ([`EeqbcDerivatives::along`]) and one for the adjoint of changed weights
//!   ([`EeqbcDerivatives::contract`] after [`EeqbcDerivatives::solve`]); along a block `U` the
//!   Hessian contraction ([`EeqbcDerivatives::second`]) has `M U` from the tangents `z_U` and
//!   `M^T U` as one more right-hand side of that adjoint.
//!
//! Reference: EEQ-BC, Froitzheim, Müller, Hansen, Grimme, J. Chem. Phys. 2025, 162, 214109,
//! doi:10.1063/5.0268978.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Mat, MatRef};

use super::cn::{self, CnKind};
use super::jet::{Jet3, JET};
use super::params::GxtbParams;
use super::scalar::{GxtbScalar, TWO_OVER_SQRT_PI};
use crate::coord::connectivity::BondConnectivity;
use crate::domain::MolecularSystem;
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{HyperDual, Scalar};
use crate::math::linalg::{self, DenseLu};
use crate::parameters::gxtb::AATOAU;
use crate::pes::native::switching::switch_off;

/// Default stiffness `s` of the switching model.
pub const DEFAULT_STIFFNESS: f64 = 1e6;

/// Start of the switch of the capacitance graph, in units of `R^vdW_AB`: bonds, contacts and
/// hydrogen bonds (up to about 2 `R^vdW`) count fully. Up to here `c_AB >= 7e-4
/// sqrt(cap_A cap_B)`, so `s c_AB >= 1e3` at the default stiffness.
pub const SWITCH_ON: f64 = 4.0;

/// End of the switch: pairs beyond `SWITCH_OFF R^vdW_AB` exchange no charge. Beyond it the
/// unswitched couplings (`c_AB`, the CN count) are below `1e-12` for every pair of elements.
pub const SWITCH_OFF: f64 = 8.0;

/// Scale of the covalent radii of the bonds that define the fragments of the first structure
/// (as the connectivity of mopt-rs elsewhere). Atoms of a metal complex whose ligands are
/// farther away end up as fragments of their own and keep their own charge in `fragment`
/// mode: give `eeqbc_fragments` there.
pub const FRAGMENT_BOND_SCALE: f64 = 1.3;

/// `kcnrad` of the charge widths (gxtb-rs `EEQBC_KCNRAD`).
const KCNRAD: f64 = 0.3;
/// Steepness of the bond capacitance (gxtb-rs `EEQBC_KBC`).
const KBC: f64 = 0.75;
/// Exponent of the CN normalization of the widths (gxtb-rs `EEQBC_NORM_EXP`).
const NORM_EXP: f64 = 0.75;
/// Electronegativity of fluorine, the normalization of `EN`.
const EN_NORM: f64 = 3.98;
/// `sqrt(2/pi)`.
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
/// Coincident atoms (Bohr) are skipped, as in gxtb-rs.
const MIN_DISTANCE: f64 = 1e-12;
/// Below this `R^2 s` the screened Coulomb kernel uses its series (gxtb-rs
/// `GAUSSIAN_ERF_SERIES_LIMIT`).
const SERIES_LIMIT: f64 = 0.01;
/// `erf(sqrt x) / (2 sqrt(x/pi)) = sum_k (-x)^k / (k! (2k + 1))` through `x^6` (DLMF 7.6.1).
const ERF_SERIES: [f64; 7] = [
    1.0,
    -1.0 / 3.0,
    1.0 / 10.0,
    -1.0 / 42.0,
    1.0 / 216.0,
    -1.0 / 1320.0,
    1.0 / 9360.0,
];
/// Steps of iterative refinement after every solve.
const REFINEMENTS: usize = 2;

/// The charge model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EeqbcModel {
    /// Size-consistent EEQ-BC with stiffness `s` (default).
    Switching {
        /// The stiffness `s` of the switched block.
        stiffness: f64,
    },
    /// One constraint per fragment.
    Fragment,
    /// The official 2.0.1 model.
    Original,
}

impl Default for EeqbcModel {
    fn default() -> Self {
        Self::Switching {
            stiffness: DEFAULT_STIFFNESS,
        }
    }
}

/// Fragments of the structure (frozen at the first structure, or given).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fragments {
    /// The fragment of every atom (0-based, fragments numbered in the order of their first
    /// atom).
    pub of_atom: Vec<usize>,
    /// Number of fragments.
    pub count: usize,
    /// The integer charge of every fragment, where given.
    pub charges: Option<Vec<i32>>,
}

impl Fragments {
    /// One fragment of all `n` atoms.
    pub fn whole(n: usize) -> Self {
        Self {
            of_atom: vec![0; n],
            count: usize::from(n > 0),
            charges: None,
        }
    }

    /// The connected components of the bonds of `sys` ([`FRAGMENT_BOND_SCALE`]).
    pub fn from_topology(sys: &MolecularSystem) -> Self {
        let bonds = BondConnectivity::from_system(sys, FRAGMENT_BOND_SCALE);
        let n = sys.n_atoms();
        let mut of_atom = vec![usize::MAX; n];
        let mut groups: Vec<Vec<usize>> = bonds
            .fragments
            .iter()
            .map(|f| f.iter().map(|a| a.index()).collect())
            .collect();
        // Atoms the connectivity leaves out (dummy atoms) are fragments of their own.
        let mut seen = vec![false; n];
        for g in &groups {
            for &a in g {
                if a < n {
                    seen[a] = true;
                }
            }
        }
        for (a, s) in seen.iter().enumerate() {
            if !s {
                groups.push(vec![a]);
            }
        }
        groups.retain(|g| !g.is_empty());
        groups.sort_by_key(|g| g.iter().copied().min().unwrap_or(usize::MAX));
        for (f, g) in groups.iter().enumerate() {
            for &a in g {
                if a < n {
                    of_atom[a] = f;
                }
            }
        }
        Self {
            of_atom,
            count: groups.len(),
            charges: None,
        }
    }

    /// Fragments as written in `-calc_opt eeqbc_fragments=...`: fragments separated by `/`
    /// (or `;`), each a list of 1-based atoms and ranges separated by `,` (`1-5,8/6,7,9-12`);
    /// every one of the `n` atoms exactly once.
    pub fn parse(text: &str, n: usize) -> MoptResult<Self> {
        let bad = |why: String| {
            MoptError::config(format!(
                "eeqbc_fragments: {why} (expected fragments separated by '/', each a list of \
                 1-based atoms and ranges such as 1-5,8/6,7,9-12)"
            ))
        };
        let mut of_atom = vec![usize::MAX; n];
        let mut count = 0;
        for part in text.split(['/', ';']).map(str::trim) {
            if part.is_empty() {
                continue;
            }
            for item in part.split(',').map(str::trim) {
                let (lo, hi) = match item.split_once('-') {
                    Some((a, b)) => (a.trim(), b.trim()),
                    None => (item, item),
                };
                let parse = |s: &str| {
                    s.parse::<usize>()
                        .map_err(|_| bad(format!("'{item}' is not an atom or a range")))
                };
                let (lo, hi) = (parse(lo)?, parse(hi)?);
                if lo == 0 || hi < lo || hi > n {
                    return Err(bad(format!("'{item}' is not within atoms 1 to {n}")));
                }
                for (a, f) in of_atom.iter_mut().enumerate().take(hi).skip(lo - 1) {
                    if *f != usize::MAX {
                        return Err(bad(format!("atom {} is in two fragments", a + 1)));
                    }
                    *f = count;
                }
            }
            count += 1;
        }
        if let Some(a) = of_atom.iter().position(|&f| f == usize::MAX) {
            return Err(bad(format!("atom {} is in no fragment", a + 1)));
        }
        Ok(Self {
            of_atom,
            count,
            charges: None,
        })
    }

    /// The same with the fragment charges of `-calc_opt eeqbc_fragment_charges=Q1,Q2,...`,
    /// which must be one integer per fragment summing to `total`.
    pub fn with_charges(mut self, text: &str, total: i32) -> MoptResult<Self> {
        let charges = text
            .split(',')
            .map(str::trim)
            .map(|c| {
                c.parse::<i32>().map_err(|_| {
                    MoptError::config(format!(
                        "eeqbc_fragment_charges: '{c}' is not an integer charge"
                    ))
                })
            })
            .collect::<MoptResult<Vec<i32>>>()?;
        if charges.len() != self.count {
            return Err(MoptError::config(format!(
                "eeqbc_fragment_charges: {} charges for {} fragments",
                charges.len(),
                self.count
            )));
        }
        let sum: i32 = charges.iter().sum();
        if sum != total {
            return Err(MoptError::config(format!(
                "eeqbc_fragment_charges: the fragment charges sum to {sum}, the total charge is \
                 {total}"
            )));
        }
        self.charges = Some(charges);
        Ok(self)
    }

    /// The atoms of fragment `f`.
    pub fn members(&self, f: usize) -> Vec<usize> {
        (0..self.of_atom.len())
            .filter(|&a| self.of_atom[a] == f)
            .collect()
    }

    /// The reference charges `qbar_A` of the local charge and of `q0`: `Q_f / N_f` with
    /// fragment charges, `Q / N` without.
    pub fn reference_charges(&self, total: i32) -> Vec<f64> {
        let n = self.of_atom.len();
        match &self.charges {
            Some(charges) => {
                let mut sizes = vec![0usize; self.count];
                for &f in &self.of_atom {
                    sizes[f] += 1;
                }
                self.of_atom
                    .iter()
                    .map(|&f| f64::from(charges[f]) / sizes[f] as f64)
                    .collect()
            }
            None => vec![f64::from(total) / n.max(1) as f64; n],
        }
    }

    /// Check the fragments against `n` atoms: every atom in one of `count` non-empty
    /// fragments, one charge per fragment where given.
    fn check(&self, n: usize) -> MoptResult<()> {
        if self.of_atom.len() != n {
            return Err(MoptError::config(format!(
                "EEQ-BC: fragments of {} atoms for a structure of {n}",
                self.of_atom.len()
            )));
        }
        let mut sizes = vec![0usize; self.count];
        for &f in &self.of_atom {
            match sizes.get_mut(f) {
                Some(s) => *s += 1,
                None => {
                    return Err(MoptError::config(format!(
                        "EEQ-BC: fragment {} of {} fragments",
                        f + 1,
                        self.count
                    )))
                }
            }
        }
        if let Some(f) = sizes.iter().position(|&s| s == 0) {
            return Err(MoptError::config(format!(
                "EEQ-BC: fragment {} has no atoms",
                f + 1
            )));
        }
        if let Some(charges) = &self.charges {
            if charges.len() != self.count {
                return Err(MoptError::config(format!(
                    "EEQ-BC: {} fragment charges for {} fragments",
                    charges.len(),
                    self.count
                )));
            }
        }
        Ok(())
    }

    /// The charge of every fragment: as given, or the total charge on a single fragment, or
    /// zero on every fragment of a neutral system.
    fn totals(&self, total: i32) -> MoptResult<Vec<f64>> {
        match &self.charges {
            Some(charges) => {
                let sum: i32 = charges.iter().sum();
                if sum != total {
                    return Err(MoptError::config(format!(
                        "EEQ-BC: the fragment charges sum to {sum}, the total charge is {total}"
                    )));
                }
                Ok(charges.iter().map(|&c| f64::from(c)).collect())
            }
            None if self.count == 1 => Ok(vec![f64::from(total)]),
            None if total == 0 => Ok(vec![0.0; self.count]),
            None => Err(MoptError::config(format!(
                "EEQ-BC: {} fragments and total charge {total}: give eeqbc_fragment_charges",
                self.count
            ))),
        }
    }
}

/// The fragments of `of_atom` written as `eeqbc_fragments` reads them (`1-3,5/4,6`).
fn describe(of_atom: &[usize]) -> String {
    let mut order: Vec<usize> = Vec::new();
    for &f in of_atom {
        if !order.contains(&f) {
            order.push(f);
        }
    }
    order
        .iter()
        .map(|&f| {
            let atoms: Vec<usize> = (0..of_atom.len()).filter(|&a| of_atom[a] == f).collect();
            let mut parts: Vec<String> = Vec::new();
            let mut i = 0;
            while i < atoms.len() {
                let mut j = i;
                while j + 1 < atoms.len() && atoms[j + 1] == atoms[j] + 1 {
                    j += 1;
                }
                parts.push(if j > i {
                    format!("{}-{}", atoms[i] + 1, atoms[j] + 1)
                } else {
                    format!("{}", atoms[i] + 1)
                });
                i = j + 1;
            }
            parts.join(",")
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// `of_atom` relabelled in the order of the first atom of every fragment.
fn canonical(of_atom: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = Vec::new();
    of_atom
        .iter()
        .map(|&f| match order.iter().position(|&g| g == f) {
            Some(i) => i,
            None => {
                order.push(f);
                order.len() - 1
            }
        })
        .collect()
}

/// What the charges are made of.
#[derive(Debug, Clone, PartialEq)]
pub struct EeqbcSetup {
    /// The model.
    pub model: EeqbcModel,
    /// The fragments (`fragment` model; fragment charges of the `switching` model).
    pub fragments: Fragments,
}

impl EeqbcSetup {
    /// A note for the run log when the bonds of `sys` group the atoms into other fragments
    /// than the frozen ones of the charge model (`fragment`, or `switching` with fragment
    /// charges); `None` otherwise. The calculator calls it for every structure: the charges
    /// keep the fragments (and fragment charges) of the first structure.
    pub fn topology_note(&self, sys: &MolecularSystem) -> Option<String> {
        let frozen = self.model == EeqbcModel::Fragment || self.fragments.charges.is_some();
        if !frozen || sys.n_atoms() != self.fragments.of_atom.len() {
            return None;
        }
        let now = Fragments::from_topology(sys);
        if canonical(&now.of_atom) == canonical(&self.fragments.of_atom) {
            return None;
        }
        Some(format!(
            "EEQ-BC: the bonds of this structure form the fragments {}, the charge model keeps \
             the fragments {} of the first structure (and their charges)",
            describe(&now.of_atom),
            describe(&self.fragments.of_atom)
        ))
    }

    /// A warning for a charged system that `switching` without fragment charges does not treat
    /// size consistently: its capacitance graph falls apart (groups of atoms that only links
    /// below [`WEAK_LINK`] join), and every group then takes its share of the charge by its
    /// number of atoms (Na+ and water: +0.75 e on the water). `None` otherwise. `solution` is
    /// that of a structure with total charge `total`.
    pub fn separation_warning(&self, solution: &EeqbcSolution, total: i32) -> Option<String> {
        let n = solution.charges.len();
        if total == 0
            || n == 0
            || self.fragments.charges.is_some()
            || !matches!(self.model, EeqbcModel::Switching { .. })
            || solution.matrix.nrows() != 2 * n
        {
            return None;
        }
        // The groups: connected by the off-diagonal elements `s l_AB` of the block `-s L`.
        let mut group: Vec<usize> = vec![usize::MAX; n];
        let mut count = 0;
        for start in 0..n {
            if group[start] != usize::MAX {
                continue;
            }
            group[start] = count;
            let mut stack = vec![start];
            while let Some(a) = stack.pop() {
                for (b, of_b) in group.iter_mut().enumerate() {
                    if *of_b == usize::MAX && solution.matrix[(n + a, n + b)] >= WEAK_LINK {
                        *of_b = count;
                        stack.push(b);
                    }
                }
            }
            count += 1;
        }
        if count < 2 {
            return None;
        }
        let shares: Vec<String> = (0..count)
            .map(|g| {
                let q: f64 = (0..n)
                    .filter(|&a| group[a] == g)
                    .map(|a| solution.charges[a])
                    .sum();
                format!("{q:+.2}")
            })
            .collect();
        Some(format!(
            "EEQ-BC (switching): the system has the charge {total:+} and falls into {count} groups \
             of atoms that exchange no charge at their distance ({}); without fragment charges \
             each takes its share of the charge by its number of atoms when they are apart (now {} \
             e), which is not size consistent (errors of the energy of the order of 1e-2 Eh): give \
             -calc_opt eeqbc_fragments={} eeqbc_fragment_charges=... (one integer per group, their \
             sum {total}), or eeqbc=original (the official model)",
            describe(&group),
            shares.join(" / "),
            describe(&group)
        ))
    }
}

/// Links `s l_AB` of the capacitance graph below this separate the atoms: with 11 (water and
/// Na+ at 18 Bohr) the charges still are those of `original` to 5e-3 e, with 0.3 (20 Bohr) they are
/// off by 0.15 e, and bonds and contacts have 1e5 and more.
pub const WEAK_LINK: f64 = 10.0;

/// `R^vdW_AB` of the bond capacitance: the D3 pair radius as its Angstrom number times the
/// mean `eeqbc_rvdw_scale` (gxtb-rs `eeqbc_vdw_rad_pair`, `eeqbc_pair_rvdw`), used as a
/// length in Bohr.
pub fn pair_vdw_radius(params: &GxtbParams, za: u8, zb: u8) -> f64 {
    let (sa, sb) = (params.eeqbc(za)[8], params.eeqbc(zb)[8]);
    params.d3_pair_radius(za, zb) / AATOAU * 0.5 * (sa + sb)
}

/// `(c, dc/dR, d^2c/dR^2)` of the bond capacitance (gxtb-rs `cpair`, `cpair_deriv`,
/// `cpair_deriv2`). `1 + erf(arg)` is evaluated as `erfc(-arg)`: the same function, without
/// the cancellation of the program's form in the tail (relative error `eps / erfc(-arg)`,
/// 3e-9 at 6 `R^vdW`), which the stiffness `s` of `switching` would amplify into noise of the
/// charges.
fn capacitance(r: f64, rv: f64, cap_a: f64, cap_b: f64) -> [f64; 3] {
    let prefactor = (cap_a * cap_b).sqrt() * 0.5;
    let m = KBC / rv;
    let arg = -KBC * (r - rv) / rv;
    let gauss = TWO_OVER_SQRT_PI * (-arg * arg).exp();
    [
        prefactor * libm::erfc(-arg),
        prefactor * gauss * (-m),
        prefactor * gauss * (-2.0 * arg * m * m),
    ]
}

/// `(sw, sw', sw'')` of the switch of the capacitance graph at `r` for `R^vdW = rv`.
fn switch(r: f64, rv: f64) -> [f64; 3] {
    let y = switch_off(
        HyperDual {
            f0: r,
            f1: 1.0,
            f2: 1.0,
            f12: 0.0,
        },
        SWITCH_ON * rv,
        SWITCH_OFF * rv,
    );
    [y.f0, y.f1, y.f12]
}

/// `g(r, s) = erf(r sqrt s) / r` and `(g, g_r, g_rr, g_s, g_rs, g_ss)` (gxtb-rs
/// `screened_coulomb_value`, `screened_coulomb_derivatives`; the series of `erf(sqrt x)/sqrt x`
/// below [`SERIES_LIMIT`]).
fn screened_coulomb(r: f64, s: f64) -> [f64; 6] {
    let sqrt_s = s.sqrt();
    let x = r * r * s;
    let ex = (-x).exp();
    let (g, g_r, g_rr) = if x < SERIES_LIMIT {
        // f(x) = sum c_k x^k, g = 2/sqrt(pi) sqrt(s) f(x), x = r^2 s.
        let (mut f, mut f1, mut f2) = (0.0, 0.0, 0.0);
        for (k, &c) in (0i32..).zip(ERF_SERIES.iter()) {
            let kf = f64::from(k);
            f += c * x.powi(k);
            if k >= 1 {
                f1 += kf * c * x.powi(k - 1);
            }
            if k >= 2 {
                f2 += kf * (kf - 1.0) * c * x.powi(k - 2);
            }
        }
        let scale = TWO_OVER_SQRT_PI * sqrt_s;
        (
            scale * f,
            2.0 * scale * s * r * f1,
            2.0 * scale * s * (f1 + 2.0 * x * f2),
        )
    } else {
        let erf_w = libm::erf(r * sqrt_s);
        let (inv_r, inv_r2) = (1.0 / r, 1.0 / (r * r));
        (
            erf_w * inv_r,
            TWO_OVER_SQRT_PI * sqrt_s * ex * inv_r - erf_w * inv_r2,
            TWO_OVER_SQRT_PI * sqrt_s * ex * (-2.0 * s - 2.0 * inv_r2)
                + 2.0 * erf_w * inv_r2 * inv_r,
        )
    };
    [
        g,
        g_r,
        g_rr,
        TWO_OVER_SQRT_PI * ex / (2.0 * sqrt_s),
        -TWO_OVER_SQRT_PI * r * sqrt_s * ex,
        -0.5 * TWO_OVER_SQRT_PI * ex * (r * r / sqrt_s + 1.0 / (2.0 * s * sqrt_s)),
    ]
}

/// Element data of one atom.
#[derive(Debug, Clone, Copy)]
struct Atom {
    z: u8,
    chi: f64,
    eta: f64,
    rad: f64,
    kcnchi: f64,
    kqchi: f64,
    cap: f64,
    rcov: f64,
    /// `1 / CNavg^0.75`.
    norm: f64,
    /// `EN / 3.98`.
    en: f64,
}

impl Atom {
    fn of(params: &GxtbParams, z: u8) -> MoptResult<Self> {
        GxtbParams::check_element(z)?;
        let p = params.eeqbc(z);
        Ok(Self {
            z,
            chi: p[0],
            eta: p[1],
            rad: p[2],
            kcnchi: p[3],
            kqchi: p[4],
            cap: p[5],
            rcov: p[6],
            norm: 1.0 / p[7].powf(NORM_EXP),
            en: params.eeqbc_electronegativity(z) / EN_NORM,
        })
    }

    /// The charge width `w` at `cn`.
    fn width(&self, cn: f64) -> f64 {
        self.rad * (1.0 - KCNRAD * cn * self.norm)
    }

    /// `dw/dCN`.
    fn width_slope(&self) -> f64 {
        -self.rad * KCNRAD * self.norm
    }

    /// `(Gamma_AA, dGamma_AA/dw, d^2Gamma_AA/dw^2)` at width `w`.
    fn self_kernel(&self, w: f64) -> [f64; 3] {
        [
            self.eta + SQRT_2_OVER_PI / w,
            -SQRT_2_OVER_PI / (w * w),
            2.0 * SQRT_2_OVER_PI / (w * w * w),
        ]
    }
}

/// The kernels of one pair `A < B` and their derivatives in `R = R_AB` and the widths.
#[derive(Debug, Clone, Copy)]
struct Pair {
    a: usize,
    b: usize,
    r: f64,
    /// `(R_A - R_B) / R`.
    e: [f64; 3],
    /// `d n / dR`, `d^2 n / dR^2` of the CN count.
    n1: f64,
    n2: f64,
    /// `c` and its `R` derivatives.
    c: f64,
    c1: f64,
    c2: f64,
    /// `l = c sw` and its `R` derivatives (zero outside `switching`).
    l: f64,
    l1: f64,
    l2: f64,
    /// `Gamma_AB` and its derivatives in `R`, `w_A` (`a`), `w_B` (`b`).
    g: f64,
    g_r: f64,
    g_rr: f64,
    g_a: f64,
    g_b: f64,
    g_ra: f64,
    g_rb: f64,
    g_aa: f64,
    g_ab: f64,
    g_bb: f64,
}

/// The atoms and positions of one structure.
struct Structure<'a> {
    params: &'a GxtbParams,
    coords: &'a [[f64; 3]],
    atoms: Vec<Atom>,
    /// `s` of `switching`.
    stiffness: Option<f64>,
}

impl<'a> Structure<'a> {
    fn new(
        params: &'a GxtbParams,
        model: EeqbcModel,
        numbers: &[u8],
        coords: &'a [[f64; 3]],
    ) -> MoptResult<Self> {
        if numbers.len() != coords.len() {
            return Err(MoptError::calc(format!(
                "EEQ-BC: {} atomic numbers for {} positions",
                numbers.len(),
                coords.len()
            )));
        }
        let stiffness = match model {
            EeqbcModel::Switching { stiffness } => {
                if !(stiffness.is_finite() && stiffness > 0.0) {
                    return Err(MoptError::config(format!(
                        "EEQ-BC: the stiffness must be positive, got {stiffness}"
                    )));
                }
                Some(stiffness)
            }
            _ => None,
        };
        Ok(Self {
            params,
            coords,
            atoms: numbers
                .iter()
                .map(|&z| Atom::of(params, z))
                .collect::<MoptResult<Vec<_>>>()?,
            stiffness,
        })
    }

    fn n(&self) -> usize {
        self.atoms.len()
    }

    /// `R_AB` and `(R_A - R_B)/R_AB`; `None` for coincident atoms.
    fn geometry(&self, a: usize, b: usize) -> Option<(f64, [f64; 3])> {
        let (xa, xb) = (self.coords[a], self.coords[b]);
        let d = [xa[0] - xb[0], xa[1] - xb[1], xa[2] - xb[2]];
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        (r > MIN_DISTANCE).then(|| (r, [d[0] / r, d[1] / r, d[2] / r]))
    }

    /// `CN` and `q^loc` (gxtb-rs `eeqbc_cn_qloc`; the count of [`cn::count`], so that `CN` is
    /// [`cn::coordination_numbers`] bit for bit).
    fn cn_qloc(&self, qbar: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.n();
        let mut cn = vec![0.0; n];
        let mut qloc = vec![0.0; n];
        for a in 0..n {
            for b in a + 1..n {
                if let Some((r, _)) = self.geometry(a, b) {
                    let (ta, tb) = (&self.atoms[a], &self.atoms[b]);
                    let count = cn::count(CnKind::Eeqbc, r, ta.rcov + tb.rcov);
                    cn[a] += count;
                    cn[b] += count;
                    let den = tb.en - ta.en;
                    qloc[a] += den * count;
                    qloc[b] -= den * count;
                }
            }
        }
        for (q, &bar) in qloc.iter_mut().zip(qbar) {
            *q += bar;
        }
        (cn, qloc)
    }

    /// The kernels of the pair `a < b` at widths `w`.
    fn pair(&self, a: usize, b: usize, w: &[f64]) -> Option<Pair> {
        let (r, e) = self.geometry(a, b)?;
        let (ta, tb) = (&self.atoms[a], &self.atoms[b]);
        let (_, n1, n2) = cn::count_derivatives(CnKind::Eeqbc, r, ta.rcov + tb.rcov);
        let rv = pair_vdw_radius(self.params, ta.z, tb.z);
        let [c, c1, c2] = capacitance(r, rv, ta.cap, tb.cap);
        let [l, l1, l2] = match self.stiffness {
            Some(_) => {
                let [s0, s1, s2] = switch(r, rv);
                [c * s0, c1 * s0 + c * s1, c2 * s0 + 2.0 * c1 * s1 + c * s2]
            }
            None => [0.0; 3],
        };
        let (wa, wb) = (w[a], w[b]);
        let s = 1.0 / (wa * wa + wb * wb);
        let k = screened_coulomb(r, s);
        let (s2, s3) = (s * s, s * s * s);
        let (sa, sb) = (-2.0 * wa * s2, -2.0 * wb * s2);
        let saa = -2.0 * s2 + 8.0 * wa * wa * s3;
        let sbb = -2.0 * s2 + 8.0 * wb * wb * s3;
        let sab = 8.0 * wa * wb * s3;
        Some(Pair {
            a,
            b,
            r,
            e,
            n1,
            n2,
            c,
            c1,
            c2,
            l,
            l1,
            l2,
            g: k[0],
            g_r: k[1],
            g_rr: k[2],
            g_a: k[3] * sa,
            g_b: k[3] * sb,
            g_ra: k[4] * sa,
            g_rb: k[4] * sb,
            g_aa: k[5] * sa * sa + k[3] * saa,
            g_ab: k[5] * sa * sb + k[3] * sab,
            g_bb: k[5] * sb * sb + k[3] * sbb,
        })
    }

    /// The pairs `a < b` (row by row).
    fn pairs<'s>(&'s self, w: &'s [f64]) -> Pairs<'s, 'a> {
        Pairs {
            st: self,
            w,
            a: 0,
            b: 1,
        }
    }
}

/// The pairs `a < b` of a structure, row by row (coincident atoms skipped).
struct Pairs<'s, 'a> {
    st: &'s Structure<'a>,
    w: &'s [f64],
    a: usize,
    b: usize,
}

impl Iterator for Pairs<'_, '_> {
    type Item = Pair;

    fn next(&mut self) -> Option<Pair> {
        let n = self.st.n();
        while self.a < n {
            if self.b >= n {
                self.a += 1;
                self.b = self.a + 1;
                continue;
            }
            let (a, b) = (self.a, self.b);
            self.b += 1;
            if let Some(p) = self.st.pair(a, b, self.w) {
                return Some(p);
            }
        }
        None
    }
}

/// The fixed vectors of `F = u^T C x - u^T A q + s v^T L lambda`.
struct Fixed<'a> {
    u: &'a [f64],
    v: &'a [f64],
    q: &'a [f64],
    lam: &'a [f64],
    x: &'a [f64],
    stiffness: Option<f64>,
}

/// The partial derivatives of the pair function `Phi_p(R, w_A, w_B, x_A, x_B)` of `F`
/// (`x_B` enters as `-x_A`).
#[derive(Debug, Clone, Copy)]
struct PairTerms {
    r: f64,
    rr: f64,
    wa: f64,
    wb: f64,
    xa: f64,
    rwa: f64,
    rwb: f64,
    rxa: f64,
    wawa: f64,
    wbwb: f64,
    wawb: f64,
}

/// `Phi_p = c [ (u_A - u_B)(x_A - x_B) - u_A q_A Gamma_AA - u_B q_B Gamma_BB
/// + Gamma_AB (u_A q_B + u_B q_A) ] + s l (v_A - v_B)(lambda_A - lambda_B)`.
fn pair_terms(p: &Pair, f: &Fixed<'_>, ka: &[f64; 3], kb: &[f64; 3]) -> PairTerms {
    let (a, b) = (p.a, p.b);
    let du = f.u[a] - f.u[b];
    let dx = f.x[a] - f.x[b];
    let sigma = f.u[a] * f.q[b] + f.u[b] * f.q[a];
    let (uqa, uqb) = (f.u[a] * f.q[a], f.u[b] * f.q[b]);
    let bracket = du * dx - uqa * ka[0] - uqb * kb[0] + p.g * sigma;
    let flow = match f.stiffness {
        Some(s) => s * (f.v[a] - f.v[b]) * (f.lam[a] - f.lam[b]),
        None => 0.0,
    };
    let wa = -uqa * ka[1] + p.g_a * sigma;
    let wb = -uqb * kb[1] + p.g_b * sigma;
    PairTerms {
        r: p.c1 * bracket + p.c * p.g_r * sigma + p.l1 * flow,
        rr: p.c2 * bracket + 2.0 * p.c1 * p.g_r * sigma + p.c * p.g_rr * sigma + p.l2 * flow,
        wa: p.c * wa,
        wb: p.c * wb,
        xa: p.c * du,
        rwa: p.c1 * wa + p.c * p.g_ra * sigma,
        rwb: p.c1 * wb + p.c * p.g_rb * sigma,
        rxa: p.c1 * du,
        wawa: p.c * (-uqa * ka[2] + p.g_aa * sigma),
        wbwb: p.c * (-uqb * kb[2] + p.g_bb * sigma),
        wawb: p.c * p.g_ab * sigma,
    }
}

/// `h e^T` into row `row` at the columns of atom `a` and `-h e^T` at those of atom `b`
/// (`h dR_AB/dR`).
fn add_distance_row(m: &mut Mat<f64>, row: usize, h: f64, p: &Pair) {
    for k in 0..3 {
        m[(row, 3 * p.a + k)] += h * p.e[k];
        m[(row, 3 * p.b + k)] -= h * p.e[k];
    }
}

/// The same into column `col` (`h dR_AB/dR` as a column).
fn add_distance_col(m: &mut Mat<f64>, col: usize, h: f64, p: &Pair) {
    for k in 0..3 {
        m[(3 * p.a + k, col)] += h * p.e[k];
        m[(3 * p.b + k, col)] -= h * p.e[k];
    }
}

/// `d2 dR dR^T + d1 d^2R/dRdR` of one pair into the `3N x 3N` matrix `h`.
fn add_pair_block(h: &mut Mat<f64>, p: &Pair, d1: f64, d2: f64) {
    for i in 0..3 {
        for j in 0..3 {
            let delta = if i == j { 1.0 } else { 0.0 };
            // `e_i e_j` in one order, so that the block is symmetric bit for bit.
            let ee = p.e[i.min(j)] * p.e[i.max(j)];
            let v = d2 * ee + d1 / p.r * (delta - ee);
            h[(3 * p.a + i, 3 * p.a + j)] += v;
            h[(3 * p.b + i, 3 * p.b + j)] += v;
            h[(3 * p.a + i, 3 * p.b + j)] -= v;
            h[(3 * p.b + i, 3 * p.a + j)] -= v;
        }
    }
}

/// The rows of `dCN/dR` (`J_t`) and `dq^loc/dR` (`J_l`) of the pair into `N x 3N` matrices.
fn add_count_rows(jt: &mut Mat<f64>, jl: &mut Mat<f64>, p: &Pair, den: f64) {
    if p.n1 == 0.0 {
        return;
    }
    add_distance_row(jt, p.a, p.n1, p);
    add_distance_row(jt, p.b, p.n1, p);
    add_distance_row(jl, p.a, den * p.n1, p);
    add_distance_row(jl, p.b, -den * p.n1, p);
}

/// `m += scale * src`.
fn add_into(m: &mut Mat<f64>, src: MatRef<'_, f64>, scale: f64) {
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            m[(i, j)] += scale * src[(i, j)];
        }
    }
}

/// `m += scale (src + src^T)` (square).
fn add_symmetric(m: &mut Mat<f64>, src: MatRef<'_, f64>, scale: f64) {
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            m[(i, j)] += scale * (src[(i, j)] + src[(j, i)]);
        }
    }
}

/// The rows of `src` scaled by `w` (`diag(w) src`).
fn scale_rows(src: &Mat<f64>, w: &[f64]) -> Mat<f64> {
    Mat::from_fn(src.nrows(), src.ncols(), |i, j| w[i] * src[(i, j)])
}

/// The solved charge equations of one structure, with what their derivatives need.
#[derive(Debug, Clone)]
pub struct EeqbcSolution {
    /// The charges `q` (e), per atom.
    pub charges: Vec<f64>,
    /// The full solution `z` (`N + 1`, `N + F` or `2N` entries).
    pub z: Vec<f64>,
    /// The EEQ-BC CN (for tests).
    pub cn: Vec<f64>,
    /// The local charges `q^loc` (for tests).
    pub local_charges: Vec<f64>,
    /// `K` (symmetric), kept for the adjoint and the Jacobian.
    pub matrix: Mat<f64>,
    model: EeqbcModel,
    numbers: Vec<u8>,
    coords: Vec<[f64; 3]>,
    /// The widths `w`.
    widths: Vec<f64>,
    /// `x = -chi + kcnchi CN + kqchi q^loc`.
    x: Vec<f64>,
    /// The factorization of `K` (`None` without atoms).
    lu: Option<DenseLu>,
}

/// Solve the charge equations of `numbers` at `coords` (Bohr) with total charge `total`.
///
/// Tests: `original` against gxtb-rs's EEQ-BC charges of the nine molecules of
/// `tests/golden/gxtb_intermediates.json` (1e-10); `switching` approaches `original` as `s`
/// grows; `fragment` with one fragment is `original`; size consistency of CH2 + H2 and of an
/// ion pair (separated fragments have the charges of the isolated fragments, 1e-9).
pub fn solve(
    params: &GxtbParams,
    setup: &EeqbcSetup,
    numbers: &[u8],
    coords: &[[f64; 3]],
    total: i32,
) -> MoptResult<EeqbcSolution> {
    let st = Structure::new(params, setup.model, numbers, coords)?;
    let n = st.n();
    let q = f64::from(total);
    // `qbar` per atom and the right-hand sides of the constraint rows.
    let (qbar, constraint) = match setup.model {
        EeqbcModel::Original => (vec![q / n.max(1) as f64; n], vec![q]),
        EeqbcModel::Fragment => {
            setup.fragments.check(n)?;
            let totals = setup.fragments.totals(total)?;
            let mut sizes = vec![0usize; setup.fragments.count];
            for &f in &setup.fragments.of_atom {
                sizes[f] += 1;
            }
            let qbar = setup
                .fragments
                .of_atom
                .iter()
                .map(|&f| totals[f] / sizes[f] as f64)
                .collect();
            (qbar, totals)
        }
        EeqbcModel::Switching { .. } => {
            let q0 = if setup.fragments.charges.is_some() {
                setup.fragments.check(n)?;
                setup.fragments.totals(total)?;
                setup.fragments.reference_charges(total)
            } else {
                vec![q / n.max(1) as f64; n]
            };
            (q0.clone(), q0)
        }
    };
    let (cn, qloc) = st.cn_qloc(&qbar);
    let widths: Vec<f64> = st
        .atoms
        .iter()
        .zip(&cn)
        .map(|(at, &c)| at.width(c))
        .collect();
    let x: Vec<f64> = st
        .atoms
        .iter()
        .zip(cn.iter().zip(&qloc))
        .map(|(at, (&c, &l))| -at.chi + at.kcnchi * c + at.kqchi * l)
        .collect();
    let dim = if n == 0 { 0 } else { n + constraint.len() };
    let mut k = Mat::<f64>::zeros(dim, dim);
    let mut rhs = Mat::<f64>::zeros(dim, 1);
    let mut diag = vec![0.0; n];
    let mut ldiag = vec![0.0; n];
    for p in st.pairs(&widths) {
        let (a, b) = (p.a, p.b);
        k[(a, b)] = -p.c * p.g;
        k[(b, a)] = -p.c * p.g;
        diag[a] += p.c;
        diag[b] += p.c;
        rhs[(a, 0)] += p.c * (x[a] - x[b]);
        rhs[(b, 0)] += p.c * (x[b] - x[a]);
        if let Some(s) = st.stiffness {
            k[(n + a, n + b)] = s * p.l;
            k[(n + b, n + a)] = s * p.l;
            ldiag[a] += p.l;
            ldiag[b] += p.l;
        }
    }
    for (a, at) in st.atoms.iter().enumerate() {
        k[(a, a)] = diag[a] * at.self_kernel(widths[a])[0] + 1.0;
        let row = match setup.model {
            EeqbcModel::Original => n,
            EeqbcModel::Fragment => n + setup.fragments.of_atom[a],
            EeqbcModel::Switching { .. } => n + a,
        };
        k[(a, row)] = 1.0;
        k[(row, a)] = 1.0;
        if let Some(s) = st.stiffness {
            k[(n + a, n + a)] = -s * ldiag[a];
        }
    }
    if n > 0 {
        for (i, &c) in constraint.iter().enumerate() {
            rhs[(n + i, 0)] = c;
        }
    }
    let lu = if n == 0 {
        None
    } else {
        Some(DenseLu::new(k.as_ref())?)
    };
    let mut sol = EeqbcSolution {
        charges: Vec::new(),
        z: Vec::new(),
        cn,
        local_charges: qloc,
        matrix: k,
        model: setup.model,
        numbers: numbers.to_vec(),
        coords: coords.to_vec(),
        widths,
        x,
        lu,
    };
    let z = sol.solve_refined(rhs.as_ref())?;
    sol.z = (0..dim).map(|i| z[(i, 0)]).collect();
    sol.charges = sol.z[..n].to_vec();
    Ok(sol)
}

/// The adjoint of the charge equations for one gradient: `K^T (zeta, eta) = (dE/dq, 0)`.
#[derive(Debug, Clone, PartialEq)]
pub struct EeqbcAdjoint {
    /// `(zeta, eta)`, as long as `z`.
    pub multipliers: Vec<f64>,
}

/// The derivatives of the full solution `z` of `K z = r` along every Cartesian coordinate.
#[derive(Debug, Clone)]
pub struct EeqbcJacobian {
    /// `dz/dR`, `len(z) x 3N` (columns `3a + k`); rows `0..N` are `dq/dR`, the others the
    /// derivatives of the multipliers, which [`EeqbcSolution::contract_second`] needs in
    /// `switching`.
    pub z: Mat<f64>,
    /// The number of atoms `N`.
    pub n_atoms: usize,
}

impl EeqbcJacobian {
    /// The charge Jacobian `dq/dR` (`N x 3N`).
    pub fn charges(&self) -> MatRef<'_, f64> {
        self.z.as_ref().subrows(0, self.n_atoms)
    }
}

/// The first derivatives of the charge equations in one pair distance and what depends on it: the
/// coefficients of `r_a - K_a z` at the solution.
#[derive(Debug, Clone, Copy)]
struct PairSlope {
    a: usize,
    b: usize,
    /// `(R_A - R_B) / R`.
    e: [f64; 3],
    /// `d n / dR` of the CN count and `EN_B - EN_A`.
    n1: f64,
    den: f64,
    /// `d (r - K z)_A / dR`, `_B` at fixed widths and `x`; of the rows of `lambda` (`A`; `B` the
    /// negative).
    row_a: f64,
    row_b: f64,
    flow: f64,
    /// `c` (the rows `A`, `B` change by `+-c (dx_A - dx_B)`).
    c: f64,
    /// The rows change by `-(aa dw_A + ab dw_B)` and `-(ba dw_A + bb dw_B)`.
    aa: f64,
    ab: f64,
    ba: f64,
    bb: f64,
}

/// The derivatives of the solved charge equations along displacements, and their adjoint,
/// without the Jacobian `dz/dR`. Blocks of `m` displacements are `m x 3N` matrices (a
/// displacement per row).
pub struct EeqbcDerivatives<'a> {
    solution: &'a EeqbcSolution,
    structure: Structure<'a>,
    kernels: Vec<[f64; 3]>,
    pairs: Vec<PairSlope>,
    /// `dw/dCN`, `dx/dCN`, `dx/dq^loc` per atom.
    slopes: Vec<f64>,
    kcn: Vec<f64>,
    kq: Vec<f64>,
}

/// The change of the charge equations along a block of displacements (a row per displacement).
#[derive(Debug, Clone)]
pub struct EeqbcAlong {
    /// `dz` (`m x len(z)`; the first `N` columns are the charges).
    pub z: Mat<f64>,
    dw: Mat<f64>,
    dx: Mat<f64>,
}

/// `F = de_dq . q` with its adjoint, for the second derivatives.
pub struct EeqbcSecond {
    adjoint: EeqbcAdjoint,
    /// `dF/dCN`, `dF/dq^loc`.
    dt: Vec<f64>,
    dl: Vec<f64>,
}

/// `d (R_A - R_B) . e` of the rows of `u` (`m x 3N`).
fn distance_change(u: &Mat<f64>, p: (usize, usize), e: &[f64; 3], out: &mut [f64]) {
    out.fill(0.0);
    for (k, f) in e.iter().enumerate() {
        let (ua, ub) = (u.col_as_slice(3 * p.0 + k), u.col_as_slice(3 * p.1 + k));
        for (o, (x, y)) in out.iter_mut().zip(ua.iter().zip(ub)) {
            *o += f * (x - y);
        }
    }
}

/// `m[:, col] += f v`.
fn add_column(m: &mut Mat<f64>, col: usize, f: f64, v: &[f64]) {
    for (o, x) in m.col_as_slice_mut(col).iter_mut().zip(v) {
        *o += f * x;
    }
}

/// `+-f e` into the columns of the atoms of a pair.
fn add_radial(m: &mut Mat<f64>, p: (usize, usize), e: &[f64; 3], f: &[f64]) {
    for (k, x) in e.iter().enumerate() {
        add_column(m, 3 * p.0 + k, *x, f);
        add_column(m, 3 * p.1 + k, -x, f);
    }
}

impl EeqbcDerivatives<'_> {
    fn n(&self) -> usize {
        self.kernels.len()
    }

    /// `(dw, dx)` (`m x N`) along the displacements `u`.
    fn atoms_along(&self, u: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
        let (m, n) = (u.nrows(), self.n());
        let mut dt = Mat::<f64>::zeros(m, n);
        let mut dl = Mat::<f64>::zeros(m, n);
        let mut dr = vec![0.0; m];
        for p in &self.pairs {
            if p.n1 == 0.0 {
                continue;
            }
            distance_change(u, (p.a, p.b), &p.e, &mut dr);
            add_column(&mut dt, p.a, p.n1, &dr);
            add_column(&mut dt, p.b, p.n1, &dr);
            add_column(&mut dl, p.a, p.den * p.n1, &dr);
            add_column(&mut dl, p.b, -p.den * p.n1, &dr);
        }
        (
            Mat::from_fn(m, n, |j, a| self.slopes[a] * dt[(j, a)]),
            Mat::from_fn(m, n, |j, a| {
                self.kcn[a] * dt[(j, a)] + self.kq[a] * dl[(j, a)]
            }),
        )
    }

    /// The adjoint of [`Self::atoms_along`] added to `out` (`m x 3N`): the weights `gw` of the
    /// widths and `gx` of `x`.
    fn atoms_contract(&self, gw: &Mat<f64>, gx: &Mat<f64>, out: &mut Mat<f64>) {
        let m = out.nrows();
        let mut f = vec![0.0; m];
        for p in &self.pairs {
            if p.n1 == 0.0 {
                continue;
            }
            let (sa, sb) = (self.slopes[p.a], self.slopes[p.b]);
            let (wa, wb) = (gw.col_as_slice(p.a), gw.col_as_slice(p.b));
            let (xa, xb) = (gx.col_as_slice(p.a), gx.col_as_slice(p.b));
            let ka = self.kcn[p.a] + p.den * self.kq[p.a];
            let kb = self.kcn[p.b] - p.den * self.kq[p.b];
            for j in 0..m {
                f[j] = p.n1 * (sa * wa[j] + sb * wb[j] + ka * xa[j] + kb * xb[j]);
            }
            add_radial(out, (p.a, p.b), &p.e, &f);
        }
    }

    /// The change of the solution along the displacements `u` (`m x 3N`): one solve.
    ///
    /// Test: against [`EeqbcSolution::jacobian`] (1e-12 relative) in the three models.
    pub fn along(&self, u: &Mat<f64>) -> MoptResult<EeqbcAlong> {
        let (m, n, dim) = (u.nrows(), self.n(), self.solution.z.len());
        let (dw, dx) = self.atoms_along(u);
        let mut rhs = Mat::<f64>::zeros(m, dim);
        let switching = self.structure.stiffness.is_some();
        let mut dr = vec![0.0; m];
        let mut row = vec![0.0; m];
        for p in &self.pairs {
            distance_change(u, (p.a, p.b), &p.e, &mut dr);
            let (wa, wb) = (dw.col_as_slice(p.a), dw.col_as_slice(p.b));
            let (xa, xb) = (dx.col_as_slice(p.a), dx.col_as_slice(p.b));
            for j in 0..m {
                row[j] = p.row_a * dr[j] + p.c * (xa[j] - xb[j]) - p.aa * wa[j] - p.ab * wb[j];
            }
            add_column(&mut rhs, p.a, 1.0, &row);
            for j in 0..m {
                row[j] = p.row_b * dr[j] + p.c * (xb[j] - xa[j]) - p.ba * wa[j] - p.bb * wb[j];
            }
            add_column(&mut rhs, p.b, 1.0, &row);
            if switching {
                add_column(&mut rhs, n + p.a, p.flow, &dr);
                add_column(&mut rhs, n + p.b, -p.flow, &dr);
            }
        }
        Ok(EeqbcAlong {
            z: self.solve(&rhs)?,
            dw,
            dx,
        })
    }

    /// `K^-1` of the rows of `rhs` (`m x len(z)`).
    pub fn solve(&self, rhs: &Mat<f64>) -> MoptResult<Mat<f64>> {
        let x = self
            .solution
            .solve_refined(rhs.transpose().to_owned().as_ref())?;
        Ok(x.transpose().to_owned())
    }

    /// `sum_i multipliers_i (r_a - K_a z)_i` for the rows of `multipliers` (`m x len(z)`), `m x
    /// 3N`: with `multipliers = K^-1 (g, 0)` the gradient of `g . q(R)`.
    ///
    /// Test: the adjoint of [`Self::along`]; with one row [`EeqbcSolution::gradient`].
    pub fn contract(&self, multipliers: &Mat<f64>) -> Mat<f64> {
        let (m, n) = (multipliers.nrows(), self.n());
        let mut out = Mat::<f64>::zeros(m, 3 * n);
        let mut gw = Mat::<f64>::zeros(m, n);
        let mut gx = Mat::<f64>::zeros(m, n);
        let switching = self.structure.stiffness.is_some();
        let mut f = vec![0.0; m];
        for p in &self.pairs {
            let (ua, ub) = (multipliers.col_as_slice(p.a), multipliers.col_as_slice(p.b));
            for j in 0..m {
                f[j] = p.row_a * ua[j] + p.row_b * ub[j];
            }
            if switching {
                let (va, vb) = (
                    multipliers.col_as_slice(n + p.a),
                    multipliers.col_as_slice(n + p.b),
                );
                for j in 0..m {
                    f[j] += p.flow * (va[j] - vb[j]);
                }
            }
            add_radial(&mut out, (p.a, p.b), &p.e, &f);
            add_column(&mut gw, p.a, -p.aa, ua);
            add_column(&mut gw, p.a, -p.ba, ub);
            add_column(&mut gw, p.b, -p.ab, ua);
            add_column(&mut gw, p.b, -p.bb, ub);
            add_column(&mut gx, p.a, p.c, ua);
            add_column(&mut gx, p.a, -p.c, ub);
            add_column(&mut gx, p.b, -p.c, ua);
            add_column(&mut gx, p.b, p.c, ub);
        }
        self.atoms_contract(&gw, &gx, &mut out);
        out
    }

    /// `F = de_dq . q` with its adjoint solution.
    pub fn second_of(&self, de_dq: &[f64]) -> MoptResult<EeqbcSecond> {
        let adjoint = self.solution.adjoint(de_dq)?;
        let f = self.solution.fixed(&adjoint.multipliers);
        let (dt, dl) = self.solution.atom_terms(&self.structure, &f, &self.kernels);
        Ok(EeqbcSecond { adjoint, dt, dl })
    }

    /// `(d^2F/dRdR - M) u` for the rows of `u` (`m x 3N`), `along` their [`Self::along`], and the
    /// right-hand sides `y` (`m x len(z)`) of the rest: `sum_A (dE/dq_A) d^2 q_A / dR dR u` is the
    /// first minus [`Self::contract`] of `K^-1 y` (the two are apart so that the caller solves
    /// once, together with other weights of the charges).
    ///
    /// Test: against [`EeqbcSolution::contract_second`] (1e-12 relative) in the three models.
    pub fn second(
        &self,
        f: &EeqbcSecond,
        u: &Mat<f64>,
        along: &EeqbcAlong,
    ) -> (Mat<f64>, Mat<f64>) {
        let (m, n, dim) = (u.nrows(), self.n(), self.solution.z.len());
        let st = &self.structure;
        let fixed = self.solution.fixed(&f.adjoint.multipliers);
        let mut out = Mat::<f64>::zeros(m, 3 * n);
        let mut y = Mat::<f64>::zeros(m, dim);
        let mut gw = Mat::<f64>::zeros(m, n);
        let mut gx = Mat::<f64>::zeros(m, n);
        let mut dr = vec![0.0; m];
        let mut v = vec![0.0; m];
        let w = fixed.u;
        for p in st.pairs(&self.solution.widths) {
            let (a, b) = (p.a, p.b);
            let (ka, kb) = (&self.kernels[a], &self.kernels[b]);
            let t = pair_terms(&p, &fixed, ka, kb);
            let den = st.atoms[b].en - st.atoms[a].en;
            let kappa = f.dt[a] + f.dt[b] + den * (f.dl[a] - f.dl[b]);
            let (d1, d2) = ((t.r + p.n1 * kappa) / p.r, t.rr + p.n2 * kappa);
            let ap = p.c1 * p.g + p.c * p.g_r;
            let (ca, cb) = (
                p.c1 * ka[0] * w[a] - ap * w[b],
                p.c1 * kb[0] * w[b] - ap * w[a],
            );
            let (vaa, vab) = (p.c * (ka[1] * w[a] - p.g_a * w[b]), -p.c * p.g_a * w[a]);
            let (vbb, vba) = (p.c * (kb[1] * w[b] - p.g_b * w[a]), -p.c * p.g_b * w[b]);
            distance_change(u, (a, b), &p.e, &mut dr);
            let (wa, wb) = (along.dw.col_as_slice(a), along.dw.col_as_slice(b));
            let (xa, xb) = (along.dx.col_as_slice(a), along.dx.col_as_slice(b));
            let (za, zb) = (along.z.col_as_slice(a), along.z.col_as_slice(b));
            for j in 0..m {
                v[j] = (d2 - d1) * dr[j] + t.rwa * wa[j] + t.rwb * wb[j] + t.rxa * (xa[j] - xb[j])
                    - ca * za[j]
                    - cb * zb[j];
            }
            if let Some(s) = st.stiffness {
                let cs = -s * p.l1 * (fixed.v[a] - fixed.v[b]);
                let (la, lb) = (along.z.col_as_slice(n + a), along.z.col_as_slice(n + b));
                for j in 0..m {
                    v[j] -= cs * (la[j] - lb[j]);
                }
                add_column(&mut y, n + a, cs, &dr);
                add_column(&mut y, n + b, -cs, &dr);
            }
            add_radial(&mut out, (a, b), &p.e, &v);
            for k in 0..3 {
                for j in 0..m {
                    v[j] = u[(j, 3 * a + k)] - u[(j, 3 * b + k)];
                }
                add_column(&mut out, 3 * a + k, d1, &v);
                add_column(&mut out, 3 * b + k, -d1, &v);
            }
            for j in 0..m {
                v[j] = t.rwa * dr[j] + t.wawa * wa[j] + t.wawb * wb[j] - vaa * za[j] - vab * zb[j];
            }
            add_column(&mut gw, a, 1.0, &v);
            for j in 0..m {
                v[j] = t.rwb * dr[j] + t.wbwb * wb[j] + t.wawb * wa[j] - vbb * zb[j] - vba * za[j];
            }
            add_column(&mut gw, b, 1.0, &v);
            add_column(&mut gx, a, t.rxa, &dr);
            add_column(&mut gx, b, -t.rxa, &dr);
            for j in 0..m {
                v[j] = ca * dr[j] + vaa * wa[j] + vba * wb[j];
            }
            add_column(&mut y, a, 1.0, &v);
            for j in 0..m {
                v[j] = cb * dr[j] + vab * wa[j] + vbb * wb[j];
            }
            add_column(&mut y, b, 1.0, &v);
        }
        self.atoms_contract(&gw, &gx, &mut out);
        (out, y)
    }
}

impl EeqbcSolution {
    /// The derivatives along displacements and their adjoint ([`EeqbcDerivatives`]).
    pub fn derivatives<'a>(
        &'a self,
        params: &'a GxtbParams,
        setup: &EeqbcSetup,
        numbers: &[u8],
        coords: &'a [[f64; 3]],
    ) -> MoptResult<EeqbcDerivatives<'a>> {
        let structure = self.structure(params, setup, numbers, coords)?;
        let kernels = self.self_kernels(&structure);
        let (q, lam) = self.z.split_at(structure.n());
        let pairs = structure
            .pairs(&self.widths)
            .map(|p| {
                let (a, b) = (p.a, p.b);
                let (ka, kb) = (&kernels[a], &kernels[b]);
                let ap = p.c1 * p.g + p.c * p.g_r;
                let dx = self.x[a] - self.x[b];
                PairSlope {
                    a,
                    b,
                    e: p.e,
                    n1: p.n1,
                    den: structure.atoms[b].en - structure.atoms[a].en,
                    row_a: p.c1 * dx - (p.c1 * ka[0] * q[a] - ap * q[b]),
                    row_b: -p.c1 * dx - (p.c1 * kb[0] * q[b] - ap * q[a]),
                    flow: structure
                        .stiffness
                        .map_or(0.0, |s| s * p.l1 * (lam[a] - lam[b])),
                    c: p.c,
                    aa: p.c * (ka[1] * q[a] - p.g_a * q[b]),
                    ab: -p.c * p.g_b * q[b],
                    ba: -p.c * p.g_a * q[a],
                    bb: p.c * (kb[1] * q[b] - p.g_b * q[a]),
                }
            })
            .collect();
        Ok(EeqbcDerivatives {
            solution: self,
            slopes: structure.atoms.iter().map(Atom::width_slope).collect(),
            kcn: structure.atoms.iter().map(|at| at.kcnchi).collect(),
            kq: structure.atoms.iter().map(|at| at.kqchi).collect(),
            structure,
            kernels,
            pairs,
        })
    }

    fn n_atoms(&self) -> usize {
        self.numbers.len()
    }

    fn stiffness(&self) -> Option<f64> {
        match self.model {
            EeqbcModel::Switching { stiffness } => Some(stiffness),
            _ => None,
        }
    }

    /// `K z` for the columns of `z`; the second block row of `switching` through pair
    /// differences, `z_q - sum_B s l_AB (z_lambda,A - z_lambda,B)`, which keeps the null
    /// space of `L` exact.
    fn apply(&self, z: MatRef<'_, f64>) -> Mat<f64> {
        let n = self.n_atoms();
        if self.stiffness().is_none() || n == 0 {
            return linalg::mul(self.matrix.as_ref(), z);
        }
        let top = linalg::mul(self.matrix.as_ref().subrows(0, n), z);
        let mut out = Mat::<f64>::zeros(z.nrows(), z.ncols());
        for col in 0..z.ncols() {
            for a in 0..n {
                out[(a, col)] = top[(a, col)];
                let own = z[(n + a, col)];
                let mut acc = z[(a, col)];
                for b in 0..n {
                    let kab = self.matrix[(n + a, n + b)];
                    if b != a && kab != 0.0 {
                        acc += kab * (z[(n + b, col)] - own);
                    }
                }
                out[(n + a, col)] = acc;
            }
        }
        out
    }

    /// `K^-1 rhs` with [`REFINEMENTS`] steps of iterative refinement.
    fn solve_refined(&self, rhs: MatRef<'_, f64>) -> MoptResult<Mat<f64>> {
        let Some(lu) = &self.lu else {
            return Ok(Mat::zeros(rhs.nrows(), rhs.ncols()));
        };
        let mut x = lu.solve(rhs);
        for _ in 0..REFINEMENTS {
            let kx = self.apply(x.as_ref());
            let res = Mat::from_fn(rhs.nrows(), rhs.ncols(), |i, j| rhs[(i, j)] - kx[(i, j)]);
            let dx = lu.solve(res.as_ref());
            add_into(&mut x, dx.as_ref(), 1.0);
        }
        for j in 0..x.ncols() {
            for i in 0..x.nrows() {
                if !x[(i, j)].is_finite() {
                    return Err(MoptError::calc(
                        "EEQ-BC: the charge equations have no finite solution (singular matrix)",
                    ));
                }
            }
        }
        Ok(x)
    }

    /// The structure of a derivative call, checked against the solved one.
    fn structure<'a>(
        &self,
        params: &'a GxtbParams,
        setup: &EeqbcSetup,
        numbers: &[u8],
        coords: &'a [[f64; 3]],
    ) -> MoptResult<Structure<'a>> {
        if setup.model != self.model
            || numbers != self.numbers.as_slice()
            || coords != self.coords.as_slice()
        {
            return Err(MoptError::calc(
                "EEQ-BC: the derivatives are asked for another structure or model than the \
                 solved one",
            ));
        }
        Structure::new(params, self.model, numbers, coords)
    }

    fn check_adjoint(&self, adjoint: &EeqbcAdjoint) -> MoptResult<()> {
        if adjoint.multipliers.len() != self.z.len() {
            return Err(MoptError::calc(format!(
                "EEQ-BC: an adjoint of {} entries for a solution of {}",
                adjoint.multipliers.len(),
                self.z.len()
            )));
        }
        Ok(())
    }

    fn fixed<'a>(&'a self, multipliers: &'a [f64]) -> Fixed<'a> {
        let n = self.n_atoms();
        let (u, v) = multipliers.split_at(n);
        let (q, lam) = self.z.split_at(n);
        Fixed {
            u,
            v,
            q,
            lam,
            x: &self.x,
            stiffness: self.stiffness(),
        }
    }

    fn self_kernels(&self, st: &Structure<'_>) -> Vec<[f64; 3]> {
        st.atoms
            .iter()
            .zip(&self.widths)
            .map(|(at, &w)| at.self_kernel(w))
            .collect()
    }

    /// `dF/dCN_A` and `dF/dq^loc_A` at fixed pair distances.
    fn atom_terms(
        &self,
        st: &Structure<'_>,
        f: &Fixed<'_>,
        kernels: &[[f64; 3]],
    ) -> (Vec<f64>, Vec<f64>) {
        let n = st.n();
        let (mut fw, mut fx) = (vec![0.0; n], vec![0.0; n]);
        for p in st.pairs(&self.widths) {
            let t = pair_terms(&p, f, &kernels[p.a], &kernels[p.b]);
            fw[p.a] += t.wa;
            fw[p.b] += t.wb;
            fx[p.a] += t.xa;
            fx[p.b] -= t.xa;
        }
        let dt = st
            .atoms
            .iter()
            .zip(fw.iter().zip(&fx))
            .map(|(at, (&w, &x))| at.width_slope() * w + at.kcnchi * x)
            .collect();
        let dl = st
            .atoms
            .iter()
            .zip(&fx)
            .map(|(at, &x)| at.kqchi * x)
            .collect();
        (dt, dl)
    }

    /// Solve the adjoint equations for the charge derivative `de_dq` (one per atom).
    pub fn adjoint(&self, de_dq: &[f64]) -> MoptResult<EeqbcAdjoint> {
        let n = self.n_atoms();
        if de_dq.len() != n {
            return Err(MoptError::calc(format!(
                "EEQ-BC: {} charge derivatives for {n} atoms",
                de_dq.len()
            )));
        }
        let mut rhs = Mat::<f64>::zeros(self.z.len(), 1);
        for (a, &g) in de_dq.iter().enumerate() {
            rhs[(a, 0)] = g;
        }
        let y = self.solve_refined(rhs.as_ref())?;
        Ok(EeqbcAdjoint {
            multipliers: (0..self.z.len()).map(|i| y[(i, 0)]).collect(),
        })
    }

    /// `dE/dR_a = multipliers . (r_a - K_a z)`, per atom, summed pair by pair: the partial
    /// gradient of `F = u^T C x - u^T A q + s v^T L lambda` at fixed vectors, in two passes
    /// over the pairs (`dF/dCN`, `dF/dq^loc`, then the pair derivatives).
    ///
    /// Test: against central differences of `de_dq . q(R)` with fixed `de_dq` in all three
    /// models (1e-7), also inside the switching interval.
    pub fn gradient(
        &self,
        params: &GxtbParams,
        setup: &EeqbcSetup,
        numbers: &[u8],
        coords: &[[f64; 3]],
        adjoint: &EeqbcAdjoint,
    ) -> MoptResult<Vec<[f64; 3]>> {
        let st = self.structure(params, setup, numbers, coords)?;
        self.check_adjoint(adjoint)?;
        let n = st.n();
        let f = self.fixed(&adjoint.multipliers);
        let kernels = self.self_kernels(&st);
        let (dt, dl) = self.atom_terms(&st, &f, &kernels);
        let mut grad = vec![[0.0; 3]; n];
        for p in st.pairs(&self.widths) {
            let (a, b) = (p.a, p.b);
            let t = pair_terms(&p, &f, &kernels[a], &kernels[b]);
            let kappa = dt[a] + dt[b] + (st.atoms[b].en - st.atoms[a].en) * (dl[a] - dl[b]);
            let d1 = t.r + p.n1 * kappa;
            for (k, e) in p.e.iter().enumerate() {
                grad[a][k] += d1 * e;
                grad[b][k] -= d1 * e;
            }
        }
        Ok(grad)
    }

    /// The Jacobian `dz/dR` of the full solution, `len(z) x 3N` (columns `3a + k`): one solve
    /// with the `3N` right-hand sides `r_a - K_a z`, built as
    /// `P + [C J_x - Y J_w; 0]` (`P` the pair-distance terms, `J_x`, `J_w` the `N x 3N`
    /// Jacobians of `x` and `w`, `Y_iA = d(A q)_i / dw_A`). For the Hessian only.
    ///
    /// Test: against central differences of `z` in all three models (1e-7), and of the
    /// charges against gxtb-rs's finite differences.
    pub fn jacobian(
        &self,
        params: &GxtbParams,
        setup: &EeqbcSetup,
        numbers: &[u8],
        coords: &[[f64; 3]],
    ) -> MoptResult<EeqbcJacobian> {
        let st = self.structure(params, setup, numbers, coords)?;
        let n = st.n();
        let dim = self.z.len();
        let (q, lam) = self.z.split_at(n);
        let kernels = self.self_kernels(&st);
        let mut rhs = Mat::<f64>::zeros(dim, 3 * n);
        let mut jt = Mat::<f64>::zeros(n, 3 * n);
        let mut jl = Mat::<f64>::zeros(n, 3 * n);
        let mut cmat = Mat::<f64>::zeros(n, n);
        let mut ymat = Mat::<f64>::zeros(n, n);
        for p in st.pairs(&self.widths) {
            let (a, b) = (p.a, p.b);
            add_count_rows(&mut jt, &mut jl, &p, st.atoms[b].en - st.atoms[a].en);
            let (ka, kb) = (&kernels[a], &kernels[b]);
            let ap = p.c1 * p.g + p.c * p.g_r;
            let dx = self.x[a] - self.x[b];
            add_distance_row(
                &mut rhs,
                a,
                p.c1 * dx - (p.c1 * ka[0] * q[a] - ap * q[b]),
                &p,
            );
            add_distance_row(
                &mut rhs,
                b,
                -p.c1 * dx - (p.c1 * kb[0] * q[b] - ap * q[a]),
                &p,
            );
            if let Some(s) = st.stiffness {
                let h = s * p.l1 * (lam[a] - lam[b]);
                add_distance_row(&mut rhs, n + a, h, &p);
                add_distance_row(&mut rhs, n + b, -h, &p);
            }
            cmat[(a, b)] -= p.c;
            cmat[(b, a)] -= p.c;
            cmat[(a, a)] += p.c;
            cmat[(b, b)] += p.c;
            ymat[(a, a)] += p.c * (ka[1] * q[a] - p.g_a * q[b]);
            ymat[(b, a)] -= p.c * p.g_a * q[a];
            ymat[(b, b)] += p.c * (kb[1] * q[b] - p.g_b * q[a]);
            ymat[(a, b)] -= p.c * p.g_b * q[b];
        }
        let slopes: Vec<f64> = st.atoms.iter().map(Atom::width_slope).collect();
        let kcn: Vec<f64> = st.atoms.iter().map(|at| at.kcnchi).collect();
        let kq: Vec<f64> = st.atoms.iter().map(|at| at.kqchi).collect();
        let jw = scale_rows(&jt, &slopes);
        let mut jx = scale_rows(&jt, &kcn);
        add_into(&mut jx, scale_rows(&jl, &kq).as_ref(), 1.0);
        let cx = linalg::mul(cmat.as_ref(), jx.as_ref());
        let yw = linalg::mul(ymat.as_ref(), jw.as_ref());
        for j in 0..3 * n {
            for i in 0..n {
                rhs[(i, j)] += cx[(i, j)] - yw[(i, j)];
            }
        }
        Ok(EeqbcJacobian {
            z: self.solve_refined(rhs.as_ref())?,
            n_atoms: n,
        })
    }

    /// `sum_A (dE/dq_A) d^2 q_A / dR_a dR_b`, `3N x 3N`, from the adjoint and the Jacobian
    /// of the full solution: `multipliers . (r_ab - K_ab z - K_a z_b - K_b z_a)`, that is
    /// `d^2F/dRdR - M - M^T` with `M_ab = multipliers . K_a z_b`. Symmetric.
    ///
    /// `d^2F/dRdR = sum_p [D2_p dR dR^T + D1_p d^2R] + Q J_y + (Q J_y)^T + J_w^T G J_w`, with
    /// `D1 = Phi_R + n' kappa`, `D2 = Phi_RR + n'' kappa`, `kappa_p` the CN and local-charge
    /// sensitivities of `F`, `Q` the mixed `(R, w)` and `(R, x)` derivatives of the pair
    /// functions, `G` their `(w, w)` Hessian; `M = W Z + J_w^T V Z_q` (`W` the pair-distance
    /// part of `K_a`, `V_AB = multipliers . dA/dw_A` row by row).
    ///
    /// Test: against central differences of [`Self::gradient`] at fixed `de_dq` (1e-6) in all
    /// three models, also inside the switching interval.
    pub fn contract_second(
        &self,
        params: &GxtbParams,
        setup: &EeqbcSetup,
        numbers: &[u8],
        coords: &[[f64; 3]],
        adjoint: &EeqbcAdjoint,
        jacobian: &EeqbcJacobian,
    ) -> MoptResult<Mat<f64>> {
        let st = self.structure(params, setup, numbers, coords)?;
        self.check_adjoint(adjoint)?;
        let n = st.n();
        let dim = self.z.len();
        if jacobian.z.nrows() != dim || jacobian.z.ncols() != 3 * n || jacobian.n_atoms != n {
            return Err(MoptError::calc(format!(
                "EEQ-BC: a Jacobian of {} x {} for a solution of {dim} entries and {n} atoms",
                jacobian.z.nrows(),
                jacobian.z.ncols()
            )));
        }
        let f = self.fixed(&adjoint.multipliers);
        let kernels = self.self_kernels(&st);
        let (dt, dl) = self.atom_terms(&st, &f, &kernels);
        let mut h = Mat::<f64>::zeros(3 * n, 3 * n);
        let mut jt = Mat::<f64>::zeros(n, 3 * n);
        let mut jl = Mat::<f64>::zeros(n, 3 * n);
        let mut qw = Mat::<f64>::zeros(3 * n, n);
        let mut qx = Mat::<f64>::zeros(3 * n, n);
        let mut gmat = Mat::<f64>::zeros(n, n);
        let mut wmat = Mat::<f64>::zeros(3 * n, dim);
        let mut vmat = Mat::<f64>::zeros(n, n);
        let u = f.u;
        for p in st.pairs(&self.widths) {
            let (a, b) = (p.a, p.b);
            let den = st.atoms[b].en - st.atoms[a].en;
            add_count_rows(&mut jt, &mut jl, &p, den);
            let (ka, kb) = (&kernels[a], &kernels[b]);
            let t = pair_terms(&p, &f, ka, kb);
            let kappa = dt[a] + dt[b] + den * (dl[a] - dl[b]);
            add_pair_block(&mut h, &p, t.r + p.n1 * kappa, t.rr + p.n2 * kappa);
            add_distance_col(&mut qw, a, t.rwa, &p);
            add_distance_col(&mut qw, b, t.rwb, &p);
            add_distance_col(&mut qx, a, t.rxa, &p);
            add_distance_col(&mut qx, b, -t.rxa, &p);
            gmat[(a, a)] += t.wawa;
            gmat[(b, b)] += t.wbwb;
            gmat[(a, b)] += t.wawb;
            gmat[(b, a)] += t.wawb;
            // `multipliers . K_a w` = `u^T A_a w_q - s v^T L_a w_lambda`.
            let ap = p.c1 * p.g + p.c * p.g_r;
            for (col, coef) in [
                (a, p.c1 * ka[0] * u[a] - ap * u[b]),
                (b, p.c1 * kb[0] * u[b] - ap * u[a]),
            ] {
                add_distance_col(&mut wmat, col, coef, &p);
            }
            if let Some(s) = st.stiffness {
                let coef = -s * p.l1 * (f.v[a] - f.v[b]);
                add_distance_col(&mut wmat, n + a, coef, &p);
                add_distance_col(&mut wmat, n + b, -coef, &p);
            }
            vmat[(a, a)] += p.c * (ka[1] * u[a] - p.g_a * u[b]);
            vmat[(a, b)] -= p.c * p.g_a * u[a];
            vmat[(b, b)] += p.c * (kb[1] * u[b] - p.g_b * u[a]);
            vmat[(b, a)] -= p.c * p.g_b * u[b];
        }
        let slopes: Vec<f64> = st.atoms.iter().map(Atom::width_slope).collect();
        let kcn: Vec<f64> = st.atoms.iter().map(|at| at.kcnchi).collect();
        let kq: Vec<f64> = st.atoms.iter().map(|at| at.kqchi).collect();
        let jw = scale_rows(&jt, &slopes);
        let mut jx = scale_rows(&jt, &kcn);
        add_into(&mut jx, scale_rows(&jl, &kq).as_ref(), 1.0);
        // Q J_y + (Q J_y)^T.
        let mut mixed = linalg::mul(qw.as_ref(), jw.as_ref());
        add_into(
            &mut mixed,
            linalg::mul(qx.as_ref(), jx.as_ref()).as_ref(),
            1.0,
        );
        add_symmetric(&mut h, mixed.as_ref(), 1.0);
        // J_w^T G J_w.
        let gw = linalg::mul(gmat.as_ref(), jw.as_ref());
        add_into(
            &mut h,
            linalg::mul(jw.as_ref().transpose(), gw.as_ref()).as_ref(),
            1.0,
        );
        // M = W Z + J_w^T (V Z_q).
        let mut m = linalg::mul(wmat.as_ref(), jacobian.z.as_ref());
        let vz = linalg::mul(vmat.as_ref(), jacobian.charges());
        add_into(
            &mut m,
            linalg::mul(jw.as_ref().transpose(), vz.as_ref()).as_ref(),
            1.0,
        );
        add_symmetric(&mut h, m.as_ref(), -1.0);
        for j in 0..3 * n {
            for i in 0..j {
                let v = 0.5 * (h[(i, j)] + h[(j, i)]);
                h[(i, j)] = v;
                h[(j, i)] = v;
            }
        }
        Ok(h)
    }

    /// The charges at positions that are jets of order three around the solved structure
    /// (the third derivatives): `K z = r` order by order, `z_S = K_0^-1 (r - K z)_S` with the
    /// lower orders of `z` known (the value is the solution itself).
    ///
    /// Test: the second-order coefficients against [`Self::contract_second`], the third-order
    /// ones against differences of them.
    pub fn charges_along(
        &self,
        params: &GxtbParams,
        setup: &EeqbcSetup,
        coords: &[[Jet3; 3]],
    ) -> MoptResult<Vec<Jet3>> {
        let real: Vec<[f64; 3]> = coords.iter().map(|x| x.map(Scalar::val)).collect();
        let st = self.structure(params, setup, &self.numbers, &real)?;
        let n = st.n();
        let c = Jet3::from_f64;
        let pairs: Vec<(usize, usize, Jet3)> = (0..n)
            .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
            .filter(|&(a, b)| st.geometry(a, b).is_some())
            .map(|(a, b)| {
                let d: [Jet3; 3] = std::array::from_fn(|k| coords[a][k] - coords[b][k]);
                (a, b, (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
            })
            .collect();
        let mut cn = vec![c(0.0); n];
        let mut qloc = vec![c(0.0); n];
        for &(a, b, r) in &pairs {
            let (ta, tb) = (&st.atoms[a], &st.atoms[b]);
            let count = cn::count(CnKind::Eeqbc, r, ta.rcov + tb.rcov);
            cn[a] += count;
            cn[b] += count;
            let den = c(tb.en - ta.en);
            qloc[a] += den * count;
            qloc[b] -= den * count;
        }
        let mut width = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n);
        for (a, at) in st.atoms.iter().enumerate() {
            let mut w = c(at.width_slope()) * cn[a];
            w.0[0] = self.widths[a];
            let mut y = c(at.kcnchi) * cn[a] + c(at.kqchi) * qloc[a];
            y.0[0] = self.x[a];
            width.push(w);
            x.push(y);
        }
        // (a, b, c_AB, c_AB Gamma_AB, s c_AB sw).
        let kernels: Vec<(usize, usize, Jet3, Jet3, Jet3)> = pairs
            .iter()
            .map(|&(a, b, r)| {
                let (ta, tb) = (&st.atoms[a], &st.atoms[b]);
                let rv = pair_vdw_radius(params, ta.z, tb.z);
                let cap = c((ta.cap * tb.cap).sqrt() * 0.5) * ((r - c(rv)) * c(KBC / rv)).erfc();
                let s = c(1.0) / (width[a] * width[a] + width[b] * width[b]);
                let root = s.sqrt();
                let arg = r * r * s;
                let g = if arg.val() < SERIES_LIMIT {
                    let mut f = c(0.0);
                    for (k, &ck) in (0i32..).zip(ERF_SERIES.iter()) {
                        f += c(ck) * arg.powi(k);
                    }
                    c(TWO_OVER_SQRT_PI) * root * f
                } else {
                    (r * root).erf() / r
                };
                let flow = match st.stiffness {
                    Some(s) => c(s) * cap * switch_off(r, SWITCH_ON * rv, SWITCH_OFF * rv),
                    None => c(0.0),
                };
                (a, b, cap, cap * g, flow)
            })
            .collect();
        let selfs: Vec<Jet3> = st
            .atoms
            .iter()
            .zip(&width)
            .map(|(at, &w)| c(at.eta) + c(SQRT_2_OVER_PI) / w)
            .collect();
        let dim = self.z.len();
        let mut z: Vec<Jet3> = self.z.iter().map(|&v| c(v)).collect();
        for order in 1..=3 {
            // The residual r - K z of the first block (and the second in `switching`; the
            // constraints are constant and linear).
            let mut res = vec![c(0.0); dim];
            for &(a, b, cap, cg, flow) in &kernels {
                let dx = x[a] - x[b];
                res[a] += cap * (dx - selfs[a] * z[a]) + cg * z[b];
                res[b] += cap * (-dx - selfs[b] * z[b]) + cg * z[a];
                if st.stiffness.is_some() {
                    let dl = flow * (z[n + a] - z[n + b]);
                    res[n + a] += dl;
                    res[n + b] -= dl;
                }
            }
            let subsets: Vec<usize> = (1..JET)
                .filter(|s: &usize| s.count_ones() == order)
                .collect();
            let rhs = Mat::from_fn(dim, subsets.len(), |i, k| res[i].0[subsets[k]]);
            let dz = self.solve_refined(rhs.as_ref())?;
            for (k, &s) in subsets.iter().enumerate() {
                for (i, zi) in z.iter_mut().enumerate() {
                    zi.0[s] = dz[(i, k)];
                }
            }
        }
        z.truncate(n);
        Ok(z)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::core_infra::json::JsonValue;
    use crate::domain::{positions, Bohr, Element, SpinCharge};
    use crate::pes::native::gxtb::cn::tests::{geometry, intermediates, numbers_of, test_molecule};
    use crate::pes::native::gxtb::scalar::GxtbScalar;

    fn params() -> &'static GxtbParams {
        GxtbParams::get().unwrap()
    }

    fn setup(model: EeqbcModel, n: usize) -> EeqbcSetup {
        EeqbcSetup {
            model,
            fragments: Fragments::whole(n),
        }
    }

    fn switching(stiffness: f64) -> EeqbcModel {
        EeqbcModel::Switching { stiffness }
    }

    fn charges(setup: &EeqbcSetup, numbers: &[u8], coords: &[[f64; 3]], total: i32) -> Vec<f64> {
        solve(params(), setup, numbers, coords, total)
            .unwrap()
            .charges
    }

    fn max_dev(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    /// Singlet CH2 (C at the origin, H below) and H2 with its centre `d` Bohr above C,
    /// slightly tilted.
    fn ch2_h2(d: f64) -> (Vec<u8>, Vec<[f64; 3]>) {
        (
            vec![6, 1, 1, 1, 1],
            vec![
                [0.0, 0.0, 0.0],
                [1.630, 0.0, -1.320],
                [-1.630, 0.0, -1.320],
                [0.70, 0.10, d],
                [-0.70, 0.05, d + 0.10],
            ],
        )
    }

    fn name(case: &JsonValue) -> String {
        case.get("name")
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_string()
    }

    /// Every `(Z_A, Z_B)`: the couplings the switch does not remove (`c_AB`, the CN count) are
    /// below 1e-12 at `SWITCH_OFF R^vdW`; at `SWITCH_ON R^vdW` the default stiffness still
    /// connects (`s c_AB` large).
    #[test]
    fn the_switch_cutoff_leaves_nothing_behind() {
        let p = params();
        let (mut worst_c, mut worst_n, mut least_sc) = (0.0f64, 0.0f64, f64::INFINITY);
        let (mut rv_min, mut rv_max) = (f64::INFINITY, 0.0f64);
        for za in 1..=103u8 {
            for zb in za..=103u8 {
                let (ta, tb) = (Atom::of(p, za).unwrap(), Atom::of(p, zb).unwrap());
                let rv = pair_vdw_radius(p, za, zb);
                rv_min = rv_min.min(rv);
                rv_max = rv_max.max(rv);
                let off = SWITCH_OFF * rv;
                worst_c = worst_c.max(capacitance(off, rv, ta.cap, tb.cap)[0]);
                worst_n = worst_n.max(cn::count(CnKind::Eeqbc, off, ta.rcov + tb.rcov));
                let on = SWITCH_ON * rv;
                least_sc = least_sc.min(
                    DEFAULT_STIFFNESS * capacitance(on, rv, ta.cap, tb.cap)[0]
                        / (ta.cap * tb.cap).sqrt(),
                );
                assert_eq!(switch(on, rv), [1.0, 0.0, 0.0]);
                assert_eq!(switch(off, rv), [0.0, 0.0, 0.0]);
            }
        }
        println!(
            "switch: R^vdW {rv_min:.4} to {rv_max:.4}; at {SWITCH_OFF} R^vdW max c_AB \
             {worst_c:.3e}, max count {worst_n:.3e}; at {SWITCH_ON} R^vdW min s c_AB / \
             sqrt(cap cap) {least_sc:.3e}"
        );
        assert!(worst_c < 1e-12 && worst_n < 1e-12);
        assert!(least_sc > 1e2);
    }

    /// The closed-form derivatives of the pair kernels against hyper-dual numbers of their
    /// values, in both branches of the screened Coulomb kernel.
    #[test]
    fn the_pair_kernels_are_their_derivatives() {
        fn gamma<T: GxtbScalar>(r: T, wa: T, wb: T) -> T {
            let s = T::one() / (wa * wa + wb * wb);
            (r * s.sqrt()).erf() / r
        }
        let hd = |v: f64, d1: f64, d2: f64| HyperDual {
            f0: v,
            f1: d1,
            f2: d2,
            f12: 0.0,
        };
        for (r, wa, wb) in [(3.1, 1.3, 0.9), (0.05, 1.1, 0.8), (7.0, 0.4, 2.5)] {
            let s = 1.0 / (wa * wa + wb * wb);
            let k = screened_coulomb(r, s);
            let (sa, sb) = (-2.0 * wa * s * s, -2.0 * wb * s * s);
            let ga = k[3] * sa;
            let gb = k[3] * sb;
            let gaa = k[5] * sa * sa + k[3] * (-2.0 * s * s + 8.0 * wa * wa * s * s * s);
            let gab = k[5] * sa * sb + k[3] * 8.0 * wa * wb * s * s * s;
            let gra = k[4] * sa;
            // Seeds: (r, r), (r, wa), (wa, wa), (wa, wb).
            let rr = gamma(
                hd(r, 1.0, 1.0),
                HyperDual::constant(wa),
                HyperDual::constant(wb),
            );
            let rw = gamma(hd(r, 1.0, 0.0), hd(wa, 0.0, 1.0), HyperDual::constant(wb));
            let ww = gamma(
                HyperDual::constant(r),
                hd(wa, 1.0, 1.0),
                HyperDual::constant(wb),
            );
            let wab = gamma(HyperDual::constant(r), hd(wa, 1.0, 0.0), hd(wb, 0.0, 1.0));
            let wbb = gamma(
                HyperDual::constant(r),
                HyperDual::constant(wa),
                hd(wb, 1.0, 0.0),
            );
            let close = |x: f64, y: f64| (x - y).abs() <= 1e-12 * y.abs().max(1e-3);
            assert!(close(k[0], rr.f0), "{r}: {} {}", k[0], rr.f0);
            assert!(close(k[1], rr.f1), "{r}: {} {}", k[1], rr.f1);
            assert!(close(k[2], rr.f12), "{r}: {} {}", k[2], rr.f12);
            assert!(close(ga, ww.f1) && close(gaa, ww.f12), "{r}");
            assert!(close(gb, wbb.f1) && close(gab, wab.f12), "{r}");
            assert!(close(gra, rw.f12), "{r}: {gra} {}", rw.f12);
        }
        // The capacitance and the switched capacitance.
        let (rv, ca, cb) = (2.6, 6.1, 2.5);
        for r in [1.5, 2.6, 11.0, 15.5, 20.0] {
            let c = capacitance(r, rv, ca, cb);
            let h = 1e-5;
            let fd1 =
                (capacitance(r + h, rv, ca, cb)[0] - capacitance(r - h, rv, ca, cb)[0]) / (2.0 * h);
            let fd2 =
                (capacitance(r + h, rv, ca, cb)[1] - capacitance(r - h, rv, ca, cb)[1]) / (2.0 * h);
            assert!(
                (fd1 - c[1]).abs() < 1e-9 && (fd2 - c[2]).abs() < 1e-8,
                "{r}"
            );
            let sw = switch(r, rv);
            let fs1 = (switch(r + h, rv)[0] - switch(r - h, rv)[0]) / (2.0 * h);
            let fs2 = (switch(r + h, rv)[1] - switch(r - h, rv)[1]) / (2.0 * h);
            assert!(
                (fs1 - sw[1]).abs() < 1e-8 && (fs2 - sw[2]).abs() < 1e-6,
                "{r}"
            );
        }
    }

    /// `original` against gxtb-rs; CN and charge conservation.
    #[test]
    fn original_charges_are_those_of_gxtb_rs() {
        let p = params();
        let mut worst = 0.0f64;
        for case in intermediates() {
            let (z, x) = geometry(&case);
            let total = case.get("charge").and_then(JsonValue::as_f64).unwrap() as i32;
            let s = setup(EeqbcModel::Original, z.len());
            let sol = solve(p, &s, &z, &x, total).unwrap();
            let reference = numbers_of(&case, "eeqbc_charges");
            let dev = max_dev(&sol.charges, &reference);
            worst = worst.max(dev);
            assert!(dev <= 1e-10, "{}: {dev:e}", name(&case));
            let sum: f64 = sol.charges.iter().sum();
            assert!((sum - f64::from(total)).abs() <= 1e-12, "{}", name(&case));
            assert_eq!(
                sol.cn,
                cn::coordination_numbers(CnKind::Eeqbc, p, &z, &x).unwrap()
            );
            // One fragment of `fragment` is `original` bit for bit.
            let mut one = setup(EeqbcModel::Fragment, z.len());
            one.fragments.charges = Some(vec![total]);
            assert_eq!(solve(p, &one, &z, &x, total).unwrap().charges, sol.charges);
        }
        println!("original vs gxtb-rs: max |dq| = {worst:.3e}");
    }

    /// The charge Jacobian of `original` against gxtb-rs's central differences (h = 1e-4).
    #[test]
    fn original_derivatives_are_those_of_gxtb_rs() {
        let p = params();
        let mut worst = 0.0f64;
        for case in intermediates() {
            let (z, x) = geometry(&case);
            let s = setup(EeqbcModel::Original, z.len());
            let sol = solve(p, &s, &z, &x, 0).unwrap();
            let jac = sol.jacobian(p, &s, &z, &x).unwrap();
            let rows = case
                .get("matrices")
                .and_then(|m| m.get("eeqbc_charge_derivatives_fd"))
                .and_then(JsonValue::as_array)
                .unwrap()
                .to_vec();
            assert_eq!(rows.len(), 3 * z.len());
            for (col, row) in rows.iter().enumerate() {
                let fd: Vec<f64> = row
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect();
                for (a, d) in fd.iter().enumerate() {
                    let dev = (d - jac.charges()[(a, col)]).abs();
                    worst = worst.max(dev);
                    assert!(dev <= 1e-7, "{} {col} {a}: {dev:e}", name(&case));
                }
            }
        }
        println!("original dq/dR vs gxtb-rs differences: max {worst:.3e}");
    }

    /// The charges, the Jacobian of `z`, the gradient and the Hessian contraction against
    /// central differences; the worst deviations `(dz, dE/dR, d2E/dR2)`.
    fn check_derivatives(
        label: &str,
        s: &EeqbcSetup,
        numbers: &[u8],
        coords: &[[f64; 3]],
        total: i32,
    ) -> [f64; 3] {
        let p = params();
        let n = numbers.len();
        let g: Vec<f64> = (0..n)
            .map(|a| 0.3 + 0.7 * (1.3 * a as f64 + 0.4).sin())
            .collect();
        let sol = solve(p, s, numbers, coords, total).unwrap();
        let adj = sol.adjoint(&g).unwrap();
        let grad = sol.gradient(p, s, numbers, coords, &adj).unwrap();
        let jac = sol.jacobian(p, s, numbers, coords).unwrap();
        let hess = sol
            .contract_second(p, s, numbers, coords, &adj, &jac)
            .unwrap();
        // The adjoint form against the dense one: the tangents, the gradient as their adjoint, and
        // the Hessian, in blocks of displacements.
        let forms = {
            let d = sol.derivatives(p, s, numbers, coords).unwrap();
            let second = d.second_of(&g).unwrap();
            let mut worst = [0.0_f64; 3];
            let scale = |m: &Mat<f64>| {
                let mut top = 1.0_f64;
                for j in 0..m.ncols() {
                    top = m.col_as_slice(j).iter().fold(top, |t, v| t.max(v.abs()));
                }
                top
            };
            let (zs, hs) = (scale(&jac.z), scale(&hess));
            let multipliers = Mat::from_fn(1, sol.z.len(), |_, i| adj.multipliers[i]);
            let back = d.contract(&multipliers);
            for x in 0..3 * n {
                worst[1] = worst[1].max((back[(0, x)] - grad[x / 3][x % 3]).abs());
            }
            let block = 5;
            for first in (0..3 * n).step_by(block) {
                let m = block.min(3 * n - first);
                let u = Mat::from_fn(m, 3 * n, |j, x| f64::from(u8::from(x == first + j)));
                let along = d.along(&u).unwrap();
                let (mut h, y) = d.second(&second, &u, &along);
                let rest = d.contract(&d.solve(&y).unwrap());
                for j in 0..m {
                    for i in 0..sol.z.len() {
                        let dev = along.z[(j, i)] - jac.z[(i, first + j)];
                        worst[0] = worst[0].max(dev.abs() / zs);
                    }
                    for x in 0..3 * n {
                        h[(j, x)] -= rest[(j, x)];
                        worst[2] = worst[2].max((h[(j, x)] - hess[(first + j, x)]).abs() / hs);
                    }
                }
            }
            worst
        };
        println!("{label}: adjoint form against the dense one {forms:?}");
        assert!(forms.iter().all(|w| *w <= 1e-11), "{label}: {forms:?}");
        // Fourth-order central differences, so that the truncation error (steep in the
        // switching interval) stays below the tolerances: f' = [8 (f(h) - f(-h)) - (f(2h) -
        // f(-2h))] / 12h.
        let h = 1e-4;
        let stencil = |f: &dyn Fn(usize) -> f64| (8.0 * (f(1) - f(2)) - (f(0) - f(3))) / (12.0 * h);
        let e = |q: &[f64]| q.iter().zip(&g).map(|(q, g)| q * g).sum::<f64>();
        let mut worst = [0.0f64; 3];
        let (mut worst_q, mut consistency) = (0.0f64, 0.0f64);
        for a in 0..n {
            for k in 0..3 {
                let col = 3 * a + k;
                // Displacements +2h, +h, -h, -2h.
                let xs: Vec<Vec<[f64; 3]>> = [2.0, 1.0, -1.0, -2.0]
                    .iter()
                    .map(|&m| {
                        let mut x = coords.to_vec();
                        x[a][k] += m * h;
                        x
                    })
                    .collect();
                let sols: Vec<EeqbcSolution> = xs
                    .iter()
                    .map(|x| solve(p, s, numbers, x, total).unwrap())
                    .collect();
                for i in 0..sol.z.len() {
                    let dev = (stencil(&|j| sols[j].z[i]) - jac.z[(i, col)]).abs();
                    worst[0] = worst[0].max(dev);
                    if i < n {
                        worst_q = worst_q.max(dev);
                    }
                }
                let fd = stencil(&|j| e(&sols[j].charges));
                worst[1] = worst[1].max((fd - grad[a][k]).abs());
                let jg: f64 = (0..n).map(|b| g[b] * jac.charges()[(b, col)]).sum();
                consistency = consistency.max((jg - grad[a][k]).abs());
                let grads: Vec<Vec<[f64; 3]>> = sols
                    .iter()
                    .zip(&xs)
                    .map(|(sj, x)| {
                        sj.gradient(p, s, numbers, x, &sj.adjoint(&g).unwrap())
                            .unwrap()
                    })
                    .collect();
                for b in 0..n {
                    for l in 0..3 {
                        let fd = stencil(&|j| grads[j][b][l]);
                        worst[2] = worst[2].max((fd - hess[(3 * b + l, col)]).abs());
                    }
                }
            }
        }
        println!(
            "{label}: dq/dR {worst_q:.2e}, dz/dR {:.2e}, gradient {:.2e}, Hessian {:.2e}, \
             J^T g - gradient {consistency:.2e}",
            worst[0], worst[1], worst[2]
        );
        assert!(worst[0] <= 1e-7 && worst[1] <= 1e-7, "{label}: {worst:?}");
        assert!(worst[2] <= 1e-6, "{label}: {worst:?}");
        assert!(consistency <= 1e-9, "{label}: {consistency:e}");
        worst
    }

    #[test]
    fn the_derivatives_are_those_of_the_charges_in_every_model() {
        let (z, x) = test_molecule();
        let n = z.len();
        check_derivatives("original Q=0", &setup(EeqbcModel::Original, n), &z, &x, 0);
        check_derivatives("original Q=+1", &setup(EeqbcModel::Original, n), &z, &x, 1);
        let fragments = Fragments::parse("1-3/4-6", n)
            .unwrap()
            .with_charges("1,0", 1)
            .unwrap();
        let frag = EeqbcSetup {
            model: EeqbcModel::Fragment,
            fragments: fragments.clone(),
        };
        check_derivatives("fragment Q=+1 (1-3/4-6)", &frag, &z, &x, 1);
        check_derivatives(
            "switching s=1e6",
            &setup(EeqbcModel::default(), n),
            &z,
            &x,
            0,
        );
        check_derivatives("switching s=1e8", &setup(switching(1e8), n), &z, &x, 0);
        let charged = EeqbcSetup {
            model: EeqbcModel::default(),
            fragments,
        };
        check_derivatives("switching Q=+1 (1-3/4-6, 1,0)", &charged, &z, &x, 1);
    }

    /// Inside the switching interval: CH2 + H2 at 15 Bohr, where the C-H and H-H pairs
    /// between the fragments lie between `SWITCH_ON` and `SWITCH_OFF` times `R^vdW`.
    #[test]
    fn the_derivatives_hold_inside_the_switching_interval() {
        let p = params();
        for d in [12.0, 15.0, 17.0] {
            let (z, x) = ch2_h2(d);
            let inside = (0..3).any(|a| {
                (3..5).any(|b| {
                    let r = Structure::new(p, EeqbcModel::default(), &z, &x)
                        .unwrap()
                        .geometry(a, b)
                        .unwrap()
                        .0;
                    let sw = switch(r, pair_vdw_radius(p, z[a], z[b]))[0];
                    sw > 1e-3 && sw < 1.0 - 1e-3
                })
            });
            assert!(inside, "{d}");
            for (label, model) in [
                ("switching", EeqbcModel::default()),
                ("switching s=1e4", switching(1e4)),
                ("original", EeqbcModel::Original),
            ] {
                check_derivatives(
                    &format!("CH2 + H2 at {d} Bohr, {label}"),
                    &setup(model, z.len()),
                    &z,
                    &x,
                    0,
                );
            }
            let frag = EeqbcSetup {
                model: EeqbcModel::Fragment,
                fragments: Fragments::parse("1-3/4-5", 5)
                    .unwrap()
                    .with_charges("0,0", 0)
                    .unwrap(),
            };
            check_derivatives(&format!("CH2 + H2 at {d} Bohr, fragment"), &frag, &z, &x, 0);
        }
    }

    /// `switching` tends to `original` on connected molecules as `s` grows (as `1/s`).
    #[test]
    fn switching_approaches_original() {
        let cases = intermediates();
        let mut worst = Vec::new();
        for s in [1e4, 1e6, 1e8] {
            let mut dev = 0.0f64;
            for case in &cases {
                let (z, x) = geometry(case);
                let original = charges(&setup(EeqbcModel::Original, z.len()), &z, &x, 0);
                let sw = charges(&setup(switching(s), z.len()), &z, &x, 0);
                let d = max_dev(&sw, &original);
                println!("s = {s:.0e} {}: max |q_sw - q_orig| = {d:.3e}", name(case));
                dev = dev.max(d);
                assert!(sw.iter().sum::<f64>().abs() <= 1e-12);
            }
            println!("s = {s:.0e}: max over the nine molecules {dev:.3e}");
            worst.push(dev);
        }
        assert!(
            worst[1] < 0.02 * worst[0] && worst[2] < 0.02 * worst[1],
            "{worst:?}"
        );
        assert!(worst[1] < 1e-4, "{worst:?}");
    }

    /// All inter-fragment pairs of a structure (fragments `split` atoms apart) beyond the
    /// switch.
    fn beyond_switch(z: &[u8], x: &[[f64; 3]], split: usize) -> bool {
        let p = params();
        let st = Structure::new(p, EeqbcModel::default(), z, x).unwrap();
        (0..split).all(|a| {
            (split..z.len()).all(|b| {
                st.geometry(a, b).unwrap().0 >= SWITCH_OFF * pair_vdw_radius(p, z[a], z[b])
            })
        })
    }

    #[test]
    fn ch2_and_h2_apart_have_the_charges_of_the_isolated_molecules() {
        let (z1, x1) = (vec![6u8, 1, 1], ch2_h2(0.0).1[..3].to_vec());
        let (z2, x2) = (vec![1u8, 1], ch2_h2(30.0).1[3..].to_vec());
        let fragment = |n: usize| EeqbcSetup {
            model: EeqbcModel::Fragment,
            fragments: Fragments::whole(n),
        };
        let pair_fragments = EeqbcSetup {
            model: EeqbcModel::Fragment,
            fragments: Fragments::parse("1-3/4-5", 5)
                .unwrap()
                .with_charges("0,0", 0)
                .unwrap(),
        };
        let models = [
            (
                "switching",
                setup(EeqbcModel::default(), 5),
                setup(EeqbcModel::default(), 3),
                setup(EeqbcModel::default(), 2),
            ),
            ("fragment", pair_fragments, fragment(3), fragment(2)),
            (
                "original",
                setup(EeqbcModel::Original, 5),
                setup(EeqbcModel::Original, 3),
                setup(EeqbcModel::Original, 2),
            ),
        ];
        let mut scan = Vec::new();
        let mut steps = 0;
        let mut d = 5.0;
        while d <= 80.0 + 1e-9 {
            scan.push(d);
            steps += 1;
            d = 5.0 + 0.25 * f64::from(steps);
        }
        for (label, both, first, second) in &models {
            let alone: Vec<f64> = charges(first, &z1, &x1, 0)
                .into_iter()
                .chain(charges(second, &z2, &x2, 0))
                .collect();
            for d in [25.0, 50.0, 200.0] {
                let (z, x) = ch2_h2(d);
                let q = charges(both, &z, &x, 0);
                let dev = max_dev(&q, &alone);
                let ch2: f64 = q[..3].iter().sum();
                println!(
                    "{label} CH2 + H2 at {d} Bohr: max |q - q_isolated| {dev:.3e}, charge of \
                     CH2 {ch2:.3e}"
                );
                if *label == "original" {
                    assert!(dev > 1e-6, "the defect of original vanished: {dev:e}");
                } else {
                    assert!(
                        dev <= 1e-9 && ch2.abs() <= 1e-12,
                        "{label} {d}: {dev:e} {ch2:e}"
                    );
                }
            }
            // The scan: continuous, bounded, and the isolated charges beyond the switch.
            let (mut jump, mut biggest, mut beyond) = (0.0f64, 0.0f64, 0.0f64);
            let mut first_beyond = f64::NAN;
            let mut previous: Option<Vec<f64>> = None;
            for &d in &scan {
                let (z, x) = ch2_h2(d);
                let q = charges(both, &z, &x, 0);
                biggest = biggest.max(q.iter().fold(0.0f64, |m, v| m.max(v.abs())));
                if let Some(prev) = &previous {
                    jump = jump.max(max_dev(&q, prev));
                }
                if beyond_switch(&z, &x, 3) {
                    if first_beyond.is_nan() {
                        first_beyond = d;
                    }
                    beyond = beyond.max(max_dev(&q, &alone));
                }
                if (d - d.round()).abs() < 1e-9 && d.round() as i64 % 5 == 0 {
                    println!(
                        "  {label} d = {d:5.1}: q(CH2) = {:+.6e}, max |q - q_isolated| = {:.3e}",
                        q[..3].iter().sum::<f64>(),
                        max_dev(&q, &alone)
                    );
                }
                previous = Some(q);
            }
            println!(
                "{label} scan 5-80 Bohr (step 0.25): largest |q| {biggest:.4}, largest step \
                 {jump:.3e}, beyond the switch (from {first_beyond} Bohr) max |q - q_isolated| \
                 {beyond:.3e}"
            );
            assert!(biggest < 1.0 && jump < 0.02, "{label}");
            if *label != "original" {
                assert!(beyond <= 1e-9, "{label}: {beyond:e}");
            }
        }
    }

    /// Na+ ... Cl- with fragment charges: beyond the switch each ion keeps its charge.
    #[test]
    fn an_ion_pair_keeps_its_fragment_charges() {
        let z = vec![11u8, 17];
        let ions = Fragments::parse("1/2", 2)
            .unwrap()
            .with_charges("1,-1", 0)
            .unwrap();
        let sw = EeqbcSetup {
            model: EeqbcModel::default(),
            fragments: ions.clone(),
        };
        let frag = EeqbcSetup {
            model: EeqbcModel::Fragment,
            fragments: ions,
        };
        let orig = setup(EeqbcModel::Original, 2);
        let (mut jump, mut beyond, mut biggest, mut steepest) = (0.0f64, 0.0f64, 0.0f64, 4.0);
        let mut previous: Option<Vec<f64>> = None;
        for step in 0..=224 {
            let d = 4.0 + 0.25 * f64::from(step);
            let x = vec![[0.0, 0.0, 0.0], [0.0, 0.3, d]];
            let q = charges(&sw, &z, &x, 0);
            assert!((q[0] + q[1]).abs() <= 1e-12);
            // Bounded, but not by 1: bonded, `q0 = (+1, -1)` in `q^loc` (as the plan has it)
            // polarizes the pair beyond the ionic charges (reported).
            biggest = biggest.max(q[0].abs());
            assert!(
                q.iter().all(|v| v.is_finite() && v.abs() <= 2.5),
                "{d}: {q:?}"
            );
            if let Some(prev) = &previous {
                if max_dev(&q, prev) > jump {
                    jump = max_dev(&q, prev);
                    steepest = d;
                }
            }
            if beyond_switch(&z, &x, 1) {
                beyond = beyond.max(max_dev(&q, &[1.0, -1.0]));
            }
            let qf = charges(&frag, &z, &x, 0);
            assert!(max_dev(&qf, &[1.0, -1.0]) <= 1e-12);
            if step % 16 == 0 {
                println!(
                    "  Na Cl d = {d:5.2}: switching ({:+.6}, {:+.6}), fragment ({:+.6}, {:+.6}), \
                     original ({:+.6}, {:+.6})",
                    q[0],
                    q[1],
                    qf[0],
                    qf[1],
                    charges(&orig, &z, &x, 0)[0],
                    charges(&orig, &z, &x, 0)[1]
                );
            }
            previous = Some(q);
        }
        println!(
            "Na+ Cl- switching scan 4-60 Bohr: largest |q| {biggest:.4}, largest step \
             {jump:.3e} (at {steepest} Bohr), beyond the switch max |q - (+1, -1)| {beyond:.3e}"
        );
        // Continuity where the charges change fastest (the ions reconnect inside the switching
        // interval): 100 times finer steps give 100 times smaller changes (no jump).
        let mut fine = 0.0f64;
        let mut previous = charges(&sw, &z, &[[0.0; 3], [0.0, 0.3, steepest - 0.5]], 0);
        for step in 1..=200 {
            let d = steepest - 0.5 + 0.0025 * f64::from(step);
            let q = charges(&sw, &z, &[[0.0; 3], [0.0, 0.3, d]], 0);
            fine = fine.max(max_dev(&q, &previous));
            previous = q;
        }
        println!("  steps of 0.0025 Bohr around {steepest} Bohr: largest change {fine:.3e}");
        assert!(beyond <= 1e-12 && jump < 0.2 && fine < 0.02 * jump);
    }

    /// Bit-identical results in pools of 1, 3 and 8 threads (a cluster large enough for the
    /// parallel products).
    #[test]
    fn the_results_do_not_depend_on_the_thread_count() {
        let mut z = Vec::new();
        let mut x = Vec::new();
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    let o = [5.6 * f64::from(i), 5.7 * f64::from(j), 5.5 * f64::from(k)];
                    let t = 0.1 * f64::from(i + 2 * j + 3 * k);
                    z.extend([8u8, 1, 1]);
                    x.push(o);
                    x.push([o[0] + 1.81, o[1] + t, o[2]]);
                    x.push([o[0] - 0.45, o[1] + 1.75, o[2] + t]);
                }
            }
        }
        let n = z.len();
        let g: Vec<f64> = (0..n).map(|a| (0.37 * a as f64).cos()).collect();
        let p = params();
        for model in [EeqbcModel::default(), EeqbcModel::Original] {
            let s = setup(model, n);
            let run = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        let sol = solve(p, &s, &z, &x, 0).unwrap();
                        let adj = sol.adjoint(&g).unwrap();
                        let grad = sol.gradient(p, &s, &z, &x, &adj).unwrap();
                        let jac = sol.jacobian(p, &s, &z, &x).unwrap();
                        let hess = sol.contract_second(p, &s, &z, &x, &adj, &jac).unwrap();
                        let mut bits: Vec<u64> = sol.z.iter().map(|v| v.to_bits()).collect();
                        bits.extend(grad.iter().flatten().map(|v| v.to_bits()));
                        for m in [&jac.z, &hess] {
                            for j in 0..m.ncols() {
                                for i in 0..m.nrows() {
                                    bits.push(m[(i, j)].to_bits());
                                }
                            }
                        }
                        bits
                    })
            };
            let one = run(1);
            assert_eq!(one, run(3), "{model:?}");
            assert_eq!(one, run(8), "{model:?}");
        }
    }

    #[test]
    fn a_change_of_the_bonds_is_noted() {
        let h = Element::parse_token("H").unwrap();
        let sys = |coords: &[[f64; 3]]| {
            MolecularSystem::new(
                vec![h; 4],
                &positions::<Bohr>(coords),
                SpinCharge {
                    charge: 0,
                    multiplicity: 1,
                },
                None,
            )
            .unwrap()
        };
        let first = sys(&[
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [0.0, 0.0, 10.0],
            [1.4, 0.0, 10.0],
        ]);
        // Atoms 2 and 3 bonded instead.
        let second = sys(&[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 8.6],
            [0.0, 0.0, 10.0],
            [5.0, 0.0, 0.0],
        ]);
        let s = EeqbcSetup {
            model: EeqbcModel::Fragment,
            fragments: Fragments::from_topology(&first),
        };
        assert_eq!(describe(&s.fragments.of_atom), "1-2/3-4");
        assert_eq!(s.topology_note(&first), None);
        let note = s.topology_note(&second).unwrap();
        assert!(
            note.contains("1/2-3/4") && note.contains("1-2/3-4"),
            "{note}"
        );
        // `original` and `switching` without fragment charges have no frozen fragments.
        let plain = setup(EeqbcModel::default(), 4);
        assert_eq!(plain.topology_note(&second), None);
    }

    #[test]
    fn mismatched_input_is_refused() {
        let p = params();
        let (z, x) = test_molecule();
        let s = setup(EeqbcModel::Original, z.len());
        assert!(solve(p, &s, &z[..3], &x, 0).is_err());
        assert!(solve(p, &s, &[1, 104], &x[..2], 0).is_err());
        let wrong = setup(EeqbcModel::Fragment, 3);
        assert!(solve(p, &wrong, &z, &x, 0).is_err());
        let charged = EeqbcSetup {
            model: EeqbcModel::Fragment,
            fragments: Fragments::parse("1-3/4-6", 6).unwrap(),
        };
        assert!(solve(p, &charged, &z, &x, 1).is_err());
        assert!(solve(p, &setup(switching(-1.0), 6), &z, &x, 0).is_err());
        let sol = solve(p, &s, &z, &x, 0).unwrap();
        assert!(sol.adjoint(&[1.0]).is_err());
        let mut moved = x.clone();
        moved[0][0] += 0.1;
        let adj = sol.adjoint(&[1.0; 6]).unwrap();
        assert!(sol.gradient(p, &s, &z, &moved, &adj).is_err());
        let other = setup(EeqbcModel::default(), 6);
        assert!(sol.jacobian(p, &other, &z, &x).is_err());
        // No atoms: nothing to solve.
        let empty = solve(p, &setup(EeqbcModel::default(), 0), &[], &[], 0).unwrap();
        assert!(empty.charges.is_empty() && empty.z.is_empty());
    }

    #[test]
    fn fragments_are_read_as_written() {
        let f = Fragments::parse("1-3,5/4,6", 6).unwrap();
        assert_eq!(f.of_atom, vec![0, 0, 0, 1, 0, 1]);
        assert_eq!(f.count, 2);
        assert_eq!(f.members(1), vec![3, 5]);
        assert_eq!(describe(&f.of_atom), "1-3,5/4,6");
        assert!(Fragments::parse("1-3/3-6", 6).is_err());
        assert!(Fragments::parse("1-3", 6).is_err());
        assert!(Fragments::parse("1-7", 6).is_err());
        assert!(Fragments::parse("a", 6).is_err());
        let charged = f.clone().with_charges("1,-2", -1).unwrap();
        assert_eq!(charged.charges, Some(vec![1, -2]));
        let q = charged.reference_charges(-1);
        assert!((q[0] - 0.25).abs() < 1e-15 && (q[3] + 1.0).abs() < 1e-15);
        assert!(f.clone().with_charges("1,1", 0).is_err());
        assert!(f.with_charges("0", 0).is_err());
        let whole = Fragments::whole(3);
        assert_eq!(whole.reference_charges(3), vec![1.0; 3]);
    }
}
