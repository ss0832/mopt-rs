//! The charge-channel population terms: first to fourth order and the anisotropic
//! electrostatics (spec §4.7-§4.9, §4.11, §4.12).
//!
//! Every population term implements [`PopulationTerm`]: its energy and its potentials as
//! functions of the [`Populations`], generic over [`GxtbScalar`]. The potentials are written
//! by hand (they are simple); the test of every term checks them against the AD gradient of
//! its energy (one [`crate::math::ad::Dual`] pass per population entry on a small molecule),
//! and the kernel-vector products of the response are one `Dual` pass of the potentials
//! ([`super::functional::Functional::fock_response`]). The geometry-only parts (kernels,
//! CN-dependent parameters) are built once per structure by the constructors and
//! differentiated with respect to the geometry by [`geometry_gradient`] (local AD over the pair
//! distance, the pair vector and the CN-dependent parameters). Terms of atomic charges fold
//! their atomic potential `dE/dq_A` into the shell potential of every shell of `A`
//! (`q_A = sum_{s in A} q_s`).
//!
//! Formulas (gxtb-rs 0.5.2 `integrals/charge_stage.rs`, kernels in `formula/charge.rs`,
//! `formula/thirdorder.rs`, `integrals/charge_kernels.rs`; shell `i` of atom `A`, `j` of `B`;
//! `f` the smoothed square root [`super::basis::smooth_sqrt`] of the g-xTB CN; all distances in
//! Bohr; the CN is that of [`super::cn::CnKind::Gxtb`]):
//!
//! - **E(1)** (`first_order_onsite_energy_potential`, `first_order_switch_core`):
//!   `sum_l mu_l [1 + kcn_A f(CN_A)] {1 + 0.0125 [erf(q_A - 0.666666666) +
//!   erf(q_A + 0.666666666)]} q_l`, `mu` = `ps_tb1_ipea`, `kcn` = `pa_tb1_ipea_cn`, `q_A` the
//!   atomic charge (the switch's derivative enters the potential).
//! - **E(2)** (`second_order_charge_energy_potential`,
//!   `reference_offsite_energy_potential_gradient_with_atoms`, `gxtb_effective_coulomb_gamma`):
//!   `1/2 sum_ij q_i gamma_ij q_j + sum_i q_i sum_{j: B != A} gamma_ij r_j`,
//!   `r_l = n0_l - Z_l` (`ps_reference_occ - ps_tb1_zeffsh`);
//!   `gamma_ij = 1/(R + exp(-0.294621155 R)/eta_ij)` with `R` the atom distance (0 within an
//!   atom), `eta_ij = 2 U'_i U'_j/(U'_i + U'_j)`, `U'_l = ps_tb2_shell_hubbard_l
//!   pa_hubbard_parameter_Z [1 + pa_tb2_hubbard_cn f(CN_A)]`. The skeleton's QUESTION
//!   ("gamma_ii = U'_i" and same-atom pairs at `R = 0`) is answered by gxtb-rs: the formula has
//!   no special cases, `R = 0` gives `gamma = eta_ij` for every pair of shells of one atom,
//!   hence `gamma_ii = U'_i` (checked by the energies against gxtb-rs, 1e-9 Eh).
//! - **E(3)** (`third_order_twobody_energy_potential`, `build_charge_tau3_into`):
//!   `1/3 sum_i q_i^2 Gamma_i sum_j tau_ij q_j`, `Gamma_l = pa_tb3_hubbard_derivs_A
//!   pg_tb3_kshell_l`; `tau_ij = -0.2093327496 eta_ij^2` within an atom (incl. `i = j`), else
//!   with `x = 1.3 R/eta_ij`: `tau = 2.3 (R/eta_ij) exp(-x) (1 - x/2)`.
//! - **E(4)** (`fourth_order_charge_energy_potential`): `1/24 sum_l 0.036 kshell_l q_l^4`.
//! - **AES** (`formula/multipole.rs` `aes_pair_atomic_energy_potential_moments`,
//!   `integrals/aes_build.rs`): over atom pairs `A < B`, `r = R_A - R_B`, with the atomic
//!   charges `q`, dipoles `mu` and traceless quadrupoles `Theta` of [`Populations`] (Buckingham
//!   form `3/2 rr - 1/2 r^2`), damping `f_n = 1/2 k_n [1 + erf(s_n (R - Rbar_AB))]`
//!   (`k` = [`AES_K`], `s` = [`AES_STEEPNESS`] for `n = 3, 5, 7, 9`; `Rbar_AB = 1/2 (s_A + s_B)
//!   R^D3_AB` in Bohr, gxtb-rs `aes_multipole_pair_radius`) and dipole scales `s_A = 1 +
//!   pa_aes_dip_scale_A f(CN_A)` on every dipole:
//!   `E_AB = -f_3 (s_A q_B mu_A.r - s_B q_A mu_B.r)/R^3
//!   - s_A s_B f_5 (3 (mu_A.r)(mu_B.r) - mu_A.mu_B R^2)/R^5
//!   + f_5 (q_B r.Theta_A.r + q_A r.Theta_B.r)/R^5
//!   + f_7 [s_B (5 (r.Theta_A.r)(mu_B.r) - 2 (Theta_A r).mu_B R^2)
//!   - s_A (5 (mu_A.r)(r.Theta_B.r) - 2 (Theta_B r).mu_A R^2)]/R^7
//!   + 1/3 f_9 [35 (r.Theta_A.r)(r.Theta_B.r) - 20 (Theta_A r).(Theta_B r) R^2
//!   + 3 Theta_A:Theta_B R^4]/R^9`. No onsite terms, no cutoff.
//!
//! Reference keys (gxtb-rs `energy_breakdown`; its CLI's `STEP_FROM_RHO term_energy`):
//! `first_order_charge` (`charge.first_onsite`), `second_order_charge` (`charge.second` +
//! `charge.second_reference`), `third_order_charge` (`charge.third_twobody`),
//! `fourth_order_charge` (`charge.fourth`), `aes_multipole` (`aes`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over Cartesian components and shells read clearer here.
#![allow(clippy::needless_range_loop)]

use std::ops::Range;

use faer::Mat;

use super::basis::{smooth_sqrt, BasisLayout};
use super::density::{Populations, Potentials};
use super::params::GxtbParams;
use super::scalar::GxtbScalar;
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{eval_value_and_gradient, Dual};

/// `k_dis` of the first order (passed as 0.025 x 1/2).
pub const FIRST_ORDER_KDIS: f64 = 0.0125;
/// `k_s` of the first order (a float literal of the program).
pub const FIRST_ORDER_KS: f64 = 0.666666666;
/// Exponent of the second-order kernel.
pub const SECOND_ORDER_K: f64 = 0.294621155;
/// Onsite factor of the third-order kernel.
pub const THIRD_ORDER_ONSITE: f64 = -0.2093327496;
/// `k^(3)` of the third-order kernel.
pub const THIRD_ORDER_K: f64 = 2.3;
/// `k^(3),x` of the third-order kernel.
pub const THIRD_ORDER_KX: f64 = 1.3;
/// `Gamma^(4)` of the fourth order (with 1/24).
pub const FOURTH_ORDER_GAMMA: f64 = 0.036;
/// AES `k_n` for `n = 3, 5, 7, 9`.
pub const AES_K: [f64; 4] = [0.3405910191, 0.1691310614, 0.074034339, -0.02];
/// AES damping steepness for `n = 3, 5, 7, 9`.
pub const AES_STEEPNESS: [f64; 4] = [0.5, 1.0, 1.0, 1.0];
/// Pairs closer than this (Bohr) are coincident atoms and skipped (gxtb-rs `1e-14`).
const MIN_DISTANCE: f64 = 1e-14;

/// A term of the energy that depends on the density only through its [`Populations`].
pub trait PopulationTerm: Send + Sync {
    /// The key of the term in the reference data (`summary.json` `terms`).
    fn label(&self) -> &'static str;

    /// The energy (Hartree) at `pop`.
    fn energy<T: GxtbScalar>(&self, pop: &Populations<T>) -> T;

    /// Add `dE/d(populations)` at `pop` to `out`.
    fn add_potentials<T: GxtbScalar>(&self, pop: &Populations<T>, out: &mut Potentials<T>);
}

/// The shells (global indices) of every atom of `numbers`, in the order of
/// [`super::basis::BasisLayout`] (atom by atom, `n_shells(Z)` each).
pub(crate) fn shell_ranges(params: &GxtbParams, numbers: &[u8]) -> MoptResult<Vec<Range<usize>>> {
    let mut start = 0;
    numbers
        .iter()
        .map(|&z| {
            GxtbParams::check_element(z)?;
            let r = start..start + params.n_shells(z);
            start = r.end;
            Ok(r)
        })
        .collect()
}

/// Add the atomic potential `v` of atom `atom` to the shell potential of its shells.
pub(crate) fn add_atom_potential<T: GxtbScalar>(
    out: &mut Potentials<T>,
    shells: &[Range<usize>],
    atom: usize,
    v: T,
) {
    for s in shells[atom].clone() {
        out.shell[s] += v;
    }
}

/// `|R_A - R_B|` and `R_A - R_B`.
pub(crate) fn pair_vector(coords: &[[f64; 3]], a: usize, b: usize) -> ([f64; 3], f64) {
    let d = [
        coords[a][0] - coords[b][0],
        coords[a][1] - coords[b][1],
        coords[a][2] - coords[b][2],
    ];
    (d, (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
}

/// `df/dCN` of the smoothed square root at `cn` (AD).
pub(crate) fn smooth_sqrt_derivative(cn: f64) -> f64 {
    smooth_sqrt(Dual::variable(cn)).eps
}

fn c<T: GxtbScalar>(x: f64) -> T {
    T::from_f64(x)
}

/// The first-order charge switch `1 + k_dis [erf(q - k_s) + erf(q + k_s)]`.
pub fn first_order_switch<T: GxtbScalar>(q: T) -> T {
    T::one()
        + c::<T>(FIRST_ORDER_KDIS) * ((q - c(FIRST_ORDER_KS)).erf() + (q + c(FIRST_ORDER_KS)).erf())
}

/// The derivative of [`first_order_switch`].
pub fn first_order_switch_derivative<T: GxtbScalar>(q: T) -> T {
    let a = q - c(FIRST_ORDER_KS);
    let b = q + c(FIRST_ORDER_KS);
    c::<T>(FIRST_ORDER_KDIS * super::scalar::TWO_OVER_SQRT_PI)
        * ((-(a * a)).exp() + (-(b * b)).exp())
}

/// The CN-dependent chemical potential `mu_l [1 + kcn f(CN)]` of one shell.
fn first_order_mu<T: GxtbScalar>(params: &GxtbParams, z: u8, shell: usize, cn: T) -> T {
    c::<T>(params.ipea(z, shell)) * (T::one() + c::<T>(params.ipea_cn(z)) * smooth_sqrt(cn))
}

/// The first-order term with its CN-dependent chemical potentials.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstOrder {
    /// `mu_l [1 + kcn_A f(CN_A)]` per shell.
    pub mu: Vec<f64>,
    /// The atom of every shell.
    pub shell_atom: Vec<usize>,
    /// The shells of every atom.
    pub atom_shells: Vec<Range<usize>>,
}

impl FirstOrder {
    /// The term with the chemical potentials changed by one for the shells of which `of` is
    /// true: the derivative of the first order for a common shift of their `mu0_l`. The second
    /// part is its `dE/dCN` at the populations `pop`.
    pub fn shift_derivative(
        params: &GxtbParams,
        layout: &BasisLayout,
        cn: &[f64],
        pop: &Populations<f64>,
        of: impl Fn(usize) -> bool,
    ) -> MoptResult<(Self, Vec<f64>)> {
        check_atoms(layout, cn.len())?;
        let shells = &layout.shells;
        let factor = |s: usize, f: f64| {
            if of(s) {
                1.0 + params.ipea_cn(layout.numbers[shells[s].atom]) * f
            } else {
                0.0
            }
        };
        let mut de_dcn = vec![0.0; layout.n_atoms()];
        for (s, sh) in shells.iter().enumerate() {
            if of(s) {
                de_dcn[sh.atom] += params.ipea_cn(layout.numbers[sh.atom])
                    * smooth_sqrt_slope(cn[sh.atom])
                    * first_order_switch(pop.atomic_charges[sh.atom])
                    * pop.shell_charges[s];
            }
        }
        Ok((
            Self {
                mu: (0..shells.len())
                    .map(|s| factor(s, smooth_sqrt(cn[shells[s].atom])))
                    .collect(),
                shell_atom: shells.iter().map(|s| s.atom).collect(),
                atom_shells: layout.atom_shells.clone(),
            },
            de_dcn,
        ))
    }

    /// Build from the g-xTB CN.
    pub fn new(params: &GxtbParams, layout: &BasisLayout, cn: &[f64]) -> MoptResult<Self> {
        check_atoms(layout, cn.len())?;
        Ok(Self {
            mu: layout
                .shells
                .iter()
                .map(|s| first_order_mu(params, layout.numbers[s.atom], s.local, cn[s.atom]))
                .collect(),
            shell_atom: layout.shells.iter().map(|s| s.atom).collect(),
            atom_shells: layout.atom_shells.clone(),
        })
    }
}

fn check_atoms(layout: &BasisLayout, n: usize) -> MoptResult<()> {
    if n != layout.n_atoms() {
        return Err(MoptError::calc(format!(
            "g-xTB Coulomb: {n} CNs for {} atoms",
            layout.n_atoms()
        )));
    }
    Ok(())
}

impl PopulationTerm for FirstOrder {
    fn label(&self) -> &'static str {
        "first_order"
    }

    fn energy<T: GxtbScalar>(&self, pop: &Populations<T>) -> T {
        let mut e = T::zero();
        for (s, &mu) in self.mu.iter().enumerate() {
            let qa = pop.atomic_charges[self.shell_atom[s]];
            e += c::<T>(mu) * first_order_switch(qa) * pop.shell_charges[s];
        }
        e
    }

    fn add_potentials<T: GxtbScalar>(&self, pop: &Populations<T>, out: &mut Potentials<T>) {
        for (a, shells) in self.atom_shells.iter().enumerate() {
            let qa = pop.atomic_charges[a];
            let sw = first_order_switch(qa);
            let mut sum = T::zero();
            for s in shells.clone() {
                out.shell[s] += c::<T>(self.mu[s]) * sw;
                sum += c::<T>(self.mu[s]) * pop.shell_charges[s];
            }
            add_atom_potential(
                out,
                &self.atom_shells,
                a,
                sum * first_order_switch_derivative(qa),
            );
        }
    }
}

/// The CN-dependent shell hardness `U'_l` of the second and third order.
fn shell_hardness<T: GxtbScalar>(params: &GxtbParams, z: u8, shell: usize, cn: T) -> T {
    c::<T>(params.hubbard(z) * params.shell_hubbard(z, shell))
        * (T::one() + c::<T>(params.hubbard_cn(z)) * smooth_sqrt(cn))
}

/// `2 a b / (a + b)`.
pub fn harmonic_mean<T: GxtbScalar>(a: T, b: T) -> T {
    c::<T>(2.0) * a * b / (a + b)
}

/// The second-order kernel `1/(R + exp(-k R)/eta)` (gxtb-rs `gxtb_effective_coulomb_gamma`
/// with `g = 1`).
pub fn second_order_kernel<T: GxtbScalar>(r: T, eta: T) -> T {
    T::one() / (r + (-(c::<T>(SECOND_ORDER_K) * r)).exp() / eta)
}

/// The third-order kernel `tau` of a shell pair at distance `r` with the mean hardness `eta`
/// (`same_atom`: the onsite form).
pub fn third_order_kernel<T: GxtbScalar>(same_atom: bool, r: T, eta: T) -> T {
    if same_atom {
        c::<T>(THIRD_ORDER_ONSITE) * eta * eta
    } else if r.val() <= 1e-12 {
        T::zero()
    } else {
        let u = r / eta;
        let x = c::<T>(THIRD_ORDER_KX) * u;
        c::<T>(THIRD_ORDER_K) * u * (-x).exp() * (T::one() - x * c(0.5))
    }
}

/// The distances between the atoms of the shells (`n_shells x n_shells`, 0 within an atom).
fn shell_distances(layout: &BasisLayout, coords: &[[f64; 3]]) -> Mat<f64> {
    let n = layout.n_shells();
    Mat::from_fn(n, n, |i, j| {
        let (a, b) = (layout.shells[i].atom, layout.shells[j].atom);
        if a == b {
            0.0
        } else {
            pair_vector(coords, a, b).1
        }
    })
}

/// The second-order term with its kernel `gamma` (`n_shells x n_shells`).
#[derive(Debug, Clone, PartialEq)]
pub struct SecondOrder {
    /// `gamma_ij` (1/Bohr = Hartree/e^2).
    pub gamma: Mat<f64>,
    /// `eta_ij` (kept for the third order).
    pub eta: Mat<f64>,
    /// `U'_l` per shell.
    pub hubbard: Vec<f64>,
    /// `sum_{j off-atom} gamma_ij r_j` per shell (the linear cross term).
    pub offsite_reference: Vec<f64>,
}

impl SecondOrder {
    /// Build from the g-xTB CN and the coordinates.
    ///
    /// Test: the energy against gxtb-rs's `charge.second + charge.second_reference` at its
    /// densities of nine molecules (1e-9 Eh).
    pub fn new(
        params: &GxtbParams,
        layout: &BasisLayout,
        coords: &[[f64; 3]],
        cn: &[f64],
    ) -> MoptResult<Self> {
        check_atoms(layout, cn.len())?;
        let hubbard: Vec<f64> = layout
            .shells
            .iter()
            .map(|s| shell_hardness(params, layout.numbers[s.atom], s.local, cn[s.atom]))
            .collect();
        let n = layout.n_shells();
        let r = shell_distances(layout, coords);
        let eta = Mat::from_fn(n, n, |i, j| harmonic_mean(hubbard[i], hubbard[j]));
        let gamma = Mat::from_fn(n, n, |i, j| second_order_kernel(r[(i, j)], eta[(i, j)]));
        let reference: Vec<f64> = layout
            .shells
            .iter()
            .map(|s| {
                let z = layout.numbers[s.atom];
                params.reference_occupation(z, s.local) - params.shell_valence_electrons(z, s.local)
            })
            .collect();
        let offsite_reference = (0..n)
            .map(|i| {
                (0..n)
                    .filter(|&j| layout.shells[j].atom != layout.shells[i].atom)
                    .map(|j| gamma[(i, j)] * reference[j])
                    .sum()
            })
            .collect();
        Ok(Self {
            gamma,
            eta,
            hubbard,
            offsite_reference,
        })
    }
}

impl PopulationTerm for SecondOrder {
    fn label(&self) -> &'static str {
        "second_order"
    }

    fn energy<T: GxtbScalar>(&self, pop: &Populations<T>) -> T {
        let q = &pop.shell_charges;
        let mut e = T::zero();
        for i in 0..q.len() {
            let mut v = T::zero();
            for j in 0..q.len() {
                v += c::<T>(self.gamma[(i, j)]) * q[j];
            }
            e += q[i] * (c::<T>(0.5) * v + c::<T>(self.offsite_reference[i]));
        }
        e
    }

    fn add_potentials<T: GxtbScalar>(&self, pop: &Populations<T>, out: &mut Potentials<T>) {
        let q = &pop.shell_charges;
        for i in 0..q.len() {
            let mut v = c::<T>(self.offsite_reference[i]);
            for j in 0..q.len() {
                v += c::<T>(self.gamma[(i, j)]) * q[j];
            }
            out.shell[i] += v;
        }
    }
}

/// The third-order term with `Gamma_l` and the kernel `tau`.
#[derive(Debug, Clone, PartialEq)]
pub struct ThirdOrder {
    /// `Gamma_l` per shell.
    pub gamma: Vec<f64>,
    /// `tau_ij` (`n_shells x n_shells`).
    pub tau: Mat<f64>,
}

impl ThirdOrder {
    /// Build from `eta` of the second order.
    pub fn new(
        params: &GxtbParams,
        layout: &BasisLayout,
        coords: &[[f64; 3]],
        second: &SecondOrder,
    ) -> MoptResult<Self> {
        let n = layout.n_shells();
        if second.eta.nrows() != n {
            return Err(MoptError::calc(
                "g-xTB third order: a second order of another basis".to_string(),
            ));
        }
        let r = shell_distances(layout, coords);
        Ok(Self {
            gamma: layout
                .shells
                .iter()
                .map(|s| {
                    params.hubbard_derivative(layout.numbers[s.atom])
                        * params.third_order_kshell(s.l)
                })
                .collect(),
            tau: Mat::from_fn(n, n, |i, j| {
                let same = layout.shells[i].atom == layout.shells[j].atom;
                third_order_kernel(same, r[(i, j)], second.eta[(i, j)])
            }),
        })
    }
}

impl PopulationTerm for ThirdOrder {
    fn label(&self) -> &'static str {
        "third_order"
    }

    fn energy<T: GxtbScalar>(&self, pop: &Populations<T>) -> T {
        let q = &pop.shell_charges;
        let mut e = T::zero();
        for i in 0..q.len() {
            let mut u = T::zero();
            for j in 0..q.len() {
                u += c::<T>(self.tau[(i, j)]) * q[j];
            }
            e += c::<T>(self.gamma[i]) * q[i] * q[i] * u;
        }
        e / c(3.0)
    }

    fn add_potentials<T: GxtbScalar>(&self, pop: &Populations<T>, out: &mut Potentials<T>) {
        let q = &pop.shell_charges;
        let n = q.len();
        let g2: Vec<T> = (0..n)
            .map(|j| c::<T>(self.gamma[j]) * q[j] * q[j])
            .collect();
        for i in 0..n {
            let mut u = T::zero();
            let mut w = T::zero();
            for j in 0..n {
                u += c::<T>(self.tau[(i, j)]) * q[j];
                w += c::<T>(self.tau[(j, i)]) * g2[j];
            }
            out.shell[i] += (c::<T>(2.0 * self.gamma[i]) * q[i] * u + w) / c(3.0);
        }
    }
}

/// The fourth-order term.
#[derive(Debug, Clone, PartialEq)]
pub struct FourthOrder {
    /// `0.036 kshell_l / 24` per shell.
    pub factor: Vec<f64>,
}

impl FourthOrder {
    /// Build for `layout` (geometry independent).
    pub fn new(params: &GxtbParams, layout: &BasisLayout) -> Self {
        Self {
            factor: layout
                .shells
                .iter()
                .map(|s| FOURTH_ORDER_GAMMA * params.fourth_order_kshell(s.l) / 24.0)
                .collect(),
        }
    }
}

impl PopulationTerm for FourthOrder {
    fn label(&self) -> &'static str {
        "fourth_order"
    }

    fn energy<T: GxtbScalar>(&self, pop: &Populations<T>) -> T {
        let mut e = T::zero();
        for (f, &q) in self.factor.iter().zip(&pop.shell_charges) {
            let q2 = q * q;
            e += c::<T>(*f) * q2 * q2;
        }
        e
    }

    fn add_potentials<T: GxtbScalar>(&self, pop: &Populations<T>, out: &mut Potentials<T>) {
        for (s, (f, &q)) in self.factor.iter().zip(&pop.shell_charges).enumerate() {
            out.shell[s] += c::<T>(4.0 * f) * q * q * q;
        }
    }
}

/// The multipoles of one atom in the AES: charge, (scaled) dipole, quadrupole matrix.
#[derive(Debug, Clone, Copy)]
struct Site<T> {
    q: T,
    mu: [T; 3],
    th: [[T; 3]; 3],
}

/// The symmetric matrix of the components (xx, xy, yy, xz, yz, zz).
fn quadrupole_matrix<T: GxtbScalar>(q: &[T; 6]) -> [[T; 3]; 3] {
    [[q[0], q[1], q[3]], [q[1], q[2], q[4]], [q[3], q[4], q[5]]]
}

/// The derivative with respect to the components (xx, xy, yy, xz, yz, zz) of a function of
/// the symmetric matrix whose entry-wise derivative is `g`.
fn fold_quadrupole<T: GxtbScalar>(g: &[[T; 3]; 3]) -> [T; 6] {
    [
        g[0][0],
        g[0][1] + g[1][0],
        g[1][1],
        g[0][2] + g[2][0],
        g[1][2] + g[2][1],
        g[2][2],
    ]
}

fn dot3<T: GxtbScalar>(a: &[T; 3], b: &[T; 3]) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn mat_vec<T: GxtbScalar>(m: &[[T; 3]; 3], v: &[T; 3]) -> [T; 3] {
    [dot3(&m[0], v), dot3(&m[1], v), dot3(&m[2], v)]
}

/// The four AES dampings `f_n` at distance `r`.
fn aes_damping<T: GxtbScalar>(r: T, r0: f64) -> [T; 4] {
    std::array::from_fn(|k| {
        c::<T>(0.5 * AES_K[k]) * (T::one() + (c::<T>(AES_STEEPNESS[k]) * (r - c(r0))).erf())
    })
}

/// The AES energy of one pair (`r = R_A - R_B`, dipole scales `sa`, `sb`; the dipoles of the
/// sites unscaled).
fn aes_pair_energy<T: GxtbScalar>(r: [T; 3], r0: f64, sa: T, sb: T, a: &Site<T>, b: &Site<T>) -> T {
    let r2 = dot3(&r, &r);
    let rr = r2.sqrt();
    let f = aes_damping(rr, r0);
    let r3 = r2 * rr;
    let r5 = r3 * r2;
    let r7 = r5 * r2;
    let r9 = r7 * r2;
    let mra = dot3(&a.mu, &r);
    let mrb = dot3(&b.mu, &r);
    let tra = mat_vec(&a.th, &r);
    let trb = mat_vec(&b.th, &r);
    let rtra = dot3(&r, &tra);
    let rtrb = dot3(&r, &trb);
    let mut tt = T::zero();
    for i in 0..3 {
        for j in 0..3 {
            tt += a.th[i][j] * b.th[j][i];
        }
    }
    let e_qm = -f[0] * (sa * b.q * mra - sb * a.q * mrb) / r3;
    let e_mm = -sa * sb * f[1] * (c::<T>(3.0) * mra * mrb - dot3(&a.mu, &b.mu) * r2) / r5;
    let e_qt = f[1] * (b.q * rtra + a.q * rtrb) / r5;
    let e_mt = f[2]
        * (sb * (c::<T>(5.0) * rtra * mrb - c::<T>(2.0) * dot3(&tra, &b.mu) * r2)
            - sa * (c::<T>(5.0) * mra * rtrb - c::<T>(2.0) * dot3(&trb, &a.mu) * r2))
        / r7;
    let e_tt = f[3]
        * (c::<T>(35.0) * rtra * rtrb - c::<T>(20.0) * dot3(&tra, &trb) * r2
            + c::<T>(3.0) * tt * r2 * r2)
        / (c::<T>(3.0) * r9);
    e_qm + e_mm + e_qt + e_mt + e_tt
}

/// The potentials of one AES pair: `(dE/dq, dE/dmu (unscaled), dE/dTheta (entry-wise))` of
/// site `a` and of site `b`.
#[allow(clippy::type_complexity)]
fn aes_pair_potentials<T: GxtbScalar>(
    r: [f64; 3],
    r0: f64,
    sa: f64,
    sb: f64,
    a: &Site<T>,
    b: &Site<T>,
) -> [(T, [T; 3], [[T; 3]; 3]); 2] {
    let r2v = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    let rv = r2v.sqrt();
    let f: [f64; 4] = aes_damping(rv, r0);
    let (r2, r3) = (c::<T>(r2v), c::<T>(r2v * rv));
    let (r5, r7, r9) = (
        c::<T>(r2v * r2v * rv),
        c::<T>(r2v * r2v * r2v * rv),
        c::<T>(r2v * r2v * r2v * r2v * rv),
    );
    let rt: [T; 3] = [c(r[0]), c(r[1]), c(r[2])];
    let (sa, sb) = (c::<T>(sa), c::<T>(sb));
    let f0 = c::<T>(f[0]);
    let f1 = c::<T>(f[1]);
    let f2 = c::<T>(f[2]);
    let f3 = c::<T>(f[3]) / c(3.0);
    let mra = dot3(&a.mu, &rt);
    let mrb = dot3(&b.mu, &rt);
    let tra = mat_vec(&a.th, &rt);
    let trb = mat_vec(&b.th, &rt);
    let rtra = dot3(&rt, &tra);
    let rtrb = dot3(&rt, &trb);
    let (three, five, two) = (c::<T>(3.0), c::<T>(5.0), c::<T>(2.0));
    let qa = sb * f0 * mrb / r3 + f1 * rtrb / r5;
    let qb = -sa * f0 * mra / r3 + f1 * rtra / r5;
    let mua: [T; 3] = std::array::from_fn(|k| {
        -f0 * sa * b.q * rt[k] / r3
            - sa * sb * f1 * (three * rt[k] * mrb - b.mu[k] * r2) / r5
            - f2 * sa * (five * rt[k] * rtrb - two * trb[k] * r2) / r7
    });
    let mub: [T; 3] = std::array::from_fn(|k| {
        f0 * sb * a.q * rt[k] / r3 - sa * sb * f1 * (three * rt[k] * mra - a.mu[k] * r2) / r5
            + f2 * sb * (five * rtra * rt[k] - two * tra[k] * r2) / r7
    });
    let tha: [[T; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            f1 * b.q * rt[i] * rt[j] / r5
                + f2 * sb * (five * mrb * rt[i] * rt[j] - two * r2 * b.mu[i] * rt[j]) / r7
                + f3 * (c::<T>(35.0) * rtrb * rt[i] * rt[j] - c::<T>(20.0) * r2 * trb[i] * rt[j]
                    + three * r2 * r2 * b.th[i][j])
                    / r9
        })
    });
    let thb: [[T; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            f1 * a.q * rt[i] * rt[j] / r5
                - f2 * sa * (five * mra * rt[i] * rt[j] - two * r2 * a.mu[i] * rt[j]) / r7
                + f3 * (c::<T>(35.0) * rtra * rt[i] * rt[j] - c::<T>(20.0) * r2 * tra[i] * rt[j]
                    + three * r2 * r2 * a.th[i][j])
                    / r9
        })
    });
    [(qa, mua, tha), (qb, mub, thb)]
}

/// The anisotropic electrostatics with its pair data.
#[derive(Debug, Clone, PartialEq)]
pub struct Multipole {
    /// The damping radii `Rbar_AB` (Bohr; `N x N`, symmetric).
    pub radii: Mat<f64>,
    /// `1 + pa_aes_dip_scale_A f(CN_A)` per atom.
    pub dipole_scale: Vec<f64>,
    /// Coordinates (Bohr), for the pair vectors.
    pub coords: Vec<[f64; 3]>,
    /// The shells of every atom.
    pub atom_shells: Vec<Range<usize>>,
}

/// The AES damping radius `1/2 (s_A + s_B) R^D3_AB` (Bohr).
pub fn aes_radius(params: &GxtbParams, za: u8, zb: u8) -> f64 {
    0.5 * (params.rvdw_scale(za) + params.rvdw_scale(zb)) * params.d3_pair_radius(za, zb)
}

impl Multipole {
    /// Build from the coordinates and the g-xTB CN.
    pub fn new(
        params: &GxtbParams,
        numbers: &[u8],
        coords: &[[f64; 3]],
        cn: &[f64],
    ) -> MoptResult<Self> {
        if cn.len() != numbers.len() || coords.len() != numbers.len() {
            return Err(MoptError::calc(
                "g-xTB AES: atoms, coordinates and CNs differ in number".to_string(),
            ));
        }
        let n = numbers.len();
        Ok(Self {
            radii: Mat::from_fn(n, n, |a, b| aes_radius(params, numbers[a], numbers[b])),
            dipole_scale: numbers
                .iter()
                .zip(cn)
                .map(|(&z, &x)| 1.0 + params.aes_dipole_scale(z) * smooth_sqrt(x))
                .collect(),
            coords: coords.to_vec(),
            atom_shells: shell_ranges(params, numbers)?,
        })
    }

    fn site<T: GxtbScalar>(pop: &Populations<T>, a: usize) -> Site<T> {
        Site {
            q: pop.atomic_charges[a],
            mu: pop.dipoles[a],
            th: quadrupole_matrix(&pop.quadrupoles[a]),
        }
    }

    /// The atom pairs `A < B` that interact, with `R_A - R_B`.
    fn pairs(&self) -> impl Iterator<Item = (usize, usize, [f64; 3])> + '_ {
        let n = self.coords.len();
        (0..n).flat_map(move |a| {
            (a + 1..n).filter_map(move |b| {
                let (d, r) = pair_vector(&self.coords, a, b);
                (r > MIN_DISTANCE).then_some((a, b, d))
            })
        })
    }
}

impl PopulationTerm for Multipole {
    fn label(&self) -> &'static str {
        "aes"
    }

    fn energy<T: GxtbScalar>(&self, pop: &Populations<T>) -> T {
        let mut e = T::zero();
        for (a, b, d) in self.pairs() {
            e += aes_pair_energy(
                [c(d[0]), c(d[1]), c(d[2])],
                self.radii[(a, b)],
                c(self.dipole_scale[a]),
                c(self.dipole_scale[b]),
                &Self::site(pop, a),
                &Self::site(pop, b),
            );
        }
        e
    }

    fn add_potentials<T: GxtbScalar>(&self, pop: &Populations<T>, out: &mut Potentials<T>) {
        for (a, b, d) in self.pairs() {
            let pots = aes_pair_potentials(
                d,
                self.radii[(a, b)],
                self.dipole_scale[a],
                self.dipole_scale[b],
                &Self::site(pop, a),
                &Self::site(pop, b),
            );
            for (atom, (v, u, w)) in [a, b].into_iter().zip(pots) {
                add_atom_potential(out, &self.atom_shells, atom, v);
                for k in 0..3 {
                    out.dipole[atom][k] += u[k];
                }
                let w = fold_quadrupole(&w);
                for k in 0..6 {
                    out.quadrupole[atom][k] += w[k];
                }
            }
        }
    }
}

/// The geometry derivatives of the Coulomb terms at fixed populations: `dE/dR` (explicit,
/// through the kernels and coordinates) and `dE/dCN` (g-xTB CN; through `mu`, `U'`, the
/// dipole scale), from local AD over the pair coordinates and the CN.
#[derive(Debug, Clone, PartialEq)]
pub struct CoulombGeometryGradient {
    /// `dE/dR_A` at fixed CN and populations.
    pub positions: Vec<[f64; 3]>,
    /// `dE/dCN_A`.
    pub de_dcn: Vec<f64>,
}

/// The geometry gradient of all Coulomb terms (E(1)-E(4), AES) at `pop`.
///
/// Per shell pair the kernels `gamma(R, U'_i, U'_j)` and `tau(R, U'_i, U'_j)` are
/// differentiated by three [`Dual`] passes and weighted with `dE/dgamma_ij = 1/2 q_i q_j +
/// [A != B] q_i r_j`, `dE/dtau_ij = 1/3 Gamma_i q_i^2 q_j`; `U'(CN)`, `mu(CN)` and `s(CN)` by
/// AD of [`smooth_sqrt`]; per AES pair five `Dual` passes (the pair vector and the two dipole
/// scales).
///
/// Test: central differences of the sum of the Coulomb energies with the terms rebuilt at
/// displaced geometries (CN fixed) and at displaced CNs (geometry fixed), populations fixed
/// (1e-7).
pub fn geometry_gradient(
    params: &GxtbParams,
    layout: &BasisLayout,
    coords: &[[f64; 3]],
    cn: &[f64],
    pop: &Populations<f64>,
) -> MoptResult<CoulombGeometryGradient> {
    check_atoms(layout, cn.len())?;
    let n_atoms = layout.n_atoms();
    let mut positions = vec![[0.0; 3]; n_atoms];
    let mut de_dcn = vec![0.0; n_atoms];
    let q = &pop.shell_charges;
    let shells = &layout.shells;
    // E(1): mu(CN).
    for (s, sh) in shells.iter().enumerate() {
        let z = layout.numbers[sh.atom];
        let dmu = first_order_mu(params, z, sh.local, Dual::variable(cn[sh.atom])).eps;
        de_dcn[sh.atom] += dmu * first_order_switch(pop.atomic_charges[sh.atom]) * q[s];
    }
    // E(2), E(3): gamma and tau through R and U'(CN).
    let hard: Vec<Dual> = shells
        .iter()
        .map(|s| {
            shell_hardness(
                params,
                layout.numbers[s.atom],
                s.local,
                Dual::variable(cn[s.atom]),
            )
        })
        .collect();
    let reference: Vec<f64> = shells
        .iter()
        .map(|s| {
            let z = layout.numbers[s.atom];
            params.reference_occupation(z, s.local) - params.shell_valence_electrons(z, s.local)
        })
        .collect();
    let gamma3: Vec<f64> = shells
        .iter()
        .map(|s| params.hubbard_derivative(layout.numbers[s.atom]) * params.third_order_kshell(s.l))
        .collect();
    let mut de_du = vec![0.0; shells.len()];
    for i in 0..shells.len() {
        for j in 0..shells.len() {
            let (a, b) = (shells[i].atom, shells[j].atom);
            let same = a == b;
            let (d, r) = if same {
                ([0.0; 3], 0.0)
            } else {
                pair_vector(coords, a, b)
            };
            let wg = 0.5 * q[i] * q[j] + if same { 0.0 } else { q[i] * reference[j] };
            let wt = gamma3[i] * q[i] * q[i] * q[j] / 3.0;
            let x = [r, hard[i].re, hard[j].re];
            let (_, g) = eval_value_and_gradient(&x, |v| {
                let eta = harmonic_mean(v[1], v[2]);
                Dual::constant(wg) * second_order_kernel(v[0], eta)
                    + Dual::constant(wt) * third_order_kernel(same, v[0], eta)
            });
            de_du[i] += g[1];
            de_du[j] += g[2];
            if !same {
                for k in 0..3 {
                    positions[a][k] += g[0] * d[k] / r;
                    positions[b][k] -= g[0] * d[k] / r;
                }
            }
        }
    }
    for (s, sh) in shells.iter().enumerate() {
        de_dcn[sh.atom] += de_du[s] * hard[s].eps;
    }
    // AES: the pair vector and the dipole scales.
    let aes = Multipole::new(params, &layout.numbers, coords, cn)?;
    for (a, b, d) in aes.pairs() {
        let (sa, sb) = (Multipole::site(pop, a), Multipole::site(pop, b));
        let lift = |s: &Site<f64>| Site {
            q: Dual::constant(s.q),
            mu: s.mu.map(Dual::constant),
            th: s.th.map(|row| row.map(Dual::constant)),
        };
        let (da, db) = (lift(&sa), lift(&sb));
        let x = [d[0], d[1], d[2], aes.dipole_scale[a], aes.dipole_scale[b]];
        let (_, g) = eval_value_and_gradient(&x, |v| {
            aes_pair_energy([v[0], v[1], v[2]], aes.radii[(a, b)], v[3], v[4], &da, &db)
        });
        for k in 0..3 {
            positions[a][k] += g[k];
            positions[b][k] -= g[k];
        }
        de_dcn[a] +=
            g[3] * params.aes_dipole_scale(layout.numbers[a]) * smooth_sqrt_derivative(cn[a]);
        de_dcn[b] +=
            g[4] * params.aes_dipole_scale(layout.numbers[b]) * smooth_sqrt_derivative(cn[b]);
    }
    Ok(CoulombGeometryGradient { positions, de_dcn })
}

// ---- the terms as functions of geometry, CN and populations together ----

/// The first derivatives of the Coulomb terms (E(1)-E(4), AES) over everything they depend on.
#[derive(Debug, Clone)]
pub struct CoulombDerivatives<T> {
    /// The potentials at `pop`.
    pub potentials: Potentials<T>,
    /// `dE/dR_A` at fixed CN and populations.
    pub positions: Vec<[T; 3]>,
    /// `dE/dCN_A`.
    pub de_dcn: Vec<T>,
}

/// `df/dCN` of the smoothed square root, generic (zero where the root is constant).
pub(crate) fn smooth_sqrt_slope<T: GxtbScalar>(cn: T) -> T {
    let shifted = cn + c(super::basis::SQRT_EPS);
    if shifted.val() > 0.0 {
        c::<T>(0.5) / shifted.sqrt()
    } else {
        T::zero()
    }
}

fn difference<T: GxtbScalar>(a: &[T; 3], b: &[T; 3]) -> [T; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The per-shell constants of the Coulomb terms.
struct ShellConstants {
    /// `pa_tb3_hubbard_derivs pg_tb3_kshell`.
    gamma3: Vec<f64>,
    /// `n0 - Z` of the second-order reference.
    reference: Vec<f64>,
}

impl ShellConstants {
    fn new(params: &GxtbParams, layout: &BasisLayout) -> Self {
        Self {
            gamma3: layout
                .shells
                .iter()
                .map(|s| {
                    params.hubbard_derivative(layout.numbers[s.atom])
                        * params.third_order_kshell(s.l)
                })
                .collect(),
            reference: layout
                .shells
                .iter()
                .map(|s| {
                    let z = layout.numbers[s.atom];
                    params.reference_occupation(z, s.local)
                        - params.shell_valence_electrons(z, s.local)
                })
                .collect(),
        }
    }
}

/// `(gamma, dgamma/dR, dgamma/deta)` and `(tau, dtau/dR, dtau/deta)` of two shells, in closed
/// form.
fn kernel_slopes<T: GxtbScalar>(same: bool, r: T, eta: T) -> ([T; 3], [T; 3]) {
    let k = c::<T>(SECOND_ORDER_K);
    let e = (-(k * r)).exp() / eta;
    let g = T::one() / (r + e);
    let g2 = g * g;
    let gamma = [g, -(g2 * (T::one() - k * e)), g2 * e / eta];
    let tau = if same {
        let t = c::<T>(THIRD_ORDER_ONSITE);
        [t * eta * eta, T::zero(), t * c(2.0) * eta]
    } else {
        // tau = k u exp(-x) (1 - x/2), u = R/eta, x = kx u.
        let u = r / eta;
        let x = c::<T>(THIRD_ORDER_KX) * u;
        let ex = c::<T>(THIRD_ORDER_K) * (-x).exp();
        let d = ex * (T::one() - c::<T>(2.0) * x + c::<T>(0.5) * x * x);
        [
            u * ex * (T::one() - c::<T>(0.5) * x),
            d / eta,
            -(d * u / eta),
        ]
    };
    (gamma, tau)
}

/// The AES of one pair with every first derivative: `dE/dr`, `(dE/ds_a, dE/ds_b)` and the
/// potentials of both sites (`r`, `sa`, `sb` as in [`aes_pair_energy`], all of them variable).
#[allow(clippy::type_complexity)]
fn aes_pair_derivatives<T: GxtbScalar>(
    r: &[T; 3],
    r0: f64,
    sa: T,
    sb: T,
    a: &Site<T>,
    b: &Site<T>,
) -> ([T; 3], [T; 2], [(T, [T; 3], [[T; 3]; 3]); 2]) {
    let (two, three, five) = (c::<T>(2.0), c::<T>(3.0), c::<T>(5.0));
    let r2 = dot3(r, r);
    let rr = r2.sqrt();
    let inv = T::one() / rr;
    let inv2 = inv * inv;
    let f = aes_damping(rr, r0);
    // g_n = f_n / R^n and (1/R) dg_n/dR for n = 3, 5, 7, 9.
    let mut g = [T::zero(); 4];
    let mut dg = [T::zero(); 4];
    let mut power = inv2 * inv;
    for k in 0..4 {
        let x = c::<T>(AES_STEEPNESS[k]) * (rr - c(r0));
        let df = c::<T>(0.5 * AES_K[k] * AES_STEEPNESS[k] * super::scalar::TWO_OVER_SQRT_PI)
            * (-(x * x)).exp();
        g[k] = f[k] * power;
        dg[k] = (df * power - c::<T>((2 * k + 3) as f64) * g[k] * inv) * inv;
        power = power * inv2;
    }
    g[3] = g[3] / three;
    dg[3] = dg[3] / three;
    let mra = dot3(&a.mu, r);
    let mrb = dot3(&b.mu, r);
    let mm = dot3(&a.mu, &b.mu);
    let tra = mat_vec(&a.th, r);
    let trb = mat_vec(&b.th, r);
    let rtra = dot3(r, &tra);
    let rtrb = dot3(r, &trb);
    let tam = dot3(&tra, &b.mu);
    let tbm = dot3(&trb, &a.mu);
    let tt2 = dot3(&tra, &trb);
    let mut tt = T::zero();
    for i in 0..3 {
        for j in 0..3 {
            tt += a.th[i][j] * b.th[j][i];
        }
    }
    let (s_ab, qa, qb) = (sa * sb, a.q, b.q);
    let dd = three * mra * mrb - mm * r2;
    let (e35a, e35b) = (c::<T>(35.0), c::<T>(20.0));
    let p3 = sb * qa * mrb - sa * qb * mra;
    let p5 = qb * rtra + qa * rtrb - s_ab * dd;
    let mta = five * rtra * mrb - two * tam * r2;
    let mtb = five * mra * rtrb - two * tbm * r2;
    let p7 = sb * mta - sa * mtb;
    let p9 = e35a * rtra * rtrb - e35b * tt2 * r2 + three * tt * r2 * r2;
    let tamu = mat_vec(&a.th, &b.mu);
    let tbmu = mat_vec(&b.th, &a.mu);
    let tatb = mat_vec(&a.th, &trb);
    let tbta = mat_vec(&b.th, &tra);
    let radial = dg[0] * p3 + dg[1] * p5 + dg[2] * p7 + dg[3] * p9;
    let dr: [T; 3] = std::array::from_fn(|k| {
        let g3 = sb * qa * b.mu[k] - sa * qb * a.mu[k];
        let g5 = two * (qb * tra[k] + qa * trb[k])
            - s_ab * (three * (a.mu[k] * mrb + mra * b.mu[k]) - two * mm * r[k]);
        let g7 = sb
            * (c::<T>(10.0) * tra[k] * mrb + five * rtra * b.mu[k]
                - two * tamu[k] * r2
                - c::<T>(4.0) * tam * r[k])
            - sa * (five * a.mu[k] * rtrb + c::<T>(10.0) * mra * trb[k]
                - two * tbmu[k] * r2
                - c::<T>(4.0) * tbm * r[k]);
        let g9 = c::<T>(70.0) * (tra[k] * rtrb + rtra * trb[k])
            - e35b * (tatb[k] + tbta[k]) * r2
            - c::<T>(40.0) * tt2 * r[k]
            + c::<T>(12.0) * tt * r2 * r[k];
        radial * r[k] + g[0] * g3 + g[1] * g5 + g[2] * g7 + g[3] * g9
    });
    let ds = [
        -(g[0] * qb * mra) - g[1] * sb * dd - g[2] * mtb,
        g[0] * qa * mrb - g[1] * sa * dd + g[2] * mta,
    ];
    let pa = {
        let q = g[0] * sb * mrb + g[1] * rtrb;
        let mu: [T; 3] = std::array::from_fn(|k| {
            -(g[0] * sa * qb * r[k])
                - s_ab * g[1] * (three * r[k] * mrb - b.mu[k] * r2)
                - g[2] * sa * (five * r[k] * rtrb - two * trb[k] * r2)
        });
        let th: [[T; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                r[i] * r[j] * (g[1] * qb + g[2] * sb * five * mrb + g[3] * e35a * rtrb)
                    - g[2] * sb * two * r2 * b.mu[i] * r[j]
                    + g[3] * (three * r2 * r2 * b.th[i][j] - e35b * r2 * trb[i] * r[j])
            })
        });
        (q, mu, th)
    };
    let pb = {
        let q = g[1] * rtra - g[0] * sa * mra;
        let mu: [T; 3] = std::array::from_fn(|k| {
            g[0] * sb * qa * r[k] - s_ab * g[1] * (three * r[k] * mra - a.mu[k] * r2)
                + g[2] * sb * (five * rtra * r[k] - two * tra[k] * r2)
        });
        let th: [[T; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                r[i] * r[j] * (g[1] * qa - g[2] * sa * five * mra + g[3] * e35a * rtra)
                    + g[2] * sa * two * r2 * a.mu[i] * r[j]
                    + g[3] * (three * r2 * r2 * a.th[i][j] - e35b * r2 * tra[i] * r[j])
            })
        });
        (q, mu, th)
    };
    (dr, ds, [pa, pb])
}

/// All first derivatives of the Coulomb terms with positions, g-xTB CNs and populations
/// variable together (the Hessian pushes [`Dual`] numbers through: the tangent of the
/// potentials and of [`geometry_gradient`] along a joint change).
///
/// Test: with `f64` against [`geometry_gradient`] and the potentials of the terms (1e-12); with
/// [`Dual`] against central differences along a joint change (1e-8).
pub fn derivatives<T: GxtbScalar>(
    params: &GxtbParams,
    layout: &BasisLayout,
    coords: &[[T; 3]],
    cn: &[T],
    pop: &Populations<T>,
) -> MoptResult<CoulombDerivatives<T>> {
    check_atoms(layout, cn.len())?;
    check_atoms(layout, coords.len())?;
    let n_atoms = layout.n_atoms();
    let z0 = T::zero();
    let mut positions = vec![[z0; 3]; n_atoms];
    let mut de_dcn = vec![z0; n_atoms];
    let mut pot = Potentials::zeros(layout);
    let q = &pop.shell_charges;
    let shells = &layout.shells;
    let consts = ShellConstants::new(params, layout);
    let slope: Vec<T> = cn.iter().map(|&x| smooth_sqrt_slope(x)).collect();
    // E(1).
    for a in 0..n_atoms {
        let z = layout.numbers[a];
        let qa = pop.atomic_charges[a];
        let sw = first_order_switch(qa);
        let mut sum = z0;
        for s in layout.atom_shells[a].clone() {
            let ipea = c::<T>(params.ipea(z, shells[s].local));
            let mu = first_order_mu(params, z, shells[s].local, cn[a]);
            pot.shell[s] += mu * sw;
            sum += mu * q[s];
            de_dcn[a] += ipea * c(params.ipea_cn(z)) * slope[a] * sw * q[s];
        }
        add_atom_potential(
            &mut pot,
            &layout.atom_shells,
            a,
            sum * first_order_switch_derivative(qa),
        );
    }
    // E(2), E(3), pair by pair (i <= j).
    let hard: Vec<T> = shells
        .iter()
        .map(|s| shell_hardness(params, layout.numbers[s.atom], s.local, cn[s.atom]))
        .collect();
    let dhard: Vec<T> = shells
        .iter()
        .map(|s| {
            let z = layout.numbers[s.atom];
            c::<T>(params.hubbard(z) * params.shell_hubbard(z, s.local) * params.hubbard_cn(z))
                * slope[s.atom]
        })
        .collect();
    let third = c::<T>(1.0 / 3.0);
    let g2: Vec<T> = (0..q.len())
        .map(|i| c::<T>(consts.gamma3[i]) * q[i] * q[i])
        .collect();
    let mut de_du = vec![z0; shells.len()];
    for a in 0..n_atoms {
        for b in a..n_atoms {
            let same = a == b;
            let d = difference(&coords[a], &coords[b]);
            let r = if same { z0 } else { dot3(&d, &d).sqrt() };
            let mut slope_r = z0;
            for i in layout.atom_shells[a].clone() {
                for j in layout.atom_shells[b].clone() {
                    if same && j < i {
                        continue;
                    }
                    let sum = hard[i] + hard[j];
                    let eta = c::<T>(2.0) * hard[i] * hard[j] / sum;
                    let (g, t) = kernel_slopes(same, r, eta);
                    // Both orders of a pair i != j, the diagonal once.
                    let (wg, wt) = if i == j {
                        pot.shell[i] += g[0] * q[i];
                        pot.shell[i] += t[0] * c::<T>(consts.gamma3[i]) * q[i] * q[i];
                        (c::<T>(0.5) * q[i] * q[i], third * g2[i] * q[i])
                    } else {
                        let (ri, rj) = if same {
                            (0.0, 0.0)
                        } else {
                            (consts.reference[i], consts.reference[j])
                        };
                        pot.shell[i] += g[0] * (q[j] + c(rj));
                        pot.shell[j] += g[0] * (q[i] + c(ri));
                        let (gi, gj) = (c::<T>(consts.gamma3[i]), c::<T>(consts.gamma3[j]));
                        pot.shell[i] += t[0] * third * (c::<T>(2.0) * gi * q[i] * q[j] + g2[j]);
                        pot.shell[j] += t[0] * third * (c::<T>(2.0) * gj * q[j] * q[i] + g2[i]);
                        (
                            q[i] * q[j] + q[i] * c(rj) + q[j] * c(ri),
                            third * (g2[i] * q[j] + g2[j] * q[i]),
                        )
                    };
                    let de_deta = wg * g[2] + wt * t[2];
                    // d eta / dU_i = 2 U_j^2 / (U_i + U_j)^2.
                    let s2 = c::<T>(2.0) / (sum * sum);
                    if i == j {
                        // eta = U_i.
                        de_du[i] += de_deta;
                    } else {
                        de_du[i] += de_deta * s2 * hard[j] * hard[j];
                        de_du[j] += de_deta * s2 * hard[i] * hard[i];
                    }
                    if !same {
                        slope_r += wg * g[1] + wt * t[1];
                    }
                }
            }
            if !same {
                let f = slope_r / r;
                for k in 0..3 {
                    positions[a][k] += f * d[k];
                    positions[b][k] -= f * d[k];
                }
            }
        }
    }
    for (s, sh) in shells.iter().enumerate() {
        de_dcn[sh.atom] += de_du[s] * dhard[s];
    }
    // E(4).
    for (s, sh) in shells.iter().enumerate() {
        let f = FOURTH_ORDER_GAMMA * params.fourth_order_kshell(sh.l) / 24.0;
        pot.shell[s] += c::<T>(4.0 * f) * q[s] * q[s] * q[s];
    }
    // AES.
    let scale: Vec<T> = (0..n_atoms)
        .map(|a| T::one() + c::<T>(params.aes_dipole_scale(layout.numbers[a])) * smooth_sqrt(cn[a]))
        .collect();
    for a in 0..n_atoms {
        for b in a + 1..n_atoms {
            let d = difference(&coords[a], &coords[b]);
            if dot3(&d, &d).val().sqrt() <= MIN_DISTANCE {
                continue;
            }
            let (za, zb) = (layout.numbers[a], layout.numbers[b]);
            let (dr, ds, pots) = aes_pair_derivatives(
                &d,
                aes_radius(params, za, zb),
                scale[a],
                scale[b],
                &Multipole::site(pop, a),
                &Multipole::site(pop, b),
            );
            for k in 0..3 {
                positions[a][k] += dr[k];
                positions[b][k] -= dr[k];
            }
            de_dcn[a] += ds[0] * c(params.aes_dipole_scale(za)) * slope[a];
            de_dcn[b] += ds[1] * c(params.aes_dipole_scale(zb)) * slope[b];
            for (atom, (v, u, w)) in [a, b].into_iter().zip(pots) {
                add_atom_potential(&mut pot, &layout.atom_shells, atom, v);
                for k in 0..3 {
                    pot.dipole[atom][k] += u[k];
                }
                let w = fold_quadrupole(&w);
                for k in 0..6 {
                    pot.quadrupole[atom][k] += w[k];
                }
            }
        }
    }
    Ok(CoulombDerivatives {
        potentials: pot,
        positions,
        de_dcn,
    })
}

/// The energy of the Coulomb terms (E(1)-E(4), AES) with positions, g-xTB CNs and populations
/// variable together (the third derivatives push jets of order three through).
pub fn energy<T: GxtbScalar>(
    params: &GxtbParams,
    layout: &BasisLayout,
    coords: &[[T; 3]],
    cn: &[T],
    pop: &Populations<T>,
) -> MoptResult<T> {
    check_atoms(layout, cn.len())?;
    check_atoms(layout, coords.len())?;
    let n_atoms = layout.n_atoms();
    let q = &pop.shell_charges;
    let shells = &layout.shells;
    let consts = ShellConstants::new(params, layout);
    let mut e = T::zero();
    for (s, sh) in shells.iter().enumerate() {
        let z = layout.numbers[sh.atom];
        e += first_order_mu(params, z, sh.local, cn[sh.atom])
            * first_order_switch(pop.atomic_charges[sh.atom])
            * q[s];
        let q2 = q[s] * q[s];
        e += c::<T>(FOURTH_ORDER_GAMMA * params.fourth_order_kshell(sh.l) / 24.0) * q2 * q2;
    }
    let hard: Vec<T> = shells
        .iter()
        .map(|s| shell_hardness(params, layout.numbers[s.atom], s.local, cn[s.atom]))
        .collect();
    let third = c::<T>(1.0 / 3.0);
    let g2: Vec<T> = (0..q.len())
        .map(|i| c::<T>(consts.gamma3[i]) * q[i] * q[i])
        .collect();
    let scale: Vec<T> = (0..n_atoms)
        .map(|a| T::one() + c::<T>(params.aes_dipole_scale(layout.numbers[a])) * smooth_sqrt(cn[a]))
        .collect();
    for a in 0..n_atoms {
        for b in a..n_atoms {
            let same = a == b;
            let d = difference(&coords[a], &coords[b]);
            let r = if same { T::zero() } else { dot3(&d, &d).sqrt() };
            for i in layout.atom_shells[a].clone() {
                for j in layout.atom_shells[b].clone() {
                    if same && j < i {
                        continue;
                    }
                    let eta = harmonic_mean(hard[i], hard[j]);
                    let g = second_order_kernel(r, eta);
                    let t = third_order_kernel(same, r, eta);
                    if i == j {
                        e += c::<T>(0.5) * g * q[i] * q[i] + third * t * g2[i] * q[i];
                    } else {
                        let mut w = q[i] * q[j];
                        if !same {
                            w += q[i] * c(consts.reference[j]) + q[j] * c(consts.reference[i]);
                        }
                        e += g * w + third * t * (g2[i] * q[j] + g2[j] * q[i]);
                    }
                }
            }
            if !same && r.val() > MIN_DISTANCE {
                e += aes_pair_energy(
                    d,
                    aes_radius(params, layout.numbers[a], layout.numbers[b]),
                    scale[a],
                    scale[b],
                    &Multipole::site(pop, a),
                    &Multipole::site(pop, b),
                );
            }
        }
    }
    Ok(e)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::density::tests::{check_potentials, closed_shell_fixtures};
    use super::*;

    fn params() -> &'static GxtbParams {
        GxtbParams::get().unwrap()
    }

    struct Terms {
        first: FirstOrder,
        second: SecondOrder,
        third: ThirdOrder,
        fourth: FourthOrder,
        aes: Multipole,
    }

    fn terms(layout: &BasisLayout, coords: &[[f64; 3]], cn: &[f64]) -> Terms {
        let p = params();
        let second = SecondOrder::new(p, layout, coords, cn).unwrap();
        Terms {
            first: FirstOrder::new(p, layout, cn).unwrap(),
            third: ThirdOrder::new(p, layout, coords, &second).unwrap(),
            fourth: FourthOrder::new(p, layout),
            aes: Multipole::new(p, &layout.numbers, coords, cn).unwrap(),
            second,
        }
    }

    impl Terms {
        fn total(&self, pop: &Populations<f64>) -> f64 {
            self.first.energy(pop)
                + self.second.energy(pop)
                + self.third.energy(pop)
                + self.fourth.energy(pop)
                + self.aes.energy(pop)
        }
    }

    /// Every term at gxtb-rs's densities (`matrices.energy_density`) against its per-term
    /// energies at exactly those densities (`matrices.step_from_energy_density`).
    #[test]
    fn the_coulomb_energies_are_those_of_gxtb_rs() {
        let mut worst = [0.0_f64; 5];
        for f in closed_shell_fixtures(&[]) {
            let pop = f.populations("energy_density");
            let t = terms(&f.layout(), &f.coords(), &f.cn);
            let r = |k: &str| f.step_term(k);
            let pairs = [
                (t.first.energy(&pop), r("charge.first_onsite")),
                (
                    t.second.energy(&pop),
                    r("charge.second") + r("charge.second_reference"),
                ),
                (t.third.energy(&pop), r("charge.third_twobody")),
                (t.fourth.energy(&pop), r("charge.fourth")),
                (t.aes.energy(&pop), r("aes")),
            ];
            for (k, (mine, theirs)) in pairs.iter().enumerate() {
                let dev = (mine - theirs).abs();
                worst[k] = worst[k].max(dev);
                println!("{} term {k}: {mine:.12} {theirs:.12} {dev:.1e}", f.name());
            }
        }
        println!("largest deviations (E1, E2, E3, E4, AES): {worst:?}");
        for w in worst {
            assert!(w <= 1e-9, "{worst:?}");
        }
    }

    #[test]
    fn the_potentials_are_the_gradients_of_the_energies() {
        for f in closed_shell_fixtures(&["H2O", "Ni(CO)4", "CeF4"]) {
            let mut pop = f.populations("energy_density");
            // Away from the symmetric point of a converged density.
            for (k, d) in pop.dipoles.iter_mut().enumerate() {
                d[0] += 0.01 * (k as f64 + 1.0);
            }
            let t = terms(&f.layout(), &f.coords(), &f.cn);
            let l = f.layout();
            let devs = [
                check_potentials(&t.first, &l, &pop),
                check_potentials(&t.second, &l, &pop),
                check_potentials(&t.third, &l, &pop),
                check_potentials(&t.fourth, &l, &pop),
                check_potentials(&t.aes, &l, &pop),
            ];
            println!("{}: potential deviations {devs:?}", f.name());
            for d in devs {
                assert!(d <= 1e-11, "{}: {devs:?}", f.name());
            }
        }
    }

    #[test]
    fn the_geometry_gradient_is_that_of_the_energy() {
        for f in closed_shell_fixtures(&["H2O", "HCN", "Ni(CO)4", "CeF4"]) {
            let p = params();
            let layout = f.layout();
            let coords = f.coords();
            let pop = f.populations("energy_density");
            let g = geometry_gradient(p, &layout, &coords, &f.cn, &pop).unwrap();
            // Fourth-order central differences; in the CN with a step of 1e-3 CN, because
            // `f = sqrt(CN)` is steep at the small CNs of CeF4 (F: 0.013).
            let diff = |e: &dyn Fn(f64) -> f64, h: f64| {
                (8.0 * (e(h) - e(-h)) - (e(2.0 * h) - e(-2.0 * h))) / (12.0 * h)
            };
            let (mut wr, mut wc) = (0.0_f64, 0.0_f64);
            for a in 0..coords.len() {
                for k in 0..3 {
                    let e = |s: f64| {
                        let mut x = coords.clone();
                        x[a][k] += s;
                        terms(&layout, &x, &f.cn).total(&pop)
                    };
                    wr = wr.max((diff(&e, 1e-3) - g.positions[a][k]).abs());
                }
                let e = |s: f64| {
                    let mut cn = f.cn.clone();
                    cn[a] += s;
                    terms(&layout, &coords, &cn).total(&pop)
                };
                wc = wc.max((diff(&e, 1e-3 * f.cn[a].min(1.0)) - g.de_dcn[a]).abs());
            }
            println!(
                "{}: Coulomb geometry gradient deviation: positions {wr:.1e}, CN {wc:.1e}",
                f.name()
            );
            assert!(wr <= 1e-7 && wc <= 1e-7, "{}: {wr:e} {wc:e}", f.name());
        }
    }
}
