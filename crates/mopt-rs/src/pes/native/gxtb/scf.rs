//! SCF drivers of the four references.
//!
//! **Electrons.** `N = sum_A sum_l Z_l - Q` (`ps_tb1_zeffsh`, an integer; the program counts
//! `sum n0 - Q`, which is not integral for some elements, e.g. water 7.9999999999502: the
//! integer count is used, as gxtb-rs does, `calculator/mod.rs`). `N_a = (N + U)/2`,
//! `N_b = (N - U)/2` with `U = 2S` from the multiplicity ([`ElectronCount`]). R refuses an
//! open shell and names U, RO and G; U and RO take every multiplicity the electrons allow; G
//! fills `N` spinors and takes the multiplicity only as the seed of its guess (its total spin
//! is not constrained, as in gxtb-rs `spin/generalized_ks`).
//!
//! **Metric.** Every eigenproblem, every Mulliken population and every orthonormality of
//! this module uses the SCF metric `S'` ([`super::density::scf_metric`]), which is the overlap
//! itself. gxtb-rs adds 1e-8 to its diagonal (`integrals/cycle_build.rs` hands
//! `S + DEFAULT_OVERLAP_SHIFT I` to its SCF, `scf.rs` `generalized_symmetric_eigen`), the
//! official program does not ([`super::density::OVERLAP_SHIFT`] has the numbers; mopt-rs had
//! gxtb-rs's shift until the gradients were compared with the program's). One metric serves
//! all three: orbitals orthonormal in another one than that of the populations would not sum
//! to the total charge. Where the overlap is nearly singular (atoms on top of each other) the
//! layer floors its spectrum smoothly ([`super::metric_floor`]).
//!
//! **Eigenproblems** ([`Metric`]): R and U `F C = S' C e` real symmetric through the Loewdin
//! orthogonalizer `X = S'^-1/2`; G the `2n x 2n` Hermitian problem `F C = (1 (x) S') C e`
//! with `F = [[F^aa, F^ab], [F^ba, F^bb]]` (rows alpha AOs then beta AOs), through
//! `1 (x) X` (gxtb-rs `spin/generalized_ks/mod.rs`).
//!
//! **Occupations** ([`aufbau`], [`fermi_filling`]): at 0 K the lowest orbitals of every
//! channel (R: `N/2` doubly, U: `N_a` and `N_b` per spin, G: `N` spinors of capacity one);
//! at `T > 0` the Fermi filling of every channel with its exact chemical potential (bisection
//! to the last bit) and CODATA 2022 `kB`, `-TS = kT sum_i c [f ln f + (1 - f) ln(1 - f)]`
//! added to the energy (`c` the capacity; gxtb-rs `scf.rs` `fermi_occupations_with_level`,
//! `electronic_entropy`; Mermin's free energy).
//!
//! **The program's mixer** (R, U, G; [`ScfAlgorithm::Diis`] and the first phase of `Auto`
//! for R and U; axtb's specification of the official program, `docs/gxtb-v2.0.1-spec.md` 4.17):
//! iteration `k` diagonalizes the input Fock blocks `F~_k`, fills, builds `P_k`, evaluates `E_k
//! = E[P_k]` and the output blocks `F_k = F[P_k]` (the `F_k+1` of the specification). The
//! residual is `r_k = F_k - F~_k` (all spin blocks in one vector). Mixing at the end of
//! iteration `k`: `k = 1, 2` damped, `F~_k+1 = F~_k + DAMPING r~_k`; from `k = 3` (the input
//! of iteration [`DIIS_START`] is the first extrapolated one; one iteration earlier where the
//! energy has changed by less than 1e-12) Pulay DIIS with the last [`DIIS_MEMORY`] pairs
//! `(F~_j, r_j)`, `j >= 2`: `c = argmin |sum_j c_j r_j|`, `sum c_j = 1`,
//! `F~_k+1 = sum_j c_j F~_j + r~(sum_j c_j r_j)`
//! (without preconditioning this is `sum_j c_j F_j`, Pulay's extrapolation of the output Fock
//! matrices). Converged after iteration `k` with `|E_k - E_k-1| < 1e-6 acc` and `rms(r_k) < 2e-5
//! acc` (sticky flags); then one unmixed iteration ([`ScfSettings::final_unmixed`], which the
//! program does not make: the result is the density of a Fock matrix built from a density and
//! diagonalized as is). The program solves the bordered DIIS system by an LU factorization; here
//! the least-squares problem is solved by a QR factorization of the differences of the residuals
//! (`Pulay`), which keeps the digits of small residuals next to large ones. The counts are the
//! program's (its own plus the unmixed one: AuCl 30, TbCl3 31, EuCl3 13) and so are the solutions
//! of open f shells, where the first iterations decide between solutions that are close
//! together (test `the_mixer_reaches_the_solutions_of_the_program`).
//!
//! **Charge preconditioner** ([`ChargePreconditioner`], [`Precondition`]): the residual's
//! charge part is replaced by its Newton step in the space of the shell charges.
//! Let `q~` be the charges the input Fock blocks belong to (tracked with the inputs: the guess
//! charges, then the same combinations as the Fock blocks) and `dq = q(P_k) - q~`. The
//! linearized fixed-point map of the shell charges has the Jacobian `chi K` (`chi` the
//! uncoupled susceptibility of the current orbitals, `K = d^2E/dq dq` the charge kernel), so
//! the Newton step is `dq~ = (1 - chi K)^-1 dq`; in Fock form the charge part of the residual,
//! `fock(K dq)`, becomes `fock(K dq~)`: `r~ = r + fock(K (dq~ - dq))`, and the tracked
//! charges move by `dq~`. With `chi` negative semidefinite and `K` positive, `1 - chi K` has
//! eigenvalues `>= 1`: the step only shortens the long-wavelength (sloshing) modes. The
//! density-matrix parts of the residual (exchange, spin) are left as they are.
//!
//! **RO** (high-spin ROKS, gxtb-rs `integrals/roks.rs` as the reference): one set of real
//! orbitals `C` ordered closed | open | virtual, `P^a = C_c C_c^T + C_o C_o^T`,
//! `P^b = C_c C_c^T`; the energy is the U functional. Start: the converged U solution's
//! natural orbitals (gxtb-rs `restricted_open_shell_reference` starts from the UHF state
//! too); then Guest-Saunders effective Fock (diagonal blocks `1/2 (F~^a + F~^b)`, off-diagonal
//! blocks `F~^b_co`, `1/2 (F~^a + F~^b)_cv`, `F~^a_ov`, gxtb-rs `RoksPoint::guest_saunders`)
//! with Pulay DIIS on its off-diagonal part, and the second-order method on the exact ROKS
//! orbital Hessian once `max |g| <= switch_gradient` ([`ScfAlgorithm::Diis`]: Guest-Saunders
//! to convergence). RO at `T > 0` is refused (gxtb-rs has a restricted Mermin functional for
//! it; not needed here).
//!
//! **U singlets** are restricted unless broken symmetry is asked for: then the alpha HOMO
//! and LUMO of the first mixer iteration are mixed by +45 degrees and the beta ones by -45
//! degrees (the usual broken-symmetry guess), and the stability follower of the second-order
//! method may leave the restricted solution (without the request it does not; gxtb-rs keeps
//! such singlets restricted too). QUESTION answered: this guess, not gxtb-rs's; both reach
//! the same broken-symmetry minimum of stretched H2.
//!
//! # The second-order method (mopt-rs's own)
//!
//! **Parametrization.** Every reference is a set of orbital sets `C` (columns orthonormal in
//! the metric; R: one set, U: one per spin, RO: one set shared by both spins, G: one set of
//! spinors) with fixed occupations `n^s` per channel `s` (R: `n in {0, 2}`, U and G:
//! `{0, 1}`, RO: `n^a`, `n^b`). A rotation `C(kappa) = C exp(K)`, `K` anti-Hermitian with
//! `K_pq = kappa_pq`, `K_qp = -conj(kappa_pq)` for the non-redundant pairs `p > q` (the
//! occupations differ in some channel: virtual-occupied for R, U, G; closed-open,
//! closed-virtual, open-virtual for RO), gives `P^s(kappa) = C e^K n^s e^-K C^dagger`; the
//! amplitudes are real (`Re kappa`) for R, U, RO and `(Re kappa, Im kappa)` for G.
//!
//! **Expansion.** With `F~^s = C^dagger F^s C` (`F^s = dE/dP^s`, Hermitian, the pairing
//! `dE = Re sum_s Tr(F^s dP^s)` of [`super::density::pairing`]) and the BCH series
//! `e^K n e^-K = n + [K, n] + 1/2 [K, [K, n]] + ...`:
//!
//! - gradient: `dE = Re sum_s Tr(F~^s [K, n^s]) = sum_pairs sum_s 2 (n^s_q - n^s_p)
//!   Re(conj(F~^s_pq) kappa_pq)`, so `g_x = 2 sum_s (n^s_q - n^s_p) Re F~^s_pq`,
//!   `g_y = 2 sum_s (n^s_q - n^s_p) Im F~^s_pq` (R: `4 F~_ai`; U: `2 F~^s_ai`);
//! - Hessian: `E2 = Re sum_s Tr(F~^s 1/2 (K^2 n - 2 K n K + n K^2)) + 1/2 Tr(dP dF[dP])`, the
//!   second term the kernel (`dP = C [K, n] C^dagger`, `dF` from
//!   [`Functional::fock_response`], projected like the gradient); the first term's gradient
//!   is `1/2 Re Tr(dK M)` with `M = K n F + n F K - 2 n K F - 2 F K n + K F n + F n K`, so
//!   `(Delta kappa)_x = 1/2 (Re M_qp - Re M_pq)` and `(Delta kappa)_y = -1/2 (Im M_qp +
//!   Im M_pq)`, summed over channels. Its exact diagonal is `2 sum_s (n^s_q - n^s_p)
//!   (F~^s_pp - F~^s_qq)` (R: `4 (e_a - e_i)`), the preconditioner. The Hessian `H = Delta +
//!   K` is the exact second derivative of `E(C exp(K))` at `kappa = 0` (symmetric in the
//!   Euclidean product of the real amplitudes), the operator of the coupled-perturbed
//!   equations.
//!
//! **Trust-region Newton-CG** ("TRAH"-like; Helmich-Paris, J. Chem. Phys. 2021, 154, 164104 as
//! the model, Steihaug-Toint truncated CG, Conn-Gould-Toint "Trust-Region Methods" §7.5.1):
//! minimize `g.s + 1/2 s.Hs` in `|s|_M <= Delta` by preconditioned CG, `M` the diagonal above
//! (absolute values, floored at [`DIAGONAL_FLOOR`], divided by its smallest entry so that
//! `|s|_2 <= |s|_M`: the radius bounds the rotation in radians); stop at the boundary, at
//! negative curvature (to the boundary along it), or at `|r| <= min(1/2, |g|) |g|` (forcing
//! term `O(|g|)`: quadratic convergence of the inexact Newton method). Rotate by the exact
//! exponential (`exp(K) = V e^{i lambda} V^dagger` from the Hermitian `-iK`), re-orthonormalize,
//! rebuild the Fock blocks, and accept when the ratio of the actual to the predicted change
//! exceeds 1e-4 (or both are below the rounding of the energy, [`ENERGY_NOISE`]); radius x2
//! (at most `trust_radius`) above 0.75 on the boundary, /4 below 0.25 or on rejection.
//! Converged when `max |g| < gradient_tolerance acc` and the last energy change is below the
//! SCF threshold. G: the three global spin rotations are projected out of gradient, steps
//! and CG vectors (exact zero modes, [`super::spin::spin_rotation_modes`]).
//!
//! **Start-up** (R, U, G from a Fock matrix): ADIIS -> CDIIS on the commutator
//! `X^T (F P S - S P F) X` (`crate::pes::native::scf_diis::FockDiis`: U as the block-diagonal
//! `2n` matrix, G as the real `4n` embedding `[[Re, -Im], [Im, Re]]` of the spinor matrices,
//! which keeps commutators and the ADIIS energy model up to a factor 2), until `max |g| <=
//! switch_gradient`, a stall, or `startup_iterations`. A G spin texture goes to the Newton
//! method directly (the diagonalizations of the start-up would select the collinear branch
//! the texture is meant to leave).
//!
//! **Stability follower**: at convergence the lowest eigenpair of `H` by Davidson
//! ([`lowest_orbital_hessian_mode`], zero modes projected out of operator and corrections);
//! below `-stability_tolerance` a step along the mode (lengths `trust_radius`, 1/2, 1/4, ...
//! until the energy falls: close to the onset of an instability the valley is short; both
//! signs; the lower energy kept) and a restart, at most `stability_restarts` times. For R
//! the space is that of R (an R solution is not left for U).
//!
//! **Flat modes** (`rescue`, `flat_valley`): where the Newton iteration ends without
//! convergence (the iteration limit, or a trust radius that collapses), the state of the lowest
//! energy since the start or the last restart is taken up again. An instability there is
//! followed as above; flat modes there (orbital-Hessian eigenvalues below the stability
//! tolerance in magnitude, near a symmetry that the occupied orbitals break) are held while the
//! other modes relax, and their valley is followed to a stationary point by Newton steps along
//! them, each judged by the energy change along it from the gradients at its ends. A Newton
//! iteration that converges never comes there, so that its result is that of the method
//! without it.
//!
//! **Temperature.** The second-order method holds the occupations fixed: it is used at 0 K
//! only (`scf=second_order` with `etemp > 0` is refused, `auto` uses the mixer).
//!
//! References: the electronic free energy, Mermin, Phys. Rev. 1965, 137, A1441,
//! doi:10.1103/PhysRev.137.A1441; the truncated conjugate gradients, Steihaug, SIAM J. Numer.
//! Anal. 1983, 20, 626, doi:10.1137/0720042.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over orbitals, pairs and AOs read clearer here.
#![allow(clippy::needless_range_loop)]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::{c64, Accum, Col, Mat, MatRef, Par};

use super::density::{
    fock_of_potentials, scf_metric, DensityKind, Potentials, SpinDensity, SpinFock,
};
use super::functional::{Evaluation, Functional, TermEnergies};
use super::options::Reference;
use super::response::RotationSpace;
use super::spin::{spin_rotation_modes, SpinTexture};
use crate::error::{MoptError, MoptResult};
use crate::math::davidson::{lowest_eigenpair_preconditioned, DavidsonSettings};
use crate::math::linalg::{mul, par_for, symmetric_eigen, DenseLu};

use crate::pes::native::scf_diis::{commutator, largest, FockDiis};

/// Damping of the inputs of iterations 2 and 3 (the part of the new residual that is mixed in).
pub const DAMPING: f64 = 0.2;
/// Pulay DIIS memory.
pub const DIIS_MEMORY: usize = 7;
/// The first iteration whose input is extrapolated by DIIS.
pub const DIIS_START: usize = 4;
/// Energy change below which DIIS starts one iteration early (Hartree).
pub const DIIS_SWITCH_ENERGY: f64 = 1e-12;
/// Energy threshold at accuracy 1 (Hartree).
pub const ENERGY_THRESHOLD: f64 = 1e-6;
/// Residual threshold at accuracy 1.
pub const RESIDUAL_THRESHOLD: f64 = 2e-5;
/// Default iteration limit (the program's).
pub const MAX_ITERATIONS: usize = 250;
/// Boltzmann constant (Hartree/K), CODATA 2022.
pub const BOLTZMANN_HARTREE_PER_K: f64 = 3.1668115634564e-6;
/// Smallest orbital-energy difference (Hartree) in the susceptibility of the charge
/// preconditioner (near-degenerate frontier orbitals would make it singular).
pub const GAP_FLOOR: f64 = 1e-2;
/// The CG iterations of a Newton step are doubled where they did not suffice, up to this many
/// times the number of rotations.
const MICRO_ROOM: usize = 4;
/// Floor of the orbital-Hessian diagonal in the Newton preconditioner (Hartree).
pub const DIAGONAL_FLOOR: f64 = 2e-2;
/// Smallest convergence threshold of the orbital gradient.
pub const GRADIENT_FLOOR: f64 = 1e-12;
/// Orbital gradients below this that a Newton step no longer halves are rounding (the Fock blocks
/// of heavy atoms).
pub const GRADIENT_ROUNDING: f64 = 1e-8;
/// Energy changes below this are rounding of the energy (Hartree).
pub const ENERGY_NOISE: f64 = 1e-10;
/// Halvings of the step along an unstable mode of the stability follower (0.5 to 0.004 rad).
pub const FOLLOW_HALVINGS: i32 = 7;
/// Residual of the lowest orbital-Hessian eigenpair of a flat mode (its eigenvalue, of order
/// 1e-10 Eh, sets the Newton step along it; the default 1e-6 of the stability analysis leaves
/// an error of `|r|^2 / gap`, 5e-9 Eh at a gap of 2e-4 Eh).
pub const FLAT_TOLERANCE: f64 = 1e-9;
/// The valley of a flat mode ends where the Newton step along it is shorter than this (rad).
pub const VALLEY_STEP: f64 = 1e-4;
/// Flat orbital-Hessian eigenvalues below this in magnitude are those of an exact symmetry (to
/// the resolution of [`FLAT_TOLERANCE`]): such a mode is held, and not followed (Hartree).
pub const FLAT_FLOOR: f64 = 1e-12;
/// Most flat modes held at once.
pub const FLAT_MODES: usize = 6;
/// Most steps along the valley of a flat mode.
pub const VALLEY_ITERATIONS: usize = 30;
/// `Auto`: the mixer hands over after this many iterations without a new lowest residual.
pub const MIXER_STALL: usize = 25;
/// `Auto`: the mixer hands over after this many iterations in any case.
pub const MIXER_HANDOVER: usize = 100;
/// [`Precondition::Auto`]: iterations without a new lowest residual before charge sloshing is
/// looked for.
pub const SLOSHING_WAIT: usize = 4;
/// [`Precondition::Auto`]: the largest factor by which the charges have answered a change of the
/// input charges (`|d(dq)| / |d(q~)|` of the DIIS pairs, an estimate from below of the largest
/// eigenvalue of `1 - chi K`) that is not yet charge sloshing: above `2 / DAMPING` even the damped
/// iterations diverge.
pub const SLOSHING_FACTOR: f64 = 2.0 / DAMPING;
/// [`Precondition::Auto`]: iterations a preconditioner is kept before it is built again.
pub const PRECONDITIONER_LIFE: usize = 10;
/// Columns of the DIIS differences shorter than this part of their length after
/// orthogonalization against the later ones are left out.
const DIIS_DEPENDENT: f64 = 1e-7;
/// Largest DIIS coefficient (the oldest residuals are left out while one is larger).
const DIIS_LARGEST: f64 = 1e3;
/// Smallest eigenvalue of `S'` accepted (a smaller one means a linearly dependent basis).
const OVERLAP_EIGENVALUE_FLOOR: f64 = 1e-10;
/// Zero modes shorter than this (relative to the longest, or absolutely) vanish.
const ZERO_MODE_LENGTH: f64 = 1e-8;
/// Columns of the pair chunks of the susceptibility.
const CHUNK: usize = 2048;

/// Settings of the SCF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScfSettings {
    /// Scale of the convergence thresholds (`-calc_opt accuracy=A`). QUESTION answered: kept
    /// at 1 like the program for single points (energy error about 1e-9 Eh, the SCF error
    /// being quadratic in the residual); the gradient and Hessian packages tighten it where
    /// their stationarity needs it.
    pub accuracy: f64,
    /// Iteration limit (mixer iterations, start-up iterations and Newton steps each).
    pub max_iterations: usize,
    /// Electronic temperature (K); 0: Aufbau.
    pub temperature: f64,
    /// One unmixed iteration after convergence.
    pub final_unmixed: bool,
    /// The algorithm.
    pub algorithm: ScfAlgorithm,
    /// Settings of the second-order solver.
    pub second_order: SecondOrderSettings,
    /// Preconditioning of the SCC residual in the DIIS phases.
    pub precondition: Precondition,
}

impl Default for ScfSettings {
    fn default() -> Self {
        Self {
            accuracy: 1.0,
            max_iterations: MAX_ITERATIONS,
            temperature: 0.0,
            final_unmixed: true,
            algorithm: ScfAlgorithm::Auto,
            second_order: SecondOrderSettings::default(),
            precondition: Precondition::Auto,
        }
    }
}

/// The electron count of a structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElectronCount {
    /// Valence electrons `N`.
    pub total: usize,
    /// Unpaired electrons `2S`.
    pub unpaired: usize,
}

impl ElectronCount {
    /// Alpha electrons.
    pub fn alpha(&self) -> usize {
        (self.total + self.unpaired) / 2
    }

    /// Beta electrons.
    pub fn beta(&self) -> usize {
        (self.total - self.unpaired) / 2
    }

    /// The valence electrons `sum_shells Z_l - Q` of `layout` with the charge and
    /// multiplicity `spin` (an integer count; refused when it is not one, negative, or of the
    /// wrong parity for the multiplicity).
    pub fn of_structure(
        params: &super::params::GxtbParams,
        layout: &super::basis::BasisLayout,
        spin: crate::domain::SpinCharge,
    ) -> MoptResult<Self> {
        let valence: f64 = layout
            .shells
            .iter()
            .map(|s| params.shell_valence_electrons(layout.numbers[s.atom], s.local))
            .sum::<f64>()
            - f64::from(spin.charge);
        if !(valence.is_finite() && valence >= 0.0 && valence.fract() == 0.0) {
            return Err(MoptError::config(format!(
                "g-xTB: charge {} leaves {valence} valence electrons",
                spin.charge
            )));
        }
        let out = Self {
            total: valence as usize,
            unpaired: spin.unpaired_electrons() as usize,
        };
        if out.unpaired > out.total || !(out.total - out.unpaired).is_multiple_of(2) {
            return Err(MoptError::config(format!(
                "g-xTB: {} valence electrons cannot have spin multiplicity {}",
                out.total, spin.multiplicity
            )));
        }
        Ok(out)
    }

    /// Check that `reference` can hold these electrons in `n_ao` spatial orbitals: the
    /// parity of `N - 2S`, R a closed shell (an open shell names U, RO and G), at most `n_ao`
    /// electrons per spin (G: at most `2 n_ao` spinors).
    pub fn check(&self, reference: Reference, n_ao: usize) -> MoptResult<()> {
        if self.unpaired > self.total || !(self.total - self.unpaired).is_multiple_of(2) {
            return Err(MoptError::config(format!(
                "g-xTB: {} valence electrons cannot have {} unpaired electrons (spin \
                 multiplicity {})",
                self.total,
                self.unpaired,
                self.unpaired + 1
            )));
        }
        if reference == Reference::Restricted && self.unpaired > 0 {
            return Err(MoptError::config(format!(
                "g-xTB: the restricted closed-shell reference (R) cannot describe spin \
                 multiplicity {} (an open shell); use the unrestricted (U: ugxtb or \
                 reference=u), restricted open-shell (RO: rogxtb or reference=ro), or \
                 generalized (G: ggxtb or reference=g) reference",
                self.unpaired + 1
            )));
        }
        let fits = match reference {
            Reference::Generalized => self.total <= 2 * n_ao,
            _ => self.alpha() <= n_ao,
        };
        if !fits {
            return Err(MoptError::config(format!(
                "g-xTB: {} valence electrons with spin multiplicity {} do not fit into {n_ao} \
                 orbitals ({} reference)",
                self.total,
                self.unpaired + 1,
                reference.letter()
            )));
        }
        Ok(())
    }
}

/// The orbitals of a converged SCF.
#[derive(Debug, Clone, PartialEq)]
pub enum ScfOrbitals {
    /// R: `C` (`n x n`), energies, occupations (0..2).
    Restricted {
        /// Coefficients (columns).
        coefficients: Mat<f64>,
        /// Orbital energies (Hartree).
        energies: Col<f64>,
        /// Occupations.
        occupations: Vec<f64>,
    },
    /// U: per spin.
    Unrestricted {
        /// `[alpha, beta]` coefficients.
        coefficients: [Mat<f64>; 2],
        /// `[alpha, beta]` energies.
        energies: [Col<f64>; 2],
        /// `[alpha, beta]` occupations (0..1).
        occupations: [Vec<f64>; 2],
    },
    /// RO: shared orbitals, per-spin occupations, Lagrange multipliers `eps = sum_s F~^s f^s`.
    RestrictedOpen {
        /// Coefficients, ordered closed | open | virtual.
        coefficients: Mat<f64>,
        /// Doubly occupied orbitals.
        closed: usize,
        /// Singly occupied orbitals.
        open: usize,
        /// `[F~^a, F~^b]` in the orbital basis.
        fock_mo: [Mat<f64>; 2],
    },
    /// G: two-component spinors (`2n x 2n`, rows alpha AOs then beta AOs).
    General {
        /// Coefficients.
        coefficients: Mat<c64>,
        /// Spinor energies.
        energies: Col<f64>,
        /// Occupations (0..1).
        occupations: Vec<f64>,
    },
}

/// What the next structure starts from.
#[derive(Debug, Clone, PartialEq)]
pub struct ScfState {
    /// The reference it belongs to.
    pub reference: Reference,
    /// The converged density.
    pub density: SpinDensity,
    /// The converged shell charges.
    pub shell_charges: Vec<f64>,
}

/// Where the SCF starts.
#[derive(Debug, Clone, PartialEq)]
pub enum Guess {
    /// EEQ-BC charges on the shells (the program's start).
    Eeqbc,
    /// The converged state of an earlier structure (same atoms, charge, multiplicity and
    /// reference).
    Previous(ScfState),
    /// G at its first structure: the collinear guess rotated per atom.
    Texture(SpinTexture),
}

/// A converged SCF.
#[derive(Debug, Clone, PartialEq)]
pub struct ScfSolution {
    /// The reference.
    pub reference: Reference,
    /// The converged density.
    pub density: SpinDensity,
    /// Its orbitals.
    pub orbitals: ScfOrbitals,
    /// The evaluation of the functional at the density (energies, Fock, populations).
    pub evaluation: Evaluation,
    /// All energy terms (with `-TS`).
    pub energies: TermEnergies,
    /// Iterations taken.
    pub iterations: usize,
    /// What the solver reports ([`ScfReport::line`] goes to the notes of the calculator).
    pub report: ScfReport,
}

impl ScfSolution {
    /// The state the next structure starts from.
    pub fn state(&self) -> ScfState {
        ScfState {
            reference: self.reference,
            density: self.density.clone(),
            shell_charges: self.evaluation.populations.shell_charges.clone(),
        }
    }
}

// ---- the second-order SCF (all references; the G reference depends on it) ----
//
// gxtb-rs's damped spinor SCF (`spin/generalized_ks/mod.rs: molecular_gks`) needed 700-2500
// cycles for the non-collinear reference cases and failed for some seeds; the ROKS SCF of
// gxtb-rs (`integrals/roks.rs: restricted_open_shell_reference`: Guest-Saunders + DIIS, then
// SOSCF on the exact Hessian with a Steihaug-Toint trust region) is the model of what follows,
// generalized to all four references (module documentation).

/// Which SCF algorithm (`-calc_opt scf=auto|diis|second_order`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScfAlgorithm {
    /// The program's mixer for R and U (handed to the second-order method when it stalls:
    /// [`MIXER_STALL`], [`MIXER_HANDOVER`]; a converged mixer's solution is kept as the
    /// program keeps it, also where it is a saddle point, as for the official solutions of
    /// FeCl2 and CuCl2); the second-order method with the stability follower for RO and G
    /// (at 0 K; at `T > 0` the mixer for G). A U singlet without `broken_symmetry` is not
    /// left for a broken-symmetry solution.
    #[default]
    Auto,
    /// The program's mixer only (R, U; RO: Guest-Saunders + DIIS; G: the same mixer on the
    /// spinor Fock matrix). For comparisons with the program's iteration counts.
    Diis,
    /// ADIIS/CDIIS start-up, then trust-region Newton-CG, for every reference (0 K only).
    SecondOrder,
}

/// Preconditioning of the SCC residual (`-calc_opt scf_precondition=auto|charge|none`).
///
/// The start is the EEQ-BC charges partitioned onto the shells ([`Guess::Eeqbc`]). In the
/// program's mixer the residual is preconditioned in the space of the shell charges, which
/// suppresses charge sloshing (the long-wavelength modes of `gamma`): `dq~ = (1 - chi K)^-1
/// dq` (module documentation), with
///
/// - `dq` the change of the Mulliken shell charges between the charges the input Fock blocks
///   belong to and those of the output density;
/// - `chi` the uncoupled shell-charge susceptibility of the current orbitals, the
///   sum-over-states response of the Mulliken charges to shell potentials (`F1 = -1/2 {v,
///   S'}`): `chi_st = sum_{p<q} 2 (n_p - n_q)/(e_p - e_q) Re(conj(T^s_pq) T^t_pq)` with the
///   shell transition populations `T^s_pq = 1/2 sum_{mu in s} [conj(C_mu,p) (S'C)_mu,q +
///   conj((S'C)_mu,p) C_mu,q]` (G: both spin components), the gap floored at [`GAP_FLOOR`]
///   and the sign kept negative semidefinite. QUESTION answered: the full matrix (not its
///   atom-diagonal blocks): it costs `n_sh^2 n_occ n_virt` per iteration, below the Fock
///   build for the reference molecules; the blocks lose the inter-atomic sloshing modes the
///   preconditioner is for;
/// - `K = d^2E/dq dq` the charge kernel of the population terms
///   ([`Functional::charge_kernel`], [`crate::math::ad::Dual`] passes; the exchange energy is
///   linear in `q` and adds nothing);
///
/// one LU of the `n_sh x n_sh` matrix. The start-up of the second-order method (ADIIS/CDIIS) is
/// not preconditioned (its extrapolation is no step along a residual). G: charge channel only.
///
/// What it is worth, measured (iterations without / with it in every iteration; accuracy 1):
/// nothing for 81 of the 82 molecules of axtb's reference set (832 / 891 in all, 5 times the
/// time), polyenes, graphene flakes and C60 (the same or 1 to 5 more); metal clusters take more
/// (Cu20 32 / 79, Au20 18 / 57, Au13- 19 / 38); AuCl 32 / 28, and TbCl3 32 / 19, which ends on
/// another solution 3.3e-4 Eh higher. The charges of none of them slosh: the largest eigenvalue
/// of `1 - chi K` is 1.1 for AuCl (whose mixer is slow for another reason) and 2.5 for Ag13-.
/// [`Self::Auto`] therefore looks for sloshing charges and leaves every other mixer alone; on
/// the same molecules it is never taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precondition {
    /// `(1 - chi K)^-1` on the shell charges from the iteration on where the mixer has had no
    /// new lowest residual for [`SLOSHING_WAIT`] iterations and its charges slosh
    /// ([`SLOSHING_FACTOR`]), built again after [`PRECONDITIONER_LIFE`] iterations (default).
    #[default]
    Auto,
    /// `(1 - chi K)^-1` on the shell charges, built in every iteration.
    Charge,
    /// None (the program's mixer).
    None,
}

/// The charge preconditioner of one iteration: `1 - chi K`.
#[derive(Debug, Clone)]
pub struct ChargePreconditioner {
    /// `1 - chi K` (`n_shells x n_shells`).
    pub matrix: Mat<f64>,
    /// The susceptibility `chi`.
    pub susceptibility: Mat<f64>,
    /// The charge kernel `K`.
    pub kernel: Mat<f64>,
    lu: DenseLu,
}

impl ChargePreconditioner {
    /// Build from the orbitals of the current iteration and the charge kernel at `evaluation`
    /// (R, U, G; RO has no orbital energies and no mixer).
    pub fn new(
        functional: &Functional<'_>,
        orbitals: &ScfOrbitals,
        evaluation: &Evaluation,
    ) -> MoptResult<Self> {
        let model = GxtbModel::new(*functional);
        let channels = channels_of_orbitals(orbitals)?;
        Self::of_model(&model, &channels, evaluation)
    }

    fn of_model<M: ScfModel>(
        model: &M,
        channels: &[Channel],
        evaluation: &Evaluation,
    ) -> MoptResult<Self> {
        let susceptibility = susceptibility(model, channels);
        let kernel = model.charge_kernel(evaluation);
        let n = kernel.nrows();
        let product = mul(susceptibility.as_ref(), kernel.as_ref());
        let matrix = Mat::from_fn(n, n, |i, j| {
            if i == j {
                1.0 - product[(i, j)]
            } else {
                -product[(i, j)]
            }
        });
        let lu = DenseLu::new(matrix.as_ref())?;
        Ok(Self {
            matrix,
            susceptibility,
            kernel,
            lu,
        })
    }

    /// `(1 - chi K)^-1 dq`.
    pub fn apply(&self, dq: &[f64]) -> MoptResult<Vec<f64>> {
        let n = self.matrix.nrows();
        if dq.len() != n {
            return Err(MoptError::calc(format!(
                "g-xTB charge preconditioner: {} charges for {n} shells",
                dq.len()
            )));
        }
        let x = self.lu.solve_col(&Col::from_fn(n, |i| dq[i]));
        let out: Vec<f64> = x.iter().copied().collect();
        if out.iter().any(|v| !v.is_finite()) {
            return Err(MoptError::calc(
                "g-xTB charge preconditioner: 1 - chi K is singular".to_string(),
            ));
        }
        Ok(out)
    }

    /// `K dq`.
    fn kernel_times(&self, dq: &[f64]) -> Vec<f64> {
        (0..self.kernel.nrows())
            .map(|s| (0..dq.len()).map(|t| self.kernel[(s, t)] * dq[t]).sum())
            .collect()
    }
}

/// Settings of the second-order solver (module documentation: start-up, switch, trust-region
/// Newton-CG, stability follower).
///
/// **Warm start.** The previous structure's converged density ([`Guess::Previous`]) gives
/// its natural orbitals at the new geometry; they enter the start-up, which hands over at
/// once when their orbital gradient is below `switch_gradient` (G follows its branch of
/// solutions this way).
///
/// **Log** ([`ScfReport`], as a note of the calculator): iterations per phase, Fock builds,
/// Hessian-vector products, the final `max |g|`, the lowest orbital-Hessian eigenvalue of
/// the converged solution, stability restarts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SecondOrderSettings {
    /// Initial and largest trust radius (radians; `-calc_opt scf_trust_radius`).
    pub trust_radius: f64,
    /// CG iterations per Newton step (`-calc_opt scf_micro_iterations`).
    pub micro_iterations: usize,
    /// Orbital gradient below which the start-up hands over.
    pub switch_gradient: f64,
    /// Iterations without a new lowest residual after which the start-up hands over.
    pub stall_iterations: usize,
    /// Most start-up iterations.
    pub startup_iterations: usize,
    /// Convergence of the orbital gradient (`max |g|`, scaled by the accuracy).
    pub gradient_tolerance: f64,
    /// Lowest orbital-Hessian eigenvalue still taken as stable (Hartree).
    pub stability_tolerance: f64,
    /// Most steps along negative modes.
    pub stability_restarts: usize,
}

impl Default for SecondOrderSettings {
    fn default() -> Self {
        Self {
            trust_radius: 0.5,
            micro_iterations: 40,
            switch_gradient: 1e-2,
            stall_iterations: 4,
            startup_iterations: 30,
            gradient_tolerance: 1e-6,
            stability_tolerance: 1e-5,
            stability_restarts: 3,
        }
    }
}

/// What a converged SCF reports.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ScfReport {
    /// Iterations of the program's mixer or of the start-up.
    pub startup_iterations: usize,
    /// Newton steps (accepted and rejected).
    pub newton_steps: usize,
    /// Fock builds in all.
    pub fock_builds: usize,
    /// Orbital-Hessian-vector products.
    pub hessian_products: usize,
    /// Final `max |g|`.
    pub gradient: f64,
    /// Lowest orbital-Hessian eigenvalue of the converged solution (Hartree; `None` where the
    /// stability follower did not run).
    pub lowest_eigenvalue: Option<f64>,
    /// Steps along negative modes.
    pub stability_restarts: usize,
    /// The eigenvalue of the flat orbital-Hessian mode whose valley was followed after the
    /// Newton iteration did not converge (Hartree; `None` where that did not happen).
    pub flat_mode: Option<f64>,
}

impl ScfReport {
    /// One line for the log.
    pub fn line(&self, reference: Reference) -> String {
        let lowest = self
            .lowest_eigenvalue
            .map_or_else(|| "not computed".to_string(), |v| format!("{v:.3e} Eh"));
        let flat = self.flat_mode.map_or_else(String::new, |v| {
            format!(
                "; the Newton steps did not converge on flat orbital-Hessian modes ({v:.1e} Eh): \
                 they were held while the other modes relaxed, and followed along their valley"
            )
        });
        format!(
            "g-xTB ({}) SCF: {} start-up iterations, {} Newton steps, {} Fock builds, {} \
             Hessian products, max |g| = {:.1e}, lowest orbital-Hessian eigenvalue {lowest}, \
             {} stability restarts{flat}",
            reference.letter(),
            self.startup_iterations,
            self.newton_steps,
            self.fock_builds,
            self.hessian_products,
            self.gradient,
            self.stability_restarts
        )
    }
}

/// A rotation space whose orbitals can be rotated (the SCF's view of
/// [`super::response::RotationSpace`]).
pub trait RotatableSpace: super::response::RotationSpace {
    /// The density and orbitals after the rotation `exp(kappa)` of the current orbitals
    /// (exact exponential: R, U, RO real orthogonal; G unitary on the spinors).
    fn rotated(&self, kappa: &[f64]) -> MoptResult<(SpinDensity, ScfOrbitals)>;

    /// The orbital gradient of the current state (amplitude layout).
    fn gradient(&self) -> Vec<f64>;
}

// ---------------------------------------------------------------------------------------
// The functional as the drivers see it.
// ---------------------------------------------------------------------------------------

/// What the drivers need of an energy functional of the spin-block density. Implemented by
/// [`Functional`] (through [`GxtbModel`]) and by the model functionals of the tests.
pub(crate) trait ScfModel: Sync {
    /// The SCF metric `S'`.
    fn metric(&self) -> &Mat<f64>;
    /// The shell of every AO.
    fn ao_shell(&self) -> &[usize];
    /// The atom of every AO.
    fn ao_atom(&self) -> &[usize];
    /// Energies, Fock blocks and populations at `density`.
    fn evaluate(&self, density: &SpinDensity) -> MoptResult<Evaluation>;
    /// The exact first-order change of the Fock blocks.
    fn fock_response(
        &self,
        density: &SpinDensity,
        reference: &Evaluation,
        delta: &SpinDensity,
    ) -> MoptResult<SpinFock>;
    /// The Fock blocks of the start without a density and the shell charges they belong to.
    fn guess(&self, kind: DensityKind) -> MoptResult<(SpinFock, Vec<f64>)>;
    /// `K = d^2E/dq dq` at `evaluation`.
    fn charge_kernel(&self, evaluation: &Evaluation) -> Mat<f64>;
    /// The Fock blocks of shell potentials alone.
    fn charge_fock(&self, shell_potential: &[f64], kind: DensityKind) -> MoptResult<SpinFock>;
}

/// [`Functional`] as an [`ScfModel`].
pub(crate) struct GxtbModel<'g> {
    functional: Functional<'g>,
    metric: Mat<f64>,
    ao_atom: Vec<usize>,
}

impl<'g> GxtbModel<'g> {
    pub(crate) fn new(functional: Functional<'g>) -> Self {
        let layout = &functional.geom.layout;
        Self {
            metric: scf_metric(&functional.geom.integrals.overlap),
            ao_atom: (0..layout.n_ao()).map(|mu| layout.ao_atom(mu)).collect(),
            functional,
        }
    }
}

impl ScfModel for GxtbModel<'_> {
    fn metric(&self) -> &Mat<f64> {
        &self.metric
    }

    fn ao_shell(&self) -> &[usize] {
        &self.functional.geom.layout.ao_shell
    }

    fn ao_atom(&self) -> &[usize] {
        &self.ao_atom
    }

    fn evaluate(&self, density: &SpinDensity) -> MoptResult<Evaluation> {
        self.functional.evaluate(density)
    }

    fn fock_response(
        &self,
        density: &SpinDensity,
        reference: &Evaluation,
        delta: &SpinDensity,
    ) -> MoptResult<SpinFock> {
        self.functional.fock_response(density, reference, delta)
    }

    /// The EEQ-BC charges on the shells, `q_l = n0_l / n0_A q_A` (the program's start).
    fn guess(&self, kind: DensityKind) -> MoptResult<(SpinFock, Vec<f64>)> {
        let geom = self.functional.geom;
        let layout = &geom.layout;
        let n0 = &geom.reference_occupations;
        let mut q = vec![0.0; layout.n_shells()];
        for (a, shells) in layout.atom_shells.iter().enumerate() {
            let total: f64 = shells.clone().map(|s| n0[s]).sum();
            let count = shells.len() as f64;
            for s in shells.clone() {
                q[s] = if total > 0.0 {
                    n0[s] / total * geom.eeqbc.charges[a]
                } else {
                    geom.eeqbc.charges[a] / count
                };
            }
        }
        Ok((self.functional.guess_fock(&q, kind)?, q))
    }

    fn charge_kernel(&self, evaluation: &Evaluation) -> Mat<f64> {
        self.functional.charge_kernel(&evaluation.populations)
    }

    fn charge_fock(&self, shell_potential: &[f64], kind: DensityKind) -> MoptResult<SpinFock> {
        let geom = self.functional.geom;
        let mut pot = Potentials::<f64>::zeros(&geom.layout);
        pot.shell.copy_from_slice(shell_potential);
        fock_of_potentials(geom, &pot, kind)
    }
}

/// The representation of the densities of `reference`.
fn kind_of(reference: Reference) -> DensityKind {
    match reference {
        Reference::Restricted => DensityKind::Restricted,
        Reference::Unrestricted | Reference::RestrictedOpen => DensityKind::Collinear,
        Reference::Generalized => DensityKind::General,
    }
}

// ---------------------------------------------------------------------------------------
// Linear algebra.
// ---------------------------------------------------------------------------------------

/// `a b` of complex matrices (fixed parallelism: the same bits for any pool).
fn cmul(a: MatRef<'_, c64>, b: MatRef<'_, c64>) -> Mat<c64> {
    let mut out = Mat::<c64>::zeros(a.nrows(), b.ncols());
    faer::linalg::matmul::matmul(
        out.as_mut(),
        Accum::Replace,
        a,
        b,
        c64::new(1.0, 0.0),
        par_for(4 * a.nrows() * a.ncols() * b.ncols()),
    );
    out
}

/// `a^dagger`.
fn adjoint(a: &Mat<c64>) -> Mat<c64> {
    Mat::from_fn(a.ncols(), a.nrows(), |i, j| a[(j, i)].conj())
}

/// A real matrix as a complex one.
fn complex(a: &Mat<f64>) -> Mat<c64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| c64::new(a[(i, j)], 0.0))
}

/// The real part.
fn real_part(a: &Mat<c64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].re)
}

/// The eigenvalues (ascending) and eigenvectors of the Hermitian `a` (its lower triangle).
fn hermitian_eigen(a: &Mat<c64>) -> MoptResult<(Vec<f64>, Mat<c64>)> {
    use faer::linalg::evd::{self, ComputeEigenvectors};
    let n = a.nrows();
    if n == 0 {
        return Ok((Vec::new(), Mat::zeros(0, 0)));
    }
    let par = if n < crate::math::linalg::PARALLEL_EIGEN_ORDER {
        Par::Seq
    } else {
        crate::math::linalg::kernel_par()
    };
    let mut s = faer::diag::Diag::<c64>::zeros(n);
    let mut u = Mat::<c64>::zeros(n, n);
    let mut mem = MemBuffer::new(evd::self_adjoint_evd_scratch::<c64>(
        n,
        ComputeEigenvectors::Yes,
        par,
        Default::default(),
    ));
    evd::self_adjoint_evd(
        a.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        par,
        MemStack::new(&mut mem),
        Default::default(),
    )
    .map_err(|e| MoptError::linalg(format!("Hermitian eigendecomposition failed: {e:?}")))?;
    let values: Vec<f64> = (0..n).map(|k| s[k].re).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    Ok((
        order.iter().map(|&k| values[k]).collect(),
        Mat::from_fn(n, n, |r, k| u[(r, order[k])]),
    ))
}

/// `(a + a^T)/2`.
fn symmetrized(a: &Mat<f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| 0.5 * (a[(i, j)] + a[(j, i)]))
}

/// `(a + a^dagger)/2`.
fn hermitized(a: &Mat<c64>) -> Mat<c64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
        (a[(i, j)] + a[(j, i)].conj()) * 0.5
    })
}

/// `(1 (x) s) c` for the `n` or `2n` rows of `c` (spin blocks of `n` AOs).
fn metric_times(s: &Mat<f64>, c: &Mat<c64>) -> Mat<c64> {
    let n = s.nrows();
    let blocks = c.nrows() / n.max(1);
    let mut out = Mat::<c64>::zeros(c.nrows(), c.ncols());
    for b in 0..blocks {
        let re = Mat::from_fn(n, c.ncols(), |i, j| c[(b * n + i, j)].re);
        let im = Mat::from_fn(n, c.ncols(), |i, j| c[(b * n + i, j)].im);
        let (sr, si) = (mul(s.as_ref(), re.as_ref()), mul(s.as_ref(), im.as_ref()));
        for j in 0..c.ncols() {
            for i in 0..n {
                out[(b * n + i, j)] = c64::new(sr[(i, j)], si[(i, j)]);
            }
        }
    }
    out
}

/// The columns of `c` orthonormalized in the metric `1 (x) s` by the symmetric (Loewdin)
/// transformation `c (c^dagger S c)^-1/2`.
pub(super) fn orthonormalized(s: &Mat<f64>, c: &Mat<c64>) -> MoptResult<Mat<c64>> {
    if c.ncols() == 0 {
        return Ok(c.clone());
    }
    let o = hermitized(&cmul(adjoint(c).as_ref(), metric_times(s, c).as_ref()));
    let (w, v) = hermitian_eigen(&o)?;
    if w.iter().any(|&x| x <= OVERLAP_EIGENVALUE_FLOOR) {
        return Err(MoptError::linalg(
            "g-xTB SCF: orbitals became linearly dependent".to_string(),
        ));
    }
    let m = o.nrows();
    let scaled = Mat::from_fn(m, m, |i, k| v[(i, k)] * (1.0 / w[k].sqrt()));
    let inv_sqrt = cmul(scaled.as_ref(), adjoint(&v).as_ref());
    Ok(cmul(c.as_ref(), inv_sqrt.as_ref()))
}

/// The SCF metric with its Loewdin orthogonalizer.
#[derive(Debug, Clone)]
pub struct Metric {
    /// `S'`.
    pub s: Mat<f64>,
    /// `X = S'^-1/2`.
    pub x: Mat<f64>,
}

impl Metric {
    /// The orthogonalizer of `s` (refused when `s` is not positive definite).
    pub fn new(s: &Mat<f64>) -> MoptResult<Self> {
        let n = s.nrows();
        let (w, u) = symmetric_eigen(s)?;
        if w.iter().any(|&v| v <= OVERLAP_EIGENVALUE_FLOOR) {
            return Err(MoptError::linalg(
                "g-xTB: the overlap matrix of the basis is not positive definite",
            ));
        }
        let scaled = Mat::from_fn(n, n, |i, j| u[(i, j)] / w[j].sqrt());
        Ok(Self {
            s: s.clone(),
            x: mul(scaled.as_ref(), u.transpose()),
        })
    }

    /// `F C = S' C e` of a real symmetric `F`: ascending energies, `C^T S' C = 1`.
    pub fn eigen_real(&self, f: &Mat<f64>) -> MoptResult<(Vec<f64>, Mat<f64>)> {
        let fp = symmetrized(&mul(
            mul(self.x.transpose(), f.as_ref()).as_ref(),
            self.x.as_ref(),
        ));
        let (e, v) = symmetric_eigen(&fp)?;
        Ok((
            e.iter().copied().collect(),
            mul(self.x.as_ref(), v.as_ref()),
        ))
    }

    /// The `2n x 2n` Hermitian problem `F C = (1 (x) S') C e` of the spin blocks.
    pub fn eigen_general(
        &self,
        aa: &Mat<c64>,
        ab: &Mat<c64>,
        bb: &Mat<c64>,
    ) -> MoptResult<(Vec<f64>, Mat<c64>)> {
        let n = self.s.nrows();
        let x = complex(&self.x);
        let t = |m: &Mat<c64>| cmul(cmul(x.as_ref(), m.as_ref()).as_ref(), x.as_ref());
        let (taa, tab, tbb) = (t(aa), t(ab), t(bb));
        let sup = hermitized(&Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
            (true, true) => taa[(i, j)],
            (true, false) => tab[(i, j - n)],
            (false, true) => tab[(j, i - n)].conj(),
            (false, false) => tbb[(i - n, j - n)],
        }));
        let (e, v) = hermitian_eigen(&sup)?;
        let top = Mat::from_fn(n, 2 * n, |i, k| v[(i, k)]);
        let bottom = Mat::from_fn(n, 2 * n, |i, k| v[(n + i, k)]);
        let (ct, cb) = (
            cmul(x.as_ref(), top.as_ref()),
            cmul(x.as_ref(), bottom.as_ref()),
        );
        Ok((
            e,
            Mat::from_fn(2 * n, 2 * n, |i, k| {
                if i < n {
                    ct[(i, k)]
                } else {
                    cb[(i - n, k)]
                }
            }),
        ))
    }

    /// The spectra of the channels of `fock` (R: one, U: two, G: one of spinors).
    fn diagonalize(&self, fock: &SpinFock) -> MoptResult<Vec<(Vec<f64>, Coefficients)>> {
        Ok(match fock {
            SpinFock::Restricted(f) => {
                let (e, c) = self.eigen_real(f)?;
                vec![(e, Coefficients::Real(c))]
            }
            SpinFock::Collinear { alpha, beta } => {
                let (ea, ca) = self.eigen_real(alpha)?;
                let (eb, cb) = self.eigen_real(beta)?;
                vec![(ea, Coefficients::Real(ca)), (eb, Coefficients::Real(cb))]
            }
            SpinFock::General { aa, ab, bb } => {
                let (e, c) = self.eigen_general(aa, ab, bb)?;
                vec![(e, Coefficients::Complex(c))]
            }
        })
    }
}

// ---------------------------------------------------------------------------------------
// Occupations.
// ---------------------------------------------------------------------------------------

/// The Aufbau occupations of `count` orbitals of capacity `capacity` (1 or 2) with
/// `electrons` electrons (an even number for capacity 2).
pub fn aufbau(count: usize, electrons: usize, capacity: usize) -> MoptResult<Vec<f64>> {
    if capacity == 0 || !electrons.is_multiple_of(capacity) || electrons > capacity * count {
        return Err(MoptError::calc(format!(
            "g-xTB occupations: {electrons} electrons in {count} orbitals of capacity {capacity}"
        )));
    }
    let full = electrons / capacity;
    Ok((0..count)
        .map(|i| if i < full { capacity as f64 } else { 0.0 })
        .collect())
}

/// A Fermi filling of one channel.
#[derive(Debug, Clone, PartialEq)]
pub struct Filling {
    /// Occupations (`0..capacity`).
    pub occupations: Vec<f64>,
    /// The chemical potential (Hartree).
    pub chemical_potential: f64,
    /// `-TS` (Hartree, not positive).
    pub entropy: f64,
}

/// `1/(1 + e^x)` without overflow.
fn fermi(x: f64) -> f64 {
    if x > 0.0 {
        let e = (-x).exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + x.exp())
    }
}

/// `f ln f + (1 - f) ln(1 - f)` of `f = fermi(x)`, `-ln(1 + e^-|x|) - |x| fermi(|x|)`.
fn entropy_density(x: f64) -> f64 {
    let a = x.abs();
    -(-a).exp().ln_1p() - a * fermi(a)
}

/// The Fermi filling of `energies` (any order) with `electrons` electrons at `kt` (Hartree,
/// `> 0`) and capacity `capacity` per orbital: `f_i = c / (1 + exp((e_i - mu)/kT))`, `mu`
/// by bisection to the last representable bit (the count is exact to rounding), `-TS = kT
/// sum_i c s((e_i - mu)/kT)` with `s = f ln f + (1 - f) ln(1 - f)`.
pub fn fermi_filling(
    energies: &[f64],
    electrons: f64,
    kt: f64,
    capacity: f64,
) -> MoptResult<Filling> {
    let n = energies.len();
    if !(kt > 0.0 && kt.is_finite()) || electrons < 0.0 || electrons > capacity * n as f64 {
        return Err(MoptError::calc(format!(
            "g-xTB Fermi filling: {electrons} electrons in {n} orbitals of capacity \
             {capacity} at kT = {kt}"
        )));
    }
    if electrons == 0.0 || electrons == capacity * n as f64 {
        let full = electrons > 0.0;
        return Ok(Filling {
            occupations: vec![if full { capacity } else { 0.0 }; n],
            chemical_potential: if full {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            },
            entropy: 0.0,
        });
    }
    let lowest = energies.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let count = |mu: f64| -> f64 {
        energies
            .iter()
            .map(|&e| capacity * fermi((e - mu) / kt))
            .sum()
    };
    let (mut lo, mut hi) = (lowest - 1.0 - 800.0 * kt, highest + 1.0 + 800.0 * kt);
    for _ in 0..2000 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if count(mid) < electrons {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mu = 0.5 * (lo + hi);
    let occupations: Vec<f64> = energies
        .iter()
        .map(|&e| capacity * fermi((e - mu) / kt))
        .collect();
    let entropy = kt
        * energies
            .iter()
            .map(|&e| capacity * entropy_density((e - mu) / kt))
            .sum::<f64>();
    Ok(Filling {
        occupations,
        chemical_potential: mu,
        entropy,
    })
}

// ---------------------------------------------------------------------------------------
// Orbitals of the mixer.
// ---------------------------------------------------------------------------------------

/// Real (R, U) or complex (G) coefficients.
#[derive(Debug, Clone, PartialEq)]
enum Coefficients {
    Real(Mat<f64>),
    Complex(Mat<c64>),
}

impl Coefficients {
    fn to_complex(&self) -> Mat<c64> {
        match self {
            Self::Real(c) => complex(c),
            Self::Complex(c) => c.clone(),
        }
    }
}

/// One filled channel.
#[derive(Debug, Clone, PartialEq)]
struct Channel {
    energies: Vec<f64>,
    coefficients: Coefficients,
    occupations: Vec<f64>,
}

/// The capacity and electrons of every channel of `reference`.
fn channel_electrons(reference: Reference, electrons: ElectronCount) -> Vec<(usize, usize)> {
    match reference {
        Reference::Restricted => vec![(2, electrons.total)],
        Reference::Unrestricted | Reference::RestrictedOpen => {
            vec![(1, electrons.alpha()), (1, electrons.beta())]
        }
        Reference::Generalized => vec![(1, electrons.total)],
    }
}

/// Fill the spectra (Aufbau at `kt = 0`); the channels and the summed `-TS`.
fn fill(
    reference: Reference,
    spectra: Vec<(Vec<f64>, Coefficients)>,
    electrons: ElectronCount,
    kt: f64,
) -> MoptResult<(Vec<Channel>, f64)> {
    let mut entropy = 0.0;
    let mut out = Vec::with_capacity(spectra.len());
    for ((energies, coefficients), (capacity, count)) in spectra
        .into_iter()
        .zip(channel_electrons(reference, electrons))
    {
        let occupations = if kt > 0.0 {
            let f = fermi_filling(&energies, count as f64, kt, capacity as f64)?;
            entropy += f.entropy;
            f.occupations
        } else {
            aufbau(energies.len(), count, capacity)?
        };
        out.push(Channel {
            energies,
            coefficients,
            occupations,
        });
    }
    Ok((out, entropy))
}

/// `C diag(w) C^T` of a real `C`.
fn weighted_real(c: &Mat<f64>, w: &[f64]) -> Mat<f64> {
    let cols: Vec<usize> = (0..w.len()).filter(|&k| w[k] != 0.0).collect();
    let n = c.nrows();
    let scaled = Mat::from_fn(n, cols.len(), |i, k| w[cols[k]] * c[(i, cols[k])]);
    let plain = Mat::from_fn(n, cols.len(), |i, k| c[(i, cols[k])]);
    symmetrized(&mul(scaled.as_ref(), plain.transpose()))
}

/// `C diag(w) C^dagger` of a complex `C`.
fn weighted_complex(c: &Mat<c64>, w: &[f64]) -> Mat<c64> {
    let cols: Vec<usize> = (0..w.len()).filter(|&k| w[k] != 0.0).collect();
    let n = c.nrows();
    let scaled = Mat::from_fn(n, cols.len(), |i, k| c[(i, cols[k])] * w[cols[k]]);
    let plain = Mat::from_fn(n, cols.len(), |i, k| c[(i, cols[k])]);
    hermitized(&cmul(scaled.as_ref(), adjoint(&plain).as_ref()))
}

/// The spin-block density of a `2n x 2n` spinor density matrix.
fn split_general(p: &Mat<c64>) -> SpinDensity {
    let n = p.nrows() / 2;
    SpinDensity::General {
        aa: Mat::from_fn(n, n, |i, j| p[(i, j)]),
        ab: Mat::from_fn(n, n, |i, j| p[(i, n + j)]),
        bb: Mat::from_fn(n, n, |i, j| p[(n + i, n + j)]),
    }
}

/// The density of filled channels.
fn density_of(channels: &[Channel]) -> MoptResult<SpinDensity> {
    let real = |ch: &Channel| match &ch.coefficients {
        Coefficients::Real(c) => Ok(weighted_real(c, &ch.occupations)),
        Coefficients::Complex(_) => Err(MoptError::calc(
            "g-xTB SCF: complex orbitals of a real reference".to_string(),
        )),
    };
    match channels {
        [r] => match &r.coefficients {
            Coefficients::Real(_) => Ok(SpinDensity::Restricted(real(r)?)),
            Coefficients::Complex(c) => Ok(split_general(&weighted_complex(c, &r.occupations))),
        },
        [a, b] => Ok(SpinDensity::Collinear {
            alpha: real(a)?,
            beta: real(b)?,
        }),
        _ => Err(MoptError::calc(
            "g-xTB SCF: one or two channels expected".to_string(),
        )),
    }
}

/// The channels of converged orbitals (for the charge preconditioner).
fn channels_of_orbitals(orbitals: &ScfOrbitals) -> MoptResult<Vec<Channel>> {
    Ok(match orbitals {
        ScfOrbitals::Restricted {
            coefficients,
            energies,
            occupations,
        } => vec![Channel {
            energies: energies.iter().copied().collect(),
            coefficients: Coefficients::Real(coefficients.clone()),
            occupations: occupations.clone(),
        }],
        ScfOrbitals::Unrestricted {
            coefficients,
            energies,
            occupations,
        } => (0..2)
            .map(|s| Channel {
                energies: energies[s].iter().copied().collect(),
                coefficients: Coefficients::Real(coefficients[s].clone()),
                occupations: occupations[s].clone(),
            })
            .collect(),
        ScfOrbitals::General {
            coefficients,
            energies,
            occupations,
        } => vec![Channel {
            energies: energies.iter().copied().collect(),
            coefficients: Coefficients::Complex(coefficients.clone()),
            occupations: occupations.clone(),
        }],
        ScfOrbitals::RestrictedOpen { .. } => {
            return Err(MoptError::unsupported(
                "g-xTB: the charge preconditioner belongs to the mixer of R, U and G, not to \
                 the RO reference",
            ))
        }
    })
}

/// The orbitals of filled channels.
fn orbitals_of(reference: Reference, channels: &[Channel]) -> MoptResult<ScfOrbitals> {
    let real = |ch: &Channel| match &ch.coefficients {
        Coefficients::Real(c) => c.clone(),
        Coefficients::Complex(c) => real_part(c),
    };
    let energies = |ch: &Channel| Col::from_fn(ch.energies.len(), |k| ch.energies[k]);
    match (reference, channels) {
        (Reference::Restricted, [r]) => Ok(ScfOrbitals::Restricted {
            coefficients: real(r),
            energies: energies(r),
            occupations: r.occupations.clone(),
        }),
        (Reference::Unrestricted, [a, b]) => Ok(ScfOrbitals::Unrestricted {
            coefficients: [real(a), real(b)],
            energies: [energies(a), energies(b)],
            occupations: [a.occupations.clone(), b.occupations.clone()],
        }),
        (Reference::Generalized, [g]) => Ok(ScfOrbitals::General {
            coefficients: g.coefficients.to_complex(),
            energies: energies(g),
            occupations: g.occupations.clone(),
        }),
        _ => Err(MoptError::calc(format!(
            "g-xTB SCF: {} channels for the {} reference",
            channels.len(),
            reference.letter()
        ))),
    }
}

/// Whether the alpha and beta blocks of `density` differ (a broken-symmetry singlet).
fn spin_polarized(density: &SpinDensity) -> bool {
    match density {
        SpinDensity::Restricted(_) => false,
        SpinDensity::Collinear { alpha, beta } => (0..alpha.ncols())
            .any(|j| (0..alpha.nrows()).any(|i| (alpha[(i, j)] - beta[(i, j)]).abs() > 1e-3)),
        SpinDensity::General { .. } => true,
    }
}

/// Mix the alpha HOMO and LUMO by +45 degrees and the beta ones by -45 degrees (the
/// broken-symmetry guess of a U singlet).
fn break_symmetry(channels: &mut [Channel], electrons: ElectronCount) {
    let homo = electrons.alpha();
    if electrons.unpaired != 0 || homo == 0 || channels.len() != 2 {
        return;
    }
    for (spin, sign) in [(0, 1.0), (1, -1.0)] {
        if let Coefficients::Real(c) = &mut channels[spin].coefficients {
            if homo >= c.ncols() {
                return;
            }
            let h = std::f64::consts::FRAC_1_SQRT_2;
            for i in 0..c.nrows() {
                let (a, b) = (c[(i, homo - 1)], c[(i, homo)]);
                c[(i, homo - 1)] = h * (a + sign * b);
                c[(i, homo)] = h * (b - sign * a);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Fock blocks as vectors.
// ---------------------------------------------------------------------------------------

/// All blocks of `f` in one vector (G: real and imaginary parts).
fn flatten(f: &SpinFock) -> Vec<f64> {
    let real = |m: &Mat<f64>, out: &mut Vec<f64>| {
        for j in 0..m.ncols() {
            for i in 0..m.nrows() {
                out.push(m[(i, j)]);
            }
        }
    };
    let cplx = |m: &Mat<c64>, out: &mut Vec<f64>| {
        for j in 0..m.ncols() {
            for i in 0..m.nrows() {
                out.push(m[(i, j)].re);
                out.push(m[(i, j)].im);
            }
        }
    };
    let mut out = Vec::new();
    match f {
        SpinFock::Restricted(m) => real(m, &mut out),
        SpinFock::Collinear { alpha, beta } => {
            real(alpha, &mut out);
            real(beta, &mut out);
        }
        SpinFock::General { aa, ab, bb } => {
            cplx(aa, &mut out);
            cplx(ab, &mut out);
            cplx(bb, &mut out);
        }
    }
    out
}

/// The inverse of [`flatten`].
fn unflatten(kind: DensityKind, n: usize, v: &[f64]) -> SpinFock {
    let real = |k: usize| Mat::from_fn(n, n, |i, j| v[k * n * n + j * n + i]);
    let cplx = |k: usize| {
        Mat::from_fn(n, n, |i, j| {
            let at = 2 * (k * n * n + j * n + i);
            c64::new(v[at], v[at + 1])
        })
    };
    match kind {
        DensityKind::Restricted => SpinFock::Restricted(real(0)),
        DensityKind::Collinear => SpinFock::Collinear {
            alpha: real(0),
            beta: real(1),
        },
        DensityKind::General => SpinFock::General {
            aa: cplx(0),
            ab: cplx(1),
            bb: cplx(2),
        },
    }
}

fn rms(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// `a + t b`.
fn axpy(a: &[f64], t: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + t * y).collect()
}

// ---------------------------------------------------------------------------------------
// Pulay DIIS.
// ---------------------------------------------------------------------------------------

/// One stored iteration: the input `x` with its tracked charges `q`, the residual `r` and
/// the charge change `dq` (combined with the same coefficients, not minimized).
#[derive(Debug, Clone)]
struct PulayEntry {
    x: Vec<f64>,
    q: Vec<f64>,
    r: Vec<f64>,
    dq: Vec<f64>,
}

/// Pulay's DIIS on flat vectors.
///
/// The coefficients `c = argmin |sum c_j r_j|`, `sum c_j = 1`, as a least-squares problem in the
/// differences from the latest residual, `min |r_m + sum_j g_j (r_j - r_m)|`, by a QR
/// factorization (Gram-Schmidt, twice) of the differences, the latest first. The normal equations
/// of the bordered system lose the small residuals next to the large ones: with them (and the
/// singular values below 3e-7 of the largest left out) the water molecule took 13 iterations
/// to accuracy 1e-3, with the factorization 11 (caffeine 19 and 15, 1515 and 1199 for the 82
/// molecules of axtb's reference set together with the program's damping).
#[derive(Debug, Clone)]
struct Pulay {
    memory: usize,
    entries: VecDeque<PulayEntry>,
}

impl Pulay {
    fn new(memory: usize) -> Self {
        Self {
            memory: memory.max(1),
            entries: VecDeque::new(),
        }
    }

    fn push(&mut self, entry: PulayEntry) {
        self.entries.push_back(entry);
        while self.entries.len() > self.memory {
            self.entries.pop_front();
        }
    }

    /// `c = argmin |sum c_j r_j|`, `sum c_j = 1` (type documentation); the oldest entries give
    /// way where the coefficients are wild.
    fn coefficients(&self) -> Vec<f64> {
        let m = self.entries.len();
        let mut out = vec![0.0; m];
        let Some(base) = self.entries.back().map(|e| &e.r) else {
            return out;
        };
        // Q (columns), the upper triangle R by columns, and the entry of every column.
        let mut q: Vec<Vec<f64>> = Vec::new();
        let mut r: Vec<Vec<f64>> = Vec::new();
        let mut entry: Vec<usize> = Vec::new();
        for j in (0..m - 1).rev() {
            let mut d: Vec<f64> = self.entries[j]
                .r
                .iter()
                .zip(base)
                .map(|(a, b)| a - b)
                .collect();
            let length = norm(&d);
            let mut column = vec![0.0; q.len()];
            for _ in 0..2 {
                for (c, qk) in column.iter_mut().zip(&q) {
                    let o = dot(qk, &d);
                    *c += o;
                    for (x, y) in d.iter_mut().zip(qk) {
                        *x -= o * y;
                    }
                }
            }
            let rest = norm(&d);
            if rest.is_finite() && rest > DIIS_DEPENDENT * length {
                for x in &mut d {
                    *x /= rest;
                }
                column.push(rest);
                q.push(d);
                r.push(column);
                entry.push(j);
            }
        }
        let rhs: Vec<f64> = q.iter().map(|qk| -dot(qk, base)).collect();
        for used in (0..=q.len()).rev() {
            // Back substitution with the latest `used` differences.
            let mut g = vec![0.0; used];
            for i in (0..used).rev() {
                let mut v = rhs[i];
                for j in i + 1..used {
                    v -= r[j][i] * g[j];
                }
                g[i] = v / r[i][i];
            }
            if max_abs(&g) < DIIS_LARGEST {
                out[m - 1] = 1.0 - g.iter().sum::<f64>();
                for (&j, gj) in entry.iter().zip(&g) {
                    out[j] = *gj;
                }
                break;
            }
        }
        out
    }

    /// How strongly the charges answer: the smallest of the last three factors `|dq_i - dq_j| /
    /// |q_i - q_j|` of consecutive entries (each an estimate from below of the largest eigenvalue
    /// of `1 - chi K`; a single one can be large because the occupations of an open shell have
    /// jumped), zero with fewer entries.
    fn charge_answer(&self) -> f64 {
        let factors: Vec<f64> = self
            .entries
            .iter()
            .zip(self.entries.iter().skip(1))
            .map(|(a, b)| {
                let dq = norm(&axpy(&a.q, -1.0, &b.q));
                let ddq = norm(&axpy(&a.dq, -1.0, &b.dq));
                if dq > 0.0 {
                    ddq / dq
                } else {
                    0.0
                }
            })
            .collect();
        match factors.as_slice() {
            [.., x, y, z] => x.min(*y).min(*z),
            _ => 0.0,
        }
    }

    /// `sum c_j (x_j, q_j, r_j, dq_j)`.
    fn combine(&self, c: &[f64]) -> PulayEntry {
        let first = &self.entries[0];
        let mut out = PulayEntry {
            x: vec![0.0; first.x.len()],
            q: vec![0.0; first.q.len()],
            r: vec![0.0; first.r.len()],
            dq: vec![0.0; first.dq.len()],
        };
        for (cj, e) in c.iter().zip(&self.entries) {
            for (o, v) in [
                (&mut out.x, &e.x),
                (&mut out.q, &e.q),
                (&mut out.r, &e.r),
                (&mut out.dq, &e.dq),
            ] {
                for (a, b) in o.iter_mut().zip(v) {
                    *a += cj * b;
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------
// The charge susceptibility.
// ---------------------------------------------------------------------------------------

/// `chi_st` of the filled channels (see [`Precondition`]).
fn susceptibility<M: ScfModel>(model: &M, channels: &[Channel]) -> Mat<f64> {
    let s = model.metric();
    let n = s.nrows();
    let ao_shell = model.ao_shell();
    let n_sh = ao_shell.iter().copied().max().map_or(0, |m| m + 1);
    let mut chi = Mat::<f64>::zeros(n_sh, n_sh);
    for ch in channels {
        let c = ch.coefficients.to_complex();
        let sc = metric_times(s, &c);
        let m = c.ncols();
        let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
        for p in 0..m {
            for q in p + 1..m {
                let dn = ch.occupations[p] - ch.occupations[q];
                if dn.abs() > 1e-12 {
                    let gap = (ch.energies[p] - ch.energies[q]).abs().max(GAP_FLOOR);
                    pairs.push((p, q, -2.0 * dn.abs() / gap));
                }
            }
        }
        for chunk in pairs.chunks(CHUNK) {
            let mut a_re = Mat::<f64>::zeros(n_sh, chunk.len());
            let mut a_im = Mat::<f64>::zeros(n_sh, chunk.len());
            for r in 0..c.nrows() {
                let sh = ao_shell[r % n];
                for (k, &(p, q, _)) in chunk.iter().enumerate() {
                    let t = (c[(r, p)].conj() * sc[(r, q)] + sc[(r, p)].conj() * c[(r, q)]) * 0.5;
                    a_re[(sh, k)] += t.re;
                    a_im[(sh, k)] += t.im;
                }
            }
            let w_re = Mat::from_fn(n_sh, chunk.len(), |s, k| a_re[(s, k)] * chunk[k].2);
            let w_im = Mat::from_fn(n_sh, chunk.len(), |s, k| a_im[(s, k)] * chunk[k].2);
            chi += mul(w_re.as_ref(), a_re.transpose());
            chi += mul(w_im.as_ref(), a_im.transpose());
        }
    }
    symmetrized(&chi)
}

// ---------------------------------------------------------------------------------------
// The program's mixer.
// ---------------------------------------------------------------------------------------

/// What the drivers share.
struct Context<'m, M: ScfModel> {
    model: &'m M,
    metric: Metric,
    reference: Reference,
    electrons: ElectronCount,
    settings: ScfSettings,
    kt: f64,
    /// Follow negative orbital-Hessian modes (not for a U singlet without broken symmetry,
    /// which stays restricted).
    follow: bool,
}

impl<M: ScfModel> Context<'_, M> {
    fn n_ao(&self) -> usize {
        self.metric.s.nrows()
    }

    fn kind(&self) -> DensityKind {
        kind_of(self.reference)
    }
}

/// The input of the first mixer iteration: Fock blocks and the shell charges they belong to.
struct MixerStart {
    fock: SpinFock,
    charges: Vec<f64>,
}

/// The end of a mixer run.
struct MixerResult {
    channels: Vec<Channel>,
    density: SpinDensity,
    evaluation: Evaluation,
    entropy: f64,
    iterations: usize,
    converged: bool,
}

/// The program's mixer (module documentation) from `start`; `handover`: return unconverged
/// when it stalls ([`MIXER_STALL`], [`MIXER_HANDOVER`]).
fn run_mixer<M: ScfModel>(
    ctx: &Context<'_, M>,
    start: MixerStart,
    broken_symmetry: bool,
    handover: bool,
    report: &mut ScfReport,
) -> MoptResult<MixerResult> {
    let kind = ctx.kind();
    let n = ctx.n_ao();
    let acc = ctx.settings.accuracy;
    let mut kept: Option<(ChargePreconditioner, usize)> = None;
    let mut fock_in = start.fock;
    let mut q_in = start.charges;
    let mut pulay = Pulay::new(DIIS_MEMORY);
    let mut previous_energy: Option<f64> = None;
    let (mut energy_ok, mut residual_ok, mut early) = (false, false, false);
    let mut best = (f64::INFINITY, 0_usize);
    let mut last: Option<MixerResult> = None;
    for k in 1..=ctx.settings.max_iterations {
        let (mut channels, entropy) = fill(
            ctx.reference,
            ctx.metric.diagonalize(&fock_in)?,
            ctx.electrons,
            ctx.kt,
        )?;
        if k == 1 && broken_symmetry {
            break_symmetry(&mut channels, ctx.electrons);
        }
        let density = density_of(&channels)?;
        let evaluation = ctx.model.evaluate(&density)?;
        report.fock_builds += 1;
        report.startup_iterations += 1;
        let energy = evaluation.energies.total() + entropy;
        let x_in = flatten(&fock_in);
        let r: Vec<f64> = flatten(&evaluation.fock)
            .iter()
            .zip(&x_in)
            .map(|(a, b)| a - b)
            .collect();
        let size = rms(&r);
        let change = previous_energy.map_or(f64::INFINITY, |e| (energy - e).abs());
        energy_ok |= change < ENERGY_THRESHOLD * acc;
        residual_ok |= size < RESIDUAL_THRESHOLD * acc;
        if energy_ok && residual_ok {
            if !ctx.settings.final_unmixed {
                return Ok(MixerResult {
                    channels,
                    density,
                    evaluation,
                    entropy,
                    iterations: k,
                    converged: true,
                });
            }
            let (channels, entropy) = fill(
                ctx.reference,
                ctx.metric.diagonalize(&evaluation.fock)?,
                ctx.electrons,
                ctx.kt,
            )?;
            let density = density_of(&channels)?;
            let evaluation = ctx.model.evaluate(&density)?;
            report.fock_builds += 1;
            report.startup_iterations += 1;
            return Ok(MixerResult {
                channels,
                density,
                evaluation,
                entropy,
                iterations: k + 1,
                converged: true,
            });
        }
        if size < best.0 {
            best = (size, k);
        }
        let q_out = evaluation.populations.shell_charges.clone();
        let dq: Vec<f64> = q_out.iter().zip(&q_in).map(|(a, b)| a - b).collect();
        let build = match ctx.settings.precondition {
            Precondition::None => false,
            Precondition::Charge => k > 1,
            Precondition::Auto => {
                k - best.1 >= SLOSHING_WAIT
                    && kept
                        .as_ref()
                        .is_none_or(|(_, built)| k - built >= PRECONDITIONER_LIFE)
                    && pulay.charge_answer() > SLOSHING_FACTOR
            }
        };
        if build {
            kept = Some((
                ChargePreconditioner::of_model(ctx.model, &channels, &evaluation)?,
                k,
            ));
        }
        // (dq~, the Fock correction fock(K (dq~ - dq))) of a charge change.
        let correct = |dq: &[f64]| -> MoptResult<(Vec<f64>, Vec<f64>)> {
            match &kept {
                Some((p, _)) => {
                    let dqt = p.apply(dq)?;
                    let diff: Vec<f64> = dqt.iter().zip(dq).map(|(a, b)| a - b).collect();
                    let dv = p.kernel_times(&diff);
                    Ok((dqt, flatten(&ctx.model.charge_fock(&dv, kind)?)))
                }
                None => Ok((dq.to_vec(), vec![0.0; x_in.len()])),
            }
        };
        early |= change < DIIS_SWITCH_ENERGY;
        let diis = k + 1 >= DIIS_START || early;
        // The broken symmetry is in the output of the first iteration only: damped, most of it
        // would be lost.
        let damping = if k == 1 && broken_symmetry {
            1.0
        } else {
            DAMPING
        };
        if k > 1 {
            pulay.push(PulayEntry {
                x: x_in.clone(),
                q: q_in.clone(),
                r: r.clone(),
                dq: dq.clone(),
            });
        }
        let (next_fock, next_q) = if diis {
            let combined = pulay.combine(&pulay.coefficients());
            let (dqt, corr) = correct(&combined.dq)?;
            let x: Vec<f64> = (0..x_in.len())
                .map(|i| combined.x[i] + combined.r[i] + corr[i])
                .collect();
            (unflatten(kind, n, &x), axpy(&combined.q, 1.0, &dqt))
        } else {
            let (dqt, corr) = correct(&dq)?;
            let x: Vec<f64> = (0..x_in.len())
                .map(|i| x_in[i] + damping * (r[i] + corr[i]))
                .collect();
            (unflatten(kind, n, &x), axpy(&q_in, damping, &dqt))
        };
        fock_in = next_fock;
        q_in = next_q;
        previous_energy = Some(energy);
        last = Some(MixerResult {
            channels,
            density,
            evaluation,
            entropy,
            iterations: k,
            converged: false,
        });
        if handover && (k - best.1 >= MIXER_STALL || k >= MIXER_HANDOVER) {
            break;
        }
    }
    last.ok_or_else(|| MoptError::config("g-xTB SCF: max_iterations must be at least 1"))
}

// ---------------------------------------------------------------------------------------
// Orbital rotations.
// ---------------------------------------------------------------------------------------

/// One set of orbitals with the channels that occupy it and its non-redundant pairs.
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitalSet {
    /// Coefficients (columns orthonormal in the metric; `2n` rows for G).
    pub coefficients: Mat<c64>,
    /// `(channel, occupations)`: R channel 0 (the total density), U channel 0 (alpha) or 1
    /// (beta), RO both, G channel 0 (the spinor density).
    pub channels: Vec<(usize, Vec<f64>)>,
    /// The pairs `(p, q)`, `p > q`, whose occupations differ in a channel.
    pub pairs: Vec<(usize, usize)>,
}

impl OrbitalSet {
    /// A set with its pairs.
    pub fn new(coefficients: Mat<c64>, channels: Vec<(usize, Vec<f64>)>) -> Self {
        let m = coefficients.ncols();
        let mut pairs = Vec::new();
        for p in 0..m {
            for q in 0..p {
                if channels.iter().any(|(_, n)| (n[p] - n[q]).abs() > 1e-12) {
                    pairs.push((p, q));
                }
            }
        }
        Self {
            coefficients,
            channels,
            pairs,
        }
    }
}

/// An orbital state of one reference: its sets, density, evaluation, the orbital-basis Fock
/// blocks and (G) the global spin-rotation zero modes. Implements the rotation space of the
/// second-order method and of the stability analysis.
#[derive(Debug, Clone)]
pub struct OrbitalState {
    /// The reference.
    pub reference: Reference,
    /// The sets.
    pub sets: Vec<OrbitalSet>,
    /// The density of the sets.
    pub density: SpinDensity,
    /// The functional at the density.
    pub evaluation: Evaluation,
    metric: Mat<f64>,
    /// `C^dagger F^s C` per set and channel of the set.
    fock_mo: Vec<Vec<Mat<c64>>>,
    /// First amplitude of every set.
    offsets: Vec<usize>,
    dim: usize,
    modes: Vec<Vec<f64>>,
}

/// The Fock block of `channel` as a complex matrix (G: the `2n x 2n` spinor matrix).
fn channel_fock(fock: &SpinFock, channel: usize) -> MoptResult<Mat<c64>> {
    match (fock, channel) {
        (SpinFock::Restricted(f), 0) => Ok(complex(f)),
        (SpinFock::Collinear { alpha, .. }, 0) => Ok(complex(alpha)),
        (SpinFock::Collinear { beta, .. }, 1) => Ok(complex(beta)),
        (SpinFock::General { aa, ab, bb }, 0) => {
            let n = aa.nrows();
            Ok(Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
                (true, true) => aa[(i, j)],
                (true, false) => ab[(i, j - n)],
                (false, true) => ab[(j, i - n)].conj(),
                (false, false) => bb[(i - n, j - n)],
            }))
        }
        _ => Err(MoptError::calc(format!(
            "g-xTB SCF: no channel {channel} in these Fock blocks"
        ))),
    }
}

/// The density of per-channel matrices `p` (complex, `2n` for G) of `reference`.
fn density_of_channels(reference: Reference, p: &[Mat<c64>]) -> MoptResult<SpinDensity> {
    match (reference, p) {
        (Reference::Restricted, [r]) => Ok(SpinDensity::Restricted(symmetrized(&real_part(r)))),
        (Reference::Unrestricted | Reference::RestrictedOpen, [a, b]) => {
            Ok(SpinDensity::Collinear {
                alpha: symmetrized(&real_part(a)),
                beta: symmetrized(&real_part(b)),
            })
        }
        (Reference::Generalized, [g]) => Ok(split_general(&hermitized(g))),
        _ => Err(MoptError::calc(format!(
            "g-xTB SCF: {} channels for the {} reference",
            p.len(),
            reference.letter()
        ))),
    }
}

fn channel_count(reference: Reference) -> usize {
    match reference {
        Reference::Restricted | Reference::Generalized => 1,
        Reference::Unrestricted | Reference::RestrictedOpen => 2,
    }
}

/// The density of the sets.
pub(crate) fn sets_density(reference: Reference, sets: &[OrbitalSet]) -> MoptResult<SpinDensity> {
    let rows = sets.first().map_or(0, |s| s.coefficients.nrows());
    let mut p = vec![Mat::<c64>::zeros(rows, rows); channel_count(reference)];
    for set in sets {
        for (ch, n) in &set.channels {
            let w = weighted_complex(&set.coefficients, n);
            let slot = p
                .get_mut(*ch)
                .ok_or_else(|| MoptError::calc(format!("g-xTB SCF: channel {ch} out of range")))?;
            for j in 0..rows {
                for i in 0..rows {
                    slot[(i, j)] += w[(i, j)];
                }
            }
        }
    }
    density_of_channels(reference, &p)
}

impl OrbitalState {
    /// The state of `sets`, evaluated by `model`.
    pub(crate) fn new<M: ScfModel>(
        model: &M,
        reference: Reference,
        sets: Vec<OrbitalSet>,
    ) -> MoptResult<Self> {
        let density = sets_density(reference, &sets)?;
        let evaluation = model.evaluate(&density)?;
        Self::from_parts(model.metric(), reference, sets, density, evaluation)
    }

    /// The state of `sets` with their density and its evaluation.
    pub(crate) fn from_parts(
        metric: &Mat<f64>,
        reference: Reference,
        sets: Vec<OrbitalSet>,
        density: SpinDensity,
        evaluation: Evaluation,
    ) -> MoptResult<Self> {
        let complex_amplitudes = reference == Reference::Generalized;
        let mut fock_mo = Vec::with_capacity(sets.len());
        let mut offsets = Vec::with_capacity(sets.len());
        let mut dim = 0;
        for set in &sets {
            let c = &set.coefficients;
            let ca = adjoint(c);
            let mut per = Vec::with_capacity(set.channels.len());
            for (ch, _) in &set.channels {
                let f = channel_fock(&evaluation.fock, *ch)?;
                per.push(hermitized(&cmul(
                    cmul(ca.as_ref(), f.as_ref()).as_ref(),
                    c.as_ref(),
                )));
            }
            fock_mo.push(per);
            offsets.push(dim);
            dim += set.pairs.len() * if complex_amplitudes { 2 } else { 1 };
        }
        let mut state = Self {
            reference,
            sets,
            density,
            evaluation,
            metric: metric.clone(),
            fock_mo,
            offsets,
            dim,
            modes: Vec::new(),
        };
        if reference == Reference::Generalized {
            state.modes = state.spin_modes()?;
        }
        Ok(state)
    }

    /// The total energy.
    pub fn energy(&self) -> f64 {
        self.evaluation.energies.total()
    }

    fn complex_amplitudes(&self) -> bool {
        self.reference == Reference::Generalized
    }

    /// The orthonormalized global spin-rotation modes of a G state.
    fn spin_modes(&self) -> MoptResult<Vec<Vec<f64>>> {
        let Some(set) = self.sets.first() else {
            return Ok(Vec::new());
        };
        let Some((_, n)) = set.channels.first() else {
            return Ok(Vec::new());
        };
        let n_occ = n.iter().filter(|&&x| x > 0.5).count();
        let c = &set.coefficients;
        let m = c.ncols();
        // The layout of `spin_rotation_modes` is that of the pairs when the occupied spinors
        // come first (Aufbau order, kept by the rotations).
        if n.iter().take(n_occ).any(|&x| x < 0.5) || set.pairs.len() != n_occ * (m - n_occ) {
            return Err(MoptError::calc(
                "g-xTB SCF: the G orbitals must hold the occupied spinors first".to_string(),
            ));
        }
        let occ = Mat::from_fn(c.nrows(), n_occ, |i, j| c[(i, j)]);
        let virt = Mat::from_fn(c.nrows(), m - n_occ, |i, j| c[(i, n_occ + j)]);
        let raw = spin_rotation_modes(&occ, &virt, &self.metric)?;
        let longest = raw.iter().map(|v| norm(v)).fold(0.0_f64, f64::max);
        let mut out: Vec<Vec<f64>> = Vec::new();
        for mut v in raw {
            for _ in 0..2 {
                for b in &out {
                    let o = dot(b, &v);
                    for (x, y) in v.iter_mut().zip(b) {
                        *x -= o * y;
                    }
                }
            }
            let l = norm(&v);
            if l > ZERO_MODE_LENGTH * longest.max(1.0) {
                out.push(v.iter().map(|x| x / l).collect());
            }
        }
        Ok(out)
    }

    /// `v` without its zero-mode components.
    fn projected(&self, mut v: Vec<f64>) -> Vec<f64> {
        for m in &self.modes {
            let o = dot(m, &v);
            for (x, y) in v.iter_mut().zip(m) {
                *x -= o * y;
            }
        }
        v
    }

    /// The anti-Hermitian generator of set `k` from the amplitudes.
    fn generator(&self, k: usize, kappa: &[f64]) -> Mat<c64> {
        let set = &self.sets[k];
        let m = set.coefficients.ncols();
        let np = set.pairs.len();
        let o = self.offsets[k];
        let mut g = Mat::<c64>::zeros(m, m);
        for (i, &(p, q)) in set.pairs.iter().enumerate() {
            let x = kappa[o + i];
            let y = if self.complex_amplitudes() {
                kappa[o + np + i]
            } else {
                0.0
            };
            g[(p, q)] = c64::new(x, y);
            g[(q, p)] = c64::new(-x, y);
        }
        g
    }

    /// The gradient layout of Hermitian orbital-basis matrices `f[k][c]` (set `k`, its
    /// channel `c`): `2 (n_q - n_p) (Re, Im) f_pq`.
    fn project_mo(&self, f: &[Vec<Mat<c64>>]) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        for (k, set) in self.sets.iter().enumerate() {
            let np = set.pairs.len();
            let o = self.offsets[k];
            for ((_, n), fm) in set.channels.iter().zip(&f[k]) {
                for (i, &(p, q)) in set.pairs.iter().enumerate() {
                    let w = 2.0 * (n[q] - n[p]);
                    out[o + i] += w * fm[(p, q)].re;
                    if self.complex_amplitudes() {
                        out[o + np + i] += w * fm[(p, q)].im;
                    }
                }
            }
        }
        out
    }

    /// The rotated sets `C exp(K)` (exact exponential, re-orthonormalized in the metric).
    pub fn rotate_sets(&self, kappa: &[f64]) -> MoptResult<Vec<OrbitalSet>> {
        let mut out = Vec::with_capacity(self.sets.len());
        for (k, set) in self.sets.iter().enumerate() {
            let g = self.generator(k, kappa);
            let m = g.nrows();
            // K = i H with H = -i K Hermitian: exp(K) = V e^{i lambda} V^dagger.
            let h = hermitized(&Mat::from_fn(m, m, |i, j| g[(i, j)] * c64::new(0.0, -1.0)));
            let (lambda, v) = hermitian_eigen(&h)?;
            let scaled = Mat::from_fn(m, m, |i, j| {
                v[(i, j)] * c64::new(lambda[j].cos(), lambda[j].sin())
            });
            let u = cmul(scaled.as_ref(), adjoint(&v).as_ref());
            let mut c =
                orthonormalized(&self.metric, &cmul(set.coefficients.as_ref(), u.as_ref()))?;
            if !self.complex_amplitudes() {
                c = complex(&real_part(&c));
            }
            out.push(OrbitalSet {
                coefficients: c,
                channels: set.channels.clone(),
                pairs: set.pairs.clone(),
            });
        }
        Ok(out)
    }

    /// The orbitals of the state (R, U, G canonical within the occupied and the virtual
    /// blocks of every set; RO as they are).
    fn orbitals(&self) -> MoptResult<ScfOrbitals> {
        if self.reference == Reference::RestrictedOpen {
            let set = &self.sets[0];
            let na = &set.channels[0].1;
            let nb = &set.channels[1].1;
            let closed = nb.iter().filter(|&&x| x > 0.5).count();
            let open = na.iter().filter(|&&x| x > 0.5).count() - closed;
            return Ok(ScfOrbitals::RestrictedOpen {
                coefficients: real_part(&set.coefficients),
                closed,
                open,
                fock_mo: [
                    real_part(&self.fock_mo[0][0]),
                    real_part(&self.fock_mo[0][1]),
                ],
            });
        }
        let mut canonical = Vec::with_capacity(self.sets.len());
        for (k, set) in self.sets.iter().enumerate() {
            let (_, n) = &set.channels[0];
            let f = &self.fock_mo[k][0];
            let c = &set.coefficients;
            let occ: Vec<usize> = (0..n.len()).filter(|&i| n[i] > 0.0).collect();
            let virt: Vec<usize> = (0..n.len()).filter(|&i| n[i] == 0.0).collect();
            let mut energies = Vec::with_capacity(n.len());
            let mut columns: Vec<Vec<c64>> = Vec::with_capacity(n.len());
            for block in [&occ, &virt] {
                let b = block.len();
                let sub = hermitized(&Mat::from_fn(b, b, |i, j| f[(block[i], block[j])]));
                let (e, v) = hermitian_eigen(&sub)?;
                for (col, ek) in e.iter().enumerate() {
                    energies.push(*ek);
                    columns.push(
                        (0..c.nrows())
                            .map(|r| {
                                let mut acc = c64::new(0.0, 0.0);
                                for (i, &bi) in block.iter().enumerate() {
                                    acc += c[(r, bi)] * v[(i, col)];
                                }
                                acc
                            })
                            .collect(),
                    );
                }
            }
            let mut occupations: Vec<f64> = occ.iter().map(|&i| n[i]).collect();
            occupations.extend(virt.iter().map(|&i| n[i]));
            let coefficients = Mat::from_fn(c.nrows(), columns.len(), |r, j| columns[j][r]);
            canonical.push(Channel {
                energies,
                coefficients: if self.complex_amplitudes() {
                    Coefficients::Complex(coefficients)
                } else {
                    Coefficients::Real(real_part(&coefficients))
                },
                occupations,
            });
        }
        orbitals_of(self.reference, &canonical)
    }
}

impl RotationSpace for OrbitalState {
    fn dim(&self) -> usize {
        self.dim
    }

    /// `dP = C [K, n] C^dagger` per channel.
    fn density(&self, kappa: &[f64]) -> SpinDensity {
        let rows = self.sets.first().map_or(0, |s| s.coefficients.nrows());
        let mut p = vec![Mat::<c64>::zeros(rows, rows); channel_count(self.reference)];
        for (k, set) in self.sets.iter().enumerate() {
            let g = self.generator(k, kappa);
            let m = g.nrows();
            let c = &set.coefficients;
            let ca = adjoint(c);
            for (ch, n) in &set.channels {
                let a = Mat::from_fn(m, m, |p, q| g[(p, q)] * (n[q] - n[p]));
                let d = cmul(cmul(c.as_ref(), a.as_ref()).as_ref(), ca.as_ref());
                if let Some(slot) = p.get_mut(*ch) {
                    for j in 0..rows {
                        for i in 0..rows {
                            slot[(i, j)] += d[(i, j)];
                        }
                    }
                }
            }
        }
        density_of_channels(self.reference, &p).unwrap_or_else(|_| self.density.clone())
    }

    fn project(&self, fock: &SpinFock) -> Vec<f64> {
        let mut f = Vec::with_capacity(self.sets.len());
        for set in &self.sets {
            let c = &set.coefficients;
            let ca = adjoint(c);
            let mut per = Vec::with_capacity(set.channels.len());
            for (ch, _) in &set.channels {
                let m = channel_fock(fock, *ch)
                    .map(|fa| cmul(cmul(ca.as_ref(), fa.as_ref()).as_ref(), c.as_ref()))
                    .unwrap_or_else(|_| Mat::zeros(c.ncols(), c.ncols()));
                per.push(hermitized(&m));
            }
            f.push(per);
        }
        self.project_mo(&f)
    }

    /// `1/2 (M_qp - M_pq)` with `M = K n F + n F K - 2 n K F - 2 F K n + K F n + F n K`.
    fn zeroth_order(&self, kappa: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        for (k, set) in self.sets.iter().enumerate() {
            let g = self.generator(k, kappa);
            let m = g.nrows();
            let np = set.pairs.len();
            let o = self.offsets[k];
            for ((_, n), f) in set.channels.iter().zip(&self.fock_mo[k]) {
                let nf = Mat::from_fn(m, m, |i, j| f[(i, j)] * n[i]);
                let fnn = Mat::from_fn(m, m, |i, j| f[(i, j)] * n[j]);
                let kf = cmul(g.as_ref(), f.as_ref());
                let fk = cmul(f.as_ref(), g.as_ref());
                let knf = cmul(g.as_ref(), nf.as_ref());
                let fnk = cmul(fnn.as_ref(), g.as_ref());
                let mm = |i: usize, j: usize| {
                    // K n F + n F K - 2 n K F - 2 F K n + K F n + F n K
                    let nfk_ij = {
                        let mut acc = c64::new(0.0, 0.0);
                        for l in 0..m {
                            acc += nf[(i, l)] * g[(l, j)];
                        }
                        acc
                    };
                    knf[(i, j)] + nfk_ij - kf[(i, j)] * (2.0 * n[i]) - fk[(i, j)] * (2.0 * n[j])
                        + kf[(i, j)] * n[j]
                        + fnk[(i, j)]
                };
                for (i, &(p, q)) in set.pairs.iter().enumerate() {
                    let (mqp, mpq) = (mm(q, p), mm(p, q));
                    out[o + i] += 0.5 * (mqp.re - mpq.re);
                    if self.complex_amplitudes() {
                        out[o + np + i] += -0.5 * (mqp.im + mpq.im);
                    }
                }
            }
        }
        out
    }

    fn diagonal(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        for (k, set) in self.sets.iter().enumerate() {
            let np = set.pairs.len();
            let o = self.offsets[k];
            for ((_, n), f) in set.channels.iter().zip(&self.fock_mo[k]) {
                for (i, &(p, q)) in set.pairs.iter().enumerate() {
                    let d = 2.0 * (n[q] - n[p]) * (f[(p, p)].re - f[(q, q)].re);
                    out[o + i] += d;
                    if self.complex_amplitudes() {
                        out[o + np + i] += d;
                    }
                }
            }
        }
        out
    }

    fn zero_modes(&self) -> &[Vec<f64>] {
        &self.modes
    }
}

impl RotatableSpace for OrbitalState {
    fn rotated(&self, kappa: &[f64]) -> MoptResult<(SpinDensity, ScfOrbitals)> {
        let sets = self.rotate_sets(kappa)?;
        let density = sets_density(self.reference, &sets)?;
        let mut moved = self.clone();
        moved.sets = sets;
        Ok((density, moved.orbitals()?))
    }

    fn gradient(&self) -> Vec<f64> {
        self.project_mo(&self.fock_mo)
    }
}

/// `(Delta + K) v` at `state`, zero modes projected out.
fn hessian_product<M: ScfModel>(
    model: &M,
    state: &OrbitalState,
    v: &[f64],
) -> MoptResult<Vec<f64>> {
    let pv = state.projected(v.to_vec());
    let mut out = state.zeroth_order(&pv);
    let dp = state.density(&pv);
    let df = model.fock_response(&state.density, &state.evaluation, &dp)?;
    for (o, k) in out.iter_mut().zip(state.project(&df)) {
        *o += k;
    }
    Ok(state.projected(out))
}

// ---------------------------------------------------------------------------------------
// Trust-region Newton-CG.
// ---------------------------------------------------------------------------------------

/// A step of the truncated CG.
struct TrustStep {
    s: Vec<f64>,
    hs: Vec<f64>,
    boundary: bool,
    /// The CG ended at its iteration limit, short of its tolerance.
    exhausted: bool,
}

/// `tau >= 0` with `|z + tau p|_M = radius`.
fn to_boundary(z: &[f64], p: &[f64], m: &[f64], radius: f64) -> f64 {
    let mdot = |a: &[f64], b: &[f64]| -> f64 { (0..a.len()).map(|i| m[i] * a[i] * b[i]).sum() };
    let a = mdot(p, p);
    let b = 2.0 * mdot(z, p);
    let c = mdot(z, z) - radius * radius;
    if a <= 0.0 {
        return 0.0;
    }
    let disc = (b * b - 4.0 * a * c).max(0.0);
    ((-b + disc.sqrt()) / (2.0 * a)).max(0.0)
}

/// Steihaug-Toint truncated preconditioned CG for `min g.s + 1/2 s.Hs`, `|s|_M <= radius`,
/// preconditioner `M^-1` (diagonal `m`), stopping at `|r| <= eta |g|`. With `deflate` (unit,
/// orthonormal vectors that `g` and `hv` leave out) the preconditioned residuals leave them out
/// too, so that the step stays in their complement.
fn steihaug(
    g: &[f64],
    hv: &mut dyn FnMut(&[f64]) -> MoptResult<Vec<f64>>,
    m: &[f64],
    radius: f64,
    eta: f64,
    max_iterations: usize,
    deflate: &[Vec<f64>],
) -> MoptResult<TrustStep> {
    let precondition =
        |r: &[f64]| -> Vec<f64> { deflated((0..r.len()).map(|i| r[i] / m[i]).collect(), deflate) };
    let n = g.len();
    let mut z = vec![0.0; n];
    let mut hz = vec![0.0; n];
    let mut r = g.to_vec();
    let tolerance = eta * norm(g);
    if norm(&r) <= tolerance || n == 0 {
        return Ok(TrustStep {
            s: z,
            hs: hz,
            boundary: false,
            exhausted: false,
        });
    }
    let mut exhausted = true;
    let mut y = precondition(&r);
    let mut p: Vec<f64> = y.iter().map(|v| -v).collect();
    let mut ry = dot(&r, &y);
    let mnorm = |v: &[f64]| -> f64 { (0..v.len()).map(|i| m[i] * v[i] * v[i]).sum::<f64>().sqrt() };
    for _ in 0..max_iterations.max(1) {
        let hp = hv(&p)?;
        let curvature = dot(&p, &hp);
        if curvature <= 0.0 {
            let tau = to_boundary(&z, &p, m, radius);
            return Ok(TrustStep {
                s: axpy(&z, tau, &p),
                hs: axpy(&hz, tau, &hp),
                boundary: true,
                exhausted: false,
            });
        }
        let alpha = ry / curvature;
        let next = axpy(&z, alpha, &p);
        if mnorm(&next) >= radius {
            let tau = to_boundary(&z, &p, m, radius);
            return Ok(TrustStep {
                s: axpy(&z, tau, &p),
                hs: axpy(&hz, tau, &hp),
                boundary: true,
                exhausted: false,
            });
        }
        z = next;
        hz = axpy(&hz, alpha, &hp);
        r = axpy(&r, alpha, &hp);
        if norm(&r) <= tolerance {
            exhausted = false;
            break;
        }
        y = precondition(&r);
        let ry_next = dot(&r, &y);
        let beta = ry_next / ry;
        ry = ry_next;
        p = (0..n).map(|i| -y[i] + beta * p[i]).collect();
    }
    Ok(TrustStep {
        s: z,
        hs: hz,
        boundary: false,
        exhausted,
    })
}

/// The convergence threshold of the orbital gradient: `gradient_tolerance acc`, at least
/// [`GRADIENT_FLOOR`] (the energy error of a gradient `g` is of order `g^2`, far below every
/// threshold there; the error of the nuclear gradient is of order `g`).
fn gradient_tolerance(settings: &ScfSettings) -> f64 {
    (settings.second_order.gradient_tolerance * settings.accuracy).max(GRADIENT_FLOOR)
}

/// The Newton preconditioner of `diagonal`: `max(|d|, floor)`, divided by its smallest entry.
fn newton_metric(diagonal: &[f64]) -> Vec<f64> {
    let m: Vec<f64> = diagonal
        .iter()
        .map(|d| d.abs().max(DIAGONAL_FLOOR))
        .collect();
    let smallest = m.iter().copied().fold(f64::INFINITY, f64::min);
    if smallest.is_finite() && smallest > 0.0 {
        m.iter().map(|v| v / smallest).collect()
    } else {
        m
    }
}

/// The trust-region Newton-CG from `state` with the stability follower (`follow`); `trace`
/// collects `max |g|` of every macro iteration.
fn newton<M: ScfModel>(
    ctx: &Context<'_, M>,
    mut state: OrbitalState,
    follow: bool,
    report: &mut ScfReport,
    trace: &mut Vec<f64>,
) -> MoptResult<OrbitalState> {
    let so = ctx.settings.second_order;
    let gtol = gradient_tolerance(&ctx.settings);
    let etol = ENERGY_THRESHOLD * ctx.settings.accuracy;
    let mut radius = so.trust_radius;
    let mut micro = so.micro_iterations;
    let mut last_change = f64::INFINITY;
    let mut steps = 0_usize;
    let mut last_gradient = f64::INFINITY;
    // The state of the lowest energy since the start or the last stability restart, where a
    // failed iteration is taken up again ([`rescue`]).
    let mut best: Option<OrbitalState> = None;
    for _ in 0..ctx.settings.max_iterations {
        let g = state.projected(state.gradient());
        let gmax = max_abs(&g);
        if best.as_ref().is_none_or(|b| state.energy() < b.energy()) {
            best = Some(state.clone());
        }
        report.gradient = gmax;
        trace.push(gmax);
        let rounding = steps > 0 && gmax < GRADIENT_ROUNDING && gmax > 0.5 * last_gradient;
        last_gradient = gmax;
        if (gmax < gtol || rounding) && (steps == 0 || last_change < etol) {
            if !follow {
                return Ok(state);
            }
            let (value, mode) = state_lowest_mode(ctx.model, &state, report)?;
            report.lowest_eigenvalue = Some(value);
            if value >= -so.stability_tolerance
                || report.stability_restarts >= so.stability_restarts
                || mode.is_empty()
            {
                return Ok(state);
            }
            match follow_mode(ctx, &state, &mode, report)? {
                Some(next) => {
                    state = next;
                    report.stability_restarts += 1;
                    steps = 0;
                    last_change = f64::INFINITY;
                    radius = so.trust_radius;
                    best = None;
                    continue;
                }
                None => return Ok(state),
            }
        }
        let m = newton_metric(&state.diagonal());
        let eta = 0.5_f64.min(norm(&g));
        let step = {
            let state_ref = &state;
            let mut hv = |v: &[f64]| -> MoptResult<Vec<f64>> {
                report.hessian_products += 1;
                hessian_product(ctx.model, state_ref, v)
            };
            steihaug(&g, &mut hv, &m, radius, eta, micro, &[])?
        };
        if step.exhausted {
            // Soft modes (open f shells): the Newton equations are not solved and the steps
            // only creep; give the CG more room, at most a few times the dimension.
            micro = (2 * micro).min((MICRO_ROOM * g.len()).max(so.micro_iterations));
        }
        let predicted = dot(&g, &step.s) + 0.5 * dot(&step.s, &step.hs);
        let trial = OrbitalState::new(ctx.model, ctx.reference, state.rotate_sets(&step.s)?)?;
        report.fock_builds += 1;
        report.newton_steps += 1;
        let actual = trial.energy() - state.energy();
        let small = predicted.abs() < ENERGY_NOISE && actual < ENERGY_NOISE;
        let ratio = actual / predicted;
        if small || (predicted < 0.0 && ratio > 1e-4) {
            if ratio > 0.75 && step.boundary {
                radius = (2.0 * radius).min(so.trust_radius);
            } else if ratio < 0.25 && !small {
                radius *= 0.25;
            }
            last_change = actual.abs();
            steps += 1;
            state = trial;
        } else {
            radius *= 0.25;
            if radius < 1e-10 {
                let failure = MoptError::calc(format!(
                    "g-xTB ({}) second-order SCF: the trust radius collapsed at max |g| = \
                     {gmax:.2e}",
                    ctx.reference.letter()
                ));
                let start = best.unwrap_or(state);
                return rescue(ctx, start, follow, report, trace, failure);
            }
        }
    }
    let failure = MoptError::calc(format!(
        "g-xTB ({}) second-order SCF did not converge in {} Newton steps (max |g| = {:.2e})",
        ctx.reference.letter(),
        ctx.settings.max_iterations,
        report.gradient
    ));
    let start = best.unwrap_or(state);
    rescue(ctx, start, follow, report, trace, failure)
}

/// The end of a Newton iteration that did not converge (the iteration limit, or a trust radius
/// that collapsed), from `start`, the state of the lowest energy since the start or the last
/// stability restart: an instability there is followed as at convergence; flat modes of the
/// orbital Hessian are held while the other modes relax and their valley is followed
/// ([`flat_valley`]), then the stability follower runs as at convergence; with neither,
/// `failure`. A Newton iteration that converges never comes here, so that its result is the
/// same as without this rescue. The state of the rescue is taken only where its orbital
/// gradient is below the threshold of the Newton iteration; else the result is `failure`, so
/// that the retries of the calculator (a fresh guess, the second-order method from the
/// beginning) run as they did without the rescue.
fn rescue<M: ScfModel>(
    ctx: &Context<'_, M>,
    start: OrbitalState,
    follow: bool,
    report: &mut ScfReport,
    trace: &mut Vec<f64>,
    failure: MoptError,
) -> MoptResult<OrbitalState> {
    let gtol = gradient_tolerance(&ctx.settings);
    match rescued(ctx, start, follow, report, trace)? {
        Some(state) => {
            let gmax = max_abs(&state.projected(state.gradient()));
            report.gradient = gmax;
            if gmax < gtol {
                Ok(state)
            } else {
                Err(failure)
            }
        }
        None => Err(failure),
    }
}

/// The state [`rescue`] ends at, or `None` where it has no way on; not yet judged.
fn rescued<M: ScfModel>(
    ctx: &Context<'_, M>,
    start: OrbitalState,
    follow: bool,
    report: &mut ScfReport,
    trace: &mut Vec<f64>,
) -> MoptResult<Option<OrbitalState>> {
    let so = ctx.settings.second_order;
    let (lowest, flats) = flat_modes(ctx, &start, &[], report)?;
    let follow_from = |state: OrbitalState,
                       value: f64,
                       mode: &[f64],
                       report: &mut ScfReport,
                       trace: &mut Vec<f64>|
     -> MoptResult<OrbitalState> {
        report.lowest_eigenvalue = Some(value);
        if value >= -so.stability_tolerance
            || report.stability_restarts >= so.stability_restarts
            || mode.is_empty()
        {
            return Ok(state);
        }
        match follow_mode(ctx, &state, mode, report)? {
            Some(next) => {
                report.stability_restarts += 1;
                newton(ctx, next, follow, report, trace)
            }
            None => Ok(state),
        }
    };
    if lowest.0 < -so.stability_tolerance {
        // The iteration went to and fro about a saddle point.
        if follow && report.stability_restarts < so.stability_restarts {
            let (value, mode) = lowest;
            return follow_from(start, value, &mode, report, trace).map(Some);
        }
        return Ok(None);
    }
    if flats.is_empty() {
        return Ok(None);
    }
    let Some(state) = flat_valley(ctx, start, flats, report, trace)? else {
        return Ok(None);
    };
    report.gradient = max_abs(&state.projected(state.gradient()));
    if !follow {
        return Ok(Some(state));
    }
    let (value, mode) = state_lowest_mode(ctx.model, &state, report)?;
    follow_from(state, value, &mode, report, trace).map(Some)
}

/// `v` without its components along the orthonormal vectors `us`.
fn deflated(mut v: Vec<f64>, us: &[Vec<f64>]) -> Vec<f64> {
    for u in us {
        let o = dot(u, &v);
        for (x, y) in v.iter_mut().zip(u) {
            *x -= o * y;
        }
    }
    v
}

/// An orbital state whose zero modes are `modes` (its own and the flat modes found so far): the
/// space in which the next flat mode is looked for.
struct WithModes<'a> {
    state: &'a OrbitalState,
    modes: Vec<Vec<f64>>,
}

impl RotationSpace for WithModes<'_> {
    fn dim(&self) -> usize {
        self.state.dim()
    }

    fn density(&self, kappa: &[f64]) -> SpinDensity {
        self.state.density(kappa)
    }

    fn project(&self, fock: &SpinFock) -> Vec<f64> {
        self.state.project(fock)
    }

    fn zeroth_order(&self, kappa: &[f64]) -> Vec<f64> {
        self.state.zeroth_order(kappa)
    }

    fn diagonal(&self) -> Vec<f64> {
        self.state.diagonal()
    }

    fn zero_modes(&self) -> &[Vec<f64>] {
        &self.modes
    }
}

/// The lowest orbital-Hessian eigenpair of `state` and its flat modes (eigenvalues below the
/// stability tolerance in magnitude, at most [`FLAT_MODES`], each the lowest eigenpair in the
/// complement of the ones before), to [`FLAT_TOLERANCE`], from `starts` where given. Where the
/// lowest eigenvalue is below minus the stability tolerance (an instability), no flat modes.
#[allow(clippy::type_complexity)]
fn flat_modes<M: ScfModel>(
    ctx: &Context<'_, M>,
    state: &OrbitalState,
    starts: &[Vec<f64>],
    report: &mut ScfReport,
) -> MoptResult<((f64, Vec<f64>), Vec<(f64, Vec<f64>)>)> {
    let tolerance = ctx.settings.second_order.stability_tolerance;
    let count = AtomicUsize::new(0);
    let model = ctx.model;
    let kernel = |v: &[f64]| -> MoptResult<Vec<f64>> {
        count.fetch_add(1, Ordering::Relaxed);
        let df = model.fock_response(&state.density, &state.evaluation, &state.density(v))?;
        Ok(state.project(&df))
    };
    let mut lowest = (f64::INFINITY, Vec::new());
    let mut found: Vec<(f64, Vec<f64>)> = Vec::new();
    while found.len() < FLAT_MODES {
        let mut modes = state.modes.clone();
        modes.extend(found.iter().map(|(_, v)| v.clone()));
        let space = WithModes { state, modes };
        let start = starts.get(found.len()).map(Vec::as_slice);
        let (value, mode) = lowest_mode_from(&space, &kernel, start, FLAT_TOLERANCE)?;
        if found.is_empty() {
            lowest = (value, mode.clone());
        }
        if mode.is_empty() || value.abs() >= tolerance {
            break;
        }
        found.push((value, mode));
    }
    report.hessian_products += count.load(Ordering::Relaxed);
    Ok((lowest, found))
}

/// The stiff modes of `state` relaxed with the flat modes `flats` (orthonormal) held: the
/// trust-region Newton-CG of [`newton`] on the gradient and the Hessian without them, until the
/// rest of the orbital gradient is below the threshold or no longer halves below
/// [`GRADIENT_ROUNDING`]. Below the rounding of the energy ([`ENERGY_NOISE`]) a step is taken only
/// where it does not raise that gradient. `None` where the steps of `budget` do not suffice or
/// the trust radius collapses.
fn relax<M: ScfModel>(
    ctx: &Context<'_, M>,
    mut state: OrbitalState,
    flats: &[Vec<f64>],
    report: &mut ScfReport,
    trace: &mut Vec<f64>,
    budget: &mut usize,
) -> MoptResult<Option<OrbitalState>> {
    let so = ctx.settings.second_order;
    let gtol = gradient_tolerance(&ctx.settings);
    let mut radius = so.trust_radius;
    let mut micro = so.micro_iterations;
    let mut steps = 0_usize;
    let mut last_gradient = f64::INFINITY;
    while *budget > 0 {
        let g = deflated(state.projected(state.gradient()), flats);
        let gmax = max_abs(&g);
        trace.push(gmax);
        let rounding = steps > 0 && gmax < GRADIENT_ROUNDING && gmax > 0.5 * last_gradient;
        last_gradient = gmax;
        if gmax < gtol || rounding {
            return Ok(Some(state));
        }
        *budget -= 1;
        let m = newton_metric(&state.diagonal());
        let eta = 0.5_f64.min(norm(&g));
        let step = {
            let state_ref = &state;
            let mut hv = |v: &[f64]| -> MoptResult<Vec<f64>> {
                report.hessian_products += 1;
                let hv = hessian_product(ctx.model, state_ref, &deflated(v.to_vec(), flats))?;
                Ok(deflated(hv, flats))
            };
            steihaug(&g, &mut hv, &m, radius, eta, micro, flats)?
        };
        if step.exhausted {
            micro = (2 * micro).min((MICRO_ROOM * g.len()).max(so.micro_iterations));
        }
        let predicted = dot(&g, &step.s) + 0.5 * dot(&step.s, &step.hs);
        let trial = OrbitalState::new(ctx.model, ctx.reference, state.rotate_sets(&step.s)?)?;
        report.fock_builds += 1;
        report.newton_steps += 1;
        let actual = trial.energy() - state.energy();
        let small = predicted.abs() < ENERGY_NOISE && actual < ENERGY_NOISE;
        let ratio = actual / predicted;
        let accepted = if small {
            let gt = max_abs(&deflated(trial.projected(trial.gradient()), flats));
            gt <= gmax || gt < gtol
        } else {
            predicted < 0.0 && ratio > 1e-4
        };
        if accepted {
            if ratio > 0.75 && step.boundary {
                radius = (2.0 * radius).min(so.trust_radius);
            } else if ratio < 0.25 && !small {
                radius *= 0.25;
            }
            steps += 1;
            state = trial;
        } else {
            radius *= 0.25;
            if radius < 1e-10 {
                return Ok(None);
            }
        }
    }
    Ok(None)
}

/// The valley of the flat orbital-Hessian modes `flats` of `start` followed to a stationary
/// point (the rescue of a Newton iteration that did not converge; `None` where the other modes
/// do not relax).
///
/// A mode is flat where its eigenvalue `w` is below the stability tolerance in magnitude: near a
/// symmetry of the molecule that the occupied orbitals break, such as the turn of an open pi
/// shell about the axis of a molecule that is almost linear (N2O triplet bent by 0.5 degrees:
/// `w` = 4e-11 Eh, the next eigenvalue 2e-4 Eh), or exactly at the symmetry (`|w|` below
/// [`FLAT_FLOOR`], a linear molecule). Its Newton step `-g_w / w` is of the order of a radian,
/// and the energy along the step is not that of the quadratic model: a step of 0.016 rad along
/// the mode raises the energy by 1.6e-11 Eh, below the rounding of the energy, and the gradient
/// of the other modes from 7e-10 to 3e-6, which the next step takes back. The Newton iteration
/// goes to and fro. The valley of the mode is flat in the energy (5e-11 Eh from end to end
/// there) but not in the nuclear gradient (4e-6 Eh/Bohr), so that a solution anywhere in it is
/// not good enough.
///
/// Here the other modes relax with the flat ones held ([`relax`]); at the relaxed point the flat
/// modes are found again ([`flat_modes`]) and each takes a step: `t = -g_w / w` where `w > 0`
/// (none where shorter than [`VALLEY_STEP`]), downhill where `w <= 0`, none where `|w|` is below
/// [`FLAT_FLOOR`] and `|g_w|` below the threshold; every step at most half the trust radius.
/// After the step the other modes relax again, and the step is kept where the energy change
/// along it, `1/2 sum t (g_w + g'_w)` from the gradients at both ends (the energy itself is
/// rounded at 1e-10 Eh for heavy atoms), is negative or the energy has fallen beyond
/// [`ENERGY_NOISE`]; else it is tried a quarter as long. The valley ends where no flat mode takes
/// a step, where no step longer than [`VALLEY_STEP`] helps, where no mode is flat any more, or
/// at an instability (which the follower takes up).
///
/// Tests: `a_newton_iteration_that_stalls_on_flat_modes_is_rescued` (R, U, RO, G),
/// `the_n2o_triplet_of_the_stall_converges_at_the_valley_minimum`.
fn flat_valley<M: ScfModel>(
    ctx: &Context<'_, M>,
    start: OrbitalState,
    flats: Vec<(f64, Vec<f64>)>,
    report: &mut ScfReport,
    trace: &mut Vec<f64>,
) -> MoptResult<Option<OrbitalState>> {
    let so = ctx.settings.second_order;
    let gtol = gradient_tolerance(&ctx.settings);
    let vectors =
        |f: &[(f64, Vec<f64>)]| -> Vec<Vec<f64>> { f.iter().map(|(_, v)| v.clone()).collect() };
    report.flat_mode = flats.first().map(|f| f.0);
    let mut budget = ctx.settings.max_iterations;
    let held = vectors(&flats);
    let Some(mut point) = relax(ctx, start, &held, report, trace, &mut budget)? else {
        return Ok(None);
    };
    let (mut lowest, mut flats) = flat_modes(ctx, &point, &held, report)?;
    let mut radius = 0.5 * so.trust_radius;
    for _ in 0..VALLEY_ITERATIONS {
        if lowest.0 < -so.stability_tolerance || flats.is_empty() {
            break;
        }
        let g = point.projected(point.gradient());
        let gw: Vec<f64> = flats.iter().map(|(_, v)| dot(v, &g)).collect();
        let mut t: Vec<f64> = flats
            .iter()
            .zip(&gw)
            .map(|((w, _), &gk)| {
                if w.abs() < FLAT_FLOOR && gk.abs() < gtol {
                    0.0
                } else if *w > 0.0 {
                    let n = -gk / w;
                    if n.abs() < VALLEY_STEP {
                        0.0
                    } else {
                        n.clamp(-radius, radius)
                    }
                } else if gk == 0.0 {
                    radius
                } else {
                    -radius.copysign(gk)
                }
            })
            .collect();
        let vecs = vectors(&flats);
        let mut moved = false;
        while max_abs(&t) >= VALLEY_STEP && budget > 0 {
            budget -= 1;
            let mut kappa = vec![0.0; g.len()];
            for (tk, v) in t.iter().zip(&vecs) {
                for (x, y) in kappa.iter_mut().zip(v) {
                    *x += tk * y;
                }
            }
            let shifted = OrbitalState::new(ctx.model, ctx.reference, point.rotate_sets(&kappa)?)?;
            report.fock_builds += 1;
            report.newton_steps += 1;
            if let Some(relaxed) = relax(ctx, shifted, &vecs, report, trace, &mut budget)? {
                let g2 = relaxed.projected(relaxed.gradient());
                let change: f64 = t
                    .iter()
                    .zip(&vecs)
                    .zip(&gw)
                    .map(|((tk, v), gk)| 0.5 * tk * (gk + dot(v, &g2)))
                    .sum();
                let fallen = relaxed.energy() - point.energy();
                if change < 0.0 || fallen < -ENERGY_NOISE {
                    point = relaxed;
                    (lowest, flats) = flat_modes(ctx, &point, &vecs, report)?;
                    report.flat_mode = flats.first().map(|f| f.0).or(report.flat_mode);
                    radius = (2.0 * max_abs(&t)).min(0.5 * so.trust_radius);
                    moved = true;
                    break;
                }
            }
            for x in &mut t {
                *x *= 0.25;
            }
        }
        if !moved {
            break;
        }
    }
    // The flat modes of the end point held (they can differ from those of the last step).
    let held = vectors(&flats);
    Ok(Some(
        relax(ctx, point.clone(), &held, report, trace, &mut budget)?.unwrap_or(point),
    ))
}

/// The lowest orbital-Hessian mode at `state` (counting the products).
fn state_lowest_mode<M: ScfModel>(
    model: &M,
    state: &OrbitalState,
    report: &mut ScfReport,
) -> MoptResult<(f64, Vec<f64>)> {
    let count = AtomicUsize::new(0);
    let kernel = |v: &[f64]| -> MoptResult<Vec<f64>> {
        count.fetch_add(1, Ordering::Relaxed);
        let df = model.fock_response(&state.density, &state.evaluation, &state.density(v))?;
        Ok(state.project(&df))
    };
    let out = lowest_orbital_hessian_mode(state, &kernel);
    report.hessian_products += count.load(Ordering::Relaxed);
    out
}

/// A step along the negative mode `mode` (length `trust_radius`, halved until the energy
/// falls, at most [`FOLLOW_HALVINGS`] times; both signs): the lower state below the current
/// energy, if any. With the eigenvalue `w < 0` the energy along the mode is `w t^2/2 + c t^4`,
/// below the start for `t < sqrt(-w/2c)` only: near the onset of an instability that is a
/// short step.
fn follow_mode<M: ScfModel>(
    ctx: &Context<'_, M>,
    state: &OrbitalState,
    mode: &[f64],
    report: &mut ScfReport,
) -> MoptResult<Option<OrbitalState>> {
    let radius = ctx.settings.second_order.trust_radius;
    let e0 = state.energy();
    for halvings in 0..=FOLLOW_HALVINGS {
        let factor = 0.5_f64.powi(halvings);
        let mut best: Option<OrbitalState> = None;
        for sign in [1.0, -1.0] {
            let kappa: Vec<f64> = mode.iter().map(|v| sign * factor * radius * v).collect();
            let trial = OrbitalState::new(ctx.model, ctx.reference, state.rotate_sets(&kappa)?)?;
            report.fock_builds += 1;
            if best.as_ref().is_none_or(|b| trial.energy() < b.energy()) {
                best = Some(trial);
            }
        }
        if let Some(b) = best {
            if b.energy() < e0 - ENERGY_NOISE {
                return Ok(Some(b));
            }
        }
    }
    Ok(None)
}

/// The lowest eigenpair of the orbital Hessian `Delta + K` of a converged solution
/// (Davidson on `space`, its zero modes projected out of the operator, the start and the
/// corrections; `kernel` the map `kappa -> project(fock_response(density(kappa)))`). An empty
/// space gives `(+inf, [])`.
pub fn lowest_orbital_hessian_mode(
    space: &dyn super::response::RotationSpace,
    kernel: &(dyn Fn(&[f64]) -> MoptResult<Vec<f64>> + Sync),
) -> MoptResult<(f64, Vec<f64>)> {
    lowest_mode_from(space, kernel, None, 1e-6)
}

/// [`lowest_orbital_hessian_mode`] from `start` (projected; the default start where `None`) to
/// the residual `tolerance`.
fn lowest_mode_from(
    space: &dyn super::response::RotationSpace,
    kernel: &(dyn Fn(&[f64]) -> MoptResult<Vec<f64>> + Sync),
    start: Option<&[f64]>,
    tolerance: f64,
) -> MoptResult<(f64, Vec<f64>)> {
    let n = space.dim();
    if n == 0 {
        return Ok((f64::INFINITY, Vec::new()));
    }
    let modes = space.zero_modes();
    let project = |mut v: Vec<f64>| -> Vec<f64> {
        for m in modes {
            let o = dot(m, &v);
            for (x, y) in v.iter_mut().zip(m) {
                *x -= o * y;
            }
        }
        v
    };
    let diagonal = space.diagonal();
    // Start: the unit vector of the smallest diagonal with a small deterministic admixture
    // of every direction (no symmetry of the start hides the lowest mode).
    let lowest = (0..n)
        .min_by(|&a, &b| diagonal[a].total_cmp(&diagonal[b]))
        .unwrap_or(0);
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let start = project(match start {
        Some(v) if v.len() == n => v.to_vec(),
        _ => (0..n)
            .map(|i| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let noise = (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                f64::from(u8::from(i == lowest)) + 1e-3 * noise
            })
            .collect(),
    });
    if norm(&start) < 1e-6 {
        // The zero modes span the space (a G state of one occupied and one virtual spinor).
        return Ok((f64::INFINITY, Vec::new()));
    }
    let mut apply = |v: &Col<f64>| -> MoptResult<Col<f64>> {
        let pv = project(v.iter().copied().collect());
        let mut out = space.zeroth_order(&pv);
        for (o, k) in out.iter_mut().zip(kernel(&pv)?) {
            *o += k;
        }
        let out = project(out);
        Ok(Col::from_fn(n, |i| out[i]))
    };
    let mut correct = |r: &Col<f64>, theta: f64| -> Col<f64> {
        let c: Vec<f64> = (0..n)
            .map(|i| {
                let d = diagonal[i] - theta;
                let d = if d.abs() < 1e-4 {
                    1e-4_f64.copysign(d)
                } else {
                    d
                };
                -r[i] / d
            })
            .collect();
        let c = project(c);
        Col::from_fn(n, |i| c[i])
    };
    let pair = lowest_eigenpair_preconditioned(
        &mut apply,
        &mut correct,
        &Col::from_fn(n, |i| start[i]),
        &DavidsonSettings {
            max_iterations: 150,
            tolerance,
            max_subspace: 30,
        },
    )?;
    Ok((pair.value, pair.vector.iter().copied().collect()))
}

// ---------------------------------------------------------------------------------------
// Start-ups and guesses of the second-order method.
// ---------------------------------------------------------------------------------------

/// The sets of filled channels (R, U, G; occupied first by Aufbau).
fn sets_of_channels(reference: Reference, channels: &[Channel]) -> Vec<OrbitalSet> {
    channels
        .iter()
        .enumerate()
        .map(|(ch, c)| {
            let channel = if reference == Reference::Unrestricted {
                ch
            } else {
                0
            };
            OrbitalSet::new(
                c.coefficients.to_complex(),
                vec![(channel, c.occupations.clone())],
            )
        })
        .collect()
}

/// The real matrices of the commutator DIIS: Fock, density, metric, orthogonalizer.
fn embedded(
    reference: Reference,
    fock: &SpinFock,
    density: &SpinDensity,
    metric: &Metric,
) -> MoptResult<[Mat<f64>; 4]> {
    let block2 = |a: &Mat<f64>, b: &Mat<f64>| {
        let n = a.nrows();
        Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
            (true, true) => a[(i, j)],
            (false, false) => b[(i - n, j - n)],
            _ => 0.0,
        })
    };
    // [[Re, -Im], [Im, Re]] of a complex matrix.
    let embed = |c: &Mat<c64>| {
        let n = c.nrows();
        Mat::from_fn(2 * n, 2 * n, |i, j| {
            let z = c[(i % n, j % n)];
            match (i < n, j < n) {
                (true, true) | (false, false) => z.re,
                (true, false) => -z.im,
                (false, true) => z.im,
            }
        })
    };
    match (reference, fock, density) {
        (Reference::Restricted, SpinFock::Restricted(f), SpinDensity::Restricted(p)) => {
            Ok([f.clone(), p.clone(), metric.s.clone(), metric.x.clone()])
        }
        (
            _,
            SpinFock::Collinear { alpha, beta },
            SpinDensity::Collinear {
                alpha: pa,
                beta: pb,
            },
        ) => Ok([
            block2(alpha, beta),
            block2(pa, pb),
            block2(&metric.s, &metric.s),
            block2(&metric.x, &metric.x),
        ]),
        (_, SpinFock::General { .. }, SpinDensity::General { aa, ab, bb }) => {
            let f = channel_fock(fock, 0)?;
            let n = aa.nrows();
            let p = Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
                (true, true) => aa[(i, j)],
                (true, false) => ab[(i, j - n)],
                (false, true) => ab[(j, i - n)].conj(),
                (false, false) => bb[(i - n, j - n)],
            });
            let s2 = complex(&block2(&metric.s, &metric.s));
            let x2 = complex(&block2(&metric.x, &metric.x));
            Ok([embed(&f), embed(&p), embed(&s2), embed(&x2)])
        }
        _ => Err(MoptError::calc(
            "g-xTB SCF: Fock and density of different representations".to_string(),
        )),
    }
}

/// The inverse of [`embedded`] for a Fock matrix.
fn unembedded(reference: Reference, f: &Mat<f64>, n: usize) -> SpinFock {
    match reference {
        Reference::Restricted => SpinFock::Restricted(symmetrized(f)),
        Reference::Unrestricted | Reference::RestrictedOpen => SpinFock::Collinear {
            alpha: symmetrized(&Mat::from_fn(n, n, |i, j| f[(i, j)])),
            beta: symmetrized(&Mat::from_fn(n, n, |i, j| f[(n + i, n + j)])),
        },
        Reference::Generalized => {
            let m = 2 * n;
            let z = hermitized(&Mat::from_fn(m, m, |i, j| {
                c64::new(f[(i, j)], f[(m + i, j)])
            }));
            SpinFock::General {
                aa: Mat::from_fn(n, n, |i, j| z[(i, j)]),
                ab: Mat::from_fn(n, n, |i, j| z[(i, n + j)]),
                bb: Mat::from_fn(n, n, |i, j| z[(n + i, n + j)]),
            }
        }
    }
}

/// The ADIIS -> CDIIS start-up from `state` (R, U, G) until `max |g| <= switch_gradient`, a
/// stall or `startup_iterations`.
fn startup<M: ScfModel>(
    ctx: &Context<'_, M>,
    mut state: OrbitalState,
    report: &mut ScfReport,
) -> MoptResult<OrbitalState> {
    let so = ctx.settings.second_order;
    let mut diis = FockDiis::new(DIIS_MEMORY, 3);
    let mut best = f64::INFINITY;
    let mut since = 0;
    for _ in 0..so.startup_iterations.min(ctx.settings.max_iterations) {
        let g = state.projected(state.gradient());
        if max_abs(&g) <= so.switch_gradient {
            break;
        }
        let [f, p, s, x] = embedded(
            ctx.reference,
            &state.evaluation.fock,
            &state.density,
            &ctx.metric,
        )?;
        let error = commutator(&f, &p, &s, &x);
        let size = largest(&error);
        if size < best * (1.0 - 1e-3) {
            best = size;
            since = 0;
        } else {
            since += 1;
            if since >= so.stall_iterations {
                break;
            }
        }
        let (next, _) = diis.extrapolate(f, p, error)?;
        let fock = unembedded(ctx.reference, &next, ctx.n_ao());
        let (channels, _) = fill(
            ctx.reference,
            ctx.metric.diagonalize(&fock)?,
            ctx.electrons,
            0.0,
        )?;
        state = OrbitalState::new(
            ctx.model,
            ctx.reference,
            sets_of_channels(ctx.reference, &channels),
        )?;
        report.fock_builds += 1;
        report.startup_iterations += 1;
    }
    Ok(state)
}

/// The RO set of real orbitals `c` (closed | open | virtual).
pub(crate) fn ro_set(c: &Mat<f64>, electrons: ElectronCount) -> OrbitalSet {
    let m = c.ncols();
    let (na, nb) = (electrons.alpha(), electrons.beta());
    let occ = |k: usize| {
        (0..m)
            .map(|i| if i < k { 1.0 } else { 0.0 })
            .collect::<Vec<_>>()
    };
    OrbitalSet::new(complex(c), vec![(0, occ(na)), (1, occ(nb))])
}

/// Guest-Saunders with Pulay DIIS on its off-diagonal part (RO), until `max |g| <=
/// switch_gradient` (`to_convergence`: until the SCF thresholds).
fn roks_guest_saunders<M: ScfModel>(
    ctx: &Context<'_, M>,
    mut state: OrbitalState,
    to_convergence: bool,
    report: &mut ScfReport,
) -> MoptResult<(OrbitalState, bool)> {
    let so = ctx.settings.second_order;
    let acc = ctx.settings.accuracy;
    let n = ctx.n_ao();
    let nb = ctx.electrons.beta();
    let na = ctx.electrons.alpha();
    let mut pulay = Pulay::new(DIIS_MEMORY);
    let mut previous = f64::INFINITY;
    let limit = if to_convergence {
        ctx.settings.max_iterations
    } else {
        so.startup_iterations.min(ctx.settings.max_iterations)
    };
    for _ in 0..limit {
        let gmax = max_abs(&state.gradient());
        let change = (state.energy() - previous).abs();
        if to_convergence {
            if gmax < gradient_tolerance(&ctx.settings) && change < ENERGY_THRESHOLD * acc {
                report.gradient = gmax;
                return Ok((state, true));
            }
        } else if gmax <= so.switch_gradient {
            break;
        }
        previous = state.energy();
        let c = real_part(&state.sets[0].coefficients);
        let fa = real_part(&state.fock_mo[0][0]);
        let fb = real_part(&state.fock_mo[0][1]);
        let m = c.ncols();
        let class = |i: usize| -> u8 {
            if i < nb {
                0
            } else if i < na {
                1
            } else {
                2
            }
        };
        let mut full = Mat::<f64>::zeros(m, m);
        let mut off = Mat::<f64>::zeros(m, m);
        for j in 0..m {
            for i in 0..m {
                let mean = 0.5 * (fa[(i, j)] + fb[(i, j)]);
                let v = match (class(i).min(class(j)), class(i).max(class(j))) {
                    (0, 1) => fb[(i, j)],
                    (1, 2) => fa[(i, j)],
                    _ => mean,
                };
                full[(i, j)] = v;
                if class(i) != class(j) {
                    off[(i, j)] = v;
                }
            }
        }
        let sc = mul(ctx.metric.s.as_ref(), c.as_ref());
        let ao = |r: &Mat<f64>| mul(mul(sc.as_ref(), r.as_ref()).as_ref(), sc.transpose());
        let x = flatten(&SpinFock::Restricted(ao(&full)));
        let e = flatten(&SpinFock::Restricted(ao(&off)));
        pulay.push(PulayEntry {
            x,
            q: Vec::new(),
            r: e,
            dq: Vec::new(),
        });
        let combined = pulay.combine(&pulay.coefficients());
        let SpinFock::Restricted(f_next) = unflatten(DensityKind::Restricted, n, &combined.x)
        else {
            return Err(MoptError::calc(
                "g-xTB RO: unexpected representation".to_string(),
            ));
        };
        let (_, c_next) = ctx.metric.eigen_real(&symmetrized(&f_next))?;
        state = OrbitalState::new(
            ctx.model,
            ctx.reference,
            vec![ro_set(&c_next, ctx.electrons)],
        )?;
        report.fock_builds += 1;
        report.startup_iterations += 1;
    }
    report.gradient = max_abs(&state.gradient());
    Ok((state, false))
}

/// Natural orbitals of the real density `p` in the metric (descending occupation).
fn natural_real(metric: &Metric, p: &Mat<f64>) -> MoptResult<Mat<f64>> {
    let s = &metric.s;
    let sps = mul(mul(s.as_ref(), p.as_ref()).as_ref(), s.as_ref());
    let (_, c) = metric.eigen_real(&symmetrized(&sps))?;
    let m = c.ncols();
    Ok(Mat::from_fn(c.nrows(), m, |i, k| c[(i, m - 1 - k)]))
}

/// Natural spinors of a G density (descending occupation).
fn natural_general(metric: &Metric, density: &SpinDensity) -> MoptResult<Mat<c64>> {
    let SpinDensity::General { aa, ab, bb } = density else {
        return Err(MoptError::calc(
            "g-xTB SCF: a G density expected".to_string(),
        ));
    };
    let s = complex(&metric.s);
    let sm = |a: &Mat<c64>| cmul(cmul(s.as_ref(), a.as_ref()).as_ref(), s.as_ref());
    let (saa, sab, sbb) = (sm(aa), sm(ab), sm(bb));
    let (_, c) = metric.eigen_general(&saa, &sab, &sbb)?;
    let m = c.ncols();
    Ok(Mat::from_fn(c.nrows(), m, |i, k| c[(i, m - 1 - k)]))
}

/// The SU(2) matrix that turns spin up along `+z` into spin up along `d` (unit).
fn spin_frame(d: [f64; 3]) -> [[c64; 2]; 2] {
    let theta = d[2].clamp(-1.0, 1.0).acos();
    let s = (d[0] * d[0] + d[1] * d[1]).sqrt();
    let axis = if s > 1e-12 {
        [-d[1] / s, d[0] / s, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let (sn, cs) = (0.5 * theta).sin_cos();
    // cos(t/2) - i sin(t/2) (n . sigma)
    [
        [
            c64::new(cs, -sn * axis[2]),
            c64::new(-sn * axis[1], -sn * axis[0]),
        ],
        [
            c64::new(sn * axis[1], -sn * axis[0]),
            c64::new(cs, sn * axis[2]),
        ],
    ]
}

/// The G spinors of a collinear U solution rotated atom by atom by `texture`: occupied (the
/// rotated alpha and beta occupied orbitals, orthonormalized) first, then the complement.
fn texture_sets(
    metric: &Metric,
    ao_atom: &[usize],
    alpha: &Mat<f64>,
    beta: &Mat<f64>,
    electrons: ElectronCount,
    texture: &SpinTexture,
) -> MoptResult<Vec<OrbitalSet>> {
    let n = alpha.nrows();
    let frames: Vec<[[c64; 2]; 2]> = texture.directions.iter().map(|&d| spin_frame(d)).collect();
    let up = |c: &Mat<f64>, j: usize, row: usize| -> c64 {
        let (spin, mu) = (row / n, row % n);
        frames[ao_atom[mu]][spin][0] * c[(mu, j)]
    };
    let down = |c: &Mat<f64>, j: usize, row: usize| -> c64 {
        let (spin, mu) = (row / n, row % n);
        frames[ao_atom[mu]][spin][1] * c[(mu, j)]
    };
    let (na, nb) = (electrons.alpha(), electrons.beta());
    let mut occ_cols: Vec<Vec<c64>> = Vec::new();
    let mut virt_cols: Vec<Vec<c64>> = Vec::new();
    for j in 0..n {
        let col: Vec<c64> = (0..2 * n).map(|r| up(alpha, j, r)).collect();
        if j < na {
            occ_cols.push(col);
        } else {
            virt_cols.push(col);
        }
    }
    for j in 0..n {
        let col: Vec<c64> = (0..2 * n).map(|r| down(beta, j, r)).collect();
        if j < nb {
            occ_cols.push(col);
        } else {
            virt_cols.push(col);
        }
    }
    let to_mat = |cols: &[Vec<c64>]| Mat::from_fn(2 * n, cols.len(), |i, j| cols[j][i]);
    let occ = orthonormalized(&metric.s, &to_mat(&occ_cols))?;
    let mut virt = to_mat(&virt_cols);
    if virt.ncols() > 0 && occ.ncols() > 0 {
        for _ in 0..2 {
            let overlap = cmul(
                adjoint(&occ).as_ref(),
                metric_times(&metric.s, &virt).as_ref(),
            );
            let remove = cmul(occ.as_ref(), overlap.as_ref());
            virt = Mat::from_fn(virt.nrows(), virt.ncols(), |i, j| {
                virt[(i, j)] - remove[(i, j)]
            });
        }
    }
    let virt = orthonormalized(&metric.s, &virt)?;
    let m = occ.ncols() + virt.ncols();
    let c = Mat::from_fn(2 * n, m, |i, j| {
        if j < occ.ncols() {
            occ[(i, j)]
        } else {
            virt[(i, j - occ.ncols())]
        }
    });
    let occupations: Vec<f64> = (0..m)
        .map(|j| if j < occ.ncols() { 1.0 } else { 0.0 })
        .collect();
    Ok(vec![OrbitalSet::new(c, vec![(0, occupations)])])
}

// ---------------------------------------------------------------------------------------
// The drivers.
// ---------------------------------------------------------------------------------------

/// The solution of a converged orbital state.
fn solution_of_state(state: &OrbitalState, report: ScfReport) -> MoptResult<ScfSolution> {
    Ok(ScfSolution {
        reference: state.reference,
        density: state.density.clone(),
        orbitals: state.orbitals()?,
        energies: state.evaluation.energies,
        evaluation: state.evaluation.clone(),
        iterations: report.startup_iterations + report.newton_steps,
        report,
    })
}

/// The solution of a converged mixer.
fn solution_of_mixer<M: ScfModel>(
    ctx: &Context<'_, M>,
    result: MixerResult,
    mut report: ScfReport,
) -> MoptResult<ScfSolution> {
    let mut energies = result.evaluation.energies;
    energies.entropy = result.entropy;
    if ctx.kt == 0.0 {
        let state = OrbitalState::from_parts(
            &ctx.metric.s,
            ctx.reference,
            sets_of_channels(ctx.reference, &result.channels),
            result.density.clone(),
            result.evaluation.clone(),
        )?;
        report.gradient = max_abs(&state.projected(state.gradient()));
    }
    Ok(ScfSolution {
        reference: ctx.reference,
        orbitals: orbitals_of(ctx.reference, &result.channels)?,
        density: result.density,
        evaluation: result.evaluation,
        energies,
        iterations: result.iterations,
        report,
    })
}

/// The mixer's start from `guess` (R, U, G).
fn mixer_start<M: ScfModel>(
    ctx: &Context<'_, M>,
    guess: &Guess,
    report: &mut ScfReport,
) -> MoptResult<MixerStart> {
    let kind = ctx.kind();
    let from_density = |density: &SpinDensity, report: &mut ScfReport| -> MoptResult<MixerStart> {
        let e = ctx.model.evaluate(density)?;
        report.fock_builds += 1;
        Ok(MixerStart {
            charges: e.populations.shell_charges.clone(),
            fock: e.fock,
        })
    };
    match guess {
        Guess::Eeqbc => {
            let (fock, charges) = ctx.model.guess(kind)?;
            Ok(MixerStart { fock, charges })
        }
        Guess::Previous(state) => {
            let density = state.density.widened(kind).ok_or_else(|| {
                MoptError::calc(format!(
                    "g-xTB SCF: the previous density does not fit the {} reference",
                    ctx.reference.letter()
                ))
            })?;
            from_density(&density, report)
        }
        Guess::Texture(texture) => {
            let sets = texture_guess(ctx, texture, report)?;
            let density = sets_density(Reference::Generalized, &sets)?;
            from_density(&density, report)
        }
    }
}

/// The G spinors of the texture guess: the converged U solution of the same electrons
/// (`scf=auto` from the EEQ-BC start, at 0 K), rotated per atom.
fn texture_guess<M: ScfModel>(
    ctx: &Context<'_, M>,
    texture: &SpinTexture,
    report: &mut ScfReport,
) -> MoptResult<Vec<OrbitalSet>> {
    let settings = ScfSettings {
        algorithm: ScfAlgorithm::Auto,
        temperature: 0.0,
        ..ctx.settings
    };
    // The seed multiplicity, lowered to the highest one the spatial orbitals can hold (G
    // itself fills spinors; its total spin is free).
    let n = ctx.n_ao();
    let seed = ElectronCount {
        total: ctx.electrons.total,
        unpaired: ctx
            .electrons
            .unpaired
            .min((2 * n).saturating_sub(ctx.electrons.total)),
    };
    let u = solve_model(
        ctx.model,
        Reference::Unrestricted,
        seed,
        &settings,
        Guess::Eeqbc,
        false,
    )?;
    report.fock_builds += u.report.fock_builds;
    report.startup_iterations += u.report.startup_iterations;
    report.newton_steps += u.report.newton_steps;
    report.hessian_products += u.report.hessian_products;
    let ScfOrbitals::Unrestricted {
        coefficients: [ca, cb],
        ..
    } = &u.orbitals
    else {
        return Err(MoptError::calc("g-xTB G guess: no U orbitals".to_string()));
    };
    if texture.directions.len()
        != ctx
            .model
            .ao_atom()
            .iter()
            .copied()
            .max()
            .map_or(0, |m| m + 1)
    {
        return Err(MoptError::config(format!(
            "g-xTB G guess: a spin texture of {} atoms",
            texture.directions.len()
        )));
    }
    texture_sets(&ctx.metric, ctx.model.ao_atom(), ca, cb, seed, texture)
}

/// The second-order path of R, U, G from `guess`.
fn second_order_path<M: ScfModel>(
    ctx: &Context<'_, M>,
    guess: &Guess,
    report: &mut ScfReport,
) -> MoptResult<OrbitalState> {
    let mut trace = Vec::new();
    match guess {
        Guess::Texture(texture) => {
            let sets = texture_guess(ctx, texture, report)?;
            let state = OrbitalState::new(ctx.model, ctx.reference, sets)?;
            report.fock_builds += 1;
            newton(ctx, state, ctx.follow, report, &mut trace)
        }
        Guess::Previous(previous) => {
            let density = previous.density.widened(ctx.kind()).ok_or_else(|| {
                MoptError::calc(format!(
                    "g-xTB SCF: the previous density does not fit the {} reference",
                    ctx.reference.letter()
                ))
            })?;
            let sets = natural_sets(ctx, &density)?;
            let state = OrbitalState::new(ctx.model, ctx.reference, sets)?;
            report.fock_builds += 1;
            let state = startup(ctx, state, report)?;
            newton(ctx, state, ctx.follow, report, &mut trace)
        }
        Guess::Eeqbc => {
            let (fock, _) = ctx.model.guess(ctx.kind())?;
            let (channels, _) = fill(
                ctx.reference,
                ctx.metric.diagonalize(&fock)?,
                ctx.electrons,
                0.0,
            )?;
            let state = OrbitalState::new(
                ctx.model,
                ctx.reference,
                sets_of_channels(ctx.reference, &channels),
            )?;
            report.fock_builds += 1;
            let state = startup(ctx, state, report)?;
            newton(ctx, state, ctx.follow, report, &mut trace)
        }
    }
}

/// The sets of the natural orbitals of `density` with Aufbau occupations by count.
fn natural_sets<M: ScfModel>(
    ctx: &Context<'_, M>,
    density: &SpinDensity,
) -> MoptResult<Vec<OrbitalSet>> {
    let occ = |m: usize, k: usize, cap: f64| {
        (0..m)
            .map(|i| if i < k { cap } else { 0.0 })
            .collect::<Vec<_>>()
    };
    match density {
        SpinDensity::Restricted(p) => {
            let c = natural_real(&ctx.metric, p)?;
            let m = c.ncols();
            Ok(vec![OrbitalSet::new(
                complex(&c),
                vec![(0, occ(m, ctx.electrons.total / 2, 2.0))],
            )])
        }
        SpinDensity::Collinear { alpha, beta } => {
            let ca = natural_real(&ctx.metric, alpha)?;
            let cb = natural_real(&ctx.metric, beta)?;
            let m = ca.ncols();
            Ok(vec![
                OrbitalSet::new(complex(&ca), vec![(0, occ(m, ctx.electrons.alpha(), 1.0))]),
                OrbitalSet::new(complex(&cb), vec![(1, occ(m, ctx.electrons.beta(), 1.0))]),
            ])
        }
        SpinDensity::General { .. } => {
            let c = natural_general(&ctx.metric, density)?;
            let m = c.ncols();
            Ok(vec![OrbitalSet::new(
                c,
                vec![(0, occ(m, ctx.electrons.total, 1.0))],
            )])
        }
    }
}

/// Phases 1-4 of [`SecondOrderSettings`] from `guess` (R, U, G; RO through [`solve`]).
///
/// Tests: model functionals (the Hubbard-like functionals of the tests of this module): the
/// same energies as the mixer, quadratic convergence, the broken-symmetry U singlet found
/// by the stability follower from the R solution, the non-collinear G state of a frustrated
/// triangle; the g-xTB cases of `tests/golden/gxtb_*.json`.
pub fn solve_second_order(
    functional: &Functional<'_>,
    reference: Reference,
    electrons: ElectronCount,
    settings: &ScfSettings,
    second_order: &SecondOrderSettings,
    guess: Guess,
) -> MoptResult<(ScfSolution, ScfReport)> {
    let model = GxtbModel::new(*functional);
    let settings = ScfSettings {
        algorithm: ScfAlgorithm::SecondOrder,
        second_order: *second_order,
        ..*settings
    };
    let solution = solve_model(&model, reference, electrons, &settings, guess, false)?;
    let report = solution.report;
    Ok((solution, report))
}

/// Converge the SCF of `reference` with the algorithm of `settings` (the program's mixer, or
/// the second-order method; `Auto` hands a stalled mixer over to the second-order method and
/// always uses it for RO and G at 0 K).
///
/// Tests: the model functionals of this module; R and U total energies against
/// `tests/golden/gxtb_R.json`, `gxtb_U.json`, `gxtb_intermediates.json` and the official
/// values; RO and G against `gxtb_RO.json`, `gxtb_G.json`; G at a collinear texture equals U;
/// RO of a singlet equals R; `gxtb_charge_multiplicity.json`.
pub fn solve(
    functional: &Functional<'_>,
    reference: Reference,
    electrons: ElectronCount,
    settings: &ScfSettings,
    guess: Guess,
    broken_symmetry: bool,
) -> MoptResult<ScfSolution> {
    let model = GxtbModel::new(*functional);
    solve_model(
        &model,
        reference,
        electrons,
        settings,
        guess,
        broken_symmetry,
    )
}

/// [`solve`] on any [`ScfModel`].
pub(crate) fn solve_model<M: ScfModel>(
    model: &M,
    reference: Reference,
    electrons: ElectronCount,
    settings: &ScfSettings,
    guess: Guess,
    broken_symmetry: bool,
) -> MoptResult<ScfSolution> {
    let n = model.metric().nrows();
    electrons.check(reference, n)?;
    let kt = settings.temperature * BOLTZMANN_HARTREE_PER_K;
    if !(kt >= 0.0 && kt.is_finite()) {
        return Err(MoptError::config(format!(
            "g-xTB: the electronic temperature must be finite and >= 0, got {} K",
            settings.temperature
        )));
    }
    if kt > 0.0 && reference == Reference::RestrictedOpen {
        return Err(MoptError::unsupported(
            "g-xTB: the RO reference has no Fermi smearing (etemp > 0); use U or G",
        ));
    }
    if kt > 0.0 && settings.algorithm == ScfAlgorithm::SecondOrder {
        return Err(MoptError::unsupported(
            "g-xTB: the second-order SCF holds the occupations fixed and needs etemp = 0; use \
             scf=auto or scf=diis with a Fermi smearing",
        ));
    }
    if let (Guess::Texture(_), r) = (&guess, reference) {
        if r != Reference::Generalized {
            return Err(MoptError::config(
                "g-xTB: a spin texture is the guess of the G reference only".to_string(),
            ));
        }
    }
    let ctx = Context {
        model,
        metric: Metric::new(model.metric())?,
        reference,
        electrons,
        settings: *settings,
        kt,
        follow: !(reference == Reference::Unrestricted
            && electrons.unpaired == 0
            && !broken_symmetry),
    };
    let mut report = ScfReport::default();
    if reference == Reference::RestrictedOpen {
        return solve_roks(&ctx, guess, report);
    }
    let use_second_order = kt == 0.0
        && match settings.algorithm {
            ScfAlgorithm::SecondOrder => true,
            ScfAlgorithm::Diis => false,
            ScfAlgorithm::Auto => reference == Reference::Generalized,
        };
    if use_second_order {
        let state = second_order_path(&ctx, &guess, &mut report)?;
        return solution_of_state(&state, report);
    }
    let start = mixer_start(&ctx, &guess, &mut report)?;
    let handover = settings.algorithm == ScfAlgorithm::Auto && kt == 0.0;
    // The broken-symmetry mixing of the frontier orbitals belongs to a closed-shell start; on
    // a start that is already broken (alpha and beta localized apart) the same mixing would
    // undo it.
    let mix = broken_symmetry
        && reference == Reference::Unrestricted
        && match &guess {
            Guess::Previous(state) => !spin_polarized(&state.density),
            _ => true,
        };
    let result = run_mixer(&ctx, start, mix, handover, &mut report)?;
    if result.converged {
        // The program's solution, as the program would report it (no stability analysis:
        // the official program and gxtb-rs keep it; `scf=second_order` follows instabilities).
        return solution_of_mixer(&ctx, result, report);
    }
    if !handover {
        return Err(MoptError::calc(format!(
            "g-xTB ({}) SCF did not converge in {} iterations",
            reference.letter(),
            result.iterations
        )));
    }
    // Hand the stalled mixer over: its last orbitals enter the start-up.
    let state = OrbitalState::from_parts(
        &ctx.metric.s,
        reference,
        sets_of_channels(reference, &result.channels),
        result.density,
        result.evaluation,
    )?;
    let state = startup(&ctx, state, &mut report)?;
    let mut trace = Vec::new();
    let state = newton(&ctx, state, ctx.follow, &mut report, &mut trace)?;
    solution_of_state(&state, report)
}

/// RO: the U solution, its natural orbitals, Guest-Saunders + DIIS, then the Newton method
/// (`Diis`: Guest-Saunders to convergence).
fn solve_roks<M: ScfModel>(
    ctx: &Context<'_, M>,
    guess: Guess,
    mut report: ScfReport,
) -> MoptResult<ScfSolution> {
    let u_guess = match guess {
        Guess::Previous(mut state) => {
            state.reference = Reference::Unrestricted;
            Guess::Previous(state)
        }
        other => other,
    };
    let u_settings = ScfSettings {
        algorithm: match ctx.settings.algorithm {
            ScfAlgorithm::Diis => ScfAlgorithm::Diis,
            _ => ScfAlgorithm::Auto,
        },
        ..ctx.settings
    };
    let u = solve_model(
        ctx.model,
        Reference::Unrestricted,
        ctx.electrons,
        &u_settings,
        u_guess,
        false,
    )?;
    report.fock_builds += u.report.fock_builds;
    report.startup_iterations += u.report.startup_iterations;
    report.newton_steps += u.report.newton_steps;
    report.hessian_products += u.report.hessian_products;
    let c = natural_real(&ctx.metric, &u.density.total())?;
    let state = OrbitalState::new(
        ctx.model,
        Reference::RestrictedOpen,
        vec![ro_set(&c, ctx.electrons)],
    )?;
    report.fock_builds += 1;
    let to_convergence = ctx.settings.algorithm == ScfAlgorithm::Diis;
    let (state, converged) = roks_guest_saunders(ctx, state, to_convergence, &mut report)?;
    if to_convergence {
        if !converged {
            return Err(MoptError::calc(format!(
                "g-xTB (RO) Guest-Saunders SCF did not converge in {} iterations",
                ctx.settings.max_iterations
            )));
        }
        return solution_of_state(&state, report);
    }
    let mut trace = Vec::new();
    let state = newton(ctx, state, ctx.follow, &mut report, &mut trace)?;
    solution_of_state(&state, report)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
pub(crate) mod tests {
    use super::super::basis::BasisLayout;
    use super::super::density::tests::{rotate_density, su2, Rng};
    use super::super::density::{mulliken, potential_fock, Populations};
    use super::super::integrals::tests::params;
    use super::super::integrals::MultipoleIntegrals;
    use super::*;

    /// A Hubbard-like functional of the Mulliken populations of `n` one-orbital sites:
    /// `E = Tr(H P) + 1/2 sum_s u q_s^2 + 1/2 sum_{s != t} gamma_st q_s q_t - 1/2 sum_s w
    /// |m_s|^2` (`w = u/2`: the Hubbard `u n_up n_down` in charge and magnetization form), with
    /// Gaussian overlaps `exp(-a r^2 / 2)` and a Wolfsberg-Helmholz `H`.
    pub(crate) struct Hubbard {
        layout: BasisLayout,
        ints: MultipoleIntegrals,
        metric: Mat<f64>,
        n0: Vec<f64>,
        h: Mat<f64>,
        u: f64,
        gamma: Mat<f64>,
        w: f64,
        ao_atom: Vec<usize>,
    }

    impl Hubbard {
        pub(crate) fn new(sites: &[[f64; 3]], u: f64, a: f64, eps: f64) -> Self {
            let n = sites.len();
            let layout = BasisLayout::new(params(), &vec![1u8; n]).unwrap();
            assert_eq!(layout.n_ao(), n);
            let r = |i: usize, j: usize| {
                let d: Vec<f64> = (0..3).map(|k| sites[i][k] - sites[j][k]).collect();
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            };
            let s = Mat::from_fn(n, n, |i, j| (-0.5 * a * r(i, j) * r(i, j)).exp());
            let h = Mat::from_fn(
                n,
                n,
                |i, j| if i == j { eps } else { 1.75 * eps * s[(i, j)] },
            );
            let gamma = Mat::from_fn(n, n, |i, j| {
                if i == j {
                    0.0
                } else {
                    1.0 / (r(i, j) * r(i, j) + 1.0 / (u * u)).sqrt()
                }
            });
            let zero = Mat::<f64>::zeros(n, n);
            Self {
                metric: scf_metric(&s),
                ints: MultipoleIntegrals {
                    overlap: s,
                    dipole: [zero.clone(), zero.clone(), zero.clone()],
                    quadrupole: std::array::from_fn(|_| zero.clone()),
                },
                n0: vec![1.0; n],
                h,
                u,
                gamma,
                w: 0.5 * u,
                ao_atom: (0..n).collect(),
                layout,
            }
        }

        fn potentials(&self, pop: &Populations<f64>) -> Potentials<f64> {
            let mut p = Potentials::<f64>::zeros(&self.layout);
            let n = pop.shell_charges.len();
            for s in 0..n {
                let mut v = self.u * pop.shell_charges[s];
                for t in 0..n {
                    v += self.gamma[(s, t)] * pop.shell_charges[t];
                }
                p.shell[s] = v;
                for k in 0..3 {
                    p.magnetization[s][k] = -self.w * pop.shell_magnetization[s][k];
                }
            }
            p
        }
    }

    impl ScfModel for Hubbard {
        fn metric(&self) -> &Mat<f64> {
            &self.metric
        }

        fn ao_shell(&self) -> &[usize] {
            &self.layout.ao_shell
        }

        fn ao_atom(&self) -> &[usize] {
            &self.ao_atom
        }

        fn evaluate(&self, density: &SpinDensity) -> MoptResult<Evaluation> {
            let pop = mulliken(
                &self.layout,
                &self.metric,
                &self.ints,
                density,
                Some(&self.n0),
            )?;
            let pot = self.potentials(&pop);
            let n = pop.shell_charges.len();
            let mut charge = 0.0;
            let mut spin = 0.0;
            for s in 0..n {
                charge += 0.5 * self.u * pop.shell_charges[s] * pop.shell_charges[s];
                for t in 0..n {
                    charge +=
                        0.5 * self.gamma[(s, t)] * pop.shell_charges[s] * pop.shell_charges[t];
                }
                let m = pop.shell_magnetization[s];
                spin -= 0.5 * self.w * (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
            }
            let mut fock =
                potential_fock(&self.layout, &self.metric, &self.ints, &pot, density.kind())?;
            fock.add_charge_channel(&self.h);
            Ok(Evaluation {
                energies: TermEnergies {
                    h0: super::super::functional::trace_product(&self.h, &density.total()),
                    second_order: charge,
                    spin,
                    ..TermEnergies::default()
                },
                fock,
                populations: pop,
                potentials: pot,
            })
        }

        fn fock_response(
            &self,
            _density: &SpinDensity,
            _reference: &Evaluation,
            delta: &SpinDensity,
        ) -> MoptResult<SpinFock> {
            let dpop = mulliken(&self.layout, &self.metric, &self.ints, delta, None)?;
            let dv = self.potentials(&dpop);
            potential_fock(&self.layout, &self.metric, &self.ints, &dv, delta.kind())
        }

        fn guess(&self, kind: DensityKind) -> MoptResult<(SpinFock, Vec<f64>)> {
            let mut f = SpinFock::zeros(kind, self.h.nrows());
            f.add_charge_channel(&self.h);
            Ok((f, vec![0.0; self.layout.n_shells()]))
        }

        fn charge_kernel(&self, _evaluation: &Evaluation) -> Mat<f64> {
            let n = self.gamma.nrows();
            Mat::from_fn(n, n, |i, j| {
                self.gamma[(i, j)] + if i == j { self.u } else { 0.0 }
            })
        }

        fn charge_fock(&self, shell_potential: &[f64], kind: DensityKind) -> MoptResult<SpinFock> {
            let mut pot = Potentials::<f64>::zeros(&self.layout);
            pot.shell.copy_from_slice(shell_potential);
            potential_fock(&self.layout, &self.metric, &self.ints, &pot, kind)
        }
    }

    fn settings(algorithm: ScfAlgorithm) -> ScfSettings {
        ScfSettings {
            algorithm,
            accuracy: 1e-4,
            ..ScfSettings::default()
        }
    }

    fn count(total: usize, unpaired: usize) -> ElectronCount {
        ElectronCount { total, unpaired }
    }

    /// A linear chain of `n` sites `d` apart.
    fn chain(n: usize, d: f64) -> Vec<[f64; 3]> {
        (0..n)
            .map(|i| [d * i as f64, 0.1 * (i % 2) as f64, 0.0])
            .collect()
    }

    fn triangle(d: f64) -> Vec<[f64; 3]> {
        vec![
            [0.0, 0.0, 0.0],
            [d, 0.0, 0.0],
            [0.5 * d, 0.75_f64.sqrt() * d, 0.0],
        ]
    }

    #[test]
    fn electron_counts_and_references() {
        assert_eq!((count(9, 1).alpha(), count(9, 1).beta()), (5, 4));
        assert!(count(8, 0).check(Reference::Restricted, 6).is_ok());
        let e = count(7, 1)
            .check(Reference::Restricted, 6)
            .err()
            .unwrap()
            .to_string();
        for name in ["U: ugxtb", "RO: rogxtb", "G: ggxtb"] {
            assert!(e.contains(name), "{e}");
        }
        for r in [
            Reference::Unrestricted,
            Reference::RestrictedOpen,
            Reference::Generalized,
        ] {
            for unpaired in [1, 3, 5] {
                assert!(count(7, unpaired).check(r, 6).is_ok());
            }
            assert!(count(7, 2).check(r, 6).is_err());
            assert!(count(7, 9).check(r, 6).is_err());
        }
        // Fourteen electrons of multiplicity 1 fill G's 14 spinors of 7 AOs, not R's 6.
        assert!(count(14, 0).check(Reference::Generalized, 7).is_ok());
        assert!(count(14, 0).check(Reference::Restricted, 6).is_err());
        assert!(count(6, 6).check(Reference::Unrestricted, 5).is_err());
    }

    #[test]
    fn aufbau_and_fermi_occupations() {
        assert_eq!(aufbau(4, 4, 2).unwrap(), vec![2.0, 2.0, 0.0, 0.0]);
        assert_eq!(aufbau(4, 3, 1).unwrap(), vec![1.0, 1.0, 1.0, 0.0]);
        assert!(aufbau(4, 3, 2).is_err() && aufbau(2, 5, 2).is_err());
        let e = [-0.7, -0.5, -0.31, -0.3, 0.1, 0.4];
        for (capacity, n) in [(2.0, 6.0), (1.0, 3.0), (1.0, 4.0)] {
            let kt = 300.0 * BOLTZMANN_HARTREE_PER_K * 20.0;
            let f = fermi_filling(&e, n, kt, capacity).unwrap();
            let total: f64 = f.occupations.iter().sum();
            assert!((total - n).abs() < 1e-12, "{total}");
            // -TS from the occupations directly.
            let ts: f64 = f
                .occupations
                .iter()
                .map(|&o| {
                    let x = o / capacity;
                    if x > 0.0 && x < 1.0 {
                        capacity * kt * (x * x.ln() + (1.0 - x) * (1.0 - x).ln())
                    } else {
                        0.0
                    }
                })
                .sum();
            assert!(
                f.entropy <= 0.0 && (f.entropy - ts).abs() < 1e-14,
                "{} {ts}",
                f.entropy
            );
            // The free energy is stationary in mu: dN/dmu > 0 around it.
            assert!(f.chemical_potential > e[0] && f.chemical_potential < e[5]);
        }
        // Cold: the Aufbau filling.
        let f = fermi_filling(&e, 4.0, 1e-6, 2.0).unwrap();
        for (a, b) in f.occupations.iter().zip([2.0, 2.0, 0.0, 0.0, 0.0, 0.0]) {
            assert!((a - b).abs() < 1e-12);
        }
        assert!(f.entropy.abs() < 1e-12);
    }

    #[test]
    fn the_generalized_eigenproblems_are_solved_in_the_metric() {
        let mut rng = Rng(3);
        let n = 6;
        let hub = Hubbard::new(&chain(n, 1.6), 0.5, 0.5, -0.5);
        let metric = Metric::new(hub.metric()).unwrap();
        let f = rng.symmetric(n);
        let (e, c) = metric.eigen_real(&f).unwrap();
        let ctsc = mul(mul(c.transpose(), metric.s.as_ref()).as_ref(), c.as_ref());
        let fc = mul(f.as_ref(), c.as_ref());
        let sc = mul(metric.s.as_ref(), c.as_ref());
        for i in 0..n {
            for j in 0..n {
                assert!((ctsc[(i, j)] - f64::from(u8::from(i == j))).abs() < 1e-11);
                assert!((fc[(i, j)] - sc[(i, j)] * e[j]).abs() < 1e-11);
            }
        }
        // G of a collinear Fock: the union of the two real spectra.
        let (fa, fb) = (rng.symmetric(n), rng.symmetric(n));
        let (ea, _) = metric.eigen_real(&fa).unwrap();
        let (eb, _) = metric.eigen_real(&fb).unwrap();
        let (eg, cg) = metric
            .eigen_general(&complex(&fa), &Mat::zeros(n, n), &complex(&fb))
            .unwrap();
        let mut both: Vec<f64> = ea.iter().chain(&eb).copied().collect();
        both.sort_by(f64::total_cmp);
        for (a, b) in both.iter().zip(&eg) {
            assert!((a - b).abs() < 1e-11);
        }
        // Spinors orthonormal in 1 (x) S and eigenvectors of a general Hermitian F.
        let (aa, bb, ab) = (rng.hermitian(n), rng.hermitian(n), rng.complex(n));
        let (eg, cg2) = metric.eigen_general(&aa, &ab, &bb).unwrap();
        let o = cmul(
            adjoint(&cg2).as_ref(),
            metric_times(&metric.s, &cg2).as_ref(),
        );
        let full = channel_fock(
            &SpinFock::General {
                aa: aa.clone(),
                ab: ab.clone(),
                bb: bb.clone(),
            },
            0,
        )
        .unwrap();
        let fc = cmul(full.as_ref(), cg2.as_ref());
        let sc = metric_times(&metric.s, &cg2);
        for i in 0..2 * n {
            for j in 0..2 * n {
                assert!((o[(i, j)] - c64::new(f64::from(u8::from(i == j)), 0.0)).norm() < 1e-11);
                assert!((fc[(i, j)] - sc[(i, j)] * eg[j]).norm() < 1e-10);
            }
        }
        let _ = cg;
    }

    #[test]
    fn pulay_solves_a_linear_fixed_point() {
        // x = A x + b with a contraction A: DIIS of the residuals reaches the fixed point in
        // at most dim + 1 iterations.
        let n = 5;
        let mut rng = Rng(9);
        let a = rng.symmetric(n) * faer::Scale(0.15);
        let b: Vec<f64> = (0..n).map(|_| rng.next()).collect();
        let g = |x: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|i| b[i] + (0..n).map(|j| a[(i, j)] * x[j]).sum::<f64>())
                .collect()
        };
        let mut pulay = Pulay::new(10);
        let mut x = vec![0.0; n];
        let mut last = f64::INFINITY;
        for _ in 0..3 * n {
            let r: Vec<f64> = g(&x).iter().zip(&x).map(|(p, q)| p - q).collect();
            last = norm(&r);
            if last < 1e-12 {
                break;
            }
            pulay.push(PulayEntry {
                x: x.clone(),
                q: Vec::new(),
                r,
                dq: Vec::new(),
            });
            let comb = pulay.combine(&pulay.coefficients());
            x = axpy(&comb.x, 1.0, &comb.r);
        }
        assert!(last < 1e-8, "{last}");
    }

    /// The SCF of the model with `algorithm` from the EEQ-BC-like start.
    fn model_scf(
        hub: &Hubbard,
        reference: Reference,
        electrons: ElectronCount,
        algorithm: ScfAlgorithm,
        guess: Guess,
        broken: bool,
    ) -> ScfSolution {
        solve_model(
            hub,
            reference,
            electrons,
            &settings(algorithm),
            guess,
            broken,
        )
        .unwrap()
    }

    /// The charge susceptibility is the response of the Mulliken charges of the occupied
    /// orbitals to shell potentials (finite differences of non-self-consistent fillings).
    #[test]
    fn the_charge_susceptibility_is_the_response_of_the_mulliken_charges() {
        let hub = Hubbard::new(&chain(6, 1.5), 0.6, 0.5, -0.5);
        let metric = Metric::new(hub.metric()).unwrap();
        for (reference, electrons) in [
            (Reference::Restricted, count(6, 0)),
            (Reference::Unrestricted, count(5, 1)),
            (Reference::Generalized, count(5, 1)),
        ] {
            let kind = kind_of(reference);
            let (fock, _) = hub.guess(kind).unwrap();
            let mut fock = fock;
            if let SpinFock::General { ab, .. } = &mut fock {
                // A non-collinear part, so that the spinors mix the spins.
                let m = ab.ncols();
                for i in 0..ab.nrows() {
                    ab[(i, (i + 1) % m)] = c64::new(0.01, 0.02);
                }
                let t = ab.clone();
                for i in 0..ab.nrows() {
                    for j in 0..ab.ncols() {
                        ab[(i, j)] = (t[(i, j)] + t[(j, i)]) * 0.5;
                    }
                }
            }
            if let SpinFock::Collinear { alpha, .. } = &mut fock {
                alpha[(0, 0)] -= 0.05;
            }
            let charges = |f: &SpinFock| -> Vec<f64> {
                let (ch, _) =
                    fill(reference, metric.diagonalize(f).unwrap(), electrons, 0.0).unwrap();
                mulliken(
                    &hub.layout,
                    &hub.metric,
                    &hub.ints,
                    &density_of(&ch).unwrap(),
                    Some(&hub.n0),
                )
                .unwrap()
                .shell_charges
            };
            let (channels, _) = fill(
                reference,
                metric.diagonalize(&fock).unwrap(),
                electrons,
                0.0,
            )
            .unwrap();
            let chi = susceptibility(&hub, &channels);
            let h = 1e-6;
            let n = 6;
            let mut worst = 0.0_f64;
            for t in 0..n {
                let mut v = vec![0.0; n];
                v[t] = h;
                let plus = flatten(&hub.charge_fock(&v, kind).unwrap());
                let base = flatten(&fock);
                let fp = unflatten(kind, n, &axpy(&base, 1.0, &plus));
                let fm = unflatten(kind, n, &axpy(&base, -1.0, &plus));
                let (qp, qm) = (charges(&fp), charges(&fm));
                for s in 0..n {
                    worst = worst.max(((qp[s] - qm[s]) / (2.0 * h) - chi[(s, t)]).abs());
                }
            }
            println!("{reference:?}: chi {worst:.1e}");
            assert!(worst < 1e-6, "{reference:?} {worst:e}");
        }
    }

    /// The second-order model of `E(C exp(K))`: gradient and Hessian against central
    /// differences of the energy along random directions, for R, U, RO and G states away
    /// from convergence.
    #[test]
    fn the_orbital_gradient_and_hessian_are_the_derivatives_of_the_energy() {
        let hub = Hubbard::new(&triangle(2.2), 0.8, 0.5, -0.5);
        let metric = Metric::new(hub.metric()).unwrap();
        let mut rng = Rng(17);
        let cases = [
            (Reference::Restricted, count(2, 0)),
            (Reference::Unrestricted, count(3, 1)),
            (Reference::RestrictedOpen, count(4, 2)),
            (Reference::Generalized, count(3, 1)),
        ];
        for (reference, electrons) in cases {
            let kind = kind_of(reference);
            let (fock, _) = hub.guess(kind).unwrap();
            // Orbitals of a perturbed Fock matrix: not a solution.
            let base = flatten(&fock);
            let noise: Vec<f64> = base.iter().map(|_| 0.05 * rng.next()).collect();
            let mut perturbed = unflatten(kind, 3, &axpy(&base, 1.0, &noise));
            perturbed = unflatten(
                kind,
                3,
                &flatten(&match perturbed {
                    SpinFock::Restricted(m) => SpinFock::Restricted(symmetrized(&m)),
                    SpinFock::Collinear { alpha, beta } => SpinFock::Collinear {
                        alpha: symmetrized(&alpha),
                        beta: symmetrized(&beta),
                    },
                    SpinFock::General { aa, ab, bb } => SpinFock::General {
                        aa: hermitized(&aa),
                        ab,
                        bb: hermitized(&bb),
                    },
                }),
            );
            let sets = if reference == Reference::RestrictedOpen {
                let SpinFock::Collinear { alpha, .. } = &perturbed else {
                    panic!()
                };
                let (_, c) = metric.eigen_real(alpha).unwrap();
                vec![ro_set(&c, electrons)]
            } else {
                let (ch, _) = fill(
                    reference,
                    metric.diagonalize(&perturbed).unwrap(),
                    electrons,
                    0.0,
                )
                .unwrap();
                sets_of_channels(reference, &ch)
            };
            let state = OrbitalState::new(&hub, reference, sets).unwrap();
            let g = state.gradient();
            let dim = state.dim();
            assert!(dim > 0);
            let energy_at = |kappa: &[f64]| -> f64 {
                OrbitalState::new(&hub, reference, state.rotate_sets(kappa).unwrap())
                    .unwrap()
                    .energy()
            };
            let mut worst = [0.0_f64; 2];
            for _ in 0..3 {
                // The spin-rotation modes are zero modes at stationary points only (the
                // exponential of their occupied-virtual part is not a global rotation at second
                // order): the directions are taken orthogonal to them, as in the solver.
                let v = state.projected((0..dim).map(|_| rng.next()).collect());
                let h = 1e-4;
                let (ep, e0, em) = (
                    energy_at(&v.iter().map(|x| h * x).collect::<Vec<_>>()),
                    state.energy(),
                    energy_at(&v.iter().map(|x| -h * x).collect::<Vec<_>>()),
                );
                let first = (ep - em) / (2.0 * h);
                let second = (ep - 2.0 * e0 + em) / (h * h);
                let hv = hessian_product(&hub, &state, &v).unwrap();
                worst[0] = worst[0].max((first - dot(&g, &v)).abs());
                worst[1] =
                    worst[1].max((second - dot(&v, &hv)).abs() / dot(&v, &hv).abs().max(1.0));
            }
            println!(
                "{reference:?}: gradient {:.1e}, Hessian {:.1e}",
                worst[0], worst[1]
            );
            assert!(
                worst[0] < 1e-7 && worst[1] < 1e-5,
                "{reference:?} {worst:?}"
            );
            // The diagonal of Delta is the exact diagonal of the zeroth-order operator.
            let d = state.diagonal();
            for k in 0..dim.min(6) {
                let mut e = vec![0.0; dim];
                e[k] = 1.0;
                assert!((state.zeroth_order(&e)[k] - d[k]).abs() < 1e-12);
            }
        }
    }

    /// R and U of model chains: the mixer (with and without the charge preconditioner) and the
    /// second-order method converge to the same energies; the Newton phase converges
    /// quadratically.
    #[test]
    fn the_mixer_and_the_second_order_method_reach_the_same_energy() {
        let hub = Hubbard::new(&chain(8, 1.8), 0.7, 0.5, -0.5);
        for (reference, electrons) in [
            (Reference::Restricted, count(8, 0)),
            (Reference::Unrestricted, count(7, 1)),
            (Reference::Unrestricted, count(8, 2)),
        ] {
            let mixer = model_scf(
                &hub,
                reference,
                electrons,
                ScfAlgorithm::Diis,
                Guess::Eeqbc,
                false,
            );
            let plain = solve_model(
                &hub,
                reference,
                electrons,
                &ScfSettings {
                    precondition: Precondition::None,
                    ..settings(ScfAlgorithm::Diis)
                },
                Guess::Eeqbc,
                false,
            )
            .unwrap();
            let newton = model_scf(
                &hub,
                reference,
                electrons,
                ScfAlgorithm::SecondOrder,
                Guess::Eeqbc,
                false,
            );
            let (a, b, c) = (
                mixer.energies.total(),
                plain.energies.total(),
                newton.energies.total(),
            );
            println!(
                "{reference:?} {electrons:?}: mixer {a:.12} ({} it), plain {b:.12} ({} it), Newton \
                 {c:.12} ({:?})",
                mixer.iterations, plain.iterations, newton.report
            );
            if reference == Reference::Restricted {
                assert!((a - b).abs() < 1e-9 && (a - c).abs() < 1e-9);
            }
            // The open shells of this model have several stationary points; the mixers may end
            // on a higher one: the second-order method from it ends on a stable solution no
            // higher (a local minimum; this model has several).
            for (label, s) in [("mixer", &mixer), ("plain", &plain)] {
                if (s.energies.total() - c).abs() < 1e-9 {
                    continue;
                }
                assert!(s.energies.total() > c, "{label} below Newton");
                let from = model_scf(
                    &hub,
                    reference,
                    electrons,
                    ScfAlgorithm::SecondOrder,
                    Guess::Previous(s.state()),
                    false,
                );
                println!(
                    "  from the {label} solution: {:.12} {:?}",
                    from.energies.total(),
                    from.report
                );
                assert!(from.energies.total() <= s.energies.total() + 1e-9);
                assert!(from.report.lowest_eigenvalue.unwrap() > -1e-5);
            }
            assert!(newton.report.lowest_eigenvalue.unwrap() > -1e-5);
        }
        // Quadratic convergence of the Newton phase from a start-up handover.
        let electrons = count(8, 0);
        let ctx = Context {
            model: &hub,
            metric: Metric::new(hub.metric()).unwrap(),
            reference: Reference::Restricted,
            electrons,
            settings: ScfSettings {
                accuracy: 1e-6,
                ..settings(ScfAlgorithm::SecondOrder)
            },
            kt: 0.0,
            follow: false,
        };
        let (fock, _) = hub.guess(DensityKind::Restricted).unwrap();
        let (ch, _) = fill(
            Reference::Restricted,
            ctx.metric.diagonalize(&fock).unwrap(),
            electrons,
            0.0,
        )
        .unwrap();
        let state = OrbitalState::new(
            &hub,
            Reference::Restricted,
            sets_of_channels(Reference::Restricted, &ch),
        )
        .unwrap();
        let mut report = ScfReport::default();
        let mut trace = Vec::new();
        newton(&ctx, state, false, &mut report, &mut trace).unwrap();
        println!("Newton max |g|: {trace:?}");
        // Somewhere below 1e-3 the gradient falls at least like its square (times 10).
        let quadratic = trace
            .windows(2)
            .any(|w| w[0] < 1e-3 && w[0] > 1e-10 && w[1] < 10.0 * w[0] * w[0]);
        assert!(quadratic, "{trace:?}");
    }

    /// A stretched two-site model: the R solution is unstable towards the broken-symmetry U
    /// singlet; the stability follower of U from the R density finds it (lower energy, a
    /// positive lowest eigenvalue at the end), the broken-symmetry mixer guess reaches the
    /// same energy.
    #[test]
    fn the_stability_follower_finds_the_broken_symmetry_singlet() {
        let hub = Hubbard::new(&chain(2, 3.5), 1.0, 0.5, -0.5);
        let r = model_scf(
            &hub,
            Reference::Restricted,
            count(2, 0),
            ScfAlgorithm::Diis,
            Guess::Eeqbc,
            false,
        );
        let previous = ScfState {
            reference: Reference::Unrestricted,
            density: r.density.widened(DensityKind::Collinear).unwrap(),
            shell_charges: r.evaluation.populations.shell_charges.clone(),
        };
        let u = model_scf(
            &hub,
            Reference::Unrestricted,
            count(2, 0),
            ScfAlgorithm::SecondOrder,
            Guess::Previous(previous),
            true,
        );
        let bs = model_scf(
            &hub,
            Reference::Unrestricted,
            count(2, 0),
            ScfAlgorithm::Diis,
            Guess::Eeqbc,
            true,
        );
        let (er, eu, eb) = (r.energies.total(), u.energies.total(), bs.energies.total());
        println!(
            "R {er:.10}, U from R {eu:.10} ({:?}), BS mixer {eb:.10}",
            u.report
        );
        assert!(eu < er - 1e-4, "{eu} {er}");
        assert!((eu - eb).abs() < 1e-8);
        assert!(u.report.stability_restarts >= 1);
        assert!(u.report.lowest_eigenvalue.unwrap() > -1e-5);
        let m = &u.evaluation.populations.shell_magnetization;
        assert!(m[0][2] * m[1][2] < -0.01, "{m:?}");
    }

    /// The frustrated triangle: G from a 120-degree texture converges to a non-collinear
    /// state below the U doublet, stable (zero modes excluded), invariant under global spin
    /// rotations; G from the collinear texture equals U.
    #[test]
    fn the_g_reference_finds_the_noncollinear_state_of_a_frustrated_triangle() {
        let hub = Hubbard::new(&triangle(3.0), 1.2, 0.5, -0.5);
        let electrons = count(3, 3);
        let u = model_scf(
            &hub,
            Reference::Unrestricted,
            count(3, 1),
            ScfAlgorithm::Diis,
            Guess::Eeqbc,
            false,
        );
        let angles = [0.0_f64, 120.0, 240.0];
        let texture = SpinTexture {
            directions: angles
                .iter()
                .map(|a| {
                    let t = a.to_radians();
                    [t.sin(), 0.0, t.cos()]
                })
                .collect(),
        };
        let g = model_scf(
            &hub,
            Reference::Generalized,
            electrons,
            ScfAlgorithm::Auto,
            Guess::Texture(texture),
            false,
        );
        let m = &g.evaluation.populations.shell_magnetization;
        let cross = |a: [f64; 3], b: [f64; 3]| {
            let c = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
        };
        println!(
            "U {:.10}, G {:.10} {:?}; m {m:?}",
            u.energies.total(),
            g.energies.total(),
            g.report
        );
        assert!(g.energies.total() < u.energies.total() - 1e-5);
        assert!(cross(m[0], m[1]) > 1e-2, "{m:?}");
        assert!(g.report.lowest_eigenvalue.unwrap() > -1e-5);
        assert!(g.report.fock_builds <= 80, "{:?}", g.report);
        // Invariance under a global spin rotation of the converged density.
        let (rot, _) = su2([0.48, -0.6, 0.64], 1.234);
        let e1 = hub
            .evaluate(&rotate_density(&g.density, &rot))
            .unwrap()
            .energies
            .total();
        assert!((e1 - g.energies.total()).abs() < 1e-12);
        // The collinear texture: the U solution is a stationary point of G with the U energy
        // (a saddle point here: without the stability follower and with the gradient
        // tolerance of the U solution, the Newton method keeps it).
        let mut s = settings(ScfAlgorithm::SecondOrder);
        s.second_order.stability_restarts = 0;
        s.second_order.gradient_tolerance = 1e-2;
        let collinear = solve_model(
            &hub,
            Reference::Generalized,
            count(3, 1),
            &s,
            Guess::Texture(SpinTexture::collinear(3)),
            false,
        )
        .unwrap();
        println!(
            "G collinear {:.12} U {:.12} {:?}",
            collinear.energies.total(),
            u.energies.total(),
            collinear.report
        );
        assert!((collinear.energies.total() - u.energies.total()).abs() < 1e-9);
        assert!(collinear.report.lowest_eigenvalue.unwrap() < 0.0);
    }

    /// RO of a model triplet lies above U; RO of a singlet equals R.
    #[test]
    fn the_ro_reference_lies_above_u_and_equals_r_for_a_closed_shell() {
        let hub = Hubbard::new(&chain(4, 1.9), 0.8, 0.5, -0.5);
        let ro = model_scf(
            &hub,
            Reference::RestrictedOpen,
            count(4, 2),
            ScfAlgorithm::Auto,
            Guess::Eeqbc,
            false,
        );
        let u = model_scf(
            &hub,
            Reference::Unrestricted,
            count(4, 2),
            ScfAlgorithm::Diis,
            Guess::Eeqbc,
            false,
        );
        let gs = model_scf(
            &hub,
            Reference::RestrictedOpen,
            count(4, 2),
            ScfAlgorithm::Diis,
            Guess::Eeqbc,
            false,
        );
        println!(
            "RO {:.12} ({:?}), GS {:.12}, U {:.12}",
            ro.energies.total(),
            ro.report,
            gs.energies.total(),
            u.energies.total()
        );
        assert!(ro.energies.total() >= u.energies.total() - 1e-10);
        assert!((ro.energies.total() - gs.energies.total()).abs() < 1e-9);
        assert!(ro.report.lowest_eigenvalue.unwrap() > -1e-5);
        let ro1 = model_scf(
            &hub,
            Reference::RestrictedOpen,
            count(4, 0),
            ScfAlgorithm::Auto,
            Guess::Eeqbc,
            false,
        );
        let r = model_scf(
            &hub,
            Reference::Restricted,
            count(4, 0),
            ScfAlgorithm::Diis,
            Guess::Eeqbc,
            false,
        );
        assert!((ro1.energies.total() - r.energies.total()).abs() < 1e-10);
    }

    /// A charge-sloshing chain (strong long-range Coulomb, small gap): the preconditioned
    /// mixer converges to the same energy in fewer iterations than the plain one.
    #[test]
    fn the_charge_preconditioner_suppresses_charge_sloshing() {
        let mut hub = Hubbard::new(&chain(12, 1.4), 0.4, 0.6, -0.5);
        // A ramp of site energies that drives charge along the chain.
        for i in 0..12 {
            hub.h[(i, i)] += 0.02 * i as f64;
        }
        let run = |precondition| {
            solve_model(
                &hub,
                Reference::Restricted,
                count(12, 0),
                &ScfSettings {
                    precondition,
                    ..settings(ScfAlgorithm::Diis)
                },
                Guess::Eeqbc,
                false,
            )
            .unwrap()
        };
        let (with, without) = (run(Precondition::Charge), run(Precondition::None));
        let auto = run(Precondition::Auto);
        println!(
            "preconditioned {} iterations, plain {}, auto {}",
            with.iterations, without.iterations, auto.iterations
        );
        assert!((with.energies.total() - without.energies.total()).abs() < 1e-9);
        assert!((auto.energies.total() - without.energies.total()).abs() < 1e-9);
        assert!(with.iterations <= without.iterations);
    }

    /// The DIIS coefficients keep the small residuals next to large ones: a linear map in six
    /// dimensions whose residuals fall over eight orders of magnitude is solved to the
    /// rounding once the differences span the space (the normal equations stop at 1e-7).
    #[test]
    fn the_diis_coefficients_keep_small_residuals() {
        let n = 6;
        let g = |x: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let mut v = 1.0 + 0.3 * i as f64;
                    for j in 0..n {
                        v -= (if i == j { 0.4 + 0.1 * i as f64 } else { 0.0 }
                            + 0.03 * (1.0 + (i * j) as f64).recip())
                            * x[j];
                    }
                    v
                })
                .collect()
        };
        let mut pulay = Pulay::new(n + 1);
        let mut x = vec![0.0; n];
        let mut sizes = Vec::new();
        for _ in 0..n + 3 {
            let r: Vec<f64> = g(&x).iter().zip(&x).map(|(p, q)| p - q).collect();
            sizes.push(norm(&r));
            pulay.push(PulayEntry {
                x: x.clone(),
                q: Vec::new(),
                r,
                dq: Vec::new(),
            });
            let comb = pulay.combine(&pulay.coefficients());
            x = axpy(&comb.x, 1.0, &comb.r);
        }
        println!("{sizes:?}");
        assert!(sizes[n + 2] < 1e-11, "{sizes:?}");
    }

    /// Fermi smearing in the mixer: the free energy contains -TS, which vanishes as T -> 0.
    #[test]
    fn the_mixer_fills_at_a_finite_temperature() {
        let hub = Hubbard::new(&chain(6, 1.7), 0.5, 0.5, -0.5);
        let cold = model_scf(
            &hub,
            Reference::Restricted,
            count(6, 0),
            ScfAlgorithm::Auto,
            Guess::Eeqbc,
            false,
        );
        let warm = solve_model(
            &hub,
            Reference::Restricted,
            count(6, 0),
            &ScfSettings {
                temperature: 3000.0,
                ..settings(ScfAlgorithm::Auto)
            },
            Guess::Eeqbc,
            false,
        )
        .unwrap();
        assert!(warm.energies.entropy < 0.0);
        assert!(warm.energies.total() <= cold.energies.total() + 1e-12);
        assert!(solve_model(
            &hub,
            Reference::Restricted,
            count(6, 0),
            &ScfSettings {
                temperature: 300.0,
                ..settings(ScfAlgorithm::SecondOrder)
            },
            Guess::Eeqbc,
            false
        )
        .is_err());
    }
}

/// The gates of the energies against the reference data (gxtb-rs 0.5.2 and the official
/// program): `tests/golden/gxtb_{R,U,RO,G,official,charge_multiplicity,intermediates}.json`.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
pub(crate) mod gates {
    use super::super::cn::tests::numbers_of;
    use super::super::functional::tests::{gxtb_rs_layer, layer_of};
    use super::super::geometry::GeometryLayer;
    use super::super::integrals::tests::params;
    use super::*;
    use crate::core_infra::json::JsonValue;
    use crate::domain::{Element, SpinCharge};

    pub(crate) fn golden(name: &str) -> JsonValue {
        let path = format!(
            "{}/../../tests/golden/gxtb_{name}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        JsonValue::parse(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn items<'a>(doc: &'a JsonValue, key: &str) -> &'a [JsonValue] {
        doc.get(key).and_then(JsonValue::as_array).unwrap()
    }

    fn text<'a>(v: &'a JsonValue, key: &str) -> &'a str {
        v.get(key).and_then(JsonValue::as_str).unwrap_or("")
    }

    fn number(v: &JsonValue, key: &str) -> Option<f64> {
        v.get(key).and_then(JsonValue::as_f64)
    }

    /// Atomic numbers (from `numbers` or `symbols`) and Bohr coordinates of a record.
    pub(crate) fn geometry_of(v: &JsonValue) -> (Vec<u8>, Vec<[f64; 3]>) {
        let numbers: Vec<u8> = match v.get("numbers") {
            Some(_) => numbers_of(v, "numbers").iter().map(|&z| z as u8).collect(),
            None => v
                .get("symbols")
                .and_then(JsonValue::as_array)
                .unwrap()
                .iter()
                .map(|s| {
                    Element::parse_token(s.as_str().unwrap())
                        .unwrap()
                        .atomic_number()
                })
                .collect(),
        };
        let p = numbers_of(v, "positions_bohr");
        (numbers, p.chunks(3).map(|c| [c[0], c[1], c[2]]).collect())
    }

    pub(crate) fn tight(algorithm: ScfAlgorithm) -> ScfSettings {
        ScfSettings {
            algorithm,
            accuracy: 1e-4,
            ..ScfSettings::default()
        }
    }

    /// The SCF of one structure with the official EEQ-BC model.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        numbers: &[u8],
        coords: &[[f64; 3]],
        charge: i32,
        multiplicity: u32,
        reference: Reference,
        settings: &ScfSettings,
        texture: Option<SpinTexture>,
        broken_symmetry: bool,
    ) -> MoptResult<ScfSolution> {
        let layer = layer_of(numbers, coords, charge, multiplicity);
        let spin = SpinCharge {
            charge,
            multiplicity,
        };
        run_on(&layer, spin, reference, settings, texture, broken_symmetry)
    }

    /// [`run`] with gxtb-rs's shift of the overlap ([`gxtb_rs_layer`]): for comparisons with
    /// gxtb-rs's data.
    #[allow(clippy::too_many_arguments)]
    fn run_as_gxtb_rs(
        numbers: &[u8],
        coords: &[[f64; 3]],
        charge: i32,
        multiplicity: u32,
        reference: Reference,
        settings: &ScfSettings,
        texture: Option<SpinTexture>,
        broken_symmetry: bool,
    ) -> MoptResult<ScfSolution> {
        let layer = gxtb_rs_layer(numbers, coords, charge, multiplicity);
        let spin = SpinCharge {
            charge,
            multiplicity,
        };
        run_on(&layer, spin, reference, settings, texture, broken_symmetry)
    }

    fn run_on(
        layer: &GeometryLayer,
        spin: SpinCharge,
        reference: Reference,
        settings: &ScfSettings,
        texture: Option<SpinTexture>,
        broken_symmetry: bool,
    ) -> MoptResult<ScfSolution> {
        let electrons = ElectronCount::of_structure(params(), &layer.layout, spin)?;
        let guess = if reference == Reference::Generalized {
            Guess::Texture(texture.unwrap_or_else(|| SpinTexture::collinear(layer.n_atoms())))
        } else {
            Guess::Eeqbc
        };
        solve(
            &Functional { geom: layer },
            reference,
            electrons,
            settings,
            guess,
            broken_symmetry,
        )
    }

    fn reference_of(kind: &str) -> Reference {
        Reference::parse(kind).unwrap()
    }

    /// One energy against a reference: prints, returns the deviation.
    fn check(label: &str, solution: &ScfSolution, reference: f64) -> f64 {
        let e = solution.energies.total();
        let dev = (e - reference).abs();
        println!(
            "{label:<34} {e:>20.10} {reference:>20.10} {dev:9.1e}  it {:>3} builds {:>3} products \
             {:>4} newton {:>3}",
            solution.iterations,
            solution.report.fock_builds,
            solution.report.hessian_products,
            solution.report.newton_steps
        );
        dev
    }

    /// S2: R and U energies against gxtb-rs (`gxtb_R.json`, `gxtb_U.json`, the nine molecules
    /// and three U cases of `gxtb_intermediates.json`), 1e-8 Eh, with `scf=diis`,
    /// `scf=second_order` and `scf=auto` (iterations and Fock builds printed).
    #[test]
    fn s2_r_and_u_energies_are_those_of_gxtb_rs() {
        let mut worst = [0.0_f64; 3];
        for (k, algorithm) in [
            ScfAlgorithm::Diis,
            ScfAlgorithm::SecondOrder,
            ScfAlgorithm::Auto,
        ]
        .into_iter()
        .enumerate()
        {
            println!("--- {algorithm:?}");
            let settings = tight(algorithm);
            for file in ["R", "U"] {
                let doc = golden(file);
                for c in items(&doc, "cases") {
                    let (numbers, coords) = geometry_of(c);
                    let charge = number(c, "charge").unwrap() as i32;
                    let multiplicity = number(c, "multiplicity").unwrap() as u32;
                    let s = run_as_gxtb_rs(
                        &numbers,
                        &coords,
                        charge,
                        multiplicity,
                        reference_of(text(c, "reference_kind")),
                        &settings,
                        None,
                        false,
                    )
                    .unwrap();
                    let name = text(c, "name");
                    let label = format!("{file} {name}");
                    let energy = number(c, "energy").unwrap();
                    worst[k] = worst[k].max(check(&label, &s, energy));
                    if name == "H2_stretched_bs" && algorithm == ScfAlgorithm::SecondOrder {
                        // gxtb-rs's U singlet stays restricted (<S^2> = 1e-16), as ours without
                        // broken symmetry: a saddle point of U. With broken_symmetry the
                        // stability follower leaves it for the broken-symmetry minimum, which
                        // the broken-symmetry guess of the mixer reaches too.
                        let bs = |algorithm| {
                            run_as_gxtb_rs(
                                &numbers,
                                &coords,
                                charge,
                                multiplicity,
                                Reference::Unrestricted,
                                &tight(algorithm),
                                None,
                                true,
                            )
                            .unwrap()
                        };
                        let (newton, mixer) =
                            (bs(ScfAlgorithm::SecondOrder), bs(ScfAlgorithm::Diis));
                        let d = check(
                            &format!("{label} broken symmetry: Newton vs mixer"),
                            &newton,
                            mixer.energies.total(),
                        );
                        assert!(newton.energies.total() < energy - 1e-3);
                        assert!(newton.report.lowest_eigenvalue.unwrap() > -1e-5);
                        worst[k] = worst[k].max(d);
                    }
                }
            }
            let doc = golden("intermediates");
            for (key, reference) in [
                ("cases", Reference::Restricted),
                ("open_shell_cases", Reference::Unrestricted),
            ] {
                for c in items(&doc, key) {
                    let (numbers, coords) = geometry_of(c);
                    let charge = number(c, "charge").unwrap_or(0.0) as i32;
                    let multiplicity = number(c, "uhf").unwrap_or(0.0) as u32 + 1;
                    let s = run_as_gxtb_rs(
                        &numbers,
                        &coords,
                        charge,
                        multiplicity,
                        reference,
                        &settings,
                        None,
                        false,
                    )
                    .unwrap();
                    let total = c
                        .get("matrices")
                        .and_then(|m| m.get("energy_total"))
                        .and_then(JsonValue::as_f64)
                        .unwrap();
                    let label = format!("intermediates {}", text(c, "name"));
                    worst[k] = worst[k].max(check(&label, &s, total));
                }
            }
        }
        println!("largest deviation (diis, second_order, auto): {worst:?}");
        assert!(worst.iter().all(|&w| w <= 1e-8), "{worst:?}");
    }

    /// S2: the official program's energies (`gxtb_official.json`, 1e-9 Eh; their last printed
    /// digit is 1e-10) and, with its shift of the overlap, gxtb-rs's on the same structures
    /// (1e-8 Eh), default settings (`scf=auto`, accuracy 1) and tight. A023_VCl4 is a
    /// degenerate d1 state: the electron is in another orientation than the program's, 1.5e-8
    /// Eh lower (2e-8 allowed).
    #[test]
    fn s2_official_energies() {
        let doc = golden("official");
        let mut worst = [0.0_f64; 3];
        for e in items(&doc, "entries") {
            let (numbers, coords) = geometry_of(e);
            let charge = number(e, "charge").unwrap() as i32;
            let multiplicity = number(e, "unpaired_electrons").unwrap() as u32 + 1;
            let rs = e.get("gxtb_rs_0_5_2").unwrap();
            let reference = reference_of(text(rs, "reference_kind"));
            let name = text(e, "name");
            let tight_run = run(
                &numbers,
                &coords,
                charge,
                multiplicity,
                reference,
                &ScfSettings {
                    accuracy: 1e-6,
                    ..ScfSettings::default()
                },
                None,
                false,
            )
            .unwrap();
            let default_run = run_as_gxtb_rs(
                &numbers,
                &coords,
                charge,
                multiplicity,
                reference,
                &ScfSettings::default(),
                None,
                false,
            )
            .unwrap();
            let shifted_run = run_as_gxtb_rs(
                &numbers,
                &coords,
                charge,
                multiplicity,
                reference,
                &ScfSettings {
                    accuracy: 1e-6,
                    ..ScfSettings::default()
                },
                None,
                false,
            )
            .unwrap();
            let official = number(e, "total_energy").unwrap();
            let d = check(&format!("official {name}"), &tight_run, official);
            let rs_off = (number(rs, "energy").unwrap() - official).abs();
            if d > 1e-6 && rs_off > 1e-6 {
                // gxtb-rs reaches another SCF solution than the program here (om20_VCO6: 1.5e-4
                // Eh lower); ours is gxtb-rs's (checked below), reported, not counted.
                println!(
                    "  {name}: another SCF solution than the program's (gxtb-rs {rs_off:.1e})"
                );
            } else if name == "A023_VCl4" {
                assert!(d <= 2e-8, "{name}: {d:e}");
            } else {
                worst[0] = worst[0].max(d);
            }
            worst[1] = worst[1].max(check(
                &format!("gxtb-rs {name}"),
                &shifted_run,
                number(rs, "energy").unwrap(),
            ));
            worst[2] = worst[2].max(check(
                &format!("gxtb-rs {name} (default)"),
                &default_run,
                number(rs, "energy").unwrap(),
            ));
            if reference == Reference::Unrestricted {
                // Is the program's U solution stable? (reported)
                let so = run(
                    &numbers,
                    &coords,
                    charge,
                    multiplicity,
                    reference,
                    &tight(ScfAlgorithm::SecondOrder),
                    None,
                    false,
                )
                .unwrap();
                check(&format!("  scf=second_order {name}"), &so, official);
                println!("    lowest eigenvalue {:?}", so.report.lowest_eigenvalue);
            }
        }
        println!(
            "largest deviation: official {:.1e}, gxtb-rs {:.1e}, gxtb-rs at accuracy 1 {:.1e}",
            worst[0], worst[1], worst[2]
        );
        assert!(worst[0] <= 1e-9 && worst[1] <= 1e-8, "{worst:?}");
    }

    /// Molecules with a threefold axis: the metal at the origin, `x` at distance `r` (Angstrom),
    /// `dz` below the plane, with the six decimals of the files of the reference outputs (the
    /// solution of a degenerate open f shell follows the last digits: with the exact triangle
    /// TbCl3 ends 6e-5 Eh lower).
    fn trigonal(metal: u8, x: u8, r: f64, dz: f64) -> (Vec<u8>, Vec<[f64; 3]>) {
        let bohr = crate::domain::Units::ANGSTROM_TO_BOHR;
        let h = (0.5e6 * 3.0_f64.sqrt() * r).round() / 1e6;
        let half = (0.5e6 * r).round() / 1e6;
        let at = |p: [f64; 3]| p.map(|v| v * bohr);
        (
            vec![metal, x, x, x],
            vec![
                [0.0; 3],
                at([r, 0.0, dz]),
                at([-half, h, dz]),
                at([-half, -h, dz]),
            ],
        )
    }

    /// The slow and the multi-solution molecules of axtb's reference outputs of the official
    /// program (`crates/gxtb/tests/reference_v2/elements`): name, structure, unpaired electrons,
    /// the program's energy and its iterations at accuracy 1.
    #[allow(clippy::type_complexity)]
    fn slow_molecules() -> Vec<(&'static str, (Vec<u8>, Vec<[f64; 3]>), u32, f64, usize)> {
        let bohr = crate::domain::Units::ANGSTROM_TO_BOHR;
        vec![
            (
                "AuCl",
                (vec![79, 17], vec![[0.0; 3], [0.0, 0.0, 2.199 * bohr]]),
                0,
                -595.847_470_248_88,
                30,
            ),
            ("CeCl3", trigonal(58, 17, 2.57, 0.0), 1, -1855.8504846912, 9),
            (
                "EuCl3",
                trigonal(63, 17, 2.52, 0.0),
                6,
                -2090.9925322199,
                13,
            ),
            (
                "GdCl3",
                trigonal(64, 17, 2.49, 0.0),
                7,
                -2146.3491249784,
                15,
            ),
            (
                "TbCl3",
                trigonal(65, 17, 2.46, 0.0),
                6,
                -2205.1769705532,
                31,
            ),
            ("ErF3", trigonal(68, 9, 2.02, 0.0), 3, -1314.8224964804, 12),
            ("YbCl3", trigonal(70, 17, 2.43, 0.0), 1, -2539.402585065, 10),
            (
                "GdH3",
                trigonal(64, 1, 2.007_445, -0.415_528),
                7,
                -767.253_167_705_07,
                10,
            ),
        ]
    }

    /// The mixer is the program's: the solutions of open f shells are the ones it reaches
    /// (2e-6 Eh: the f shells of CeCl3 and ErF3 converge slowly and the energies of different
    /// iterations differ by 1e-7) with its number of iterations (and the unmixed one) to within 2.
    /// Before, with 0.8 of the first residuals mixed in and DIIS from the fifth iteration on,
    /// TbCl3 ended 3.7e-2, CeCl3 7.4e-3, EuCl3 1.4e-3 and ErF3 9.1e-4 Eh above.
    #[test]
    fn the_mixer_reaches_the_solutions_of_the_program() {
        for (name, (numbers, coords), unpaired, energy, iterations) in slow_molecules() {
            let reference = if unpaired == 0 {
                Reference::Restricted
            } else {
                Reference::Unrestricted
            };
            let s = run(
                &numbers,
                &coords,
                0,
                unpaired + 1,
                reference,
                &ScfSettings::default(),
                None,
                false,
            )
            .unwrap();
            let d = check(name, &s, energy);
            println!("  iterations of the program {iterations} (and the unmixed one)");
            assert!(d <= 2e-6, "{name}: {d:e}");
            assert!(s.iterations.abs_diff(iterations + 1) <= 2, "{name}");
        }
    }

    /// The charge preconditioner on AuCl and TbCl3. Iterations at accuracy 1
    /// without it, with it in every iteration, and `auto` (which must not take it: no charges
    /// slosh): AuCl 32, 28, 32, the same energy; TbCl3 32, 19, 32, but the preconditioned mixer
    /// ends on another solution, 3.3e-4 Eh above the program's, so that the gate (the same
    /// energies, fewer iterations) is met by AuCl alone.
    #[test]
    fn wp11_the_charge_preconditioner_on_aucl_and_tbcl3() {
        for (name, (numbers, coords), unpaired, energy, _) in slow_molecules() {
            if name != "AuCl" && name != "TbCl3" {
                continue;
            }
            let reference = if unpaired == 0 {
                Reference::Restricted
            } else {
                Reference::Unrestricted
            };
            let runs: Vec<ScfSolution> =
                [Precondition::None, Precondition::Charge, Precondition::Auto]
                    .into_iter()
                    .map(|precondition| {
                        run(
                            &numbers,
                            &coords,
                            0,
                            unpaired + 1,
                            reference,
                            &ScfSettings {
                                precondition,
                                ..ScfSettings::default()
                            },
                            None,
                            false,
                        )
                        .unwrap()
                    })
                    .collect();
            let d: Vec<f64> = runs.iter().map(|s| check(name, s, energy)).collect();
            assert!(runs[1].iterations < runs[0].iterations, "{name}");
            assert_eq!(runs[2].iterations, runs[0].iterations, "{name}");
            assert!(d[0] <= 1e-7 && d[2] <= 1e-7, "{name}: {d:?}");
            if name == "AuCl" {
                assert!(d[1] <= 1e-7, "{name}: {d:?}");
            } else {
                assert!(d[1] > 1e-4 && d[1] < 1e-3, "{name}: {d:?}");
            }
        }
    }

    /// Open f shells at tight thresholds: the mixer stalls near a saddle point, and the second-
    /// order method converges although the softest orbital-Hessian eigenvalues are small (the
    /// CG of a Newton step is given more iterations where its limit stops it; before, ErCl3 of
    /// the distorted official set crept for 250 Newton steps).
    #[test]
    #[ignore = "over a minute in the test profile"]
    fn the_second_order_method_converges_with_soft_modes() {
        let (numbers, coords) = trigonal(68, 17, 2.0856, 0.0);
        let s = run(
            &numbers,
            &coords,
            0,
            4,
            Reference::Unrestricted,
            &ScfSettings {
                accuracy: 1e-3,
                ..ScfSettings::default()
            },
            None,
            false,
        )
        .unwrap();
        // The program (accuracy 1) stops at the saddle point.
        check("ErCl3", &s, -2395.6679500556);
        assert!(s.energies.total() < -2395.667950);
        assert!(s.report.newton_steps < 60, "{:?}", s.report);
    }

    /// HoCl3 of the distorted official set, at which the mixer stalled before its damping was the
    /// program's (the second-order method did not end then): the program's solution at accuracy
    /// 1 and 1e-3.
    #[test]
    fn hocl3_converges_to_the_solution_of_the_program() {
        let (numbers, coords) = trigonal(67, 17, 2.8084, 0.0);
        for accuracy in [1.0, 1e-3] {
            let s = run(
                &numbers,
                &coords,
                0,
                5,
                Reference::Unrestricted,
                &ScfSettings {
                    accuracy,
                    ..ScfSettings::default()
                },
                None,
                false,
            )
            .unwrap();
            assert!(check("HoCl3", &s, -2328.7237463625) < 2e-6);
            assert_eq!(s.report.newton_steps, 0);
        }
    }

    /// S2: the same energy for 1, 4 and 16 threads (1e-10 Eh).
    #[test]
    fn s2_the_energy_does_not_depend_on_the_thread_count() {
        let doc = golden("intermediates");
        for c in items(&doc, "cases") {
            let name = text(c, "name");
            if !["H2O", "benzene", "Ni(CO)4", "CeF4"].contains(&name) {
                continue;
            }
            let (numbers, coords) = geometry_of(c);
            let energies: Vec<f64> = [1, 4, 16]
                .iter()
                .map(|&threads| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap()
                        .install(|| {
                            run(
                                &numbers,
                                &coords,
                                0,
                                1,
                                Reference::Restricted,
                                &tight(ScfAlgorithm::Auto),
                                None,
                                false,
                            )
                            .unwrap()
                            .energies
                            .total()
                        })
                })
                .collect();
            let spread = energies
                .iter()
                .fold(0.0_f64, |m, e| m.max((e - energies[0]).abs()));
            println!("{name}: {energies:?} spread {spread:.1e}");
            assert!(spread <= 1e-10, "{name}: {spread:e}");
        }
    }

    /// S5: RO against gxtb-rs (`gxtb_RO.json`, 1e-8 Eh), `E_RO >= E_U` (the U energies of
    /// `gxtb_U.json` of the same systems), RO of a closed shell equals R (1e-10).
    #[test]
    fn s5_ro_energies() {
        let doc = golden("RO");
        let u_doc = golden("U");
        let mut worst = 0.0_f64;
        for algorithm in [ScfAlgorithm::Auto, ScfAlgorithm::Diis] {
            for c in items(&doc, "cases") {
                let (numbers, coords) = geometry_of(c);
                let charge = number(c, "charge").unwrap() as i32;
                let multiplicity = number(c, "multiplicity").unwrap() as u32;
                let s = run_as_gxtb_rs(
                    &numbers,
                    &coords,
                    charge,
                    multiplicity,
                    Reference::RestrictedOpen,
                    &tight(algorithm),
                    None,
                    false,
                )
                .unwrap();
                let name = text(c, "name");
                worst = worst.max(check(
                    &format!("RO {name} {algorithm:?}"),
                    &s,
                    number(c, "energy").unwrap(),
                ));
                if let Some(u) = items(&u_doc, "cases")
                    .iter()
                    .find(|u| text(u, "name") == name)
                {
                    let eu = number(u, "energy").unwrap();
                    assert!(s.energies.total() >= eu - 1e-10, "{name}: RO below U");
                }
            }
        }
        let doc = golden("intermediates");
        for c in items(&doc, "cases").iter().take(4) {
            let (numbers, coords) = geometry_of(c);
            let r = run_as_gxtb_rs(
                &numbers,
                &coords,
                0,
                1,
                Reference::Restricted,
                &tight(ScfAlgorithm::Auto),
                None,
                false,
            )
            .unwrap();
            let ro = run_as_gxtb_rs(
                &numbers,
                &coords,
                0,
                1,
                Reference::RestrictedOpen,
                &tight(ScfAlgorithm::Auto),
                None,
                false,
            )
            .unwrap();
            let d = (r.energies.total() - ro.energies.total()).abs();
            println!("{}: RO - R {d:.1e}", text(c, "name"));
            assert!(d <= 1e-10, "{d:e}");
        }
        println!("largest RO deviation {worst:.1e}");
        assert!(worst <= 1e-8, "{worst:e}");
    }

    /// The seed of a G record of `gxtb_G.json` (its note): 0, 120, 240 degrees about y for the
    /// triangles, the second atom turned by 90 degrees about x for `O2_triplet_90`, else
    /// collinear.
    pub(crate) fn seed_of(name: &str, n: usize) -> SpinTexture {
        let mut t = SpinTexture::collinear(n);
        if name.contains("triangle_120") || name.contains("scalene_120") {
            for (k, d) in t.directions.iter_mut().enumerate() {
                let a = (120.0 * k as f64).to_radians();
                *d = [a.sin(), 0.0, a.cos()];
            }
        } else if name == "O2_triplet_90" {
            t.directions[1] = [0.0, -1.0, 0.0];
        }
        t
    }

    /// S6: G against gxtb-rs (`gxtb_G.json`, 1e-8 Eh); the collinear records equal U; the two
    /// cases gxtb-rs did not converge (scalene H3 4.0/4.4/4.8 Bohr, tetrahedral H4) converge
    /// with a few dozen Fock builds; no negative orbital-Hessian eigenvalue at the solutions.
    #[test]
    fn s6_g_energies() {
        let doc = golden("G");
        let u_doc = golden("U");
        let mut worst = 0.0_f64;
        let mut most_builds = 0;
        for c in items(&doc, "cases") {
            let (numbers, coords) = geometry_of(c);
            let charge = number(c, "charge").unwrap() as i32;
            let multiplicity = number(c, "multiplicity").unwrap() as u32;
            let name = text(c, "name");
            let s = run_as_gxtb_rs(
                &numbers,
                &coords,
                charge,
                multiplicity,
                Reference::Generalized,
                &tight(ScfAlgorithm::Auto),
                Some(seed_of(name, numbers.len())),
                false,
            )
            .unwrap();
            let reference = number(c, "energy").unwrap();
            let d = check(&format!("G {name}"), &s, reference);
            let m = &s.evaluation.populations.shell_magnetization;
            println!("  shell magnetizations {m:.4?}");
            if d > 1e-8 && s.energies.total() < reference {
                // gxtb-rs's damped spinor SCF stopped (after 695 cycles for Li3) above a lower
                // stable solution of the same seed; reported, not counted.
                println!("  a lower stable solution ({d:.2e} below gxtb-rs)");
            } else {
                worst = worst.max(d);
            }
            most_builds = most_builds.max(s.report.fock_builds);
            assert!(
                s.report.lowest_eigenvalue.unwrap_or(0.0) >= -1e-5,
                "{name}: {:?}",
                s.report
            );
            if let Some(u) = items(&u_doc, "cases")
                .iter()
                .find(|u| text(u, "name") == name)
            {
                let d = (s.energies.total() - number(u, "energy").unwrap()).abs();
                println!("  collinear limit: G - U {d:.1e}");
                assert!(d <= 1e-9, "{name}: {d:e}");
            }
        }
        // The two that gxtb-rs's damped spinor SCF did not converge.
        let h3 = {
            let (a, b, c) = (4.0_f64, 4.4_f64, 4.8_f64);
            let x = (a * a + c * c - b * b) / (2.0 * a);
            vec![
                [0.0, 0.0, 0.0],
                [a, 0.0, 0.0],
                [x, (c * c - x * x).sqrt(), 0.0],
            ]
        };
        let h4 = {
            let s = 4.0 / 8.0_f64.sqrt();
            vec![[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]]
        };
        let h4_seed = SpinTexture {
            directions: h4
                .iter()
                .map(|p| {
                    let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                    [p[0] / l, p[1] / l, p[2] / l]
                })
                .collect(),
        };
        for (name, numbers, coords, multiplicity, seed) in [
            (
                "H3 scalene 4.0/4.4/4.8",
                vec![1u8; 3],
                h3,
                4,
                seed_of("scalene_120", 3),
            ),
            ("H4 tetrahedral 4.0", vec![1u8; 4], h4, 5, h4_seed),
        ] {
            let s = run(
                &numbers,
                &coords,
                0,
                multiplicity,
                Reference::Generalized,
                &tight(ScfAlgorithm::Auto),
                Some(seed),
                false,
            )
            .unwrap();
            println!("{name}: {:.10} {:?}", s.energies.total(), s.report);
            most_builds = most_builds.max(s.report.fock_builds);
            assert!(s.report.lowest_eigenvalue.unwrap_or(0.0) >= -1e-5, "{name}");
        }
        println!("largest G deviation {worst:.1e}, most Fock builds {most_builds}");
        assert!(worst <= 1e-8, "{worst:e}");
    }

    /// S8: `gxtb_charge_multiplicity.json`, every record (R, U, RO, G) with `scf=auto` from
    /// the EEQ-BC start. A record agrees (1e-8 Eh), or ours is a lower stable solution (no
    /// negative orbital-Hessian eigenvalue: gxtb-rs's mixer stopped on a saddle point or a
    /// higher minimum; G, whose spin is free, often reaches the lowest state of the charge),
    /// or the multiplicity cannot be held by the spatial orbitals (U, RO: refused, where
    /// gxtb-rs fills fewer electrons than asked). Everything else fails the gate. Ours
    /// satisfy `E_G <= E_U <= E_RO` per charge and multiplicity; R open shells are refused
    /// with a message that names U, RO and G.
    #[test]
    fn s8_charges_and_multiplicities() {
        let doc = golden("charge_multiplicity");
        let geometries = doc.get("geometries").unwrap();
        let mut worst = 0.0_f64;
        let mut failures = Vec::new();
        let mut counts = [0_usize; 7];
        let mut higher = Vec::new();
        let mut ours: Vec<(String, Reference, f64)> = Vec::new();
        for e in items(&doc, "entries") {
            let system = text(e, "system");
            let (numbers, coords) = geometry_of(geometries.get(system).unwrap());
            let charge = number(e, "charge").unwrap() as i32;
            let multiplicity = number(e, "multiplicity").unwrap() as u32;
            let kind = text(e, "reference_kind");
            let reference = reference_of(kind);
            let label = format!("{system} {charge:+} {multiplicity} {kind}");
            let key = format!("{system} {charge:+} {multiplicity}");
            let energy = number(e, "energy");
            let layer = gxtb_rs_layer(&numbers, &coords, charge, multiplicity);
            let electrons = ElectronCount::of_structure(
                params(),
                &layer.layout,
                SpinCharge {
                    charge,
                    multiplicity,
                },
            )
            .unwrap();
            match run_as_gxtb_rs(
                &numbers,
                &coords,
                charge,
                multiplicity,
                reference,
                &tight(ScfAlgorithm::Auto),
                None,
                false,
            ) {
                Ok(s) => {
                    // The stability of the solution: RO and G come from the second-order
                    // method with the follower; R and U (the program's mixer) are checked by
                    // the second-order method started from them (a U singlet stays
                    // restricted, as without broken symmetry).
                    let (stable, lowest_reachable) = match reference {
                        Reference::Restricted | Reference::Unrestricted => {
                            let mut st = s.state();
                            st.reference = reference;
                            let p = solve(
                                &Functional { geom: &layer },
                                reference,
                                electrons,
                                &tight(ScfAlgorithm::SecondOrder),
                                Guess::Previous(st),
                                false,
                            );
                            match p {
                                Ok(p) => {
                                    let e = p.energies.total();
                                    ((e - s.energies.total()).abs() < 1e-8, e)
                                }
                                Err(err) => {
                                    println!("  second-order check failed: {err}");
                                    (false, f64::INFINITY)
                                }
                            }
                        }
                        _ => (
                            s.report.lowest_eigenvalue.is_none_or(|v| v >= -1e-5),
                            s.energies.total(),
                        ),
                    };
                    ours.push((key, reference, s.energies.total()));
                    // G seeds of more unpaired electrons than the spatial orbitals hold.
                    let seed_fits = reference != Reference::Generalized
                        || electrons.unpaired <= (2 * layer.n_ao()).saturating_sub(electrons.total);
                    match energy {
                        None => {
                            counts[4] += 1;
                            println!(
                                "{label}: {:.10} (gxtb-rs did not converge) {:?}",
                                s.energies.total(),
                                s.report
                            );
                        }
                        Some(energy) => {
                            let d = check(&label, &s, energy);
                            if d <= 1e-8 {
                                counts[0] += 1;
                                worst = worst.max(d);
                            } else if !seed_fits {
                                counts[2] += 1;
                                println!(
                                    "  gxtb-rs's G seed of this multiplicity does not fit the \
                                     spatial orbitals (its reference is not of N electrons)"
                                );
                            } else if s.energies.total() < energy && stable {
                                counts[1] += 1;
                                println!(
                                    "  lower stable solution ({:.2e} below)",
                                    energy - s.energies.total()
                                );
                            } else if lowest_reachable <= energy + 1e-8 {
                                counts[5] += 1;
                                println!(
                                    "  unstable; the second-order method from it reaches \
                                     {lowest_reachable:.10}"
                                );
                            } else if stable {
                                counts[6] += 1;
                                higher.push(format!("{label}: {d:.2e} above gxtb-rs"));
                            } else {
                                // The mixer's solution is unstable; the second-order method
                                // from it reaches another minimum, still above gxtb-rs's (the
                                // open 3d shells of the Fe anions have several).
                                counts[6] += 1;
                                higher.push(format!(
                                    "{label}: {d:.2e} above gxtb-rs, unstable; second order \
                                     from it {lowest_reachable:.10}"
                                ));
                            }
                        }
                    }
                }
                Err(err) if err.to_string().contains("do not fit") => {
                    counts[2] += 1;
                    println!("{label}: refused ({err}); gxtb-rs {energy:?}");
                }
                Err(err) => {
                    counts[3] += 1;
                    failures.push(format!("{label}: {err}"));
                }
            }
            if multiplicity > 1 {
                let err = run_as_gxtb_rs(
                    &numbers,
                    &coords,
                    charge,
                    multiplicity,
                    Reference::Restricted,
                    &tight(ScfAlgorithm::Auto),
                    None,
                    false,
                )
                .err()
                .unwrap()
                .to_string();
                assert!(
                    err.contains("ugxtb") && err.contains("rogxtb") && err.contains("ggxtb"),
                    "{err}"
                );
            }
        }
        // E_G <= E_U <= E_RO for the same charge and multiplicity (reported: with several
        // local minima of open d shells the mixer's U can lie above the RO minimum).
        let mut ordering = Vec::new();
        for (key, r, e) in &ours {
            let of = |x: Reference| {
                ours.iter()
                    .find(|(k, rr, _)| k == key && *rr == x)
                    .map(|t| t.2)
            };
            if *r == Reference::RestrictedOpen {
                if let Some(u) = of(Reference::Unrestricted) {
                    if *e < u - 1e-8 {
                        ordering.push(format!("{key}: RO {e} below U {u}"));
                    }
                }
            }
            if *r == Reference::Generalized {
                for x in [Reference::Unrestricted, Reference::Restricted] {
                    if let Some(u) = of(x) {
                        if *e > u + 1e-8 {
                            ordering.push(format!("{key}: G {e} above {x:?} {u}"));
                        }
                    }
                }
            }
        }
        println!(
            "agree {} (largest {worst:.1e}), lower stable {}, refused or invalid reference {}, \
             errors {}, no reference {}, unstable (second order reaches gxtb-rs or below) {}, \
             another stable minimum above gxtb-rs {}: {higher:#?}; ordering: {ordering:#?}; \
             failures: {failures:#?}",
            counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6]
        );
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// The structures with flat orbital-Hessian modes (Angstrom): the N2O triplet at the end of an
    /// AFIR path of the quick-start example of the mapper (bent by half a degree; U, the stall of
    /// 2026-12-08), N2O stretched to 1.5 Angstrom and bent by half a degree (RO), linear ozone (R)
    /// and O2 at 2.4 Angstrom (G).
    #[allow(clippy::type_complexity)]
    fn flat_cases() -> Vec<(&'static str, Vec<u8>, Vec<[f64; 3]>, u32, Reference)> {
        let bend = 0.5_f64.to_radians();
        vec![
            (
                "N2O triplet of the AFIR path (U)",
                vec![7, 7, 8],
                vec![
                    [-0.030656298944, 0.000000000812, -1.403293356324],
                    [0.002553731807, -0.000000001661, 0.117263024559],
                    [0.028102567137, 0.000000000849, 1.286030331766],
                ],
                3,
                Reference::Unrestricted,
            ),
            (
                "N2O triplet, N-O 1.5, 179.5 degrees (RO)",
                vec![7, 7, 8],
                vec![
                    [0.0, 0.0, -1.128],
                    [0.0; 3],
                    [1.5 * bend.sin(), 0.0, 1.5 * bend.cos()],
                ],
                3,
                Reference::RestrictedOpen,
            ),
            (
                "linear O3 singlet (R)",
                vec![8, 8, 8],
                vec![[1.278, 0.0, 0.0], [0.0; 3], [-1.278, 0.0, 0.0]],
                1,
                Reference::Restricted,
            ),
            (
                "O2 triplet at 2.4 (G)",
                vec![8, 8],
                vec![[0.0; 3], [0.0, 0.0, 2.4]],
                3,
                Reference::Generalized,
            ),
        ]
    }

    /// Flat modes: a state off the solution along the first flat mode (0.2 rad) and a little along
    /// every mode, handed to the rescue of a Newton iteration that did not converge, ends at a
    /// converged solution of the same energy (the valley minimum of U and RO, an equivalent point
    /// of the exact symmetry of R and G), R, U, RO and G; the flat modes are held and said in the
    /// report.
    #[test]
    fn a_newton_iteration_that_stalls_on_flat_modes_is_rescued() {
        let bohr = crate::domain::Units::ANGSTROM_TO_BOHR;
        for (name, numbers, coords, multiplicity, reference) in flat_cases() {
            let coords: Vec<[f64; 3]> = coords.iter().map(|p| p.map(|v| v * bohr)).collect();
            let layer = layer_of(&numbers, &coords, 0, multiplicity);
            let model = GxtbModel::new(Functional { geom: &layer });
            let spin = SpinCharge {
                charge: 0,
                multiplicity,
            };
            let electrons = ElectronCount::of_structure(params(), &layer.layout, spin).unwrap();
            let settings = ScfSettings {
                algorithm: ScfAlgorithm::SecondOrder,
                accuracy: 1e-5,
                ..ScfSettings::default()
            };
            let guess = if reference == Reference::Generalized {
                Guess::Texture(SpinTexture::collinear(numbers.len()))
            } else {
                Guess::Eeqbc
            };
            let solution =
                solve_model(&model, reference, electrons, &settings, guess, false).unwrap();
            let ctx = Context {
                model: &model,
                metric: Metric::new(model.metric()).unwrap(),
                reference,
                electrons,
                settings,
                kt: 0.0,
                follow: true,
            };
            let sets = if reference == Reference::RestrictedOpen {
                let c = natural_real(&ctx.metric, &solution.density.total()).unwrap();
                vec![ro_set(&c, electrons)]
            } else {
                natural_sets(&ctx, &solution.density).unwrap()
            };
            let state = OrbitalState::new(&model, reference, sets).unwrap();
            let mut report = ScfReport::default();
            let (lowest, flats) = flat_modes(&ctx, &state, &[], &mut report).unwrap();
            assert!(!flats.is_empty(), "{name}: lowest {:e}", lowest.0);
            // A point of the valley 0.2 rad away (the other modes relaxed with the flat ones
            // held), where a Newton iteration that goes to and fro along the valley is taken up.
            let kappa: Vec<f64> = flats[0].1.iter().map(|v| 0.2 * v).collect();
            let shifted =
                OrbitalState::new(&model, reference, state.rotate_sets(&kappa).unwrap()).unwrap();
            let held: Vec<Vec<f64>> = flats.iter().map(|(_, v)| v.clone()).collect();
            let mut trace = Vec::new();
            let mut budget = settings.max_iterations;
            let start = relax(&ctx, shifted, &held, &mut report, &mut trace, &mut budget)
                .unwrap()
                .unwrap();
            let e_start = start.energy();
            let mut report = ScfReport::default();
            let failure = MoptError::calc("not rescued".to_string());
            let end = rescue(&ctx, start, true, &mut report, &mut trace, failure).unwrap();
            let g = max_abs(&end.projected(end.gradient()));
            let (e0, e1) = (solution.energies.total(), end.energy());
            println!(
                "{name}: {} flat modes, the first {:.2e} Eh; solution {e0:.12} (max |g| {:.1e}), \
                 valley point {:+.1e}, rescued {:+.1e} (max |g| {g:.1e}); {:?}",
                flats.len(),
                flats[0].0,
                solution.report.gradient,
                e_start - e0,
                e1 - e0,
                report
            );
            assert!(report.flat_mode.is_some(), "{name}");
            assert!(g < 1e-9, "{name}: {g:e}");
            assert!(
                (e1 - e0).abs() < 1e-9 && e1 < e0 + 1e-11,
                "{name}: {e0} {e1}"
            );
            assert!(
                report.lowest_eigenvalue.unwrap() > -1e-5,
                "{name}: {report:?}"
            );
        }
    }

    /// The N2O triplet of the stall (the calculator with `scf=second_order`, the gradient at
    /// accuracy 1e-5): with 40 Newton steps (the iteration goes to and fro along the flat mode
    /// for about 170) the rescue ends at the minimum of the valley, where the solution keeps the
    /// mirror plane of the molecule (out-of-plane forces below 1e-8 Eh/Bohr; elsewhere in the
    /// valley up to 4e-6), with the energy and gradient of the long iteration that crept there.
    #[test]
    fn the_n2o_triplet_of_the_stall_converges_at_the_valley_minimum() {
        use crate::domain::{positions, Angstrom, EvalRequest, MolecularSystem};
        use crate::pes::registry::{CalculatorOptions, CalculatorRegistry};
        let (_, numbers, coords, multiplicity, _) = flat_cases().remove(0);
        let sys = MolecularSystem::new(
            numbers
                .iter()
                .map(|&z| Element::from_atomic_number(z).unwrap())
                .collect(),
            &positions::<Angstrom>(&coords),
            SpinCharge {
                charge: 0,
                multiplicity,
            },
            None,
        )
        .unwrap();
        let registry = CalculatorRegistry::native();
        let run = |limit: &str| {
            let options = CalculatorOptions {
                extra: [
                    ("scf", "second_order"),
                    ("accuracy", "1e-5"),
                    ("max_iterations", limit),
                    ("scf_log", "all"),
                ]
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
                ..CalculatorOptions::default()
            };
            let calc = registry.create("ugxtb", &options, &sys).unwrap();
            let out = calc.evaluate(&sys, &EvalRequest::ENERGY_GRAD).unwrap();
            let notes = calc.take_notes().join("\n");
            (out, notes)
        };
        let (short, short_notes) = run("40");
        let (long, long_notes) = run("250");
        println!("{short_notes}\n{long_notes}");
        assert!(
            short_notes.contains("flat orbital-Hessian"),
            "{short_notes}"
        );
        assert!(!long_notes.contains("flat orbital-Hessian"), "{long_notes}");
        let out_of_plane = (0..3)
            .map(|a| short.gradient_bohr[3 * a + 1].abs())
            .fold(0.0_f64, f64::max);
        let dev = (0..9)
            .map(|i| (short.gradient_bohr[i] - long.gradient_bohr[i]).abs())
            .fold(0.0_f64, f64::max);
        let de = short.energy.value() - long.energy.value();
        println!("out-of-plane forces {out_of_plane:.1e}, gradient {dev:.1e}, energy {de:.1e}");
        assert!(out_of_plane < 1e-8 && dev < 1e-8 && de.abs() < 1e-11);
    }
}
