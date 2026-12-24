//! The stability analysis of a converged SCF solution of every reference, with the complex
//! (time-reversal-breaking) and non-collinear (spin-flip) forms.
//!
//! **One space for all.** Every R, U and RO solution is a special G state: its spatial
//! orbitals become spinors that are pure alpha or pure beta (R: every occupied orbital twice;
//! U: the orbitals of each spin; RO: the shared orbitals with the alpha and the beta
//! occupations), [`super::density::SpinDensity::widened`]. The orbital Hessian of the G
//! rotation space at that state ([`super::scf::OrbitalState`] of the G reference: complex
//! amplitudes `kappa_ai` for every virtual spinor `a` and occupied spinor `i`, real parameters
//! `(Re, Im)`; the exact Hessian `Delta + K` with the kernel by [`Functional::fock_response`],
//! which handles complex spin blocks) contains every second variation of the energy in the
//! space of single-determinant (two-component, complex) wavefunctions.
//!
//! **Classes.** At a real collinear state the Hessian commutes with two symmetries of the
//! state and of the functional:
//!
//! - the spin rotations about the spin axis `z` (`S_z` is conserved: the energy depends on the
//!   magnetization only through rotation-invariant scalars, [`super::spin`] and the
//!   spin-block rule of the exchange): a spin-conserving rotation (alpha to alpha, beta to
//!   beta; `Delta S_z = 0`) and a spin-flip rotation (alpha to beta or beta to alpha;
//!   `Delta S_z = -+1`) belong to different irreducible representations and do not couple;
//! - complex conjugation of the orbitals (time reversal without the spin part): the orbitals
//!   are real and the energy is invariant under `P -> conj(P)` (every population is a real
//!   part, the conjugation reflects `m_y`, and every term depends on the magnetization
//!   through `m . m`), so real (`Re kappa`) and imaginary (`Im kappa`) rotations do not
//!   couple.
//!
//! A closed shell (R) has the full spin symmetry SU(2) besides: the spin-conserving rotations
//! split into singlet (`kappa^aa = kappa^bb`) and triplet (`kappa^aa = -kappa^bb`, the `M_S =
//! 0` component) combinations, and the spin-flip rotations are the `M_S = +-1` components of
//! the triplets: the lowest spin-flip eigenvalue is the lower of the two triplet ones (the
//! test checks it), and a spin-flip instability of a closed shell is said only where no
//! triplet class says it. This is the classification of Seeger and Pople (J. Chem. Phys.
//! 1977, 66, 3045): with `A` and `B` the blocks of the Hessian over the amplitudes and their
//! conjugates, the real rotations have the stability matrices `A + B`, the imaginary ones
//! `A - B`, each for singlets and triplets (RHF -> RHF, RHF -> UHF, RHF -> complex RHF and
//! the complex triplet), the spin-flip ones the instabilities towards general (non-collinear)
//! spin orbitals; Fukutome (Int. J. Quantum Chem. 1981, 20, 955) classifies the solutions of
//! the general Hartree-Fock equations by the same symmetry group (time reversal and spin
//! rotations). In g-xTB the imaginary singlet and the imaginary triplet of a closed shell are
//! degenerate: an imaginary change of the density changes no population and no magnetization,
//! so that only the exchange, the same for both, answers. The table of the classes:
//!
//! | reference | internal | external |
//! |---|---|---|
//! | R | real singlet | real triplet (R -> U), imaginary singlet (R -> complex R), imaginary triplet (R -> complex U, in G), spin flip (R -> G) |
//! | U | real spin-conserving | imaginary spin-conserving (U -> complex U), spin flip (U -> G) |
//! | RO | the ROKS rotations ([`super::response::RotationSpace`] of RO) | real spin-conserving (RO -> U), imaginary spin-conserving, spin flip (RO -> G) |
//! | G | all (the three global spin rotations projected out) | none |
//!
//! The classes of R and U exhaust the G rotations of the state (the test counts them and
//! finds the lowest eigenvalue of the whole space again). The G reference keeps no
//! multiplicity: the spin-flip class of a high-spin U state is also negative where a state of
//! lower spin lies below it (an excited triplet, a quintet of a molecule with a triplet ground
//! state), and the G solution it leads to is then that state.
//!
//! Zero eigenvalues besides the global spin rotations are those of the symmetry of the
//! molecule or atom that the solution breaks (the open pi shell of OH turned about the axis,
//! the d shell of an atom): the class is stable with a lowest eigenvalue of zero.
//!
//! An imaginary instability says that the energy falls through complex determinants, not that
//! the solution at the end is complex: from the vertical triplet of water (U and RO) the way
//! down ends at another real U solution, which the real rotations reach over a barrier only
//! (test). Among 189 R, U and RO solutions of the reference data it was the only imaginary
//! instability of an internally stable solution, besides RO solutions of the Fe anions, which
//! are unstable towards U in the real class too; no complex solution was found.
//!
//! Each class is the lowest eigenpair of the Hessian projected on the amplitudes of the class
//! (Davidson, [`crate::math::davidson`], preconditioned by the orbital-energy differences;
//! the global spin rotations, [`super::spin::spin_rotation_modes`], are removed: they are
//! exact zero modes in the spin-flip class of a state with a non-zero spin and vanish for a
//! closed shell). The eigenvalues are given in the normalization of the spinor amplitudes
//! (an R internal eigenvalue in the amplitudes of the R rotation space is twice the real
//! singlet value here; RO internal: in the ROKS amplitudes). An RO solution is stationary in
//! the ROKS space only: its external classes are the curvature of a slope (the gradient
//! towards U is reported with them; the U energy is lower than the RO energy anyway).
//!
//! **Cost.** One Fock build for the G form of the state, then per class one Davidson run of
//! typically 10-40 products, each one linearized Fock build of the spinor density
//! ([`Functional::fock_response`]); R tests five classes, U three, RO four, G one.
//!
//! **Use.** Not run by default: `scf=auto` keeps the solution its mixer converged to, as the
//! official program, and does not follow instabilities (`scf=second_order`, and a mixer that
//! stalls and is handed to it, follow them inside their own reference). `-stability N`
//! (every N evaluations) and `-calc_opt scf_stability=report|follow` (every solution) run the
//! analysis ([`super::calculator`], [`stabilize`]), as the PySCF engine does
//! (`mopt_rs.calculators.pyscf_stability`): an internal instability is followed with
//! `-stability N` and `scf_stability=follow`, an external one is said, or followed into the
//! reference it leads to with `-stability_external switch`, and the solution is tested again,
//! up to [`ROUNDS`] times. A stable solution is not mentioned with `-stability N` alone;
//! `scf_stability` puts the table of every analysis into the notes ([`StabilitySettings`]).
//!
//! Reference: the iterative eigensolver, Davidson, J. Comput. Phys. 1975, 17, 87,
//! doi:10.1016/0021-9991(75)90065-0.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over amplitudes and spinors read clearer here.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};

use faer::{c64, Col, Mat};

#[cfg(test)]
use super::density::SpinDensity;
use super::density::{scf_metric, DensityKind};
use super::functional::Functional;
use super::options::Reference;
use super::response::RotationSpace;
use super::scf::{
    self, ElectronCount, Guess, GxtbModel, OrbitalSet, OrbitalState, RotatableSpace, ScfAlgorithm,
    ScfOrbitals, ScfSettings, ScfSolution, ScfState,
};
use crate::error::{MoptError, MoptResult};
use crate::math::davidson::{lowest_eigenpair_preconditioned, DavidsonSettings};

/// Eigenvalues below `-STABILITY_TOLERANCE` (Hartree) are instabilities.
pub const STABILITY_TOLERANCE: f64 = 1e-5;

/// A class of orbital rotations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstabilityClass {
    /// R: real singlet rotations (internal).
    RealSinglet,
    /// R: real triplet rotations, `M_S = 0` (R -> U).
    RealTriplet,
    /// R: imaginary singlet rotations (R -> complex R).
    ImaginarySinglet,
    /// R: imaginary triplet rotations, `M_S = 0` (R -> complex U, contained in G).
    ImaginaryTriplet,
    /// R, U, RO: spin-flip rotations, real and imaginary (-> G).
    SpinFlip,
    /// U: real spin-conserving rotations (internal); RO: towards U.
    SpinConservingReal,
    /// U, RO: imaginary spin-conserving rotations (-> complex U, contained in G).
    SpinConservingImaginary,
    /// RO: the ROKS rotations (internal).
    RoInternal,
    /// G: all rotations (internal).
    General,
}

impl InstabilityClass {
    /// The name of the class in the report.
    pub fn name(self, reference: Reference) -> &'static str {
        match (self, reference) {
            (Self::RealSinglet, _) => "real singlet (internal)",
            (Self::RealTriplet, _) => "real triplet (R -> U)",
            (Self::ImaginarySinglet, _) => "imaginary singlet (R -> complex R)",
            (Self::ImaginaryTriplet, _) => "imaginary triplet (R -> complex U)",
            (Self::SpinFlip, Reference::Restricted) => "spin flip (R -> G)",
            (Self::SpinFlip, Reference::RestrictedOpen) => "spin flip (RO -> G)",
            (Self::SpinFlip, _) => "spin flip (U -> G)",
            (Self::SpinConservingReal, Reference::RestrictedOpen) => {
                "real spin-conserving (RO -> U)"
            }
            (Self::SpinConservingReal, _) => "real spin-conserving (internal)",
            (Self::SpinConservingImaginary, Reference::RestrictedOpen) => {
                "imaginary spin-conserving (RO -> complex U)"
            }
            (Self::SpinConservingImaginary, _) => "imaginary spin-conserving (U -> complex U)",
            (Self::RoInternal, _) => "ROKS rotations (internal)",
            (Self::General, _) => "all rotations (internal)",
        }
    }

    /// Whether the class stays inside `reference`.
    pub fn internal(self, reference: Reference) -> bool {
        matches!(
            (self, reference),
            (Self::RealSinglet, _)
                | (Self::RoInternal, _)
                | (Self::General, _)
                | (Self::SpinConservingReal, Reference::Unrestricted)
        )
    }

    /// The reference an instability of the class leads to, where mopt-rs has it (`None`:
    /// internal, or a complex R or U, which mopt-rs does not have; G contains them). The
    /// imaginary triplet of a closed shell leads to G like the spin flips, which are its other
    /// components.
    pub fn target(self, reference: Reference) -> Option<Reference> {
        match (self, reference) {
            (Self::RealTriplet, _) | (Self::SpinConservingReal, Reference::RestrictedOpen) => {
                Some(Reference::Unrestricted)
            }
            (Self::SpinFlip | Self::ImaginaryTriplet, _) => Some(Reference::Generalized),
            _ => None,
        }
    }

    /// What an instability of the class leads to, for the report.
    pub fn leads_to(self, reference: Reference) -> &'static str {
        if self.internal(reference) {
            return "a lower solution of the same kind";
        }
        match (self, self.target(reference)) {
            (_, Some(Reference::Unrestricted)) => "towards an unrestricted solution (U)",
            (Self::ImaginaryTriplet, _) => "towards a complex unrestricted solution (in G)",
            (_, Some(_)) => "towards a non-collinear solution or one of another spin (G)",
            (_, None) => {
                "towards a complex solution (mopt-rs has no complex R or U reference; G, ggxtb, \
                 contains it)"
            }
        }
    }
}

/// The lowest eigenpair of one class.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassResult {
    /// The class.
    pub class: InstabilityClass,
    /// The lowest eigenvalue (Hartree; `+inf` for a class without rotations).
    pub lowest: f64,
    /// Its eigenvector (amplitudes of the analysed space).
    pub mode: Vec<f64>,
    /// Number of independent rotations of the class.
    pub dimension: usize,
    /// Whether Davidson converged.
    pub converged: bool,
}

/// The stability analysis of one solution.
#[derive(Debug, Clone, PartialEq)]
pub struct StabilityAnalysis {
    /// The reference of the solution.
    pub reference: Reference,
    /// The classes analysed.
    pub classes: Vec<ClassResult>,
    /// Fock builds.
    pub fock_builds: usize,
    /// Orbital-Hessian-vector products (linearized Fock builds).
    pub hessian_products: usize,
    /// RO: `max |g|` of the energy along the real spin-conserving (U) rotations at the RO
    /// solution (it is not a stationary point of U).
    pub external_gradient: Option<f64>,
}

impl StabilityAnalysis {
    /// The unstable internal class, if any.
    pub fn internal_instability(&self) -> Option<&ClassResult> {
        self.classes
            .iter()
            .find(|c| c.class.internal(self.reference) && c.lowest < -STABILITY_TOLERANCE)
    }

    /// Whether an internal class is unstable.
    pub fn internal_unstable(&self) -> bool {
        self.internal_instability().is_some()
    }

    /// The unstable external classes, lowest first. The spin flips of a closed shell, the
    /// other components of its triplets, are left out where a triplet class is unstable.
    pub fn external_instabilities(&self) -> Vec<&ClassResult> {
        let unstable =
            |c: &&ClassResult| !c.class.internal(self.reference) && c.lowest < -STABILITY_TOLERANCE;
        let triplet = self.classes.iter().filter(unstable).any(|c| {
            matches!(
                c.class,
                InstabilityClass::RealTriplet | InstabilityClass::ImaginaryTriplet
            )
        });
        let mut out: Vec<&ClassResult> = self
            .classes
            .iter()
            .filter(unstable)
            .filter(|c| !(triplet && c.class == InstabilityClass::SpinFlip))
            .collect();
        out.sort_by(|a, b| a.lowest.total_cmp(&b.lowest));
        out
    }

    /// The class `-stability_external switch` goes on from: an unstable class that leads to U
    /// (whose solution is tested again, and contains the next step), else the lowest one that
    /// leads to G.
    pub fn switch_class(&self) -> Option<&ClassResult> {
        let unstable = self.external_instabilities();
        [Reference::Unrestricted, Reference::Generalized]
            .into_iter()
            .find_map(|target| {
                unstable
                    .iter()
                    .copied()
                    .find(|c| c.class.target(self.reference) == Some(target))
            })
    }

    /// The reference to switch to (`-stability_external switch`): that of
    /// [`Self::switch_class`].
    pub fn switch_target(&self) -> Option<Reference> {
        self.switch_class()
            .and_then(|c| c.class.target(self.reference))
    }

    /// The lowest eigenvalue of `class`, where it was analysed.
    pub fn lowest(&self, class: InstabilityClass) -> Option<f64> {
        self.classes
            .iter()
            .find(|c| c.class == class)
            .map(|c| c.lowest)
    }

    /// The report: one line per class.
    pub fn table(&self) -> String {
        let r = self.reference;
        let mut s = format!(
            "g-xTB ({}) stability analysis: lowest orbital-Hessian eigenvalue per class of \
             rotations (Eh; spinor normalization; {} Fock builds, {} Hessian products)",
            r.letter(),
            self.fock_builds,
            self.hessian_products
        );
        for c in &self.classes {
            let verdict = if c.lowest < -STABILITY_TOLERANCE {
                let others = r == Reference::Restricted && c.class == InstabilityClass::SpinFlip;
                format!(
                    "UNSTABLE: {}{}",
                    c.class.leads_to(r),
                    if others {
                        "; the other components of the triplets"
                    } else {
                        ""
                    }
                )
            } else if c.lowest.is_infinite() {
                "no rotations".to_string()
            } else {
                "stable".to_string()
            };
            let value = if c.lowest.is_infinite() {
                "-".to_string()
            } else {
                format!("{:+.4e}", c.lowest)
            };
            let _ = write!(
                s,
                "\n  {:<46} {:>12}  {}{}",
                c.class.name(r),
                value,
                verdict,
                if c.converged || c.lowest.is_infinite() {
                    ""
                } else {
                    " (Davidson not converged)"
                }
            );
        }
        if let Some(g) = self.external_gradient {
            let _ = write!(
                s,
                "\n  the RO solution is not stationary towards U: max |g| = {g:.3e}"
            );
        }
        s
    }
}

/// What the calculator does with the analysis (`-stability N`, `-stability_external`,
/// `-calc_opt scf_stability`).
///
/// | | when | internal instability | external instability | table in the notes |
/// |---|---|---|---|---|
/// | `-stability N` | every `N`-th evaluation | followed | `-stability_external` | no |
/// | `scf_stability=first` (the default of RO and G) | the first evaluation | G: followed; R, U, RO: said | said (`off`: not tested) | yes |
/// | `scf_stability=report` | every evaluation | said | said (`off`: not tested) | yes |
/// | `scf_stability=follow` | every evaluation | followed | `-stability_external` | yes |
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StabilitySettings {
    /// `-stability N`: every `N` evaluations the solution is analysed and an internal
    /// instability followed (0: never).
    pub every: usize,
    /// `-stability_external`.
    pub external: ExternalMode,
    /// `-calc_opt scf_stability` (`None`: not given, see [`Self::mode_of`]).
    pub mode: Option<StabilityMode>,
}

impl StabilitySettings {
    /// The mode for a solution of `reference`: the one given; without one, and without
    /// `-stability N`, the first solution of a run is analysed for RO and G, whose SCF has many
    /// solutions, and nothing for R and U.
    pub fn mode_of(&self, reference: Reference) -> StabilityMode {
        match (self.mode, reference) {
            (Some(mode), _) => mode,
            (None, Reference::RestrictedOpen | Reference::Generalized) if self.every == 0 => {
                StabilityMode::First
            }
            (None, _) => StabilityMode::Off,
        }
    }
}

impl Default for StabilitySettings {
    fn default() -> Self {
        Self {
            every: 0,
            external: ExternalMode::Report,
            mode: None,
        }
    }
}

/// `-stability_external`: what is done about an external instability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExternalMode {
    /// Not tested.
    Off,
    /// Named in the notes; the kind is kept (default).
    #[default]
    Report,
    /// The run goes on with the kind it leads to (U or G).
    Switch,
}

impl ExternalMode {
    /// `off`, `report` (or empty), `switch`.
    pub fn parse(text: &str) -> MoptResult<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "" | "report" => Ok(Self::Report),
            "switch" => Ok(Self::Switch),
            other => Err(MoptError::config(format!(
                "-stability_external is one of off, report, switch, not '{other}'"
            ))),
        }
    }
}

/// `-calc_opt scf_stability`: the analysis of the solutions of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StabilityMode {
    /// Only with `-stability N` (the default of R and U).
    #[default]
    Off,
    /// The first solution of a run, the table in the notes (the default of RO and G). G goes on
    /// from a stabler solution; its later structures start from the density of the one before,
    /// so that they stay on it.
    First,
    /// Every solution, the table in the notes.
    Report,
    /// Every solution, an internal instability followed.
    Follow,
}

impl StabilityMode {
    /// `off`, `first`, `report`, `follow`.
    pub fn parse(text: &str) -> MoptResult<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "first" => Ok(Self::First),
            "report" => Ok(Self::Report),
            "follow" => Ok(Self::Follow),
            other => Err(MoptError::config(format!(
                "gxtb: scf_stability must be off, first, report, or follow, got '{other}'"
            ))),
        }
    }
}

/// The spin (0 alpha, 1 beta; `None`: a general spinor) and spatial index of every spinor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Label {
    spin: Option<usize>,
    spatial: usize,
}

/// A spinor of the spatial orbital `k` of `c` with spin `spin`, `2n` rows.
fn spinor(c: &Mat<f64>, k: usize, spin: usize) -> Vec<c64> {
    let n = c.nrows();
    (0..2 * n)
        .map(|r| {
            if r / n == spin {
                c64::new(c[(r % n, k)], 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        })
        .collect()
}

/// The G form of a solution: its spinors (occupied first) and their labels.
fn spinor_set(orbitals: &ScfOrbitals) -> MoptResult<(OrbitalSet, Vec<Label>)> {
    let mut occ: Vec<(Vec<c64>, Label)> = Vec::new();
    let mut virt: Vec<(Vec<c64>, Label)> = Vec::new();
    let mut add = |c: &Mat<f64>, k: usize, spin: usize, occupied: bool| {
        let item = (
            spinor(c, k, spin),
            Label {
                spin: Some(spin),
                spatial: k,
            },
        );
        if occupied {
            occ.push(item);
        } else {
            virt.push(item);
        }
    };
    match orbitals {
        ScfOrbitals::Restricted {
            coefficients,
            occupations,
            ..
        } => {
            for spin in 0..2 {
                for (k, &o) in occupations.iter().enumerate() {
                    add(coefficients, k, spin, o > 1.0);
                }
            }
        }
        ScfOrbitals::Unrestricted {
            coefficients,
            occupations,
            ..
        } => {
            for spin in 0..2 {
                for (k, &o) in occupations[spin].iter().enumerate() {
                    add(&coefficients[spin], k, spin, o > 0.5);
                }
            }
        }
        ScfOrbitals::RestrictedOpen {
            coefficients,
            closed,
            open,
            ..
        } => {
            for spin in 0..2 {
                let count = if spin == 0 { closed + open } else { *closed };
                for k in 0..coefficients.ncols() {
                    add(coefficients, k, spin, k < count);
                }
            }
        }
        ScfOrbitals::General {
            coefficients,
            occupations,
            ..
        } => {
            for k in 0..coefficients.ncols() {
                let item = (
                    (0..coefficients.nrows())
                        .map(|r| coefficients[(r, k)])
                        .collect(),
                    Label {
                        spin: None,
                        spatial: k,
                    },
                );
                if occupations[k] > 0.5 {
                    occ.push(item);
                } else {
                    virt.push(item);
                }
            }
        }
    }
    let n_occ = occ.len();
    let all: Vec<(Vec<c64>, Label)> = occ.into_iter().chain(virt).collect();
    let rows = all.first().map_or(0, |(v, _)| v.len());
    let c = Mat::from_fn(rows, all.len(), |i, j| all[j].0[i]);
    let occupations = (0..all.len())
        .map(|j| if j < n_occ { 1.0 } else { 0.0 })
        .collect();
    Ok((
        OrbitalSet::new(c, vec![(0, occupations)]),
        all.into_iter().map(|(_, l)| l).collect(),
    ))
}

/// An orthogonal projector on the amplitudes of a class: kept amplitudes, and pairs `(a, b,
/// sign)` combined into `(v_a + sign v_b)/2 (1, sign)`.
#[derive(Debug, Clone, Default)]
struct ClassProjector {
    kept: Vec<usize>,
    combined: Vec<(usize, usize, f64)>,
}

impl ClassProjector {
    fn apply(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; v.len()];
        for &k in &self.kept {
            out[k] = v[k];
        }
        for &(a, b, sign) in &self.combined {
            let m = 0.5 * (v[a] + sign * v[b]);
            out[a] = m;
            out[b] = sign * m;
        }
        out
    }

    fn dimension(&self) -> usize {
        self.kept.len() + self.combined.len()
    }

    /// The members (for the start vector).
    fn members(&self) -> Vec<usize> {
        let mut m = self.kept.clone();
        m.extend(self.combined.iter().map(|c| c.0));
        m
    }
}

/// The projectors of the classes of `reference` on the G amplitudes of `state` (`labels`
/// of its spinors).
fn class_projectors(
    reference: Reference,
    state: &OrbitalState,
    labels: &[Label],
) -> Vec<(InstabilityClass, ClassProjector)> {
    let pairs = &state.sets[0].pairs;
    let np = pairs.len();
    let spins = |k: usize| {
        let (p, q) = pairs[k];
        (labels[p].spin, labels[q].spin)
    };
    let same = |k: usize| matches!(spins(k), (Some(a), Some(b)) if a == b);
    let flip = |k: usize| matches!(spins(k), (Some(a), Some(b)) if a != b);
    match reference {
        Reference::Generalized => vec![(
            InstabilityClass::General,
            ClassProjector {
                kept: (0..2 * np).collect(),
                combined: Vec::new(),
            },
        )],
        Reference::Restricted => {
            // Singlet and triplet combinations of the alpha and beta pair of the same
            // spatial orbitals, real (x) and imaginary (y) parts.
            let mut index: HashMap<(usize, usize, usize), usize> = HashMap::new();
            for k in 0..np {
                if let (true, (Some(s), _)) = (same(k), spins(k)) {
                    let (p, q) = pairs[k];
                    index.insert((labels[p].spatial, labels[q].spatial, s), k);
                }
            }
            let mut matched: Vec<(usize, usize)> = Vec::new();
            for (&(a, i, s), &k) in &index {
                if s == 0 {
                    if let Some(&kb) = index.get(&(a, i, 1)) {
                        matched.push((k, kb));
                    }
                }
            }
            matched.sort_unstable();
            let combos = |offset: usize, sign: f64| ClassProjector {
                kept: Vec::new(),
                combined: matched
                    .iter()
                    .map(|&(a, b)| (offset + a, offset + b, sign))
                    .collect(),
            };
            let flips: Vec<usize> = (0..np)
                .filter(|&k| flip(k))
                .flat_map(|k| [k, np + k])
                .collect();
            vec![
                (InstabilityClass::RealSinglet, combos(0, 1.0)),
                (InstabilityClass::RealTriplet, combos(0, -1.0)),
                (InstabilityClass::ImaginarySinglet, combos(np, 1.0)),
                (InstabilityClass::ImaginaryTriplet, combos(np, -1.0)),
                (
                    InstabilityClass::SpinFlip,
                    ClassProjector {
                        kept: flips,
                        combined: Vec::new(),
                    },
                ),
            ]
        }
        Reference::Unrestricted | Reference::RestrictedOpen => {
            let same_x: Vec<usize> = (0..np).filter(|&k| same(k)).collect();
            let same_y: Vec<usize> = same_x.iter().map(|k| np + k).collect();
            let flips: Vec<usize> = (0..np)
                .filter(|&k| flip(k))
                .flat_map(|k| [k, np + k])
                .collect();
            vec![
                (
                    InstabilityClass::SpinConservingReal,
                    ClassProjector {
                        kept: same_x,
                        combined: Vec::new(),
                    },
                ),
                (
                    InstabilityClass::SpinConservingImaginary,
                    ClassProjector {
                        kept: same_y,
                        combined: Vec::new(),
                    },
                ),
                (
                    InstabilityClass::SpinFlip,
                    ClassProjector {
                        kept: flips,
                        combined: Vec::new(),
                    },
                ),
            ]
        }
    }
}

/// `(Delta + K) v` at `state` (no projection), counting the products.
fn hessian_times(
    functional: &Functional<'_>,
    state: &OrbitalState,
    v: &[f64],
    count: &AtomicUsize,
) -> MoptResult<Vec<f64>> {
    count.fetch_add(1, Ordering::Relaxed);
    let mut out = state.zeroth_order(v);
    let df = functional.fock_response(&state.density, &state.evaluation, &state.density(v))?;
    for (o, k) in out.iter_mut().zip(state.project(&df)) {
        *o += k;
    }
    Ok(out)
}

/// `v` without the zero modes of `state`.
fn without_zero_modes(state: &OrbitalState, mut v: Vec<f64>) -> Vec<f64> {
    for m in state.zero_modes() {
        let o: f64 = m.iter().zip(&v).map(|(a, b)| a * b).sum();
        for (x, y) in v.iter_mut().zip(m) {
            *x -= o * y;
        }
    }
    v
}

/// The lowest eigenpair of the Hessian of `state` on the class of `projector`.
fn lowest_in_class(
    functional: &Functional<'_>,
    state: &OrbitalState,
    class: InstabilityClass,
    projector: &ClassProjector,
    count: &AtomicUsize,
) -> MoptResult<ClassResult> {
    let n = state.dim();
    let project = |v: &[f64]| without_zero_modes(state, projector.apply(v));
    let empty = ClassResult {
        class,
        lowest: f64::INFINITY,
        mode: Vec::new(),
        dimension: projector.dimension(),
        converged: true,
    };
    if projector.dimension() == 0 {
        return Ok(empty);
    }
    let diagonal = state.diagonal();
    let members = projector.members();
    // The member of the smallest diagonal, with a small deterministic admixture of all.
    let lowest = members
        .iter()
        .copied()
        .min_by(|&a, &b| diagonal[a].total_cmp(&diagonal[b]))
        .unwrap_or(0);
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let raw: Vec<f64> = (0..n)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let noise = (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            f64::from(u8::from(i == lowest)) + 1e-3 * noise
        })
        .collect();
    let start = project(&raw);
    let length: f64 = start.iter().map(|x| x * x).sum::<f64>().sqrt();
    if length < 1e-6 {
        // The class is spanned by zero modes.
        return Ok(empty);
    }
    let mut apply = |v: &Col<f64>| -> MoptResult<Col<f64>> {
        let pv = project(&v.iter().copied().collect::<Vec<_>>());
        let hv = hessian_times(functional, state, &pv, count)?;
        let out = project(&hv);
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
        let c = project(&c);
        Col::from_fn(n, |i| c[i])
    };
    let pair = lowest_eigenpair_preconditioned(
        &mut apply,
        &mut correct,
        &Col::from_fn(n, |i| start[i]),
        &DavidsonSettings {
            max_iterations: 200,
            tolerance: 1e-6,
            max_subspace: 30,
        },
    )?;
    Ok(ClassResult {
        class,
        lowest: pair.value,
        mode: pair.vector.iter().copied().collect(),
        dimension: projector.dimension(),
        converged: pair.converged,
    })
}

/// The G form of `solution` as an orbital state of the G reference, with the labels of its
/// spinors (one Fock build).
pub(crate) fn spinor_state(
    functional: &Functional<'_>,
    solution: &ScfSolution,
) -> MoptResult<(OrbitalState, Vec<(Option<usize>, usize)>)> {
    let (set, labels) = spinor_set(&solution.orbitals)?;
    let sets = vec![set];
    let density = scf::sets_density(Reference::Generalized, &sets)?;
    let evaluation = functional.evaluate(&density)?;
    let metric = scf_metric(&functional.geom.integrals.overlap);
    let state =
        OrbitalState::from_parts(&metric, Reference::Generalized, sets, density, evaluation)?;
    Ok((state, labels.iter().map(|l| (l.spin, l.spatial)).collect()))
}

/// An RO solution as an orbital state of the RO reference, with the projector of its class
/// (all ROKS rotations; one Fock build).
fn roks_state(
    functional: &Functional<'_>,
    solution: &ScfSolution,
) -> MoptResult<(OrbitalState, ClassProjector)> {
    let ScfOrbitals::RestrictedOpen {
        coefficients,
        closed,
        open,
        ..
    } = &solution.orbitals
    else {
        return Err(MoptError::calc(
            "g-xTB stability: an RO solution without RO orbitals".to_string(),
        ));
    };
    let electrons = ElectronCount {
        total: 2 * closed + open,
        unpaired: *open,
    };
    let state = OrbitalState::new(
        &GxtbModel::new(*functional),
        Reference::RestrictedOpen,
        vec![scf::ro_set(coefficients, electrons)],
    )?;
    let projector = ClassProjector {
        kept: (0..state.dim()).collect(),
        combined: Vec::new(),
    };
    Ok((state, projector))
}

/// The stability analysis of `solution` (module documentation): the internal class, and the
/// external classes unless `external` is false.
///
/// Tests: the classes decouple at converged R and U states; every class's eigenvalue equals
/// the lowest eigenvalue of the energy's second derivatives along the rotations of the class
/// by differences; the known cases (stretched H2, singlet O2, the triangles, FeCl2 and CuCl2,
/// water and benzene).
pub fn analyze(
    functional: &Functional<'_>,
    solution: &ScfSolution,
    external: bool,
) -> MoptResult<StabilityAnalysis> {
    let reference = solution.reference;
    let count = AtomicUsize::new(0);
    let mut fock_builds = 0;
    let mut classes = Vec::new();
    let mut external_gradient = None;
    if reference == Reference::RestrictedOpen {
        // The internal class in the ROKS space.
        let (ro, projector) = roks_state(functional, solution)?;
        fock_builds += 1;
        classes.push(lowest_in_class(
            functional,
            &ro,
            InstabilityClass::RoInternal,
            &projector,
            &count,
        )?);
    }
    let analyse_g = reference != Reference::RestrictedOpen || external;
    if analyse_g {
        let (state, raw_labels) = spinor_state(functional, solution)?;
        fock_builds += 1;
        let labels: Vec<Label> = raw_labels
            .iter()
            .map(|&(spin, spatial)| Label { spin, spatial })
            .collect();
        let mut projectors = class_projectors(reference, &state, &labels);
        if reference == Reference::RestrictedOpen {
            let g = state.gradient();
            if let Some((_, p)) = projectors
                .iter()
                .find(|(c, _)| *c == InstabilityClass::SpinConservingReal)
            {
                let pg = p.apply(&g);
                external_gradient = Some(pg.iter().fold(0.0_f64, |m, v| m.max(v.abs())));
            }
        }
        if !external {
            projectors.retain(|(c, _)| c.internal(reference));
        }
        for (class, projector) in &projectors {
            classes.push(lowest_in_class(
                functional, &state, *class, projector, &count,
            )?);
        }
    }
    Ok(StabilityAnalysis {
        reference,
        classes,
        fock_builds,
        hessian_products: count.load(Ordering::Relaxed),
        external_gradient,
    })
}

/// The largest number of times the SCF goes on from a stabler solution for one structure (that
/// of `mopt_rs.calculators.pyscf_stability`).
pub const ROUNDS: usize = 5;

/// A solution is lower than another one by more than this (Hartree; the mixer's solutions at
/// the default accuracy are above their stationary value by about this much).
const LOWER: f64 = 1e-8;

/// What [`stabilize`] ends with.
#[derive(Debug, Clone, PartialEq)]
pub struct Stabilized {
    /// The solution to go on with (its reference may be another one).
    pub solution: ScfSolution,
    /// What to say in the notes of the run (nothing for a stable solution that is not listed).
    pub lines: Vec<String>,
    /// Whether the solution is another one than that handed in.
    pub changed: bool,
    /// The reference a `switch` went on with, for the rest of the run.
    pub switched: Option<Reference>,
}

/// The second-order SCF of `reference` from `solution`, its instabilities followed and a U
/// singlet free to break its symmetry.
fn go_on(
    functional: &Functional<'_>,
    reference: Reference,
    electrons: ElectronCount,
    settings: &ScfSettings,
    solution: &ScfSolution,
) -> MoptResult<ScfSolution> {
    let kind = match reference {
        Reference::Restricted => DensityKind::Restricted,
        Reference::Unrestricted | Reference::RestrictedOpen => DensityKind::Collinear,
        Reference::Generalized => DensityKind::General,
    };
    let density = solution.density.widened(kind).ok_or_else(|| {
        MoptError::calc(format!(
            "g-xTB stability: the {} density is no start for {}",
            solution.reference.letter(),
            reference.letter()
        ))
    })?;
    electrons.check(reference, functional.geom.n_ao())?;
    scf::solve(
        functional,
        reference,
        electrons,
        &ScfSettings {
            algorithm: ScfAlgorithm::SecondOrder,
            temperature: 0.0,
            ..*settings
        },
        Guess::Previous(ScfState {
            reference,
            density,
            shell_charges: solution.evaluation.populations.shell_charges.clone(),
        }),
        true,
    )
}

/// Test `solution` and go on to a stabler one where it is unstable, testing again what it goes
/// on with (at most [`ROUNDS`] times): an internal instability is followed with `follow` (and
/// said without); an external one is named with `ExternalMode::Report`, and with
/// `ExternalMode::Switch` the SCF goes on with the reference it leads to
/// ([`StabilityAnalysis::switch_class`]), the classes mopt-rs has no reference for being named.
/// `listed`: the table of every analysis is said. A solution with a Fermi smearing has no
/// integer occupations to rotate and is not tested.
pub fn stabilize(
    functional: &Functional<'_>,
    electrons: ElectronCount,
    settings: &ScfSettings,
    solution: ScfSolution,
    external: ExternalMode,
    follow: bool,
    listed: bool,
) -> MoptResult<Stabilized> {
    let start = solution.energies.total();
    let mut out = Stabilized {
        solution,
        lines: Vec::new(),
        changed: false,
        switched: None,
    };
    if settings.temperature > 0.0 {
        out.lines.push(
            "SCF stability: not tested (etemp > 0: the rotations are those of integer \
             occupations)"
                .to_string(),
        );
        return Ok(out);
    }
    let mut followable = follow;
    let mut tested = false;
    for _ in 0..ROUNDS {
        let reference = out.solution.reference;
        let letter = reference.letter();
        let before = out.solution.energies.total();
        let analysis = analyze(functional, &out.solution, external != ExternalMode::Off)?;
        if listed {
            out.lines.push(analysis.table());
        }
        if let Some(c) = analysis.internal_instability() {
            let what = format!(
                "SCF stability: the {letter} solution is unstable within its kind ({}, {:+.3e} \
                 Eh)",
                c.class.name(reference),
                c.lowest
            );
            if !follow {
                out.lines.push(format!(
                    "{what}; it is kept (-stability N or scf_stability=follow go on from it)"
                ));
            } else if followable {
                let next = go_on(functional, reference, electrons, settings, &out.solution)?;
                let after = next.energies.total();
                if after < before - LOWER {
                    out.lines.push(format!(
                        "{what}; the SCF went on along the unstable rotation ({before:.10} -> \
                         {after:.10} Hartree; {})",
                        next.report.line(reference)
                    ));
                    out.solution = next;
                    out.changed = true;
                    continue;
                }
                followable = false;
                out.lines.push(format!(
                    "{what}; no lower solution was found along it, the solution is kept"
                ));
            }
        }
        let switch = match external {
            ExternalMode::Switch => analysis.switch_class(),
            ExternalMode::Off | ExternalMode::Report => None,
        };
        if let Some((c, target)) =
            switch.and_then(|c| c.class.target(reference).map(|target| (c, target)))
        {
            let what = format!(
                "SCF stability: the {letter} solution was unstable {} ({}, {:+.3e} Eh)",
                c.class.leads_to(reference),
                c.class.name(reference),
                c.lowest
            );
            let next = go_on(functional, target, electrons, settings, &out.solution)?;
            let after = next.energies.total();
            if after < before - LOWER {
                out.lines.push(format!(
                    "{what}; the run goes on with {} ({before:.10} -> {after:.10} Hartree; {}){}",
                    target.letter(),
                    next.report.line(target),
                    if target == Reference::Generalized {
                        "; G keeps no multiplicity, see the magnetization"
                    } else {
                        ""
                    }
                ));
                out.solution = next;
                out.changed = true;
                out.switched = Some(target);
                continue;
            }
            out.lines.push(format!(
                "{what}; no lower {} solution was found, the kind is kept",
                target.letter()
            ));
        } else if external != ExternalMode::Off {
            for c in analysis.external_instabilities() {
                let way = match c.class.target(reference) {
                    Some(target) => format!(
                        "the kind is kept (-stability_external switch goes on with {})",
                        target.letter()
                    ),
                    None => "the kind is kept".to_string(),
                };
                out.lines.push(format!(
                    "SCF stability: the {letter} solution is unstable {} ({}, {:+.3e} Eh); {way}",
                    c.class.leads_to(reference),
                    c.class.name(reference),
                    c.lowest
                ));
            }
        }
        tested = true;
        break;
    }
    if !tested {
        out.lines.push(format!(
            "SCF stability: the SCF went on {ROUNDS} times; the last solution was not tested again"
        ));
    }
    if out.changed {
        out.lines.push(format!(
            "SCF stability: {start:.10} -> {:.10} Hartree; the evaluation is that of the stabler \
             solution",
            out.solution.energies.total()
        ));
    }
    Ok(out)
}

/// The class projector of `class` on the G form of `solution` (tests and diagnostics): the
/// state, and the projector as a function.
#[cfg(test)]
fn class_space(
    functional: &Functional<'_>,
    solution: &ScfSolution,
    class: InstabilityClass,
) -> (OrbitalState, ClassProjector) {
    if class == InstabilityClass::RoInternal {
        return roks_state(functional, solution).unwrap();
    }
    let (state, raw) = spinor_state(functional, solution).unwrap();
    let labels: Vec<Label> = raw
        .iter()
        .map(|&(spin, spatial)| Label { spin, spatial })
        .collect();
    let p = class_projectors(solution.reference, &state, &labels)
        .into_iter()
        .find(|(c, _)| *c == class)
        .map(|(_, p)| p)
        .unwrap();
    (state, p)
}

/// Whether `density` is collinear along `z` and real (the forms the classes assume).
#[cfg(test)]
fn is_real_collinear(density: &SpinDensity) -> bool {
    match density {
        SpinDensity::Restricted(_) | SpinDensity::Collinear { .. } => true,
        SpinDensity::General { aa, ab, bb } => {
            let small = |m: &Mat<c64>, im_only: bool| {
                (0..m.nrows()).all(|i| {
                    (0..m.ncols()).all(|j| {
                        if im_only {
                            m[(i, j)].im.abs() < 1e-12
                        } else {
                            m[(i, j)].norm() < 1e-12
                        }
                    })
                })
            };
            small(ab, false) && small(aa, true) && small(bb, true)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::super::density::tests::Rng;
    use super::super::functional::tests::layer_of;
    use super::super::scf::gates::{geometry_of, golden, run, seed_of, tight};
    use super::*;
    use crate::core_infra::json::JsonValue;

    /// The SCF of a structure with its geometry layer kept (the analysis needs it).
    struct Case {
        numbers: Vec<u8>,
        coords: Vec<[f64; 3]>,
        charge: i32,
        multiplicity: u32,
    }

    impl Case {
        fn new(numbers: &[u8], coords: &[[f64; 3]], charge: i32, multiplicity: u32) -> Self {
            Self {
                numbers: numbers.to_vec(),
                coords: coords.to_vec(),
                charge,
                multiplicity,
            }
        }

        fn solve(&self, reference: Reference, settings: &ScfSettings) -> ScfSolution {
            run(
                &self.numbers,
                &self.coords,
                self.charge,
                self.multiplicity,
                reference,
                settings,
                None,
                false,
            )
            .unwrap()
        }

        fn with<T>(&self, f: impl FnOnce(&Functional<'_>) -> T) -> T {
            let layer = layer_of(&self.numbers, &self.coords, self.charge, self.multiplicity);
            f(&Functional { geom: &layer })
        }

        fn analyze(&self, solution: &ScfSolution) -> StabilityAnalysis {
            self.with(|f| analyze(f, solution, true).unwrap())
        }

        fn electrons(&self, f: &Functional<'_>) -> ElectronCount {
            ElectronCount::of_structure(
                super::super::integrals::tests::params(),
                &f.geom.layout,
                crate::domain::SpinCharge {
                    charge: self.charge,
                    multiplicity: self.multiplicity,
                },
            )
            .unwrap()
        }

        /// [`stabilize`] of `solution`.
        fn stabilize(
            &self,
            solution: ScfSolution,
            external: ExternalMode,
            follow: bool,
            listed: bool,
        ) -> Stabilized {
            self.with(|f| {
                stabilize(
                    f,
                    self.electrons(f),
                    &tight(ScfAlgorithm::Auto),
                    solution,
                    external,
                    follow,
                    listed,
                )
                .unwrap()
            })
        }
    }

    fn h2(r: f64) -> Case {
        Case::new(&[1, 1], &[[0.0, 0.0, 0.0], [0.0, 0.0, r]], 0, 1)
    }

    fn named(file: &str, key: &str, name: &str) -> (Vec<u8>, Vec<[f64; 3]>, JsonValue) {
        let doc = golden(file);
        let c = doc
            .get(key)
            .and_then(JsonValue::as_array)
            .unwrap()
            .iter()
            .find(|c| c.get("name").and_then(JsonValue::as_str) == Some(name))
            .unwrap()
            .clone();
        let (n, x) = geometry_of(&c);
        (n, x, c)
    }

    fn number(v: &JsonValue, key: &str) -> f64 {
        v.get(key).and_then(JsonValue::as_f64).unwrap()
    }

    /// A molecule of the official set with its record.
    fn official(name: &str) -> (Case, JsonValue) {
        let doc = golden("official");
        let e = doc
            .get("entries")
            .and_then(JsonValue::as_array)
            .unwrap()
            .iter()
            .find(|e| e.get("name").and_then(JsonValue::as_str) == Some(name))
            .unwrap()
            .clone();
        let (n, x) = geometry_of(&e);
        let m = number(&e, "unpaired_electrons") as u32 + 1;
        (Case::new(&n, &x, number(&e, "charge") as i32, m), e)
    }

    /// The second derivative of the energy along `exp(t kappa)` at `state` (Richardson
    /// extrapolation of the central differences with `h` and `2h`).
    fn curvature(functional: &Functional<'_>, state: &OrbitalState, kappa: &[f64], h: f64) -> f64 {
        let energy = |t: f64| along(functional, state, kappa, t);
        let e0 = energy(0.0);
        let second = |h: f64| (energy(h) - 2.0 * e0 + energy(-h)) / (h * h);
        (4.0 * second(h) - second(2.0 * h)) / 3.0
    }

    /// The energy after the rotation `exp(t kappa)` of `state`.
    fn along(functional: &Functional<'_>, state: &OrbitalState, kappa: &[f64], t: f64) -> f64 {
        let k: Vec<f64> = kappa.iter().map(|v| t * v).collect();
        OrbitalState::new(
            &GxtbModel::new(*functional),
            state.reference,
            state.rotate_sets(&k).unwrap(),
        )
        .unwrap()
        .energy()
    }

    /// `stabilize` with the given external mode, internal instabilities followed.
    fn followed(case: &Case, solution: ScfSolution, external: ExternalMode) -> Stabilized {
        case.stabilize(solution, external, true, false)
    }

    /// At converged R, U and RO states the Hessian has no element between two classes (1e-9),
    /// the classes exhaust the G rotations (their dimensions and the lowest eigenvalue), and
    /// the R spin-flip class is degenerate with the lower of the two triplet classes.
    #[test]
    fn the_classes_decouple_at_real_collinear_states() {
        let mut rng = Rng(0x0c1a_55e5);
        let mut cases: Vec<(Case, Reference)> = Vec::new();
        for name in ["H2O", "HCN", "Ni(CO)4"] {
            let (n, x, _) = named("intermediates", "cases", name);
            cases.push((Case::new(&n, &x, 0, 1), Reference::Restricted));
        }
        for name in ["O2", "OH", "CH3"] {
            let (n, x, c) = named("intermediates", "open_shell_cases", name);
            let m = number(&c, "uhf") as u32 + 1;
            cases.push((Case::new(&n, &x, 0, m), Reference::Unrestricted));
        }
        for name in ["A026_FeCl2", "A029_CuCl2"] {
            cases.push((official(name).0, Reference::Unrestricted));
        }
        for name in ["CH2_triplet", "OH", "NO"] {
            let (n, x, c) = named("RO", "cases", name);
            let m = number(&c, "multiplicity") as u32;
            cases.push((Case::new(&n, &x, 0, m), Reference::RestrictedOpen));
        }
        let mut worst = 0.0_f64;
        for (case, reference) in &cases {
            let s = case.solve(*reference, &tight(ScfAlgorithm::Auto));
            case.with(|f| {
                let (state, raw) = spinor_state(f, &s).unwrap();
                let labels: Vec<Label> = raw
                    .iter()
                    .map(|&(spin, spatial)| Label { spin, spatial })
                    .collect();
                let projectors = class_projectors(*reference, &state, &labels);
                let count = AtomicUsize::new(0);
                // The classes exhaust the space: their dimensions and their lowest eigenvalue.
                let total: usize = projectors.iter().map(|(_, p)| p.dimension()).sum();
                assert_eq!(total, state.dim());
                let whole = class_projectors(Reference::Generalized, &state, &labels);
                let lowest =
                    lowest_in_class(f, &state, InstabilityClass::General, &whole[0].1, &count)
                        .unwrap()
                        .lowest;
                let of_classes = analyze(f, &s, true)
                    .unwrap()
                    .classes
                    .iter()
                    .filter(|c| c.class != InstabilityClass::RoInternal)
                    .fold(f64::INFINITY, |m, c| m.min(c.lowest));
                println!("{reference:?}: whole space {lowest:+.6e}, classes {of_classes:+.6e}");
                assert!((lowest - of_classes).abs() < 1e-6, "{lowest} {of_classes}");
                let random = |p: &ClassProjector, rng: &mut Rng| {
                    let v: Vec<f64> = (0..state.dim()).map(|_| rng.next()).collect();
                    let v = without_zero_modes(&state, p.apply(&v));
                    let l: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                    v.iter().map(|x| x / l.max(1e-300)).collect::<Vec<_>>()
                };
                for (i, (ci, pi)) in projectors.iter().enumerate() {
                    if pi.dimension() == 0 {
                        continue;
                    }
                    let vi = random(pi, &mut rng);
                    let hv = hessian_times(f, &state, &vi, &count).unwrap();
                    let scale = hv.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
                    for (j, (cj, pj)) in projectors.iter().enumerate() {
                        if i == j || pj.dimension() == 0 {
                            continue;
                        }
                        let vj = random(pj, &mut rng);
                        let e: f64 = vj.iter().zip(&hv).map(|(a, b)| a * b).sum();
                        println!("{reference:?} {ci:?} x {cj:?}: {e:.1e}");
                        worst = worst.max(e.abs() / scale);
                    }
                }
            });
            if *reference == Reference::Restricted {
                let a = case.analyze(&s);
                let flip = a.lowest(InstabilityClass::SpinFlip).unwrap();
                let triplet = a
                    .lowest(InstabilityClass::RealTriplet)
                    .unwrap()
                    .min(a.lowest(InstabilityClass::ImaginaryTriplet).unwrap());
                println!("{}", a.table());
                assert!((flip - triplet).abs() < 1e-6, "{flip} {triplet}");
            }
        }
        println!("largest coupling {worst:.1e}");
        assert!(worst <= 1e-9, "{worst:e}");
    }

    /// The lowest eigenvalue of every class equals that of the energy's second derivatives
    /// along the rotations of the class, built by differences of the energy (1e-6).
    #[test]
    fn every_class_agrees_with_the_hessian_by_differences() {
        let of = |file: &str, key: &str, name: &str, multiplicity: u32| {
            let (n, x, _) = named(file, key, name);
            Case::new(&n, &x, 0, multiplicity)
        };
        // The U singlet of stretched H2 is the broken-symmetry one (with zero modes); the RO
        // ones are no stationary points of the spaces of their external classes; the G one is
        // the 120-degree state of the H3 triangle (with three zero modes).
        let cases = [
            (h2(1.4), Reference::Restricted),
            (h2(3.6), Reference::Restricted),
            (
                of("intermediates", "cases", "H2O", 1),
                Reference::Restricted,
            ),
            (of("U", "cases", "OH", 2), Reference::Unrestricted),
            (of("U", "cases", "O2_triplet", 3), Reference::Unrestricted),
            (h2(3.6), Reference::Unrestricted),
            (of("RO", "cases", "OH", 2), Reference::RestrictedOpen),
            (
                of("RO", "cases", "CH2_triplet", 3),
                Reference::RestrictedOpen,
            ),
            (
                of("G", "cases", "H3_triangle_120", 4),
                Reference::Generalized,
            ),
        ];
        let mut worst = 0.0_f64;
        for (case, reference) in &cases {
            let generalized = *reference == Reference::Generalized;
            let s = run(
                &case.numbers,
                &case.coords,
                case.charge,
                case.multiplicity,
                *reference,
                &ScfSettings {
                    accuracy: 1e-7,
                    ..tight(match reference {
                        Reference::Restricted | Reference::Unrestricted => ScfAlgorithm::Diis,
                        _ => ScfAlgorithm::Auto,
                    })
                },
                generalized.then(|| seed_of("H3_triangle_120", 3)),
                *reference == Reference::Unrestricted && case.multiplicity == 1,
            )
            .unwrap();
            let a = case.analyze(&s);
            println!("{}", a.table());
            for c in &a.classes {
                if c.lowest.is_infinite() {
                    continue;
                }
                case.with(|f| {
                    let (state, p) = class_space(f, &s, c.class);
                    // An orthonormal basis of the class (zero modes removed).
                    let n = state.dim();
                    let mut basis: Vec<Vec<f64>> = Vec::new();
                    for k in 0..n {
                        let mut e = vec![0.0; n];
                        e[k] = 1.0;
                        let mut v = without_zero_modes(&state, p.apply(&e));
                        for _ in 0..2 {
                            for b in &basis {
                                let o: f64 = b.iter().zip(&v).map(|(x, y)| x * y).sum();
                                for (x, y) in v.iter_mut().zip(b) {
                                    *x -= o * y;
                                }
                            }
                        }
                        let l: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                        if l > 1e-8 {
                            basis.push(v.iter().map(|x| x / l).collect());
                        }
                    }
                    // Second derivatives along the basis and its pair sums (polarization:
                    // H_ij = (D(i+j) - D(i) - D(j))/2), extrapolated in the step.
                    let h = 5e-3;
                    let d = basis.len();
                    let diagonal: Vec<f64> =
                        basis.iter().map(|b| curvature(f, &state, b, h)).collect();
                    let mut hm = Mat::<f64>::zeros(d, d);
                    for i in 0..d {
                        hm[(i, i)] = diagonal[i];
                        for j in 0..i {
                            let sum: Vec<f64> = (0..n).map(|m| basis[i][m] + basis[j][m]).collect();
                            let v =
                                0.5 * (curvature(f, &state, &sum, h) - diagonal[i] - diagonal[j]);
                            hm[(i, j)] = v;
                            hm[(j, i)] = v;
                        }
                    }
                    let (w, _) = crate::math::linalg::symmetric_eigen(&hm).unwrap();
                    let dev = (w[0] - c.lowest).abs();
                    println!(
                        "  {:?} ({d} rotations): Davidson {:+.8e}, differences {:+.8e} ({dev:.1e})",
                        c.class, c.lowest, w[0]
                    );
                    worst = worst.max(dev);
                });
            }
        }
        println!("largest deviation {worst:.1e}");
        assert!(worst <= 1e-6, "{worst:e}");
    }

    /// Stretched H2: no instability at 1.4 Bohr, a real triplet one beyond the Coulson-Fischer
    /// point; the U solution it leads to is the broken-symmetry one, stable inside U.
    #[test]
    fn stretched_h2_has_a_triplet_instability_beyond_the_coulson_fischer_point() {
        let mut onset = None;
        let check = |case: &Case| -> f64 {
            let s = case.solve(Reference::Restricted, &tight(ScfAlgorithm::Auto));
            let a = case.analyze(&s);
            let t = a.lowest(InstabilityClass::RealTriplet).unwrap();
            let er = s.energies.total();
            if t > STABILITY_TOLERANCE {
                assert!(
                    a.classes.iter().all(|c| c.lowest > STABILITY_TOLERANCE),
                    "{}",
                    a.table()
                );
                let out = followed(case, s, ExternalMode::Switch);
                assert!(!out.changed && out.lines.is_empty());
            } else {
                assert_eq!(
                    a.switch_target(),
                    Some(Reference::Unrestricted),
                    "{}",
                    a.table()
                );
                let out = followed(case, s, ExternalMode::Switch);
                println!("{}", out.lines.join("\n"));
                assert_eq!(out.switched, Some(Reference::Unrestricted));
                let eu = out.solution.energies.total();
                let au = case.analyze(&out.solution);
                println!("  U {eu:.10} (R {er:.10})\n{}", au.table());
                assert!(eu < er && !au.internal_unstable());
                assert!(au.external_instabilities().is_empty());
                // The broken-symmetry solution; without it a U singlet stays restricted.
                let u = |broken: bool| {
                    run(
                        &case.numbers,
                        &case.coords,
                        0,
                        1,
                        Reference::Unrestricted,
                        &tight(ScfAlgorithm::Auto),
                        None,
                        broken,
                    )
                    .unwrap()
                    .energies
                    .total()
                };
                let (bs, plain) = (u(true), u(false));
                println!("  broken-symmetry start {bs:.10}, without {plain:.10}");
                assert!((eu - bs).abs() < 1e-8, "{eu} {bs}");
                assert!((er - plain).abs() < 1e-8, "{er} {plain}");
            }
            t
        };
        for r in [1.4, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.5, 4.5] {
            let t = check(&h2(r));
            println!("H2 {r} Bohr: real triplet {t:+.5e}");
            if t < -STABILITY_TOLERANCE && onset.is_none() {
                onset = Some(r);
            }
        }
        println!("Coulson-Fischer point: the first unstable distance is {onset:?} Bohr");
        assert_eq!(onset, Some(2.8));
        // The U singlet of gxtb-rs, which stayed restricted (its energy is the R energy here).
        let (n, x, c) = named("U", "cases", "H2_stretched_bs");
        println!("H2_stretched_bs of gxtb-rs {:.10}", number(&c, "energy"));
        assert!(check(&Case::new(&n, &x, 0, 1)) < -STABILITY_TOLERANCE);
    }

    /// O2 as a closed-shell singlet (`pi*_x` doubly occupied). In Hartree-Fock its triplet
    /// rotation `pi*_x -> pi*_y` (the alpha and the beta orbital turned apart about the axis)
    /// lowers the energy, two electrons of different shape repelling each other less (`J_xy =
    /// J_xx - 2 K_xy`). The Coulomb terms of g-xTB know the populations of the shells, which
    /// the rotation does not change, its exchange is a sum over the two spins, each of which
    /// is only turned, and the shell magnetizations stay zero; only the interatomic multipole
    /// terms answer. The class is therefore stable at the equilibrium distance, by 1.5e-4 Eh
    /// (confirmed by differences of the energy; `pi*_x(alpha) pi*_y(beta)` lies 3.7e-5 Eh
    /// higher), and the real singlet class has the zero mode of the turned `pi*` shell. The
    /// triplet instability (of the sigma and pi bonds) is there when the bond is stretched.
    #[test]
    fn closed_shell_o2_has_a_triplet_instability_when_stretched() {
        let (n, x, _) = named("U", "cases", "O2_triplet");
        let case = Case::new(&n, &x, 0, 1);
        let s = case.solve(Reference::Restricted, &tight(ScfAlgorithm::Auto));
        let a = case.analyze(&s);
        println!("{}", a.table());
        let triplet = a.lowest(InstabilityClass::RealTriplet).unwrap();
        case.with(|f| {
            let (state, _) = class_space(f, &s, InstabilityClass::RealTriplet);
            let mode = &a
                .classes
                .iter()
                .find(|c| c.class == InstabilityClass::RealTriplet)
                .unwrap()
                .mode;
            let differences = curvature(f, &state, mode, 5e-3);
            println!(
                "real triplet {triplet:+.8e}, along its mode by differences {differences:+.8e}"
            );
            assert!((triplet - differences).abs() < 1e-6);
            // pi*_x^2 -> pi*_x(alpha) pi*_y(beta): the whole rotation by 45 degrees.
            for t in [0.2, 0.4, 0.6, std::f64::consts::FRAC_PI_4 * 2.0_f64.sqrt()] {
                println!(
                    "  t = {t:.3}: {:+.6e} Eh",
                    along(f, &state, mode, t) - state.energy()
                );
            }
        });
        assert!(triplet > STABILITY_TOLERANCE);
        assert!(a.lowest(InstabilityClass::RealSinglet).unwrap().abs() < 1e-8);
        let mut unstable = Vec::new();
        for factor in [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5] {
            let stretched: Vec<[f64; 3]> = vec![
                x[0],
                std::array::from_fn(|k| x[0][k] + factor * (x[1][k] - x[0][k])),
            ];
            let case = Case::new(&n, &stretched, 0, 1);
            let s = case.solve(Reference::Restricted, &tight(ScfAlgorithm::SecondOrder));
            let a = case.analyze(&s);
            let t = a.lowest(InstabilityClass::RealTriplet).unwrap();
            println!(
                "O2 x {factor}: R {:.8}, real triplet {t:+.5e}, real singlet {:+.3e}, imaginary \
                 {:+.3e}",
                s.energies.total(),
                a.lowest(InstabilityClass::RealSinglet).unwrap(),
                a.lowest(InstabilityClass::ImaginarySinglet).unwrap()
            );
            if t < -STABILITY_TOLERANCE {
                assert_eq!(a.switch_target(), Some(Reference::Unrestricted));
                let er = s.energies.total();
                let out = followed(&case, s, ExternalMode::Switch);
                println!("{}", out.lines.join("\n"));
                assert!(out.solution.energies.total() < er - 1e-8);
                assert!(!case.analyze(&out.solution).internal_unstable());
                unstable.push(factor);
            }
        }
        assert!(
            !unstable.contains(&1.0) && unstable.contains(&1.4),
            "{unstable:?}"
        );
    }

    /// The energy of the G solution of a record of `gxtb_G.json` from its spin texture.
    fn texture_energy(name: &str) -> f64 {
        let (n, x, c) = named("G", "cases", name);
        run(
            &n,
            &x,
            number(&c, "charge") as i32,
            number(&c, "multiplicity") as u32,
            Reference::Generalized,
            &tight(ScfAlgorithm::Auto),
            Some(seed_of(name, n.len())),
            false,
        )
        .unwrap()
        .energies
        .total()
    }

    /// The frustrated triangles: the U states (quartet and doublet) have a spin-flip
    /// instability; G from them reaches the energy of the 120-degree texture (that of
    /// `gxtb_G.json` or lower).
    #[test]
    fn the_triangles_have_a_spin_flip_instability_towards_the_120_degree_state() {
        for name in ["H3_triangle_120", "Li3_triangle_120"] {
            let (n, x, c) = named("G", "cases", name);
            let golden_g = number(&c, "energy");
            let of_texture = texture_energy(name);
            // The quartet of the seed and the doublet (the frustrated collinear state).
            for m in [number(&c, "multiplicity") as u32, 2] {
                let case = Case::new(&n, &x, 0, m);
                let u = case.solve(Reference::Unrestricted, &tight(ScfAlgorithm::Auto));
                let eu = u.energies.total();
                let a = case.analyze(&u);
                println!("{name} U, multiplicity {m}:\n{}", a.table());
                assert!(a.lowest(InstabilityClass::SpinFlip).unwrap() < -STABILITY_TOLERANCE);
                assert_eq!(a.switch_target(), Some(Reference::Generalized));
                let out = followed(&case, u, ExternalMode::Switch);
                println!("{}", out.lines.join("\n"));
                let g = out.solution;
                let eg = g.energies.total();
                println!(
                    "  G {eg:.10} (from the texture {of_texture:.10}, gxtb_G.json \
                     {golden_g:.10}, U {eu:.10})"
                );
                assert_eq!(g.reference, Reference::Generalized);
                assert!((eg - of_texture).abs() < 1e-8);
                let ag = case.analyze(&g);
                println!("{}", ag.table());
                assert!(!ag.internal_unstable() && !is_real_collinear(&g.density));
            }
        }
    }

    /// FeCl2 and CuCl2 of the official set: the program's U solutions have an internal
    /// instability; following it reaches the lower states found with `scf=second_order`,
    /// internally stable.
    #[test]
    fn the_official_fecl2_and_cucl2_solutions_are_internally_unstable() {
        for (name, gain) in [("A026_FeCl2", 1.0e-2), ("A029_CuCl2", 5.0e-4)] {
            let (case, e) = official(name);
            let u = case.solve(Reference::Unrestricted, &tight(ScfAlgorithm::Auto));
            let eu = u.energies.total();
            let a = case.analyze(&u);
            println!(
                "{name} ({eu:.10}, official {:.10}):\n{}",
                number(&e, "total_energy"),
                a.table()
            );
            assert!(a.internal_unstable());
            // Nothing is followed on report alone.
            let kept = case.stabilize(u.clone(), ExternalMode::Report, false, true);
            assert!(!kept.changed);
            assert!(kept.lines.iter().any(|l| l.contains("it is kept")));
            let out = followed(&case, u, ExternalMode::Report);
            println!("{}", out.lines.join("\n"));
            let af = case.analyze(&out.solution);
            println!(
                "{name} followed: {:.10}\n{}",
                out.solution.energies.total(),
                af.table()
            );
            assert!(out.changed && out.switched.is_none());
            assert!(out.solution.energies.total() < eu - gain);
            assert!(!af.internal_unstable());
        }
    }

    /// Stable closed shells: water and benzene, every class positive.
    #[test]
    fn water_and_benzene_are_stable_in_every_class() {
        for name in ["H2O", "benzene"] {
            let (n, x, _) = named("intermediates", "cases", name);
            let case = Case::new(&n, &x, 0, 1);
            let s = case.solve(Reference::Restricted, &tight(ScfAlgorithm::Auto));
            let a = case.analyze(&s);
            println!("{name}:\n{}", a.table());
            assert!(a.classes.iter().all(|c| c.lowest > STABILITY_TOLERANCE));
            assert_eq!(a.classes.len(), 5);
        }
    }

    /// The unstable imaginary (complex) classes of an analysis.
    fn complex_instabilities(a: &StabilityAnalysis) -> Vec<String> {
        a.classes
            .iter()
            .filter(|c| {
                matches!(
                    c.class,
                    InstabilityClass::ImaginarySinglet
                        | InstabilityClass::ImaginaryTriplet
                        | InstabilityClass::SpinConservingImaginary
                ) && c.lowest < -STABILITY_TOLERANCE
            })
            .map(|c| format!("{:?} {:+.4e}", c.class, c.lowest))
            .collect()
    }

    /// The vertical triplet of water: a real U solution that is stable within U and unstable
    /// in the imaginary rotations. The eigenvalue is the curvature by differences of the
    /// energy; the analysis names the class and says that mopt-rs has no complex U. Downhill
    /// through the complex determinants the energy falls by 1.7e-2 Eh to a solution whose
    /// density is real again: another real U solution, to which the real rotations have a
    /// barrier (a rotation `phi_i -> cos t phi_i + sin t phi_a` adds `sin 2t phi_i phi_a` to
    /// the density, the imaginary one `cos t phi_i + i sin t phi_a` does not).
    #[test]
    fn the_water_triplet_has_an_imaginary_instability() {
        let doc = golden("charge_multiplicity");
        let (n, x) = geometry_of(doc.get("geometries").unwrap().get("H2O").unwrap());
        let case = Case::new(&n, &x, 0, 3);
        let u = case.solve(Reference::Unrestricted, &tight(ScfAlgorithm::SecondOrder));
        let a = case.analyze(&u);
        println!("{}", a.table());
        assert!(!a.internal_unstable());
        let c = a
            .classes
            .iter()
            .find(|c| c.class == InstabilityClass::SpinConservingImaginary)
            .unwrap();
        assert!(c.lowest < -1e-2);
        assert!(a.external_instabilities().iter().any(|c| c
            .class
            .target(Reference::Unrestricted)
            .is_none()
            && c.class
                .leads_to(Reference::Unrestricted)
                .contains("no complex R or U")));
        case.with(|f| {
            let (state, _) = class_space(f, &u, c.class);
            let differences = curvature(f, &state, &c.mode, 5e-3);
            println!(
                "curvature {:+.8e}, by differences {differences:+.8e}",
                c.lowest
            );
            assert!((differences - c.lowest).abs() < 1e-6);
            let e0 = state.energy();
            assert!((e0 - u.energies.total()).abs() < 1e-9);
            // Downhill in the complex collinear space: preconditioned steepest descent in the
            // spin-conserving amplitudes, real and imaginary (they keep the spinors pure, so
            // that the labels and the projector stay valid; the G methods would leave the
            // triplet for the singlet through the spin flips).
            let labels: Vec<Label> = spinor_state(f, &u)
                .unwrap()
                .1
                .iter()
                .map(|&(spin, spatial)| Label { spin, spatial })
                .collect();
            let conserving = ClassProjector {
                kept: class_projectors(Reference::Unrestricted, &state, &labels)
                    .into_iter()
                    .filter(|(class, _)| *class != InstabilityClass::SpinFlip)
                    .flat_map(|(_, p)| p.kept)
                    .collect(),
                combined: Vec::new(),
            };
            let model = GxtbModel::new(*f);
            let rotated = |s: &OrbitalState, kappa: &[f64]| {
                OrbitalState::new(
                    &model,
                    Reference::Generalized,
                    s.rotate_sets(kappa).unwrap(),
                )
                .unwrap()
            };
            let kappa: Vec<f64> = c.mode.iter().map(|v| 0.3 * v).collect();
            let mut z = rotated(&state, &kappa);
            let mut steps = 0;
            let mut step = 1.0;
            let slope = loop {
                let g = conserving.apply(&z.gradient());
                let slope = g.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                if slope < 1e-6 || steps >= 2000 {
                    break slope;
                }
                let d = z.diagonal();
                let down = |t: f64| -> Vec<f64> {
                    g.iter()
                        .zip(&d)
                        .map(|(g, d)| -t * g / d.abs().max(0.3))
                        .collect()
                };
                let next = rotated(&z, &down(step));
                steps += 1;
                if next.energy() < z.energy() + 1e-13 {
                    z = next;
                    step = (1.1 * step).min(1.0);
                } else {
                    step *= 0.5;
                }
            };
            println!("{steps} steps, largest gradient {slope:.1e}");
            assert!(slope < 1e-6);
            let SpinDensity::General { aa, ab, bb } = &z.density else {
                panic!("a general density");
            };
            let largest = |m: &Mat<c64>, part: fn(&c64) -> f64| {
                (0..m.ncols())
                    .flat_map(|j| (0..m.nrows()).map(move |i| part(&m[(i, j)]).abs()))
                    .fold(0.0_f64, f64::max)
            };
            let (im, flip) = (
                largest(aa, |v| v.im).max(largest(bb, |v| v.im)),
                largest(ab, |v| v.norm()),
            );
            println!(
                "downhill {:.10} (real U {e0:.10}), largest Im P {im:.1e}, largest P^ab {flip:.1e}",
                z.energy()
            );
            assert!(z.energy() < e0 - 1e-3 && flip < 1e-12);
            // The density at the end is real: the U solution it starts is the same one, and
            // stable in both spin-conserving classes.
            assert!(im < 1e-3, "{im:e}");
            let real = |m: &Mat<c64>| Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)].re);
            let lower = scf::solve(
                f,
                Reference::Unrestricted,
                case.electrons(f),
                &tight(ScfAlgorithm::SecondOrder),
                Guess::Previous(ScfState {
                    reference: Reference::Unrestricted,
                    density: SpinDensity::Collinear {
                        alpha: real(aa),
                        beta: real(bb),
                    },
                    shell_charges: z.evaluation.populations.shell_charges.clone(),
                }),
                false,
            )
            .unwrap();
            let after = analyze(f, &lower, true).unwrap();
            println!(
                "U from it {:.10}\n{}",
                lower.energies.total(),
                after.table()
            );
            assert!((lower.energies.total() - z.energy()).abs() < 1e-8);
            assert!(!after.internal_unstable());
            assert!(
                after
                    .lowest(InstabilityClass::SpinConservingImaginary)
                    .unwrap()
                    > -STABILITY_TOLERANCE
            );
        });
    }

    /// The charge and multiplicity set, the records of R, U and RO and the official set: every
    /// R, U and RO solution of `scf=auto` analysed, and again after its internal
    /// instabilities were followed; the imaginary (complex)
    /// instabilities found are listed (a saddle point within its kind usually has them too;
    /// those of internally stable solutions are the genuine ones).
    #[test]
    fn search_the_charge_and_multiplicity_set_for_complex_instabilities() {
        let doc = golden("charge_multiplicity");
        let geometries = doc.get("geometries").unwrap();
        let text = |v: &JsonValue, key: &str| -> String {
            v.get(key).and_then(JsonValue::as_str).unwrap().to_string()
        };
        let mut cases: Vec<(String, Case, Reference)> = Vec::new();
        for e in doc.get("entries").and_then(JsonValue::as_array).unwrap() {
            let kind = text(e, "reference_kind");
            let system = text(e, "system");
            let (n, x) = geometry_of(geometries.get(&system).unwrap());
            let charge = number(e, "charge") as i32;
            let m = number(e, "multiplicity") as u32;
            cases.push((
                format!("{system} {charge:+} {m} {kind}"),
                Case::new(&n, &x, charge, m),
                Reference::parse(&kind).unwrap(),
            ));
        }
        for file in ["R", "U", "RO"] {
            let doc = golden(file);
            for c in doc.get("cases").and_then(JsonValue::as_array).unwrap() {
                let (n, x) = geometry_of(c);
                let m = number(c, "multiplicity") as u32;
                cases.push((
                    format!("{file} {}", text(c, "name")),
                    Case::new(&n, &x, number(c, "charge") as i32, m),
                    Reference::parse(file).unwrap(),
                ));
            }
        }
        let doc = golden("official");
        for e in doc.get("entries").and_then(JsonValue::as_array).unwrap() {
            let (case, _) = official(&text(e, "name"));
            let reference = if case.multiplicity == 1 {
                Reference::Restricted
            } else {
                Reference::Unrestricted
            };
            cases.push((format!("official {}", text(e, "name")), case, reference));
        }
        let mut complex = Vec::new();
        let mut genuine = Vec::new();
        let (mut counted, mut moved) = (0, 0);
        for (label, case, reference) in cases {
            if reference == Reference::Generalized {
                continue;
            }
            let Ok(s) = run(
                &case.numbers,
                &case.coords,
                case.charge,
                case.multiplicity,
                reference,
                &tight(ScfAlgorithm::Auto),
                None,
                false,
            ) else {
                continue;
            };
            let a = case.analyze(&s);
            counted += 1;
            for line in complex_instabilities(&a) {
                complex.push(format!("{label}: {line}"));
            }
            let row = |a: &StabilityAnalysis| {
                a.classes
                    .iter()
                    .map(|c| format!("{:?} {:+.2e}", c.class, c.lowest))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            println!("{label}: {}", row(&a));
            let mut last = a;
            if last.internal_unstable() {
                let e0 = s.energies.total();
                let out = followed(&case, s, ExternalMode::Off);
                last = case.analyze(&out.solution);
                moved += 1;
                println!(
                    "  followed, {:+.3e} Eh: {}",
                    out.solution.energies.total() - e0,
                    row(&last)
                );
                assert!(out.changed, "{label}: {:?}", out.lines);
            }
            assert!(
                !last.internal_unstable(),
                "{label}: still unstable within its kind"
            );
            for line in complex_instabilities(&last) {
                genuine.push(format!("{label}: {line}"));
            }
        }
        println!(
            "{counted} solutions analysed, {moved} of them internally unstable and followed; \
             complex instabilities of the scf=auto solutions: {complex:#?}; of the internally \
             stable ones: {genuine:#?}"
        );
        assert!(counted > 150);
        assert!(genuine.iter().any(|g| g.starts_with("H2O +0 3 U")));
    }

    /// The G solutions of `gxtb_G.json` have no negative internal eigenvalue; their one class is
    /// the whole space without the spin rotations.
    #[test]
    fn g_solutions_are_internally_stable() {
        let doc = golden("G");
        for c in doc.get("cases").and_then(JsonValue::as_array).unwrap() {
            let name = c.get("name").and_then(JsonValue::as_str).unwrap();
            let (n, x) = geometry_of(c);
            let m = number(c, "multiplicity") as u32;
            let case = Case::new(&n, &x, number(c, "charge") as i32, m);
            let g = run(
                &n,
                &x,
                case.charge,
                m,
                Reference::Generalized,
                &tight(ScfAlgorithm::Auto),
                Some(seed_of(name, n.len())),
                false,
            )
            .unwrap();
            let a = case.analyze(&g);
            println!("{name}: {:.10}\n{}", g.energies.total(), a.table());
            assert_eq!(a.classes.len(), 1);
            assert!(!a.internal_unstable() && a.external_instabilities().is_empty());
            assert_eq!(
                is_real_collinear(&g.density),
                !name.contains("120") && !name.contains("90"),
                "{name}"
            );
            let out = followed(&case, g, ExternalMode::Switch);
            assert!(!out.changed && out.lines.is_empty());
        }
        // A G solution that was left at a saddle point (the collinear doublet of the H3
        // triangle, instabilities not followed) is said, and followed to the 120-degree state.
        let (n, x, _) = named("G", "cases", "H3_triangle_120");
        let case = Case::new(&n, &x, 0, 2);
        let mut settings = tight(ScfAlgorithm::SecondOrder);
        settings.second_order.stability_restarts = 0;
        settings.second_order.gradient_tolerance = 1e-1;
        let saddle = case.solve(Reference::Generalized, &settings);
        let a = case.analyze(&saddle);
        println!("collinear G {:.10}\n{}", saddle.energies.total(), a.table());
        assert!(a.internal_unstable());
        let out = followed(&case, saddle, ExternalMode::Report);
        println!("{}", out.lines.join("\n"));
        assert!(out.changed && out.switched.is_none());
        assert!((out.solution.energies.total() - texture_energy("H3_triangle_120")).abs() < 1e-8);
        assert!(!case.analyze(&out.solution).internal_unstable());
    }

    /// The analysis does not depend on the number of threads.
    #[test]
    fn the_eigenvalues_do_not_depend_on_the_thread_count() {
        let (benzene, _) = {
            let (n, x, c) = named("intermediates", "cases", "benzene");
            (Case::new(&n, &x, 0, 1), c)
        };
        let of = |file: &str, name: &str, multiplicity: u32| {
            let (n, x, _) = named(file, "cases", name);
            Case::new(&n, &x, 0, multiplicity)
        };
        let cases = [
            (benzene, Reference::Restricted),
            (official("A026_FeCl2").0, Reference::Unrestricted),
            (of("RO", "CH2_triplet", 3), Reference::RestrictedOpen),
            (of("G", "Li3_triangle_120", 2), Reference::Generalized),
        ];
        for (case, reference) in &cases {
            let found: Vec<Vec<f64>> = [1, 4, 16]
                .iter()
                .map(|&threads| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap()
                        .install(|| {
                            let s = case.solve(*reference, &tight(ScfAlgorithm::Auto));
                            let a = case.analyze(&s);
                            a.classes.iter().map(|c| c.lowest).collect()
                        })
                })
                .collect();
            let mut worst = 0.0_f64;
            for other in &found[1..] {
                for (a, b) in found[0].iter().zip(other) {
                    worst = worst.max((a - b).abs());
                }
            }
            println!(
                "{reference:?}: {:?}, largest difference {worst:.1e}",
                found[0]
            );
            assert!(worst <= 1e-10, "{worst:e}");
        }
    }

    /// RO: the internal class and the external ones with the gradient towards U.
    #[test]
    fn ro_solutions_report_their_classes() {
        let (n, x, _) = named("RO", "cases", "CH2_triplet");
        let case = Case::new(&n, &x, 0, 3);
        let ro = case.solve(Reference::RestrictedOpen, &tight(ScfAlgorithm::Auto));
        let a = case.analyze(&ro);
        println!("{}", a.table());
        assert!(!a.internal_unstable());
        assert_eq!(a.classes.len(), 4);
        assert!(a.external_gradient.unwrap() > 0.0);
        let out = followed(&case, ro, ExternalMode::Switch);
        assert!(!out.changed && out.lines.is_empty());
        // The RO singlet of stretched H2 (the R solution) goes on as the broken-symmetry U, and
        // the RO quartet and doublet of the H3 triangle as the 120-degree G state (the doublet
        // by way of U where the real class is unstable).
        let case = h2(3.5);
        let ro = case.solve(Reference::RestrictedOpen, &tight(ScfAlgorithm::Auto));
        println!("{}", case.analyze(&ro).table());
        let out = followed(&case, ro, ExternalMode::Switch);
        println!("{}", out.lines.join("\n"));
        assert_eq!(out.switched, Some(Reference::Unrestricted));
        let bs = run(
            &case.numbers,
            &case.coords,
            0,
            1,
            Reference::Unrestricted,
            &tight(ScfAlgorithm::Auto),
            None,
            true,
        )
        .unwrap()
        .energies
        .total();
        assert!((out.solution.energies.total() - bs).abs() < 1e-8);
        let (n, x, _) = named("G", "cases", "H3_triangle_120");
        let of_texture = texture_energy("H3_triangle_120");
        for m in [4, 2] {
            let case = Case::new(&n, &x, 0, m);
            let ro = case.solve(Reference::RestrictedOpen, &tight(ScfAlgorithm::Auto));
            println!("{}", case.analyze(&ro).table());
            let out = followed(&case, ro, ExternalMode::Switch);
            println!("{}", out.lines.join("\n"));
            assert_eq!(out.switched, Some(Reference::Generalized), "{m}");
            assert!((out.solution.energies.total() - of_texture).abs() < 1e-8);
        }
    }
}
