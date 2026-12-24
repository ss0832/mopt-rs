//! Ask/tell geometry optimizer.
//!
//! The optimizer never calls a calculator. [`GeometryOptimizer::ask`] returns the evaluations
//! needed at the current structure (one for an ordinary run; several for combined surfaces such
//! as crossing-point searches or EDEEL); [`GeometryOptimizer::tell`] consumes the results and
//! performs one iteration of MultiOptPy's `Optimize` loop: surface assembly (bias potentials and
//! state combination, see [`PesExpr`]), Hessian bookkeeping, trust radius, step generation and
//! enhancement, method blending, back-transformation, rigid-body alignment, convergence, and
//! dissociation checks. The same state machine is driven by Rust calculators
//! (`workflow::driver`) and by Python calculators (through the Python bindings, `mopt_rs`).
//!
//! MultiOptPy: one iteration of `optimization.py:Optimize` with
//!  `optimizer.py:CalculateMoveVector.calc_move_vector`.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use crate::domain::{Angstrom, AtomId, Bohr, Hartree, Quantity};
use faer::{Col, Mat};

use super::constrained::ConstraintProjection;
use super::convergence::{rms_all, ConvergenceCriteria, ConvergenceReport};
use super::crossing_check::{self, CrossingCheckSettings};
use super::lowest_mode::{LowestModeSearch, LowestModeSettings};
use super::mode_kill::{self, ModeKillSettings, ModeKillVerdict};
use super::molecules::{Molecules, Motion};
use super::registry::{MethodContext, MethodRegistry, ResolvedMethod};
use super::stationary::{StationaryKind, StationaryPoint};
use super::step::ccqn::CcqnSettings;
use super::step::dimer::{axis_line, guess_axis, AxisWanted};
use super::step::{ensure_finite_step, NullSpaceStep, PreviousPoint, StepInput};
use super::trust::{OuterTrustRadius, TrustSettings, TrustUpdateInput};
use super::update::{apply_update, project_out_rigid};
use crate::coord::alignment::align_unweighted_centered;
use crate::coord::connectivity::BondConnectivity;
use crate::coord::system::transform::BackTransformOptions;
use crate::coord::system::{back_transform, CoordinateFrame, CoordinateRegistry, CoordinateSystem};
use crate::domain::{EvalOutput, EvalRequest, MolecularSystem};
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::math::linalg::{col_dot, col_norm, symmetric_eigen, symmetrize};
use crate::math::null_space::NullSpaceBasis;
use crate::math::projection::{
    build_tr_rot_basis, project_out_basis_mat, project_out_basis_vec, project_out_tr_rot_hessian,
};
use crate::model_hessian::ModelHessian;
use crate::path::dimer::rotation::AxisSearch;
use crate::pes::combine::{CrossingStates, EvalTask, PesExpr, SurfaceEvaluation};
use crate::pes::constraint::{
    breaks_rigid_body, Constraint, ConstraintFrame, ConstraintMethod, ConstraintSet,
};
use crate::pes::term::{Frame, PesTerm, TermContext};

/// The model Hessian that preconditions the refinement of the lowest modes of a method that takes
/// its axis from them, when no other model Hessian is given.
const PRECONDITIONER: &str = "lindh2007d3";
/// Change of the internal coordinates along a rigid-body motion of unit length below which they
/// do not have it.
const RIGID_IN_COORDINATES: f64 = 1e-6;

/// A step is taken back when the energy rose by more than this (Hartree) and by more than
/// twice the climb that the quadratic model foresaw (the sum over the modes in which it does,
/// which is none in a minimization).
const RISE_TAKEN_BACK: f64 = 1e-3;
/// The same in a search for a saddle point, whose climb the model knows less well.
const RISE_TAKEN_BACK_SADDLE: f64 = 2e-3;
/// Steps shorter than this (Bohr) are not taken back.
const SHORTEST_TAKEN_BACK: f64 = 0.02;
/// Steps taken back in a row at most.
const TAKEN_BACK_IN_ROW: usize = 6;
/// Bounds of the length of the next step relative to the one taken back.
const FRACTION_AFTER: (f64, f64) = (0.1, 0.5);

/// The model Hessian of [`OptimizerSettings::start_from_model`]: the one of `-modelhess` without a
/// name.
pub const START_MODEL: &str = crate::model_hessian::DEFAULT_MODEL;

/// The model Hessian of [`OptimizerSettings::start_from_model`] on a search for a crossing point by
/// gradient projection: the one that needed the fewest iterations there (65 searches with g-xTB
/// and GFN1-xTB: 3347 against 3850 with [`START_MODEL`] and 4440 from the unit matrix;
/// `docs/source/optimization.md`).
pub const CROSSING_START_MODEL: &str = "lindh";

/// Optimizer settings (the `optmain` options handled by the state machine).
#[derive(Debug, Clone)]
pub struct OptimizerSettings {
    /// `-opt`: one method, or two blended by the RMS force. Empty: the method for the
    /// saddle order ([`super::registry::default_methods`]).
    pub methods: Vec<String>,
    /// `-order`: number of negative-curvature directions (0 = minimization).
    pub saddle_order: usize,
    /// `-ns`: maximum number of iterations (energy evaluations).
    pub max_iterations: usize,
    /// `-tcc` / `-lcc`.
    pub criteria: ConvergenceCriteria,
    /// `-tr` / `-mintr`.
    pub trust: TrustSettings,
    /// `-fc N`: request the exact Hessian every `N` iterations.
    pub exact_hessian_interval: Option<usize>,
    /// `-coord`: coordinate system name.
    pub coordinates: String,
    /// Remove rigid-body motion (false for model surfaces in a fixed frame).
    pub rigid_body_invariant: bool,
    /// `-update_proj`: take the translations and rotations of the structure out of the kept
    /// Hessian after every update (on by default; with `rigid_body_invariant` in Cartesian
    /// coordinates). An exact Hessian is projected when it is taken over either way.
    pub project_updates: bool,
    /// `-dc`: stop when fragments separate by more than this distance.
    pub dissociation_distance: Option<Quantity<Bohr>>,
    /// CCQN reaction-coordinate axis and parameters (for `ccqn*` methods).
    pub ccqn: Option<CcqnSettings>,
    /// `-fix`, `-pc`: geometric constraints, held exactly (see [`crate::pes::constraint`]).
    pub constraints: Vec<Constraint>,
    /// `-constraint_method`: how the constraints are kept (steps in their null space by
    /// default, or the projection with stiffness; 2.5.0).
    pub constraint_method: crate::pes::constraint::ConstraintMethod,
    /// Whether `constraint_method` was given (on the command line, in a settings file, from
    /// Python) rather than taken by default: a null space that does not apply is then refused
    /// instead of falling back to the projection.
    pub constraint_method_given: bool,
    /// Take the steps of a search for a crossing point by gradient projection within the seam
    /// (the null space of the branching plane) also without hard constraints, where the
    /// coordinates and the method allow it (`crossing_null_space` of the mapper); on by
    /// default, and off with [`Self::constraint_method`] set to the projection.
    pub null_space_seam: bool,
    /// `-modelhess`: model Hessian replacing the current Hessian (see
    /// [`crate::model_hessian::resolve`]); used when no exact Hessians are requested.
    pub model_hessian: Option<String>,
    /// Start from the model Hessian [`START_MODEL`] where nothing else gives a first Hessian (no
    /// model, no exact Hessians, no scale of the method's own) and a minimum of one state of a
    /// structure of two or more atoms is searched (on by default); off: the unit matrix, as with the
    /// model `identity` and in MultiOptPy. A search for a crossing point by gradient projection
    /// starts from [`CROSSING_START_MODEL`]; other combinations of states from the unit matrix.
    pub start_from_model: bool,
    /// `-mfc`: model Hessian every this many iterations.
    pub model_hessian_interval: usize,
    /// `-modekill`: at convergence, leave a stationary point with more negative curvatures
    /// than `saddle_order` (see [`crate::opt::mode_kill`]); off by default.
    pub mode_kill: Option<ModeKillSettings>,
    /// When a search for a conical intersection has converged, check its branching plane
    /// with gradients at displaced structures and go on if the point is not stationary on
    /// the seam (see [`crate::opt::crossing_check`]); on by default.
    pub crossing_check: Option<CrossingCheckSettings>,
    /// On a gradient projection of two states (`-mf opt_mesx`, `-mf opt_meci`): judge a
    /// step for the trust radius by the function the projected gradient belongs to instead of
    /// the mean energy of the two states (`-projection_trust merit`; `SeamPoint` in this
    /// module has the function).
    pub projection_trust: bool,
    /// `-d`: step factor of the methods that have one (`None`: their own).
    pub step_factor: Option<f64>,
    /// `-of`: groups of atoms that get the mean gradient of the group, so that each group
    /// moves as a whole with methods that do not use a Hessian.
    pub fragments: Vec<Vec<AtomId>>,
    /// Whether the methods that allow it ([`StepGenerator::gives_steps_back`]) have steps taken
    /// back after which the energy rose by much more than the quadratic model allows (new in
    /// 2.2.1). Off where the surface keeps something of the structure evaluated last (the
    /// relaxed environment of ONIOM).
    ///
    /// [`StepGenerator::gives_steps_back`]: super::step::StepGenerator::gives_steps_back
    pub take_steps_back: bool,
}

impl Default for OptimizerSettings {
    fn default() -> Self {
        Self {
            methods: Vec::new(),
            saddle_order: 0,
            max_iterations: 1000,
            criteria: ConvergenceCriteria::NORMAL,
            trust: TrustSettings::default(),
            exact_hessian_interval: None,
            coordinates: "cart".to_string(),
            rigid_body_invariant: true,
            project_updates: true,
            dissociation_distance: Some(Quantity::<Angstrom>::new(10.0).to()),
            ccqn: None,
            constraints: Vec::new(),
            constraint_method: crate::pes::constraint::ConstraintMethod::NullSpace,
            constraint_method_given: false,
            null_space_seam: true,
            model_hessian: None,
            start_from_model: true,
            model_hessian_interval: 50,
            mode_kill: None,
            crossing_check: Some(CrossingCheckSettings::default()),
            projection_trust: false,
            step_factor: None,
            fragments: Vec::new(),
            take_steps_back: true,
        }
    }
}

/// The two states of a gradient projection at one structure, as an iteration reports them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossingReport {
    /// The energy of the first state minus that of the second (Hartree).
    pub gap: f64,
    /// The norm of the difference of the gradients of the two states (Hartree/Bohr).
    pub gradient_difference: f64,
}

/// The problem of a step reduced to the null space of the constraints
/// (`-constraint_method nullspace`): coefficients along the columns of `z`.
struct ReducedStep {
    /// The basis (optimizer coordinates x dimension).
    z: Mat<f64>,
    gradient: Col<f64>,
    raw_gradient: Col<f64>,
    /// `Z^T (H - C) Z`: the Hessian of the Lagrangian.
    hessian: Mat<f64>,
    bias_hessian: Option<Mat<f64>>,
    previous: Option<PreviousPoint>,
    /// On a search for a crossing point by gradient projection: the Newton step that closes
    /// the gap along the difference gradient within the constraints (optimizer coordinates).
    gap: Option<Col<f64>>,
    /// The gradient convergence is judged by there (Cartesian; see `gap`).
    seam_judged: Option<Col<f64>>,
}

/// The slope of the energy difference of two states below which it says nothing about where they
/// cross (Hartree/Bohr); that of two different states is a hundred times larger and more.
const FLAT_GAP: f64 = 1e-4;

/// What a step on a gradient projection of two states is judged by.
///
/// The projected gradient `G = 2 (E_1 - E_2) x + P (g_1 + g_2) / 2` is not the gradient of the
/// mean energy that the search reports: the first term closes the gap, and the second leaves
/// out the branching plane. So the ratio of the change of the mean energy to the prediction
/// of the quadratic model of `G` says nothing about the model (measured on a model of two
/// crossing surfaces: ratios of -98, 284, -48 in consecutive steps, and a trust radius that
/// shrinks at every step). `G` is, with `|g_1 - g_2|` and the plane held, the gradient of
///
/// `Phi = (E_1 + E_2) / 2 within the seam + (E_1 - E_2)^2 / |g_1 - g_2|`,
///
/// whose curvature along `x` is the `2 |g_1 - g_2|` of the Hessian of the projection. Its
/// decrease over a step `s` from the point kept here is
///
/// `(f - f') + sum_u (g . u) (u . s) + ((E_1 - E_2)^2 - (E_1' - E_2')^2) / |g_1 - g_2|`,
///
/// with the mean energy `f`, the mean gradient `g`, and the unit vectors `u` of the branching
/// plane at the point (the second term takes the change of `f` along the plane out, to first
/// order). The trust radius takes this in the place of `f - f'` (composite-step trust regions
/// for equality constraints judge a step by such a merit function: Byrd, Schnabel, Shultz,
/// SIAM J. Numer. Anal. 1987, 24, 1152).
#[derive(Debug, Clone)]
struct SeamPoint {
    /// Flat Cartesian coordinates (Bohr).
    x: Col<f64>,
    /// `E_1 - E_2`.
    gap: f64,
    /// `|g_1 - g_2|`.
    difference: f64,
    /// `(E_1 + E_2) / 2`.
    mean_energy: f64,
    /// `(g_1 + g_2) / 2`.
    mean_gradient: Col<f64>,
    /// Unit vectors of the branching plane.
    plane: Vec<Col<f64>>,
}

impl SeamPoint {
    /// The decrease of the function of the projected gradient from this point to `next`.
    fn decrease_to(&self, next: &Self) -> f64 {
        let n = self.x.nrows();
        if next.x.nrows() != n {
            return self.mean_energy - next.mean_energy;
        }
        let s = Col::from_fn(n, |i| next.x[i] - self.x[i]);
        let along: f64 = self
            .plane
            .iter()
            .filter(|u| u.nrows() == n)
            .map(|u| col_dot(&self.mean_gradient, u) * col_dot(u, &s))
            .sum();
        let closed = if self.difference > 1e-10 {
            (self.gap * self.gap - next.gap * next.gap) / self.difference
        } else {
            0.0
        };
        (self.mean_energy - next.mean_energy) + along + closed
    }
}

/// The gradient of a search for a crossing point by gradient projection within hard
/// constraints, and the gradient whose multipliers the constraint frame takes.
struct SeamWithin {
    gradient: Col<f64>,
    multipliers_of: Col<f64>,
}

/// A search for a crossing point by gradient projection (`-mf opt_mesx`, `opt_mesx_2`,
/// `opt_meci`) within the hard constraints `set` at `sys`, at the seam point `seam`.
///
/// The combiner gives the pseudo-gradient `G = 2 dE x1 + P_b g_m` (`x1` the unit difference
/// gradient, `P_b` the projection that removes the branching plane, `g_m` the mean gradient of
/// the states), and the constraints were then taken out of it: `P_c G`. The two projections
/// do not commute where `x1` is not orthogonal to the constraint gradients: `P_c P_b g_m` has
/// a part along `P_c x1`, which the gap term can cancel, and `P_c G` vanishes at points that
/// are no crossing (HNO with its N-O distance held "converged" with the states 7.6 mEh
/// apart, 2.4.1). Within the constraints the gradient is instead
///
/// `G_c = 2 dE P_c x1 + P_cb g_m`,
///
/// with `P_cb` the projection that removes the constraint gradients and the branching plane
/// together. Both terms lie within the constraints, and they are orthogonal (`P_c x1` lies in
/// the span of `x1` and the constraint gradients), so `G_c` vanishes only where the gap is
/// closed and the mean energy is stationary within the seam and the constraints. The gap
/// term keeps the curvature `2 |g_1 - g_2|` along `x1` of the combiner, projected as the
/// Hessian is: a Newton step along `P_c x1` closes the gap within the constraints. The
/// multipliers of the constraints (their curvature in the Hessian of the Lagrangian) are
/// those of the fit of `g_m` by the branching plane and the constraint gradients together:
/// the frame takes them from `g_m - B theta`, `theta` the coefficients of the plane `B` in
/// that fit.
///
/// A difference gradient that lies along the constraints leaves no way to the seam within
/// them: an error (below 1e-6 of it left), a note below a tenth.
fn seam_within_constraints(
    set: &ConstraintSet,
    sys: &MolecularSystem,
    seam: &SeamPoint,
    notes: &mut Vec<String>,
) -> MoptResult<SeamWithin> {
    let jacobian = set.frame(sys, &seam.mean_gradient)?.jacobian;
    let n = jacobian.ncols();
    let rows: Vec<Col<f64>> = (0..jacobian.nrows())
        .map(|k| Col::from_fn(n, |i| jacobian[(k, i)]))
        .collect();
    let within = |v: &Col<f64>, q: &Mat<f64>| -> Col<f64> {
        if q.ncols() == 0 {
            v.clone()
        } else {
            v - q * (q.transpose() * v)
        }
    };
    let qc = crate::math::linalg::orthonormalize_columns(n, &rows, 1e-10);
    let x1 = &seam.plane[0];
    let x1c = within(x1, &qc);
    let share = col_norm(&x1c) / col_norm(x1).max(f64::MIN_POSITIVE);
    if share < 1e-6 {
        return Err(MoptError::config(format!(
            "the difference gradient of the two states lies along the constraints \
             ({share:.1e} of it is left within them): the seam cannot be reached while the \
             constraints hold"
        )));
    }
    if share < 0.1 {
        notes.push(format!(
            "Crossing search: only {share:.3} of the difference gradient lies within the \
             constraints; they keep the search from the seam"
        ));
    }
    // The fit of the mean gradient by the plane and the constraints: the plane part from the
    // normal equations within the constraints.
    let b: Vec<Col<f64>> = seam.plane.iter().map(|v| within(v, &qc)).collect();
    let m = b.len();
    let gram = Mat::from_fn(m, m, |i, j| col_dot(&b[i], &b[j]));
    let rhs: Vec<f64> = b.iter().map(|v| col_dot(v, &seam.mean_gradient)).collect();
    let theta: Vec<f64> = match m {
        1 => vec![rhs[0] / gram[(0, 0)]],
        _ => {
            let (values, vectors) = symmetric_eigen(&gram)?;
            let largest = values.iter().copied().fold(0.0_f64, f64::max);
            (0..m)
                .map(|i| {
                    (0..m)
                        .filter(|&k| values[k] > 1e-12 * largest)
                        .map(|k| {
                            let r: f64 = (0..m).map(|j| vectors[(j, k)] * rhs[j]).sum();
                            vectors[(i, k)] * r / values[k]
                        })
                        .sum()
                })
                .collect()
        }
    };
    let mut multipliers_of = seam.mean_gradient.clone();
    for (t, v) in theta.iter().zip(&seam.plane) {
        multipliers_of -= v * faer::Scale(*t);
    }
    let mut together = rows;
    together.extend(seam.plane.iter().cloned());
    let qcb = crate::math::linalg::orthonormalize_columns(n, &together, 1e-10);
    let gradient = &x1c * faer::Scale(2.0 * seam.gap) + within(&seam.mean_gradient, &qcb);
    Ok(SeamWithin {
        gradient,
        multipliers_of,
    })
}

/// The part of a step along the second direction of the branching plane (cosine) from which a
/// pair of negative curvature that the update did not take makes that direction an eigenvector
/// of the Hessian of a search for a conical intersection (see where `decouple` is called).
const ALONG_THE_SECOND_DIRECTION: f64 = 0.5;

/// Make the unit vector `u` an eigenvector of the symmetric `h`, keeping its curvature along
/// `u`: `h <- Q h Q + (u . h u) u u^T` with `Q = I - u u^T`.
fn decouple(h: &mut Mat<f64>, u: &Col<f64>) {
    let hu = &*h * u;
    let c = col_dot(u, &hu);
    let n = u.nrows();
    for j in 0..n {
        for i in 0..n {
            h[(i, j)] += 2.0 * c * u[i] * u[j] - u[i] * hu[j] - hu[i] * u[j];
        }
    }
}

/// Give every atom of a group the mean gradient of the group (MultiOptPy
/// `calc_fragment_grads`).
fn average_over_fragments(gradient: &mut Col<f64>, fragments: &[Vec<AtomId>]) {
    for fragment in fragments {
        if fragment.is_empty() {
            continue;
        }
        for c in 0..3 {
            let mean =
                fragment.iter().map(|a| gradient[a.dof(c)]).sum::<f64>() / fragment.len() as f64;
            for a in fragment {
                gradient[a.dof(c)] = mean;
            }
        }
    }
}

/// Next action requested by the optimizer.
#[derive(Debug, Clone)]
pub enum Action {
    /// Perform these evaluations and pass the results to `tell` in the same order.
    Evaluate(Vec<EvalTask>),
    /// The optimization has terminated.
    Finished(Termination),
}

/// Why the optimization stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Termination {
    /// All convergence criteria were met.
    Converged,
    /// The iteration limit was reached.
    MaxIterations,
    /// Fragments separated beyond the dissociation distance.
    Dissociated,
    /// A search for a conical intersection met its criteria, but the check of its branching
    /// plane ([`crate::opt::crossing_check`]) found it not stationary on the seam every time
    /// the search was sent on with a corrected plane: the structure is not a converged
    /// crossing point.
    SeamCheckFailed,
}

/// `<S^2>` of one evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct SpinSquare {
    /// Label of the evaluation.
    pub label: String,
    /// `<S^2>` of the wavefunction.
    pub value: f64,
    /// `S (S + 1)` of the multiplicity asked for.
    pub exact: f64,
}

/// Values of the coordinates an optimization runs in (other than Cartesian ones).
#[derive(Debug, Clone, PartialEq)]
pub struct CoordinateValues {
    /// Name of the coordinate system.
    pub system: String,
    /// Names of the coordinates where each is one internal coordinate.
    pub labels: Option<Vec<String>>,
    /// Their values in atomic units (Bohr, radian).
    pub values: Vec<f64>,
}

/// Summary of one iteration.
#[derive(Debug, Clone)]
pub struct IterationReport {
    /// Iteration index.
    pub iteration: usize,
    /// Structure that was evaluated.
    pub system: MolecularSystem,
    /// Energy of the surface without in-process terms (bias potentials).
    pub energy: Quantity<Hartree>,
    /// Energy of the full surface.
    pub biased_energy: Quantity<Hartree>,
    /// Cartesian gradient of the full surface.
    pub gradient: Col<f64>,
    /// Cartesian gradient of the surface without in-process terms.
    pub raw_gradient: Col<f64>,
    /// Energies of the evaluations, terms, and combined states that make up the surface.
    pub components: Vec<(String, Quantity<Hartree>)>,
    /// Convergence test.
    pub convergence: ConvergenceReport,
    /// Norm of the Cartesian step taken.
    pub step_norm: Quantity<Bohr>,
    /// Outer trust radius used to cap the step.
    pub trust_radius: Quantity<Bohr>,
    /// Notes from method resolution and blending.
    pub notes: Vec<String>,
    /// What the methods did inside their steps (debug level of the run log).
    pub debug_notes: Vec<String>,
    /// What the programs behind the calculators printed during the evaluations (label of
    /// the evaluation, text).
    pub program_outputs: Vec<(String, String)>,
    /// The structure in the coordinates of the optimization, unless they are Cartesian.
    pub coordinates: Option<CoordinateValues>,
    /// `<S^2>` of the evaluations whose calculators tell it.
    pub spin_squares: Vec<SpinSquare>,
    /// Eigenvalues of the Hessian of the full surface (rigid motions projected out and
    /// left out), in an iteration in which it was evaluated.
    pub hessian_eigenvalues: Option<Vec<f64>>,
    /// On a gradient projection of two states: their gap and the norm of the difference of
    /// their gradients at the structure.
    pub crossing: Option<CrossingReport>,
    /// The step to the structure evaluated in this iteration was taken back: the report is that
    /// of the structure before it, which the iteration before reported already.
    pub step_taken_back: bool,
}

/// `h` with its block of rigid-body motions replaced by `scale` times the unit matrix:
/// `P h P + scale D D^T` with the orthonormal rigid-body basis `D` and `P = 1 - D D^T`.
///
/// A model Hessian of the bonded curvature (Lindh, Swart, Fischer, Schlegel) has none along
/// the translations and rotations. On a surface that is not invariant under them (an external
/// field or a tether in the calculator, or a calculator that says so; not constraints that
/// pin the frame, which have their own projection) the gradient has
/// components there, the step generators drop modes of zero curvature as rigid-body ones, and
/// the updates never learn the curvature, as no step goes there: the run stalls with a constant
/// gradient. Those directions get the curvature of a start without a model instead.
///
/// MultiOptPy: no counterpart (new in mopt-rs; MultiOptPy takes the model as it is).
fn with_rigid_body_curvature(sys: &MolecularSystem, h: &Mat<f64>, scale: f64) -> Mat<f64> {
    let d = build_tr_rot_basis(sys, false);
    let mut out = project_out_basis_mat(&d, h);
    out += (&d * d.transpose()) * scale;
    out
}

/// The least curvature a model Hessian gives an inner mode (Hartree/Bohr^2). Iterations with
/// `lindh2007d3` and GFN2-xTB for 0, 1e-3, 3e-3, 1e-2 and 3e-2: two water molecules 62, 19, 20, 23,
/// 29; three 111, 64, 73, 116, 120; two of methane 26, 12, 11, 27, 3 (the last ends early);
/// butane, one molecule, 30, 30, 30, 30, 32.
const LEAST_MODEL_CURVATURE: f64 = 1e-3;

/// `h` of a model with every curvature smaller in size than [`LEAST_MODEL_CURVATURE`] raised to
/// it; the rigid motions `rigid` (where the surface does not change under them) keep none.
///
/// The bonded models have no curvature between molecules that lie apart, or next to none with a
/// dispersion term. The step generators drop such modes as rigid-body ones, no step goes there, and
/// so no update learns the curvature: the molecules of a loose complex did not move at all, whatever
/// the force between them.
///
/// MultiOptPy: no counterpart (new in mopt-rs; MultiOptPy takes the model as it is).
fn with_least_curvature(h: &Mat<f64>, rigid: Option<&Mat<f64>>) -> MoptResult<Mat<f64>> {
    let inner = match rigid {
        Some(d) => project_out_basis_mat(d, h),
        None => h.clone(),
    };
    let (values, modes) = symmetric_eigen(&inner)?;
    let least = LEAST_MODEL_CURVATURE;
    let mut raise = Mat::<f64>::zeros(h.nrows(), h.ncols());
    for (k, value) in values.iter().enumerate() {
        if value.abs() < least {
            let v = modes.col(k);
            raise += (v * v.transpose()) * (least - value);
        }
    }
    // The flat modes and the rigid ones span one space of (nearly) no curvature together: the
    // projection leaves the flat ones of it.
    if let Some(d) = rigid {
        raise = project_out_basis_mat(d, &raise);
    }
    Ok(h + raise)
}

/// Energies and gradients of one evaluated structure, of the calculator alone (`raw_*`) and
/// of the whole surface.
#[derive(Debug, Clone)]
struct LastEvaluation {
    raw_energy: Quantity<Hartree>,
    raw_gradient: Col<f64>,
    energy: Quantity<Hartree>,
    gradient: Col<f64>,
    /// The iteration whose surface it was.
    iteration: usize,
}

struct Previous {
    system: MolecularSystem,
    point: PreviousPoint,
    cartesian_step_norm: Quantity<Bohr>,
    /// The rotations of the molecules on the step, where they are followed
    /// ([`crate::opt::molecules`]); the step of `point` is then that of the frames of the
    /// molecules.
    motion: Option<Motion>,
    /// Energies and gradients of the evaluations at that point, where the step can be taken
    /// back.
    results: Option<Vec<EvalOutput>>,
    spin_squares: Vec<SpinSquare>,
    /// The exact Hessian of the in-process terms at that point (optimizer coordinates, with
    /// the constraint projection), where it was computed: the quadratic model of the step
    /// is that of the whole surface, the quasi-Newton Hessian of the calculator plus this.
    bias_hessian: Option<Mat<f64>>,
}

/// What a step that is taken back leaves: the surface of the structure before it, and the
/// secant pair it gave.
struct TakenBack {
    surface: SurfaceEvaluation,
    results: Vec<EvalOutput>,
    spin_squares: Vec<SpinSquare>,
    pair: Option<(Col<f64>, Col<f64>)>,
    note: String,
}

/// Ask/tell geometry optimizer.
pub struct GeometryOptimizer {
    settings: OptimizerSettings,
    methods: Vec<ResolvedMethod>,
    coords: Box<dyn CoordinateSystem>,
    surface: PesExpr,
    /// Evaluations requested at the current structure.
    pending: Vec<EvalTask>,
    initial: MolecularSystem,
    current: MolecularSystem,
    iteration: usize,
    hessian: Mat<f64>,
    previous: Option<Previous>,
    trust: OuterTrustRadius,
    termination: Option<Termination>,
    pending_notes: Vec<String>,
    last_hessian_update: Option<String>,
    /// In a saddle-point search: the number of negative curvatures of the last exact or model
    /// Hessian, which the quasi-Newton updates after it may not exceed (with the saddle order)
    /// ([crate::opt::update::keeps_inertia]).
    negatives_at_reset: Option<usize>,
    /// The last evaluated structure: the energy and gradient of the calculator alone and of
    /// the whole surface (with the in-process terms), as consistent pairs.
    last_eval: Option<LastEvaluation>,
    /// Resolved constraints (`None` until resolved; eigenvector constraints wait for the first
    /// Hessian).
    constraints: Option<ConstraintSet>,
    /// `-modelhess`.
    model: Option<Box<dyn ModelHessian>>,
    /// The model is that of [`OptimizerSettings::start_from_model`], which nobody named: a
    /// surface that combines states takes another or none.
    model_by_default: bool,
    /// The Hessian is requested at the current structure for the mode-kill check.
    verify_hessian: bool,
    /// Displacements made by the mode kill so far.
    mode_kill_rounds: usize,
    hisd_mode_kill: bool,
    /// The check of the branching plane under way (see [`crate::opt::crossing_check`]).
    probe: Option<Probe>,
    /// Times the search was sent on with a corrected branching plane.
    crossing_restarts: usize,
    /// The two states at the structure of the iteration before, on a gradient projection.
    seam: Option<SeamPoint>,
    /// The refinement of the lowest modes under way ([`crate::opt::lowest_mode`]).
    refinement: Option<Box<Refinement>>,
    /// A finished refinement whose products the iteration imposes on its Hessian after the
    /// quasi-Newton update.
    refined: Option<LowestModeSearch>,
    /// The iteration of the last refinement.
    last_refinement: Option<usize>,
    /// The rotations of a dimer axis under way ([`crate::opt::step::dimer`]).
    axis_turn: Option<Box<AxisTurn>>,
    /// The iteration whose axis was turned.
    axis_turned: Option<usize>,
    /// Steps taken back since the last one that was kept.
    taken_back_in_row: usize,
    /// An exact Hessian was computed at a structure whose step was taken back: the next
    /// evaluation asks for one.
    hessian_owed: bool,
    /// Whether the surface itself does not change under rigid motions (the setting before
    /// constraints that pin the frame turned `rigid_body_invariant` off): the rigid motions
    /// that keep such constraints are then zero modes, left out of a null-space basis.
    surface_invariant: bool,
    /// The methods the null-space method was found to be the projection for, said once.
    null_space_said: bool,
    /// Whether the note on nearly parallel directions of the null space was given.
    parallel_said: bool,
    /// Whether the fall-back of the default null space to the projection was said.
    fallback_said: bool,
}

/// A refinement of the lowest modes at the current structure: the evaluations of the
/// structure wait while gradients at displaced structures are taken.
struct Refinement {
    /// The evaluations of the current structure, for the iteration after the refinement.
    results: Vec<EvalOutput>,
    /// The report shown for each gradient at a displaced structure.
    report: IterationReport,
    /// Cartesian coordinates and gradient of the calculator at the current structure.
    x: Col<f64>,
    gradient: Col<f64>,
    search: LowestModeSearch,
    /// Direction of the displacement under way.
    direction: Col<f64>,
    eta: f64,
}

/// The rotations of a dimer axis at the current structure: the evaluations of the structure
/// wait while gradients at displaced structures are taken.
struct AxisTurn {
    results: Vec<EvalOutput>,
    /// The report shown for each gradient at a displaced structure.
    report: IterationReport,
    x: Col<f64>,
    search: AxisSearch,
    separation: f64,
}

/// A check of the branching plane of a converged search for a conical intersection.
struct Probe {
    /// Report of the converged iteration.
    report: IterationReport,
    /// Unit vector along the difference gradient.
    x: Col<f64>,
    /// The difference gradient of the two states at the converged structure.
    difference: Col<f64>,
    /// Whether every product so far changed the difference gradient as two smooth states
    /// do ([`crossing_check::changes_smoothly`]).
    smooth: bool,
    /// Mean gradient of the two states on the whole surface.
    mean_gradient: Col<f64>,
    /// Second direction of the branching plane as the search has it.
    given: Col<f64>,
    /// Direction of the displacements of the product under way.
    direction: Col<f64>,
    /// Products done.
    done: usize,
}

/// What follows a converged iteration.
enum AfterConvergence {
    Finish,
    /// Ask for the Hessian at the same structure.
    CheckHessian,
    /// Go on from this structure (mode kill).
    Continue(Box<MolecularSystem>),
    /// The mode kill of a checked Hessian ([`ModeKillSettings::checked_hessian`]) used up its
    /// displacements and the structure still has more imaginary modes than asked for: not a
    /// stationary point of the order asked for, so the run does not end as converged.
    WrongOrder,
}

impl GeometryOptimizer {
    /// Create an optimizer with the default method and coordinate registries.
    pub fn new(settings: OptimizerSettings, initial: MolecularSystem) -> MoptResult<Self> {
        Self::with_registries(
            settings,
            initial,
            &MethodRegistry::default(),
            &CoordinateRegistry::default(),
        )
    }

    /// Create an optimizer resolving names in the given registries.
    pub fn with_registries(
        settings: OptimizerSettings,
        initial: MolecularSystem,
        methods: &MethodRegistry,
        coordinates: &CoordinateRegistry,
    ) -> MoptResult<Self> {
        let mut settings = settings;
        if settings.methods.is_empty() {
            settings.methods = super::registry::default_methods(settings.saddle_order);
        }
        if settings.methods.len() > 2 {
            return Err(MoptError::config("-opt takes one or two methods"));
        }
        if settings.max_iterations == 0 {
            return Err(MoptError::config("the iteration limit must be positive"));
        }
        let mut settings = settings;
        let surface_invariant = settings.rigid_body_invariant;
        // Frozen atoms, fixed coordinates, and oriented groups pin the frame: no re-centering
        // or rigid-body projection (MultiOptPy's `allactive_flag`).
        if breaks_rigid_body(&settings.constraints) {
            settings.rigid_body_invariant = false;
        }
        // `-modelhess identity`: the unit matrix, as MultiOptPy starts.
        if settings
            .model_hessian
            .as_deref()
            .is_some_and(crate::model_hessian::is_identity)
        {
            settings.model_hessian = None;
            settings.start_from_model = false;
        }
        // O1NumHess is not a model: it is a Hessian from the calculator's gradients, asked for
        // like an exact Hessian every `-mfc` iterations (see `pes::o1numhess`).
        if settings
            .model_hessian
            .as_deref()
            .is_some_and(crate::pes::o1numhess::is_o1numhess)
        {
            settings.model_hessian = None;
            settings
                .exact_hessian_interval
                .get_or_insert(settings.model_hessian_interval.max(1));
        }
        let ctx = MethodContext {
            saddle_order: settings.saddle_order,
            trust: settings.trust,
            ccqn: settings.ccqn.clone().map(Arc::new),
        };
        let mut resolved: Vec<ResolvedMethod> = settings
            .methods
            .iter()
            .map(|m| methods.resolve(m, &ctx))
            .collect::<MoptResult<_>>()?;
        if let Some(delta) = settings.step_factor {
            if !(delta.is_finite() && delta > 0.0) {
                return Err(MoptError::config(format!(
                    "the step factor (-d) must be a positive number, got {delta}"
                )));
            }
            for m in &mut resolved {
                if !m.generator.set_step_factor(delta) {
                    m.warnings.push(format!(
                        "-d: {} has no step factor; the value is not used",
                        m.method
                    ));
                }
            }
        }
        for fragment in &settings.fragments {
            if let Some(a) = fragment.iter().find(|a| a.index() >= initial.n_atoms()) {
                return Err(MoptError::config(format!(
                    "-of: atom {} of a fragment does not exist ({} atoms)",
                    a.index() + 1,
                    initial.n_atoms()
                )));
            }
        }
        if !settings.fragments.is_empty() && resolved.iter().any(|m| m.generator.uses_hessian()) {
            if let Some(m) = resolved.first_mut() {
                m.warnings.push(
                    "-of: the fragments keep their shape only with methods that do not use a \
                     Hessian (as in MultiOptPy)"
                        .to_string(),
                );
            }
        }
        let pending_notes = resolved.iter().flat_map(|m| m.warnings.clone()).collect();
        // Every new geometry is re-centered at the origin (MultiOptPy's Kabsch step). Centering
        // the start as well keeps that translation out of the first secant pair.
        let initial = if settings.rigid_body_invariant && !initial.has_pbc() {
            align_unweighted_centered(&initial, &initial)?
        } else {
            initial
        };
        // Resolve the constraints now (those resolved before, at the input of a command, come
        // back unchanged) unless one needs the first Hessian, and start on them.
        settings.constraints = settings
            .constraints
            .iter()
            .map(|c| c.resolve(&initial, None))
            .collect::<MoptResult<_>>()
            .context("constraints at the start")?;
        let needs_hessian = settings.constraints.iter().any(Constraint::is_pending);
        let constraints = if settings.constraints.is_empty() || needs_hessian {
            None
        } else {
            Some(ConstraintSet::new(&settings.constraints, &initial, None)?)
        };
        let initial = match &constraints {
            Some(c) => c.restore(&initial).context("constraints at the start")?,
            None => initial,
        };
        let model_by_default = settings.start_from_model
            && initial.n_atoms() > 1
            && settings.model_hessian.is_none()
            && settings.exact_hessian_interval.is_none()
            && settings.saddle_order == 0
            // A search for a saddle point whatever the order says.
            && !crate::opt::registry::uses_ccqn(&settings.methods)
            && resolved.iter().any(|m| m.generator.uses_hessian())
            && resolved
                .iter()
                .all(|m| m.generator.initial_hessian_scale().is_none());
        if model_by_default {
            settings.model_hessian = Some(START_MODEL.to_string());
        }
        let model = settings
            .model_hessian
            .as_deref()
            .map(crate::model_hessian::resolve)
            .transpose()?;
        let mut coords = coordinates.create(&settings.coordinates)?;
        coords
            .initialize(&initial)
            .context("coordinate system setup")?;
        // Constraints that pin the frame hold Cartesian values: coordinates without the
        // position and orientation of the structure (internal coordinates) cannot keep them
        // (the projection of a frozen atom in them takes away the internal motions of the
        // atom, and the run stalls with a gradient left).
        let coordinate_count = coords.dim(&initial);
        if breaks_rigid_body(&settings.constraints) && coordinate_count < initial.dof() {
            return Err(MoptError::unsupported(format!(
                "-coord {}: {coordinate_count} coordinates for {} Cartesian ones, without the \
                 position and orientation of the structure; constraints that pin the frame (-fix, \
                 -pc x|y|z|rot|eigvec|atoms_pair, -uc with x(), y(), z()) need coordinates that \
                 have them (cart, or tric)",
                coords.name(),
                initial.dof()
            )));
        }
        let mut pending_notes: Vec<String> = pending_notes;
        if let Some(c) = &constraints {
            pending_notes.extend(c.notes().iter().cloned());
        }
        if !settings.coordinates.eq_ignore_ascii_case(coords.name()) {
            pending_notes.push(format!("Coordinate system: {}", coords.name()));
        }
        // MultiOptPy starts from an identity Cartesian Hessian.
        let frame = CoordinateFrame::new(coords.as_ref(), &initial)?;
        // ... unless the method asks for another scale (e.g. CCQN's 70 eV/Angstrom^2).
        let scale = resolved
            .iter()
            .find_map(|m| m.generator.initial_hessian_scale())
            .unwrap_or(1.0);
        let hessian =
            frame.hessian_to_q(&(Mat::<f64>::identity(initial.dof(), initial.dof()) * scale));
        let uses_hessian = resolved.iter().any(|m| m.generator.uses_hessian());
        let adaptive = uses_hessian && settings.exact_hessian_interval.is_some();
        let trust = OuterTrustRadius::new(settings.trust, settings.saddle_order, adaptive);
        let mut opt = Self {
            settings,
            methods: resolved,
            coords,
            surface: PesExpr::single(),
            pending: Vec::new(),
            current: initial.clone(),
            initial,
            iteration: 0,
            hessian,
            previous: None,
            trust,
            termination: None,
            pending_notes,
            last_hessian_update: None,
            negatives_at_reset: None,
            last_eval: None,
            constraints,
            model,
            model_by_default,
            verify_hessian: false,
            mode_kill_rounds: 0,
            hisd_mode_kill: false,
            probe: None,
            crossing_restarts: 0,
            seam: None,
            refinement: None,
            refined: None,
            last_refinement: None,
            axis_turn: None,
            axis_turned: None,
            taken_back_in_row: 0,
            hessian_owed: false,
            surface_invariant,
            null_space_said: false,
            parallel_said: false,
            fallback_said: false,
        };
        opt.refresh_pending()?;
        Ok(opt)
    }

    /// Replace the surface (default: the calculator on the whole structure).
    pub fn set_surface(&mut self, mut surface: PesExpr) -> MoptResult<()> {
        if self.iteration > 0 {
            return Err(MoptError::config(
                "the surface cannot be changed after the first iteration",
            ));
        }
        surface.validate()?;
        // The start from a model on surfaces of several states (`-mf`): the searches for a
        // crossing point have a model of their own, the other functions of the states none.
        if self.model_by_default && surface.combines_states() {
            let name = surface.searches_crossing().then_some(CROSSING_START_MODEL);
            self.model = name.map(crate::model_hessian::resolve).transpose()?;
            self.settings.model_hessian = name.map(str::to_string);
        }
        // An optimizer that removes rigid-body motions (recentering, superposition, projection
        // of the rigid modes) is only right on a surface that does not see them; a term that
        // depends on where the structure is must have been accounted for when the settings
        // were made (`pes::term::frame_invariant`).
        if self.settings.rigid_body_invariant {
            let moving: Vec<String> = surface
                .terms()?
                .iter()
                .filter(|t| t.frame() != Frame::Invariant)
                .map(|t| format!("'{}' ({:?})", t.name(), t.frame()))
                .collect();
            if !moving.is_empty() {
                return Err(MoptError::config(format!(
                    "the term(s) {} depend on the position or orientation of the structure, but \
                     the optimizer removes rigid-body motions; decide the setting \
                     rigid_body_invariant with pes::term::frame_invariant over the calculator \
                     and every term",
                    moving.join(", ")
                )));
            }
        }
        // Constraints that pin the frame turned the setting off, so the check above let such a
        // term in (`Optimizer.add_term` of Python): its rigid motions are no zero modes of the
        // surface, and the null-space method keeps them (2.5.0).
        if self.surface_invariant
            && surface
                .terms()?
                .iter()
                .any(|t| t.frame() != Frame::Invariant)
        {
            self.surface_invariant = false;
        }
        // The second direction of the branching plane of a MECI search is carried over from
        // the structures before; on such a surface it is kept without the rigid-body motions
        // of the present structure (see `pes::combine::projection`).
        surface.set_frame_invariant(self.settings.rigid_body_invariant);
        self.surface = surface;
        self.refresh_pending()
    }

    /// Whether the optimizer removes rigid-body motions (recentres and superposes the
    /// structures, projects the rigid modes): the setting, switched off by constraints that
    /// pin the frame.
    pub fn removes_rigid_body_motion(&self) -> bool {
        self.settings.rigid_body_invariant
    }

    /// Take `moved` as the current structure and forget the points before it: the previous
    /// one and the histories of the methods and of their Hessian updates.
    fn start_anew_at(&mut self, moved: MolecularSystem) {
        self.current = moved;
        self.previous = None;
        for m in &mut self.methods {
            m.generator.reset();
            if let Some(up) = m.updater.as_mut() {
                up.reset();
            }
            for e in &mut m.enhancers {
                e.reset();
            }
        }
    }

    /// Send a converged optimization on from `moved`, a structure displaced from the one it
    /// converged to (the mode kill within a seam, whose analysis is made outside the
    /// optimizer), with an exact Hessian there. `false`, and nothing changed, where it did not
    /// converge or has no iteration left.
    pub fn go_on_from(&mut self, moved: MolecularSystem) -> MoptResult<bool> {
        if self.termination != Some(Termination::Converged)
            || self.iteration >= self.settings.max_iterations
        {
            return Ok(false);
        }
        self.termination = None;
        self.seam = None;
        self.hessian_owed = true;
        self.start_anew_at(moved);
        self.refresh_pending()?;
        Ok(true)
    }

    /// Select the post-displacement method for an explicit standalone mode kill.
    pub(crate) fn enable_hisd_mode_kill(&mut self) {
        self.hisd_mode_kill = self.settings.mode_kill.is_some();
    }

    /// Follow `directions` (Cartesian displacements, one per mode of the saddle order) from
    /// the start instead of the lowest modes of the first Hessian: the mode closest to them is
    /// taken uphill, and then tracked by overlap. The method must follow modes
    /// (`mf_rsirfo_*`) or be the dimer method, whose first axis the direction is, and the
    /// coordinates must be Cartesian.
    pub fn follow_directions(&mut self, directions: &[Col<f64>]) -> MoptResult<()> {
        if !self.coords.is_cartesian() {
            return Err(MoptError::unsupported(
                "a direction to follow (-follow) is given in Cartesian coordinates; it is not \
                 available with -coord",
            ));
        }
        let n = 3 * self.current.n_atoms();
        if let Some(d) = directions.iter().find(|d| d.nrows() != n) {
            return Err(MoptError::config(format!(
                "a direction to follow has {} components for {n} coordinates",
                d.nrows()
            )));
        }
        let mut seeded = false;
        for m in &mut self.methods {
            seeded |= m.generator.seed_followed_modes(directions);
        }
        if seeded {
            Ok(())
        } else {
            Err(MoptError::config(
                "a direction to follow (-follow) needs a method that follows modes (mf_rsirfo_*) \
                 or the dimer method (dimer)",
            ))
        }
    }

    /// Use `model` as the model Hessian (instead of the one named in the settings), e.g. a
    /// model of your own; `None` removes it.
    pub fn set_model_hessian(&mut self, model: Option<Box<dyn ModelHessian>>) {
        self.model = model;
        self.model_by_default = false;
    }

    /// Add an in-process term (e.g. a bias potential) to the whole surface.
    pub fn add_term(&mut self, label: &str, term: Arc<dyn PesTerm>) -> MoptResult<()> {
        let surface = std::mem::take(&mut self.surface).plus_term(label, term);
        self.set_surface(surface)
    }

    /// The surface being optimized.
    pub fn surface(&self) -> &PesExpr {
        &self.surface
    }

    /// The evaluations that give the surface with its Hessian at `sys` (for analyses after
    /// the optimization); pass their results to [`Self::surface_hessian`].
    pub fn hessian_tasks(&self, sys: &MolecularSystem) -> MoptResult<Vec<EvalTask>> {
        self.surface.tasks(sys, &EvalRequest::ENERGY_GRAD_HESS)
    }

    /// [`Self::hessian_tasks`] for a check of stability ([`EvalRequest::for_stability`]): a
    /// surface whose Hessian is an approximation for the steps computes it to convergence,
    /// or gives none.
    pub fn hessian_check_tasks(&self, sys: &MolecularSystem) -> MoptResult<Vec<EvalTask>> {
        self.surface
            .tasks(sys, &EvalRequest::ENERGY_GRAD_HESS_CHECK)
    }

    /// Energy, Cartesian gradient, and Cartesian Hessian of the whole surface (calculators
    /// and in-process terms such as bias potentials) at `sys`, from the results of
    /// [`Self::hessian_tasks`].
    pub fn surface_hessian(
        &mut self,
        sys: &MolecularSystem,
        results: Vec<EvalOutput>,
    ) -> MoptResult<(Quantity<Hartree>, Col<f64>, Mat<f64>)> {
        let ctx = TermContext::new(self.analysis_iteration(), &self.initial, None);
        let surf = self
            .surface
            .evaluate(sys, &EvalRequest::ENERGY_GRAD_HESS, results, &ctx)?;
        let mut hessian = surf
            .raw
            .hessian_bohr
            .ok_or_else(|| MoptError::calc("the surface returned no Hessian"))?;
        if let Some(terms) = surf.term_hessian {
            hessian += terms;
        }
        Ok((surf.total.energy, surf.total.gradient_bohr, hessian))
    }

    /// If the surface is a crossing search of two states: the states with their Hessians
    /// and the branching plane at `sys`, from the results of [`Self::hessian_tasks`]. The
    /// branching plane of a conical intersection is the one of the last iteration.
    pub fn crossing(
        &self,
        sys: &MolecularSystem,
        results: Vec<EvalOutput>,
    ) -> MoptResult<Option<CrossingStates>> {
        let ctx = TermContext::new(self.analysis_iteration(), &self.initial, None);
        self.surface.crossing(sys, results, &ctx)
    }

    /// [`Self::crossing`] for the derivatives of `request` (without Hessians when it asks
    /// for none), from the results of the tasks of the surface at `sys` for that request.
    pub fn crossing_states(
        &self,
        sys: &MolecularSystem,
        request: &EvalRequest,
        results: Vec<EvalOutput>,
    ) -> MoptResult<Option<CrossingStates>> {
        let ctx = TermContext::new(self.analysis_iteration(), &self.initial, None);
        self.surface.crossing_states(sys, request, results, &ctx)
    }

    /// Starting structure.
    pub fn initial(&self) -> &MolecularSystem {
        &self.initial
    }

    /// The constraints of the run with every value fixed ([`Constraint::resolve`]): at the
    /// start of the optimizer, or as they were handed in already resolved; eigenvector
    /// constraints once the first Hessian has resolved them (pending before). Follow-up stages
    /// (an IRC, a vibrational analysis, further optimizations) take these, so that they hold
    /// the values of the input and not those of their own starting structures.
    pub fn resolved_constraints(&self) -> &[Constraint] {
        &self.settings.constraints
    }

    /// The constraints as the optimizer holds them (`None` before they are resolved, and
    /// without constraints).
    pub fn constraint_set(&self) -> Option<&ConstraintSet> {
        self.constraints.as_ref()
    }

    /// The iteration whose surface the last evaluated structure was evaluated on (the
    /// iteration that terms with a ramp saw), `None` before the first evaluation: the surface
    /// on which a converged structure is stationary, for the analyses and paths that follow.
    pub fn last_surface_iteration(&self) -> Option<usize> {
        self.last_eval.as_ref().map(|l| l.iteration)
    }

    /// The iteration the terms see in the analyses after the run ([`Self::surface_hessian`],
    /// [`Self::crossing`]): that of the last evaluation, or of the start before any.
    fn analysis_iteration(&self) -> usize {
        self.last_surface_iteration().unwrap_or(self.iteration)
    }

    fn refresh_pending(&mut self) -> MoptResult<()> {
        self.pending = self.surface.tasks(&self.current, &self.request())?;
        Ok(())
    }

    /// Current structure (the last evaluated one after termination).
    pub fn current(&self) -> &MolecularSystem {
        &self.current
    }

    /// Iterations performed so far.
    pub fn iterations(&self) -> usize {
        self.iteration
    }

    /// The converged stationary point, if the run converged with the saddle order of `K`.
    pub fn stationary_point<K: StationaryKind>(&self) -> MoptResult<StationaryPoint<K>> {
        if self.termination != Some(Termination::Converged) {
            return Err(MoptError::conv(format!(
                "no {}: the optimization has not converged ({:?})",
                K::NAME,
                self.termination
            )));
        }
        if self.settings.saddle_order != K::SADDLE_ORDER {
            return Err(MoptError::config(format!(
                "a {} needs saddle order {}, but the run used {}",
                K::NAME,
                K::SADDLE_ORDER,
                self.settings.saddle_order
            )));
        }
        let last = self
            .last_eval
            .clone()
            .ok_or_else(|| MoptError::conv("no evaluation recorded"))?;
        Ok(StationaryPoint::new(
            self.current.clone(),
            last.raw_energy,
            last.energy,
            last.gradient,
            last.raw_gradient,
            self.iteration,
        ))
    }

    /// Termination reason, once finished.
    pub fn termination(&self) -> Option<Termination> {
        self.termination
    }

    /// Hessian in the optimizer's coordinates.
    pub fn hessian(&self) -> &Mat<f64> {
        &self.hessian
    }

    /// The Hessian that is kept after the last iteration, with the line of the log that says
    /// what it is: `Hessian update: NAME` where it was updated, and otherwise why it was not
    /// (a pair that the update does not take, an update undone by the guard of a saddle-point
    /// search, a model Hessian taken over, the first iteration). `None` for the methods that
    /// keep no Hessian. Up to 2.1.1 only an updated Hessian was given, so that the log of
    /// every other iteration had no eigenvalues and no word about it.
    pub(crate) fn updated_hessian(&self) -> Option<(&str, &Mat<f64>)> {
        self.last_hessian_update
            .as_deref()
            .map(|line| (line, &self.hessian))
    }

    /// Whether the optimizer's coordinates are Cartesian (then [`Self::hessian`] is the
    /// Cartesian Hessian).
    pub fn is_cartesian(&self) -> bool {
        self.coords.is_cartesian()
    }

    /// Next action.
    pub fn ask(&self) -> Action {
        match self.termination {
            Some(t) => Action::Finished(t),
            None => Action::Evaluate(self.pending.clone()),
        }
    }

    /// Derivatives requested in the current iteration.
    fn request(&self) -> EvalRequest {
        let need_hessian = self.verify_hessian
            || self.hessian_owed
            || self.starting_hessian_due()
            || self
                .settings
                .exact_hessian_interval
                .is_some_and(|n| n > 0 && self.iteration.is_multiple_of(n));
        if self.verify_hessian {
            // The Hessian of the mode kill is that of a check of stability.
            EvalRequest::ENERGY_GRAD_HESS_CHECK
        } else if need_hessian {
            EvalRequest::ENERGY_GRAD_HESS
        } else {
            EvalRequest::ENERGY_GRAD
        }
    }

    /// Consume the results of the evaluations returned by [`Self::ask`], in the same order.
    pub fn tell(&mut self, results: Vec<EvalOutput>) -> MoptResult<IterationReport> {
        self.last_hessian_update = None;
        if self.termination.is_some() {
            return Err(MoptError::config(
                "tell() called after the optimization finished",
            ));
        }
        let it = self.iteration;
        if self.refinement.is_some() {
            return self
                .refinement_step(results)
                .map_err(|e| e.context(format!("refinement of the lowest modes, iteration {it}")));
        }
        if self.axis_turn.is_some() {
            return self
                .axis_step(results)
                .map_err(|e| e.context(format!("rotation of the dimer, iteration {it}")));
        }
        if self.probe.is_some() {
            return self
                .probe_step(results)
                .map_err(|e| e.context(format!("check of the branching plane, iteration {it}")));
        }
        self.step(results)
            .map_err(|e| e.context(format!("optimizer iteration {it}")))
    }

    /// The two structures of a product of the check: the current one displaced along
    /// `direction` and against it.
    fn probe_structures(&self, direction: &Col<f64>) -> MoptResult<[MolecularSystem; 2]> {
        let delta = self
            .settings
            .crossing_check
            .map_or(crossing_check::DEFAULT_DISPLACEMENT_BOHR, |c| {
                c.displacement
            });
        let x = self.current.coords_flat_bohr();
        let moved = |sign: f64| {
            self.current
                .with_flat_coords_bohr(&Col::from_fn(x.nrows(), |i| {
                    x[i] + sign * delta * direction[i]
                }))
        };
        Ok([moved(1.0)?, moved(-1.0)?])
    }

    /// The evaluations of a product of the check.
    fn probe_tasks(&self, direction: &Col<f64>) -> MoptResult<Vec<EvalTask>> {
        let [plus, minus] = self.probe_structures(direction)?;
        let mut tasks = self.surface.tasks(&plus, &EvalRequest::ENERGY_GRAD)?;
        tasks.extend(self.surface.tasks(&minus, &EvalRequest::ENERGY_GRAD)?);
        Ok(tasks)
    }

    /// A direction for the first product: without symmetry, orthogonal to `x`, and without
    /// rigid-body motion.
    fn probe_seed(&self, x: &Col<f64>) -> MoptResult<Option<Col<f64>>> {
        let mut seed = crossing_check::seed(x.nrows());
        if self.settings.rigid_body_invariant && !self.current.has_pbc() {
            let rigid = build_tr_rot_basis(&self.current, false);
            seed = project_out_basis_vec(&rigid, &seed);
        }
        let seed = self.within_constraints(&seed)?;
        Ok(crossing_check::orthogonal_unit(
            &seed,
            &self.constrained_unit(x)?,
        ))
    }

    /// The unit vector `x` taken into the directions the constraints allow and normalized
    /// again (`x` itself without constraints, or when nothing of it is left).
    fn constrained_unit(&self, x: &Col<f64>) -> MoptResult<Col<f64>> {
        if self
            .constraints
            .as_ref()
            .is_none_or(ConstraintSet::is_empty)
        {
            return Ok(x.clone());
        }
        let p = self.within_constraints(x)?;
        let length = col_norm(&p);
        Ok(if length > 1e-10 {
            Col::from_fn(p.nrows(), |i| p[i] / length)
        } else {
            x.clone()
        })
    }

    /// `v` (Cartesian) without its components along the gradients of the constraints at the
    /// current structure: a direction the constrained search can take, or a gradient as the
    /// convergence test sees it (`v` itself without constraints).
    fn within_constraints(&self, v: &Col<f64>) -> MoptResult<Col<f64>> {
        match &self.constraints {
            Some(c) if !c.is_empty() => Ok(c.frame(&self.current, v)?.project_gradient(v)),
            _ => Ok(v.clone()),
        }
    }

    /// Consume the results of a product of the check of the branching plane.
    fn probe_step(&mut self, results: Vec<EvalOutput>) -> MoptResult<IterationReport> {
        let Some(mut probe) = self.probe.take() else {
            return Err(MoptError::config(
                "no check of the branching plane under way",
            ));
        };
        let check = self.settings.crossing_check.unwrap_or_default();
        let half = results.len() / 2;
        let mut results = results;
        let second = results.split_off(half);
        let [plus, minus] = self.probe_structures(&probe.direction)?;
        let ctx = TermContext::new(self.iteration, &self.initial, None);
        let request = EvalRequest::ENERGY_GRAD;
        let difference =
            |sys: &MolecularSystem, results: Vec<EvalOutput>| -> MoptResult<Col<f64>> {
                let states = self
                    .surface
                    .crossing_states(sys, &request, results, &ctx)?
                    .ok_or_else(|| MoptError::calc("the surface is not a crossing of two states"))?
                    .states;
                Ok(&states.gradients[0] - &states.gradients[1])
            };
        let (d_plus, d_minus) = (difference(&plus, results)?, difference(&minus, second)?);
        let n = d_plus.nrows();
        let w = Col::from_fn(n, |i| (d_plus[i] - d_minus[i]) / (2.0 * check.displacement));
        // Two states that cross without a cone: every product changes their difference
        // gradient as that of two smooth states (within the directions the constraints allow).
        let (d0, d_plus, d_minus) = (
            self.within_constraints(&probe.difference)?,
            self.within_constraints(&d_plus)?,
            self.within_constraints(&d_minus)?,
        );
        probe.smooth = probe.smooth && crossing_check::changes_smoothly(&d0, &d_plus, &d_minus);
        probe.done += 1;
        let mut report = probe.report.clone();
        report.debug_notes = crossing_check::smoothness(&d0, &d_plus, &d_minus)
            .map(|(even, turn)| {
                format!(
                    "Check of the branching plane, product {}: change of the difference \
                     gradient even/odd {even:.3e}, turn {turn:.3e} (a crossing without a cone: \
                     at most {} and {})",
                    probe.done,
                    crossing_check::SMOOTH_EVEN_RATIO,
                    crossing_check::SMOOTH_TURN
                )
            })
            .into_iter()
            .collect();
        report.iteration = self.iteration;
        self.iteration += 1;
        let out_of_iterations = self.iteration >= self.settings.max_iterations;
        // Only directions the constrained search can take: the product along a direction the
        // constraints forbid says nothing about the seam the search moves on.
        let w = self.within_constraints(&w)?;
        let x_free = self.constrained_unit(&probe.x)?;
        // A difference gradient that does not change at all is that of two states with the
        // same Hessian, which cross without a cone (`probe.smooth`), unless the constraints
        // took the change out.
        let y = crossing_check::orthogonal_unit(&w, &x_free);
        if y.is_none() && !probe.smooth {
            report.notes = vec![
                "Check of the branching plane: the difference of the two gradients does not \
                 change with the structure; the converged structure is accepted as it is."
                    .to_string(),
            ];
            self.termination = Some(Termination::Converged);
            return Ok(report);
        }
        if let Some(y) = y
            .as_ref()
            .filter(|_| probe.done < check.products && !out_of_iterations)
        {
            report.notes = vec![format!(
                "Check of the branching plane: product {} of {}.",
                probe.done, check.products
            )];
            self.pending = self.probe_tasks(y)?;
            probe.direction = y.clone();
            self.probe = Some(probe);
            return Ok(report);
        }
        // The gradient the convergence of the search is judged by: without the constraint
        // forces (frozen atoms, held distances), as in the iterations.
        let mean = self.within_constraints(&probe.mean_gradient)?;
        // Without a cone the branching plane is the difference gradient alone, and the mean
        // gradient is tested without its component along it.
        let (rest, found, plane) = match (probe.smooth, y) {
            (false, Some(y)) => {
                let overlap = col_dot(&y, &probe.given).abs();
                (
                    crossing_check::within_seam(&mean, &x_free, &y),
                    format!(
                        "its second direction from gradients at displaced structures overlaps \
                         {overlap:.4} with that of the search"
                    ),
                    vec![probe.x.clone(), y],
                )
            }
            // (Not smooth without a direction was accepted above.)
            _ => {
                let along = col_dot(&mean, &x_free);
                (
                    Col::from_fn(n, |i| mean[i] - along * x_free[i]),
                    "the difference of the two gradients changes at the displaced structures \
                     as that of two states that cross without a conical intersection, so that \
                     the branching plane is the difference gradient alone"
                        .to_string(),
                    vec![probe.x.clone()],
                )
            }
        };
        let test = self
            .settings
            .criteria
            .check(&rest, &Col::zeros(rest.nrows()));
        let summary = format!(
            "Check of the branching plane: {found}; RMS of the mean gradient within the seam \
             {:.3e} Hartree/Bohr",
            test.rms_force.value()
        );
        if test.converged {
            report.notes = vec![format!("{summary}: converged.")];
            // The plane of one direction is the one of the converged point, for what reads it
            // after the search (the analysis within the seam).
            if probe.smooth {
                self.surface.set_branching_plane(&plane);
            }
            self.termination = Some(Termination::Converged);
        } else if self.crossing_restarts >= check.max_restarts || out_of_iterations {
            report.notes = vec![format!(
                "{summary}: the structure is not stationary on the seam, and the search stops \
                 after {} corrections of the branching plane.",
                self.crossing_restarts
            )];
            self.termination = Some(if out_of_iterations {
                Termination::MaxIterations
            } else {
                Termination::SeamCheckFailed
            });
        } else {
            report.notes = vec![format!(
                "{summary}: the structure is not stationary on the seam; the search goes on \
                 with {}.",
                if probe.smooth {
                    "the difference gradient alone as its branching plane"
                } else {
                    "this branching plane"
                }
            )];
            self.surface.set_branching_plane(&plane);
            self.crossing_restarts += 1;
            self.previous = None;
            for m in &mut self.methods {
                m.generator.reset();
                if let Some(up) = m.updater.as_mut() {
                    up.reset();
                }
                for e in &mut m.enhancers {
                    e.reset();
                }
            }
            self.refresh_pending()?;
        }
        Ok(report)
    }

    /// Whether the lowest modes can be refined from gradients at displaced structures: a search
    /// for a saddle point in Cartesian coordinates without constraints on a surface of one state.
    fn refinement_possible(&self) -> bool {
        self.settings.saddle_order > 0
            && self.coords.is_cartesian()
            && self.settings.constraints.is_empty()
            && !self.surface.is_two_state()
    }

    /// Whether the first iteration asks for an exact Hessian because a method reads the lowest
    /// mode of the Hessian at the start ([`StepGenerator::needs_starting_curvature`]) and nothing
    /// else gives it one.
    fn starting_hessian_due(&self) -> bool {
        self.iteration == 0
            && self.settings.exact_hessian_interval.is_none()
            && self.model.is_none()
            && !self.refinement_possible()
            && self
                .methods
                .iter()
                .any(|m| m.generator.needs_starting_curvature())
    }

    /// The settings of a refinement of the lowest modes if one is due at this iteration: the
    /// method asks for it, the search is for a saddle point in Cartesian coordinates without
    /// constraints on a surface of one state, no exact Hessian is computed here, and either
    /// none was made yet or the kept Hessian has fewer negative curvatures than the saddle
    /// order at least `min_interval` iterations after the last one (Sella's rule).
    fn refinement_due(&self) -> MoptResult<Option<LowestModeSettings>> {
        let Some(settings) = self
            .methods
            .iter()
            .find_map(|m| m.generator.lowest_mode_refinement())
        else {
            return Ok(None);
        };
        let exact_now = self
            .settings
            .exact_hessian_interval
            .is_some_and(|n| n > 0 && self.iteration.is_multiple_of(n));
        let applicable = self.refinement_possible()
            && self.probe.is_none()
            && !self.verify_hessian
            && !exact_now
            && self.last_refinement != Some(self.iteration);
        if !applicable {
            return Ok(None);
        }
        match self.last_refinement {
            None => Ok(Some(settings)),
            Some(last) if self.iteration >= last + settings.min_interval.max(1) => {
                let h = match self.rigid_basis() {
                    Some(d) if d.nrows() == self.hessian.nrows() => {
                        project_out_basis_mat(&d, &self.hessian)
                    }
                    _ => self.hessian.clone(),
                };
                let negatives = crate::opt::update::negative_curvatures(&h)?;
                Ok((negatives < self.settings.saddle_order).then_some(settings))
            }
            Some(_) => Ok(None),
        }
    }

    /// Whether the last [`Self::tell`] took a gradient of a dimer at a displaced structure and
    /// asks for another one: its report is that of the structure before its iteration is made.
    pub fn turning_axis(&self) -> bool {
        self.axis_turn.is_some()
    }

    /// The axis a method asks to have turned at this iteration
    /// ([`StepGenerator::axis_wanted`]); `None` where it was, or where a converged structure
    /// is checked with its Hessian.
    fn axis_due(&self) -> Option<AxisWanted> {
        if self.axis_turned == Some(self.iteration) || self.verify_hessian || self.probe.is_some() {
            return None;
        }
        self.methods.iter().find_map(|m| m.generator.axis_wanted())
    }

    /// `v` at the structure `sys` (Cartesian) without the motions that a step does not make:
    /// averaged over the fragments, without the rigid motions, within the constraints.
    fn free_part(
        &self,
        sys: &MolecularSystem,
        constraints: Option<&ConstraintSet>,
        v: &Col<f64>,
    ) -> MoptResult<Col<f64>> {
        let mut out = v.clone();
        if !self.settings.fragments.is_empty() {
            average_over_fragments(&mut out, &self.settings.fragments);
        }
        if self.settings.rigid_body_invariant {
            out = project_out_basis_vec(&build_tr_rot_basis(sys, false), &out);
        }
        match constraints {
            Some(c) => Ok(c.frame(sys, &out)?.project_gradient(&out)),
            None => Ok(out),
        }
    }

    /// The constraints of the run, also before its first iteration has resolved them.
    fn constraints_now(&self) -> MoptResult<Option<ConstraintSet>> {
        if self.constraints.is_some() || self.settings.constraints.is_empty() {
            return Ok(self.constraints.clone());
        }
        let resolved = self
            .settings
            .constraints
            .iter()
            .map(|c| c.resolve(&self.current, None))
            .collect::<MoptResult<Vec<_>>>()?;
        ConstraintSet::new(&resolved, &self.current, None).map(Some)
    }

    /// The report of the current structure, evaluated as `surf`, before its iteration is made.
    fn waiting_report(&self, surf: SurfaceEvaluation) -> IterationReport {
        let mut convergence = self.settings.criteria.check(
            &surf.total.gradient_bohr,
            &Col::zeros(surf.total.gradient_bohr.nrows()),
        );
        convergence.converged = false;
        IterationReport {
            iteration: self.iteration,
            system: self.current.clone(),
            energy: surf.raw.energy,
            biased_energy: surf.total.energy,
            gradient: surf.total.gradient_bohr,
            raw_gradient: surf.raw.gradient_bohr,
            components: surf.components,
            convergence,
            step_norm: Quantity::new(0.0),
            trust_radius: self.trust.radius(),
            notes: Vec::new(),
            debug_notes: Vec::new(),
            program_outputs: Vec::new(),
            coordinates: None,
            spin_squares: Vec::new(),
            hessian_eigenvalues: None,
            crossing: None,
            step_taken_back: false,
        }
    }

    /// Start the rotations of the axis `wanted` at the current structure with its evaluations
    /// `results`: the gradient at the end point is asked for. `Err(results)`: nothing is left
    /// to turn (the iteration goes on, and the method says what it lacks).
    fn start_axis(
        &mut self,
        results: Vec<EvalOutput>,
        wanted: AxisWanted,
    ) -> MoptResult<Result<IterationReport, Vec<EvalOutput>>> {
        if !self.coords.is_cartesian() {
            return Err(MoptError::unsupported(
                "-opt dimer takes its steps in Cartesian coordinates: use -coord cart",
            ));
        }
        if self.surface.is_two_state() {
            return Err(MoptError::unsupported(
                "-opt dimer takes one function to search on, not a model function of two states",
            ));
        }
        let ctx = TermContext::new(self.iteration, &self.initial, None);
        let request = self.request();
        let surf =
            self.surface
                .evaluate_as_requested(&self.current, &request, results.clone(), &ctx)?;
        let set = self.constraints_now()?;
        let x = self.current.coords_flat_bohr();
        let gradient = self.free_part(&self.current, set.as_ref(), &surf.total.gradient_bohr)?;
        let start = match wanted.axis {
            Some(axis) if axis.nrows() == x.nrows() => Some(axis),
            _ => self.first_axis(&surf, &gradient)?,
        };
        let axis = match start {
            Some(a) => {
                let a = self.free_part(&self.current, set.as_ref(), &a)?;
                let size = col_norm(&a);
                (size > 1e-8).then(|| a * (1.0 / size))
            }
            None => None,
        };
        let Some(axis) = axis else {
            return Ok(Err(results));
        };
        let search = AxisSearch::new(wanted.settings, gradient, axis);
        let separation = wanted.settings.separation;
        let report = self.waiting_report(surf);
        if let Some(a) = search.asked() {
            self.pending = self.displaced_tasks(&x, a, separation)?;
        }
        self.axis_turn = Some(Box::new(AxisTurn {
            results,
            report: report.clone(),
            x,
            search,
            separation,
        }));
        Ok(Ok(report))
    }

    /// The first axis of a dimer: the lowest mode of the exact Hessian of this structure where
    /// there is one, else a guess from the model Hessian of the run (or a default one).
    fn first_axis(
        &self,
        surf: &SurfaceEvaluation,
        gradient: &Col<f64>,
    ) -> MoptResult<Option<Col<f64>>> {
        let rigid = self.rigid_basis();
        let without_rigid = |h: Mat<f64>| match &rigid {
            Some(d) if d.nrows() == h.nrows() => project_out_basis_mat(d, &h),
            _ => h,
        };
        if let Some(h) = surf.total.hessian_bohr.clone() {
            return guess_axis(&without_rigid(h), rigid, gradient, false);
        }
        let default_model = self
            .model
            .is_none()
            .then(|| crate::model_hessian::resolve(PRECONDITIONER))
            .transpose()?;
        let mut pre = self.hessian.clone();
        if let Some(model) = self.model.as_ref().or(default_model.as_ref()) {
            if let Ok(h) = model.hessian(&self.current, &surf.raw.gradient_bohr) {
                let finite = (0..h.nrows()).all(|i| (0..h.ncols()).all(|j| h[(i, j)].is_finite()));
                if h.nrows() == pre.nrows() && finite {
                    pre = h;
                }
            }
        }
        guess_axis(&without_rigid(pre), rigid, gradient, true)
    }

    /// Consume the gradient at the end point of the dimer; when the rotations are done, the
    /// iteration of the current structure is made with the axis.
    fn axis_step(&mut self, results: Vec<EvalOutput>) -> MoptResult<IterationReport> {
        let Some(mut run) = self.axis_turn.take() else {
            return Err(MoptError::config("no rotation of a dimer under way"));
        };
        let Some(asked) = run.search.asked().cloned() else {
            return Err(MoptError::config("the rotations of the dimer are done"));
        };
        let moved = self
            .current
            .with_flat_coords_bohr(&(&run.x + &asked * run.separation))?;
        let ctx = TermContext::new(self.iteration, &self.initial, None);
        let surf =
            self.surface
                .evaluate_as_requested(&moved, &EvalRequest::ENERGY_GRAD, results, &ctx)?;
        // Within the constraints of the displaced structure first: the difference then has the
        // curvature of the constraint surface; and only the motions of this structure turn.
        let set = self.constraints_now()?;
        let there = match &set {
            Some(c) => c
                .frame(&moved, &surf.total.gradient_bohr)?
                .project_gradient(&surf.total.gradient_bohr),
            None => surf.total.gradient_bohr,
        };
        let end = self.free_part(&self.current, set.as_ref(), &there)?;
        run.search.tell(end);
        if let Some(next) = run.search.asked() {
            self.pending = self.displaced_tasks(&run.x, next, run.separation)?;
            let shown = run.report.clone();
            self.axis_turn = Some(run);
            return Ok(shown);
        }
        self.axis_turned = Some(self.iteration);
        for m in &mut self.methods {
            m.generator
                .take_axis(run.search.axis().clone(), run.search.curvature());
        }
        self.refresh_pending()?;
        let mut report = self.step(run.results)?;
        report.notes.insert(0, axis_line(&run.search));
        Ok(report)
    }

    /// The rigid-body basis of the current structure where the surface does not change under
    /// rigid motions (Cartesian coordinates).
    fn rigid_basis(&self) -> Option<Mat<f64>> {
        (self.coords.is_cartesian() && self.settings.rigid_body_invariant)
            .then(|| build_tr_rot_basis(&self.current, false))
    }

    /// How the constraints are kept at this iteration (`constrained`: the run has
    /// constraints): the method of the settings, or the projection where the null space does
    /// not apply and was not given explicitly (said once). Where it was given explicitly it is
    /// refused there: a method that cannot take its steps in a reduced basis
    /// ([`NullSpaceStep::Unavailable`]), and a search for a crossing point in other than
    /// Cartesian coordinates.
    fn constraint_method_here(
        &mut self,
        constrained: bool,
        notes: &mut Vec<String>,
    ) -> MoptResult<ConstraintMethod> {
        let method = self.settings.constraint_method;
        if !constrained || method != ConstraintMethod::NullSpace {
            return Ok(method);
        }
        let method_refused = self
            .methods
            .iter()
            .find_map(|m| match m.generator.null_space() {
                NullSpaceStep::Unavailable(why) => {
                    Some(format!("the method '{}' cannot take it: {why}", m.method))
                }
                _ => None,
            });
        let coordinates_refused = (self.seam.is_some() && !self.coords.is_cartesian()).then(|| {
            "a search for a crossing point takes it in Cartesian coordinates only (-coord cart)"
                .to_string()
        });
        let given = self.settings.constraint_method_given;
        match (method_refused, coordinates_refused) {
            (None, None) => Ok(method),
            (Some(why), _) if given => Err(MoptError::config(format!(
                "-constraint_method nullspace: {why}; use -constraint_method projection or \
                 another method"
            ))),
            (None, Some(why)) if given => Err(MoptError::unsupported(format!(
                "-constraint_method nullspace: {why}; use -constraint_method projection with \
                 other coordinates"
            ))),
            (Some(why), _) | (None, Some(why)) => {
                if !self.fallback_said {
                    self.fallback_said = true;
                    notes.push(if self.settings.constraints.is_empty() {
                        format!(
                            "The search follows the projected gradient: steps within the null \
                             space of the seam (the default) do not apply here ({why})"
                        )
                    } else {
                        format!(
                            "The constraints are kept by projection: the null-space method (the \
                             default) does not apply here ({why})"
                        )
                    });
                }
                Ok(ConstraintMethod::Projection)
            }
        }
    }

    /// The null space of the constraints of `cf` in the optimizer's `nq` coordinates
    /// (`-constraint_method nullspace`): in Cartesian coordinates the coordinates a constraint
    /// pins one by one (frozen atoms, `x`, `y`, `z`) by index; the other constraint gradients
    /// carried into the coordinates as gradients are; and, where the surface does not change
    /// under rigid motions, those motions (all six, five for a line; in a periodic cell the
    /// translations; with constraints that pin the frame, also in a periodic cell, the rigid
    /// motions that keep them), which are zero modes and no steps.
    /// `seam` (Cartesian, carried into the coordinates as gradients are) joins the directions:
    /// the branching plane of a search for a crossing point by gradient projection, so that the
    /// basis is that of the constraints, the rigid motions and the seam together (their
    /// projections one after the other would not commute).
    fn null_space_basis(
        &self,
        frame: &CoordinateFrame,
        cf: &ConstraintFrame,
        nq: usize,
        seam: &[Col<f64>],
    ) -> MoptResult<NullSpaceBasis> {
        let cartesian = self.coords.is_cartesian();
        let nx = cf.jacobian.ncols();
        let rows: Vec<Col<f64>> = (0..cf.jacobian.nrows())
            .map(|k| Col::from_fn(nx, |i| cf.jacobian[(k, i)]))
            .collect();
        let mut pinned = Vec::new();
        let mut directions: Vec<Col<f64>> = seam.iter().map(|d| frame.gradient_to_q(d)).collect();
        for row in &rows {
            let nonzero: Vec<usize> = (0..nx).filter(|&i| row[i] != 0.0).collect();
            match nonzero.as_slice() {
                [i] if cartesian && (row[*i].abs() - 1.0).abs() < 1e-12 => pinned.push(*i),
                _ => directions.push(frame.gradient_to_q(row)),
            }
        }
        if self.surface_invariant {
            if cartesian {
                let sys = &self.current;
                if breaks_rigid_body(&self.settings.constraints) {
                    // Also in a periodic cell: a frozen atom makes the translations of the others
                    // motions of the surface (`rigid_motions_keeping` takes the translations of
                    // a cell there).
                    directions.extend(crate::math::projection::rigid_motions_keeping(sys, &rows));
                } else if sys.has_pbc() {
                    for c in 0..3 {
                        directions.push(Col::from_fn(nx, |i| if i % 3 == c { 1.0 } else { 0.0 }));
                    }
                } else {
                    let r = build_tr_rot_basis(sys, false);
                    directions.extend((0..r.ncols()).map(|c| r.col(c).to_owned()));
                }
            } else if let Some(r) = self.internal_rigid_basis(frame) {
                directions.extend((0..r.ncols()).map(|c| r.col(c).to_owned()));
            }
        }
        NullSpaceBasis::new(nq, &pinned, &directions).context("-constraint_method nullspace")
    }

    /// The rigid-body motions in internal coordinates that have them, for the methods that take
    /// them out ([`StepGenerator::excludes_rigid_body`]).
    fn internal_rigid_basis(&self, frame: &CoordinateFrame) -> Option<Mat<f64>> {
        let wanted = self
            .methods
            .iter()
            .any(|m| m.generator.excludes_rigid_body());
        if !wanted
            || self.coords.is_cartesian()
            || !self.settings.rigid_body_invariant
            || self.current.has_pbc()
        {
            return None;
        }
        let d = build_tr_rot_basis(&self.current, false);
        let columns: Vec<Col<f64>> = (0..d.ncols())
            .map(|j| frame.displacement_to_q(&d.col(j).to_owned()))
            .filter(|c| col_norm(c) > RIGID_IN_COORDINATES)
            .collect();
        let n = columns.first()?.nrows();
        let basis = crate::math::linalg::orthonormalize_columns(n, &columns, RIGID_IN_COORDINATES);
        (basis.ncols() > 0).then_some(basis)
    }

    /// The evaluations of the current structure displaced by `eta` along `direction`.
    fn displaced_tasks(
        &self,
        x: &Col<f64>,
        direction: &Col<f64>,
        eta: f64,
    ) -> MoptResult<Vec<EvalTask>> {
        let moved = self
            .current
            .with_flat_coords_bohr(&Col::from_fn(x.nrows(), |i| x[i] + eta * direction[i]))?;
        self.surface.tasks(&moved, &EvalRequest::ENERGY_GRAD)
    }

    /// Start a refinement of the lowest modes at the current structure with its evaluations
    /// `results`: the gradient at the first displaced structure is asked for, and the report
    /// of the structure is returned without a step. `Err(results)`: no direction to refine
    /// along (the iteration goes on as usual).
    fn start_refinement(
        &mut self,
        results: Vec<EvalOutput>,
        settings: LowestModeSettings,
    ) -> MoptResult<Result<IterationReport, Vec<EvalOutput>>> {
        let ctx = TermContext::new(self.iteration, &self.initial, None);
        let surf = self.surface.evaluate_as_requested(
            &self.current,
            &EvalRequest::ENERGY_GRAD,
            results.clone(),
            &ctx,
        )?;
        let x = self.current.coords_flat_bohr();
        let gradient = surf.raw.gradient_bohr.clone();
        let rigid = self.rigid_basis();
        // The preconditioner: the kept Hessian, or the model Hessian of this structure before
        // the first step (a default one where the method takes its axis from the lowest mode).
        let mut pre = self.hessian.clone();
        if self.previous.is_none() {
            let default_model = (self.model.is_none()
                && self
                    .methods
                    .iter()
                    .any(|m| m.generator.needs_starting_curvature()))
            .then(|| crate::model_hessian::resolve(PRECONDITIONER))
            .transpose()?;
            if let Some(model) = self.model.as_ref().or(default_model.as_ref()) {
                if let Ok(h) = model.hessian(&self.current, &gradient) {
                    let finite =
                        (0..h.nrows()).all(|i| (0..h.ncols()).all(|j| h[(i, j)].is_finite()));
                    if h.nrows() == pre.nrows() && finite {
                        pre = h;
                    }
                }
            }
        }
        if let Some(d) = rigid.as_ref().filter(|d| d.nrows() == pre.nrows()) {
            pre = project_out_basis_mat(d, &pre);
        }
        let search = LowestModeSearch::new(settings, self.settings.saddle_order, &pre, rigid)?;
        let Some(direction) = search.first_direction(&gradient) else {
            return Ok(Err(results));
        };
        let report = self.waiting_report(surf);
        self.pending = self.displaced_tasks(&x, &direction, settings.eta)?;
        let mut shown = report.clone();
        shown.notes.push(
            "Lowest-mode refinement: gradient 1 at a displaced structure requested".to_string(),
        );
        self.refinement = Some(Box::new(Refinement {
            results,
            report,
            x,
            gradient,
            search,
            direction,
            eta: settings.eta,
        }));
        Ok(Ok(shown))
    }

    /// Consume the gradient at a displaced structure of the refinement under way; when the
    /// refinement is done, the iteration of the current structure is made with it.
    fn refinement_step(&mut self, results: Vec<EvalOutput>) -> MoptResult<IterationReport> {
        let Some(mut run) = self.refinement.take() else {
            return Err(MoptError::config(
                "no refinement of the lowest modes under way",
            ));
        };
        let moved = self
            .current
            .with_flat_coords_bohr(&Col::from_fn(run.x.nrows(), |i| {
                run.x[i] + run.eta * run.direction[i]
            }))?;
        let ctx = TermContext::new(self.iteration, &self.initial, None);
        let surf =
            self.surface
                .evaluate_as_requested(&moved, &EvalRequest::ENERGY_GRAD, results, &ctx)?;
        let product = Col::from_fn(run.x.nrows(), |i| {
            (surf.raw.gradient_bohr[i] - run.gradient[i]) / run.eta
        });
        run.search.push(run.direction.clone(), product);
        if let Some(next) = run.search.next_direction()? {
            self.pending = self.displaced_tasks(&run.x, &next, run.eta)?;
            run.direction = next;
            let mut shown = run.report.clone();
            shown.notes.push(format!(
                "Lowest-mode refinement: gradient {} at a displaced structure requested",
                run.search.len() + 1
            ));
            self.refinement = Some(run);
            return Ok(shown);
        }
        let ritz = run.search.ritz()?;
        let shown: Vec<String> = ritz
            .values
            .iter()
            .zip(&ritz.residuals)
            .take(self.settings.saddle_order + 1)
            .map(|(v, r)| format!("{v:.6} (residual {r:.2e})"))
            .collect();
        let summary = format!(
            "Lowest modes refined from {} gradient(s) at displaced structures; lowest curvatures \
             {}{}",
            run.search.len(),
            shown.join(", "),
            if run.search.converged(&ritz) {
                ""
            } else {
                " (not converged)"
            }
        );
        self.refined = Some(run.search);
        self.last_refinement = Some(self.iteration);
        self.refresh_pending()?;
        let mut report = self.step(run.results)?;
        report.notes.insert(0, summary);
        Ok(report)
    }

    /// [`Self::tell`] for a surface with a single evaluation.
    pub fn tell_one(&mut self, eval: EvalOutput) -> MoptResult<IterationReport> {
        if self.pending.len() != 1 {
            return Err(MoptError::config(format!(
                "the surface needs {} evaluations per iteration; use tell()",
                self.pending.len()
            )));
        }
        self.tell(vec![eval])
    }

    /// Whether steps of this run can be taken back.
    fn can_take_back(&self) -> bool {
        self.settings.take_steps_back
            && !self.surface.is_two_state()
            && self
                .constraints
                .as_ref()
                .is_none_or(|c| c.lenient_summary().is_none())
            && self.methods.iter().all(|m| m.generator.gives_steps_back())
    }

    /// The molecules of the current structure, where steps and Hessian updates are made in
    /// their frames ([`crate::opt::molecules`]): several of them in Cartesian coordinates, on a
    /// surface that does not change under rigid motions, without constraints, with methods
    /// that allow it.
    fn molecules_here(&self) -> MoptResult<Option<Molecules>> {
        let followed = self.coords.is_cartesian()
            && self.settings.rigid_body_invariant
            && self.settings.constraints.is_empty()
            && self.settings.fragments.is_empty()
            && !self.surface.is_two_state()
            && self
                .methods
                .iter()
                .all(|m| m.generator.follows_molecules() && m.enhancers.is_empty());
        if followed {
            Molecules::of(&self.current)
        } else {
            Ok(None)
        }
    }

    /// Whether the step to the current structure, whose surface is `surf`, is to be taken back;
    /// the current structure is then the one before it.
    ///
    /// The energy must have risen by more than [`RISE_TAKEN_BACK`] and by more than twice the
    /// climb that the quadratic model foresaw, the sum of its contributions over the modes in
    /// which it goes up. A minimization has none of these, so every such rise is one the model
    /// did not foresee; a search for a saddle point climbs along the modes that it follows, and
    /// only a rise beyond that is taken back. The step is not wasted: its secant pair goes into
    /// the Hessian, and the next step from the same point is shorter.
    ///
    /// MultiOptPy: no counterpart (new in mopt-rs 2.2.1; MultiOptPy keeps every step).
    fn take_step_back(&mut self, surf: &SurfaceEvaluation) -> MoptResult<Option<TakenBack>> {
        if !self.can_take_back() || self.taken_back_in_row >= TAKEN_BACK_IN_ROW {
            return Ok(None);
        }
        let Some(prev) = &self.previous else {
            return Ok(None);
        };
        let Some(results) = &prev.results else {
            return Ok(None);
        };
        let saddle = self.settings.saddle_order > 0;
        let tolerance = if saddle {
            RISE_TAKEN_BACK_SADDLE
        } else {
            RISE_TAKEN_BACK
        };
        let rise = (surf.total.energy - prev.point.energy).value();
        if rise.is_nan() || rise <= tolerance {
            return Ok(None);
        }
        if prev.cartesian_step_norm.value() < SHORTEST_TAKEN_BACK {
            return Ok(None);
        }
        // The surface of this iteration at the structure before (a bias may have a ramp).
        let ctx = TermContext::new(self.iteration, &self.initial, None);
        let mut before = self.surface.evaluate(
            &prev.system,
            &EvalRequest::ENERGY_GRAD,
            results.clone(),
            &ctx,
        )?;
        if !self.settings.fragments.is_empty() {
            average_over_fragments(&mut before.total.gradient_bohr, &self.settings.fragments);
            average_over_fragments(&mut before.raw.gradient_bohr, &self.settings.fragments);
        }
        let rise = (surf.total.energy - before.total.energy).value();
        if rise.is_nan() || rise <= tolerance {
            return Ok(None);
        }
        // The model of the step, mode by mode.
        let (g, s) = (&prev.point.gradient, &prev.point.step);
        let n = self.hessian.nrows();
        if n != g.nrows() || n != s.nrows() {
            return Ok(None);
        }
        let mut h = match &prev.bias_hessian {
            Some(b) if b.nrows() == n && b.ncols() == n => &self.hessian + b,
            _ => self.hessian.clone(),
        };
        symmetrize(&mut h);
        let slope = col_dot(g, s);
        let predicted = slope + 0.5 * col_dot(s, &(&h * s));
        let (climb, fall) = if saddle {
            let (values, vectors) = symmetric_eigen(&h)?;
            let (mut up, mut down) = (0.0, 0.0);
            for k in 0..n {
                let mode = vectors.col(k).to_owned();
                let (gk, sk) = (col_dot(g, &mode), col_dot(s, &mode));
                let change = gk * sk + 0.5 * values[k] * sk * sk;
                if change > 0.0 {
                    up += change;
                } else {
                    down -= change;
                }
            }
            (up, down)
        } else {
            (0.0, predicted.abs())
        };
        if !climb.is_finite() || rise <= 2.0 * climb + tolerance {
            return Ok(None);
        }
        let fraction = if saddle {
            // The error of the model grows with the cube of the length.
            let error = (rise - predicted).max(f64::MIN_POSITIVE);
            libm::cbrt((climb + fall).max(tolerance) / error)
        } else {
            // The minimum of the parabola of the energies and the slope.
            -slope / (2.0 * (rise - slope))
        };
        let (least, most) = FRACTION_AFTER;
        let fraction = if fraction.is_finite() {
            fraction.clamp(least, most)
        } else {
            least
        };
        let pair = self.pair_of_step(prev, &surf.raw.gradient_bohr);
        let note = format!(
            "Step taken back: the energy rose by {rise:.6} Hartree ({}); the next step from the \
             structure before is at most {fraction:.2} times as long, with the Hessian updated \
             by this one.",
            if saddle {
                format!("the model foresaw {predicted:+.6}, {climb:.6} of it uphill")
            } else {
                format!("the model foresaw {predicted:+.6}")
            }
        );
        let back = TakenBack {
            surface: before,
            results: results.clone(),
            spin_squares: prev.spin_squares.clone(),
            pair,
            note,
        };
        self.hessian_owed = surf.raw.hessian_bohr.is_some();
        if let Some(prev) = self.previous.take() {
            self.current = prev.system;
        }
        self.refined = None;
        self.taken_back_in_row += 1;
        for m in &mut self.methods {
            m.generator.step_taken_back(fraction);
            for e in &mut m.enhancers {
                e.reset();
            }
        }
        Ok(Some(back))
    }

    /// The secant pair of the step from `prev` to the current structure in the coordinates (and
    /// the frames) of `prev`; `None` where the coordinates cannot be evaluated.
    fn pair_of_step(
        &self,
        prev: &Previous,
        raw_gradient: &Col<f64>,
    ) -> Option<(Col<f64>, Col<f64>)> {
        if let Some(motion) = &prev.motion {
            return Some((
                prev.point.step.clone(),
                motion.turned_back(raw_gradient) - &prev.point.raw_gradient,
            ));
        }
        if self.coords.needs_reinitialization(&self.current) {
            return None;
        }
        let s = self.coords.displacement(&self.current, &prev.system).ok()?;
        let frame = CoordinateFrame::new(self.coords.as_ref(), &self.current).ok()?;
        let y = frame.gradient_to_q(raw_gradient);
        (s.nrows() == y.nrows() && y.nrows() == prev.point.raw_gradient.nrows())
            .then(|| (s, y - &prev.point.raw_gradient))
    }

    fn step(&mut self, results: Vec<EvalOutput>) -> MoptResult<IterationReport> {
        let results = match self.axis_due() {
            Some(wanted) => match self.start_axis(results, wanted)? {
                Ok(report) => return Ok(report),
                Err(results) => results,
            },
            None => results,
        };
        let results = match self.refinement_due()? {
            Some(settings) => match self.start_refinement(results, settings)? {
                Ok(report) => return Ok(report),
                Err(results) => results,
            },
            None => results,
        };
        let mut notes = std::mem::take(&mut self.pending_notes);

        // Assemble the surface: calculators, bias potentials, and state combination.
        let ctx = TermContext::new(self.iteration, &self.initial, None);
        let request = self.request();
        let mut spin_squares: Vec<SpinSquare> = self
            .pending
            .iter()
            .zip(&results)
            .filter_map(|(task, out)| {
                let value = out.orbitals.as_ref()?.spin_square?;
                let s = 0.5 * (f64::from(task.system.spin_charge.multiplicity) - 1.0);
                Some(SpinSquare {
                    label: task.label.clone(),
                    value,
                    exact: s * (s + 1.0),
                })
            })
            .collect();
        let mut program_outputs: Vec<(String, String)> = self
            .pending
            .iter()
            .zip(&results)
            .filter_map(|(task, out)| {
                let text = out.orbitals.as_ref()?.program_output.clone()?;
                Some((task.label.clone(), text))
            })
            .collect();
        let verifying = std::mem::take(&mut self.verify_hessian);
        // Kept for the check of the branching plane of a crossing search.
        let for_crossing = (self.settings.crossing_check.is_some() && self.surface.is_two_state())
            .then(|| results.clone());
        // The energies and gradients of the evaluations (no Hessians), for the two states of
        // a gradient projection at this structure.
        let light: Option<Vec<EvalOutput>> = self.surface.is_two_state().then(|| {
            results
                .iter()
                .map(|r| EvalOutput::energy_gradient(r.energy, r.gradient_bohr.clone()))
                .collect()
        });
        // Kept for a model Hessian of a surface of two states, which goes through its
        // combiner like an exact one (it needs the energies and gradients only).
        let model_due = self.settings.exact_hessian_interval.is_none()
            && self.model.is_some()
            && self
                .iteration
                .is_multiple_of(self.settings.model_hessian_interval.max(1));
        let for_model = if model_due { light.clone() } else { None };
        // Kept for the case that the step from here is taken back.
        let mut kept_results: Option<Vec<EvalOutput>> = self.can_take_back().then(|| {
            results
                .iter()
                .map(|r| EvalOutput::energy_gradient(r.energy, r.gradient_bohr.clone()))
                .collect()
        });
        // The Hessians of the terms only where something reads them: a method or enhancer of
        // the step (the methods with a Hessian, GPMin, TRIM), or an iteration that asks for a
        // Hessian anyway (the exact Hessian, the mode kill). Gradient-only methods do without.
        let term_hessians = self.methods.iter().any(|m| {
            m.generator.uses_bias_hessian() || m.enhancers.iter().any(|e| e.uses_bias_hessian())
        });
        let mut surf = if term_hessians {
            self.surface
                .evaluate(&self.current, &request, results, &ctx)?
        } else {
            self.surface
                .evaluate_as_requested(&self.current, &request, results, &ctx)?
        };
        let seam_now: Option<SeamPoint> = match light {
            Some(light) => self
                .surface
                .crossing_states(&self.current, &EvalRequest::ENERGY_GRAD, light, &ctx)?
                .and_then(
                    |c| match (&c.states.energies[..], &c.states.gradients[..]) {
                        ([e1, e2], [g1, g2]) => Some(SeamPoint {
                            x: self.current.coords_flat_bohr(),
                            gap: e1 - e2,
                            difference: col_norm(&(g1 - g2)),
                            mean_energy: 0.5 * (e1 + e2),
                            mean_gradient: Col::from_fn(g1.nrows(), |i| 0.5 * (g1[i] + g2[i])),
                            plane: c.plane,
                        }),
                        _ => None,
                    },
                ),
            None => None,
        };
        let crossing_report = seam_now.as_ref().map(|s| CrossingReport {
            gap: s.gap,
            gradient_difference: s.difference,
        });
        if !self.settings.fragments.is_empty() {
            average_over_fragments(&mut surf.total.gradient_bohr, &self.settings.fragments);
            average_over_fragments(&mut surf.raw.gradient_bohr, &self.settings.fragments);
        }
        if surf.raw.hessian_bohr.is_some() {
            self.hessian_owed = false;
        }
        // A step after which the energy rose by much more than the model allows is taken back:
        // from here on the iteration is that of the structure before it, with the Hessian
        // updated by the pair of the step.
        let mut back_pair: Option<(Col<f64>, Col<f64>)> = None;
        let mut step_taken_back = false;
        match self.take_step_back(&surf)? {
            Some(back) => {
                step_taken_back = true;
                surf = back.surface;
                kept_results = Some(back.results);
                spin_squares = back.spin_squares;
                program_outputs.clear();
                back_pair = back.pair;
                notes.push(back.note);
            }
            None => self.taken_back_in_row = 0,
        }
        let exact_now = surf.raw.hessian_bohr.is_some();
        let molecules = self.molecules_here()?;
        let hessian_eigenvalues = match surf.total.hessian_bohr.as_ref() {
            Some(h) if exact_now => {
                let projected = if self.settings.rigid_body_invariant {
                    project_out_tr_rot_hessian(&self.current, h, false)
                } else {
                    h.clone()
                };
                let (values, _) = symmetric_eigen(&projected)?;
                Some(
                    values
                        .iter()
                        .copied()
                        .filter(|v| v.abs() > 1e-10)
                        .collect::<Vec<f64>>(),
                )
            }
            _ => None,
        };
        let raw_energy = surf.raw.energy;
        let biased_energy = surf.total.energy;
        let biased_grad = surf.total.gradient_bohr;

        // Coordinates whose definition is about to break down at this structure are set up
        // anew here, before anything is expressed in them.
        if self.coords.needs_reinitialization(&self.current) {
            self.reinitialize_coordinates(&mut notes)?;
        }

        // Transform to the optimizer's coordinates.
        let frame = CoordinateFrame::new(self.coords.as_ref(), &self.current)?;
        // The rigid motions of this structure, where the surface does not change under them
        // and the coordinates are Cartesian (internal coordinates have none).
        let inertia_basis = (self.coords.is_cartesian() && self.settings.rigid_body_invariant)
            .then(|| build_tr_rot_basis(&self.current, false));
        // The kept Hessian has no curvature along the rigid motions of the structure it belongs
        // to: an exact Hessian is projected when it is taken over (its curvatures there are
        // those of its noise), an updated one after every update (below, `-update_proj`).
        let raw_curvature = molecules
            .as_ref()
            .filter(|_| exact_now)
            .map(|m| m.curvature(&surf.raw.gradient_bohr));
        if let Some(h) = &surf.raw.hessian_bohr {
            self.hessian = frame.hessian_to_q(h);
            // The second derivatives along steps that turn the molecules.
            if let Some(c) = &raw_curvature {
                self.hessian += c;
            }
            project_out_rigid(&mut self.hessian, inertia_basis.as_ref());
            // An exact Hessian has its lowest modes right: the next refinement waits as after
            // one.
            self.last_refinement = Some(self.iteration);
        }
        // Model Hessian (MultiOptPy: every `-mfc` iterations when `-fc` is not used).
        let mut model_line: Option<String> = None;
        let model_now = self.settings.exact_hessian_interval.is_none()
            && surf.raw.hessian_bohr.is_none()
            && self
                .iteration
                .is_multiple_of(self.settings.model_hessian_interval.max(1));
        let model_now = match (&self.model, model_now) {
            (Some(model), true) => {
                let mut h = model
                    .hessian(&self.current, &surf.raw.gradient_bohr)
                    .context(format!("model Hessian '{}'", model.name()))?;
                // Only where the surface itself is not invariant: constraints that pin the frame
                // (frozen atoms, fixed coordinates) have their own projection, and the bonds to
                // the frozen atoms give the model its curvature there.
                if !self.settings.rigid_body_invariant
                    && !breaks_rigid_body(&self.settings.constraints)
                    && !self.current.has_pbc()
                {
                    let scale = self
                        .methods
                        .iter()
                        .find_map(|m| m.generator.initial_hessian_scale())
                        .unwrap_or(1.0);
                    h = with_rigid_body_curvature(&self.current, &h, scale);
                }
                let finite = (0..h.nrows()).all(|i| (0..h.ncols()).all(|j| h[(i, j)].is_finite()));
                // The names of MultiOptPy's own models are for comparison with it, and `ts` made
                // the lowest mode a negative one on purpose.
                let as_it_is = self.settings.model_hessian.as_deref().is_some_and(|n| {
                    crate::model_hessian::ModelSpec::parse(n).is_ok_and(|s| s.legacy || s.ts)
                });
                if finite && !as_it_is && !self.current.has_pbc() {
                    let rigid = self
                        .settings
                        .rigid_body_invariant
                        .then(|| build_tr_rot_basis(&self.current, false));
                    h = with_least_curvature(&h, rigid.as_ref())?;
                }
                if let Some(results) = for_model {
                    let here = TermContext::new(self.iteration, &self.initial, None);
                    if let Some(through) = self
                        .surface
                        .model_hessian_of_states(&self.current, results, &here, &h)
                        .context("the model Hessian of the two states")?
                    {
                        h = through;
                    }
                }
                if self.settings.rigid_body_invariant && !self.current.has_pbc() {
                    h = project_out_tr_rot_hessian(&self.current, &h, false);
                }
                // A model can break down at a degenerate structure (MultiOptPy takes the
                // Hessian as it is, after which RS-I-RFO falls back to steepest descent for the
                // rest of the run): keep the Hessian in use and say so.
                if (0..h.nrows()).all(|i| (0..h.ncols()).all(|j| h[(i, j)].is_finite())) {
                    self.hessian = frame.hessian_to_q(&h);
                    model_line = Some(format!("Hessian: model Hessian '{}'", model.name()));
                    true
                } else {
                    notes.push(format!(
                        "Model Hessian '{}' is not finite at this structure; the current \
                         Hessian is kept.",
                        model.name()
                    ));
                    false
                }
            }
            _ => false,
        };
        if self.constraints.is_none() && !self.settings.constraints.is_empty() {
            // The eigenvector constraints resolve at the first Hessian; the resolved set is
            // what follow-up stages receive ([`Self::resolved_constraints`]).
            let h = surf.raw.hessian_bohr.as_ref();
            self.settings.constraints = self
                .settings
                .constraints
                .iter()
                .map(|c| c.resolve(&self.current, h))
                .collect::<MoptResult<_>>()
                .context("constraints")?;
            let set = ConstraintSet::new(&self.settings.constraints, &self.current, h)
                .context("constraints")?;
            notes.extend(set.notes().iter().cloned());
            self.constraints = Some(set);
        }
        // A search for a crossing point by gradient projection within hard constraints: see
        // [`seam_within_constraints`]. Its gradient replaces the pseudo-gradient of the
        // combiner, and the constraint frame takes the multipliers of the fit of the mean
        // gradient by the branching plane and the constraints together.
        let seam_within = match (&seam_now, &self.constraints) {
            (Some(s), Some(set)) if !s.plane.is_empty() => {
                Some(seam_within_constraints(set, &self.current, s, &mut notes)?)
            }
            _ => None,
        };
        let biased_grad = match &seam_within {
            Some(w) => {
                let mut g = w.gradient.clone();
                if !self.settings.fragments.is_empty() {
                    average_over_fragments(&mut g, &self.settings.fragments);
                }
                g
            }
            None => biased_grad,
        };
        let cframe = self
            .constraints
            .as_ref()
            .map(|c| {
                let of = seam_within
                    .as_ref()
                    .map_or(&biased_grad, |w| &w.multipliers_of);
                c.frame(&self.current, of)
            })
            .transpose()?;
        let projection = cframe
            .as_ref()
            .map(|cf| ConstraintProjection::new(&frame, cf))
            .transpose()?;
        // The gradient without the constraint forces decides convergence (that of a crossing
        // search within constraints has none: its multipliers are not those of this frame).
        let free_grad = match (&cframe, &seam_within) {
            (Some(_), Some(_)) => biased_grad.clone(),
            (Some(cf), None) => cf.project_gradient(&biased_grad),
            (None, _) => biased_grad.clone(),
        };
        let mut g_q = frame.gradient_to_q(&biased_grad);
        if let Some(p) = &projection {
            g_q = p.vector(&g_q);
        }
        let raw_q = frame.gradient_to_q(&surf.raw.gradient_bohr);
        let bias_curvature = molecules
            .as_ref()
            .filter(|_| surf.term_hessian.is_some())
            .map(|m| m.curvature(&(&biased_grad - &surf.raw.gradient_bohr)));
        let bias_hessian_q = surf.term_hessian.as_ref().map(|h| match &projection {
            Some(p) => p.matrix(&frame.hessian_to_q(h)),
            None => match &bias_curvature {
                Some(c) => frame.hessian_to_q(h) + c,
                None => frame.hessian_to_q(h),
            },
        });

        // Outer trust radius (uses the Hessian before this iteration's update).
        // On a gradient projection the step is judged by the function of the projected
        // gradient (`projection_trust`).
        let merit = match (&self.seam, &seam_now) {
            (Some(before), Some(now)) if self.settings.projection_trust => {
                Some(before.decrease_to(now))
            }
            _ => None,
        };
        // The prediction is that of the model the step was taken with: the energies and
        // gradients include the bias potentials, so the Hessian does as well.
        let model_hessian = self
            .previous
            .as_ref()
            .and_then(|p| p.bias_hessian.as_ref())
            .filter(|b| b.nrows() == self.hessian.nrows() && b.ncols() == self.hessian.ncols())
            .map(|b| &self.hessian + b);
        let trust_input = self.previous.as_ref().map(|p| TrustUpdateInput {
            energy: biased_energy,
            prev_energy: p.point.energy,
            prev_gradient: &p.point.gradient,
            prev_step: &p.point.step,
            prev_cartesian_step_norm: p.cartesian_step_norm,
            hessian: model_hessian.as_ref().unwrap_or(&self.hessian),
            decrease: merit,
        });
        self.trust.update(trust_input);
        self.seam = seam_now;
        notes.extend(self.trust.take_notes());

        // The inertia of a new exact or model Hessian bounds the updates after it. Where the
        // surface does not change under rigid motions, their directions are left out of the
        // count: their curvatures are zero up to the noise of the Hessian (an exact Hessian of
        // HCN had one of them at -1e-5), and counted they let the guard below skip updates of
        // a search whose inertia is fine.
        let without_rigid = |h: &Mat<f64>| match &inertia_basis {
            Some(b) if b.nrows() == h.nrows() => project_out_basis_mat(b, h),
            _ => h.clone(),
        };
        if self.settings.saddle_order > 0 && (surf.raw.hessian_bohr.is_some() || model_now) {
            self.negatives_at_reset =
                crate::opt::update::negative_curvatures(&without_rigid(&self.hessian)).ok();
        }
        // What belongs to the structure before turns with the molecules.
        if let Some(prev) = self.previous.as_mut() {
            if let Some(motion) = &prev.motion {
                prev.point.gradient = motion.turned(&prev.point.gradient);
                prev.point.raw_gradient = motion.turned(&prev.point.raw_gradient);
                prev.point.step = motion.turned(&prev.point.step);
                if !exact_now && !model_now {
                    self.hessian = motion.turned_matrix(&self.hessian);
                }
                for m in &mut self.methods {
                    if let Some(up) = m.updater.as_mut() {
                        up.map_pairs(&|v| motion.turned(v));
                    }
                }
            }
        }
        // Quasi-Newton update with the unbiased gradient.
        let mut update_debug: Vec<String> = Vec::new();
        let mut update_line: Option<String> = None;
        // The step of a pair of negative curvature that the update did not take.
        let mut not_taken: Option<Col<f64>> = None;
        let pair = match (back_pair, &self.previous) {
            (Some(pair), _) => Some(pair),
            (None, Some(prev)) => {
                let s = if prev.motion.is_some() {
                    prev.point.step.clone()
                } else {
                    self.coords.displacement(&self.current, &prev.system)?
                };
                Some((s, &raw_q - &prev.point.raw_gradient))
            }
            (None, None) => None,
        };
        if let Some((s, y)) = pair {
            let learns = self
                .methods
                .iter()
                .any(|m| m.generator.learns_negative_curvature());
            let saddle = self.settings.saddle_order > 0;
            if let Some(up) = self.methods.iter_mut().find_map(|m| m.updater.as_mut()) {
                // Secant pairs from before an exact Hessian are already contained in it; a block
                // updater must not impose them again (only the newest pair is applied, as in
                // MultiOptPy).
                if surf.raw.hessian_bohr.is_some() || model_now {
                    up.reset();
                }
                // Saddle searches learn negative curvature from the steps along the
                // transition vector (see `apply_update`).
                let negative = learns || (saddle && up.learns_saddle_curvature());
                // The secant mismatch the update acts on, for the debug level of the log (it is
                // to be compared with the noise of the gradients).
                if self.hessian.nrows() == s.nrows() && s.nrows() == y.nrows() {
                    let mismatch = &y - &self.hessian * &s;
                    update_debug.push(format!(
                        "Hessian update: |y - H s| = {:.3e}, |s| = {:.3e}, |y| = {:.3e}, s . y = {:.3e}",
                        col_norm(&mismatch),
                        col_norm(&s),
                        col_norm(&y),
                        col_dot(&s, &y)
                    ));
                }
                // In a saddle search an update may not give the Hessian more negative curvatures
                // than the saddle order or the last exact Hessian had: near convergence the steps
                // are short and the change of a gradient with noise (a relaxed environment) is
                // read as curvature, which turned soft modes negative and sent the step along
                // them (docs/source/oniom.md).
                let before = saddle.then(|| self.hessian.clone());
                let skipped = crate::opt::update::skip_reason(up.as_ref(), &s, &y, negative);
                if skipped.is_some() && col_dot(&s, &y) <= 0.0 {
                    not_taken = Some(s.clone());
                }
                if let Some(reason) = skipped {
                    update_line = Some(crate::opt::update::kept_line(reason));
                }
                if apply_update(up.as_mut(), &mut self.hessian, &s, &y, negative)? {
                    update_line = Some(crate::opt::update::updated_line(up.name()));
                    if let Some(before) = before {
                        let allowed = self
                            .settings
                            .saddle_order
                            .max(self.negatives_at_reset.unwrap_or(0));
                        if let Some(count) = crate::opt::update::keeps_inertia(
                            &without_rigid(&self.hessian),
                            allowed,
                        )? {
                            update_debug.push(format!(
                                "Hessian update skipped: it gave {count} negative curvature(s), \
                                 more than the {allowed} of the last exact Hessian and the \
                                 saddle order"
                            ));
                            self.hessian = before;
                            update_line = Some(crate::opt::update::kept_line(&format!(
                                "the update '{}' gave {count} negative curvature(s), more than the {allowed} allowed, and was undone",
                                up.name()
                            )));
                        }
                    }
                }
                // The secant pair joins two structures and is not orthogonal to the rigid
                // motions of the newer one, so an update puts curvature along them. A Hessian
                // that was not updated (a pair skipped, or undone by the guard) belongs to the
                // structure before and is brought to this one as well.
                if self.settings.project_updates {
                    project_out_rigid(&mut self.hessian, inertia_basis.as_ref());
                }
            }
        }
        // The products of a refinement at this structure, imposed on the updated Hessian.
        let mut refined_line: Option<String> = None;
        if let Some(search) = self.refined.take() {
            if self.coords.is_cartesian() && self.hessian.nrows() == self.current.dof() {
                search.update(&mut self.hessian);
                project_out_rigid(&mut self.hessian, inertia_basis.as_ref());
                if self.settings.saddle_order > 0 {
                    self.negatives_at_reset =
                        crate::opt::update::negative_curvatures(&without_rigid(&self.hessian)).ok();
                }
                refined_line = Some(format!(
                    "Hessian: lowest modes refined from {} gradient(s) at displaced structures",
                    search.len()
                ));
            }
        }

        // The line of the log about the Hessian that is kept (see `updated_hessian`): every
        // iteration of a method with a Hessian has one, and its eigenvalues with it.
        let keeps_hessian = self
            .methods
            .iter()
            .any(|m| m.updater.is_some() || m.generator.uses_hessian());
        self.last_hessian_update = if keeps_hessian {
            let exact_line = surf
                .raw
                .hessian_bohr
                .is_some()
                .then(|| "Hessian: exact, computed at this structure".to_string());
            let mut lines: Vec<String> = exact_line.into_iter().chain(model_line).collect();
            match update_line {
                Some(line) => lines.push(line),
                None if lines.is_empty() && refined_line.is_some() => {}
                None if lines.is_empty() && self.previous.is_none() => lines
                    .push("Hessian: the initial one (no update before the first step)".to_string()),
                None if lines.is_empty() => lines.push(crate::opt::update::kept_line(
                    "the method has no update formula",
                )),
                None => {}
            }
            lines.extend(refined_line);
            Some(lines.join("\n"))
        } else {
            if self.iteration == 0 {
                notes.push(format!(
                    "No Hessian is kept by '{}': no eigenvalues are shown.",
                    self.settings.methods.join(" + ")
                ));
            }
            None
        };

        // A search for a conical intersection steps on the projected gradient, which has no part
        // along the second direction `y` of the branching plane, and the Hessian of the
        // projection has `y` as an eigenvector (`P W P`, `pes::combine::projection`). A
        // quasi-Newton Hessian learns its couplings with `y` from the steps, and the update does
        // not take a pair of negative curvature: after such a step along `y` the Hessian keeps a
        // soft direction there, coupled to directions with gradient, and the next steps run the
        // same way. Measured on ozone S1/S2 of GFN0-xTB with `y` without rigid-body motions: 180
        // steps of 0.01 Bohr, about 86 % along `y` (the mean energy rising by 1.3e-3 Hartree a
        // step), 138 of 207 updates skipped, until the two states ran parallel. Where the step
        // of a pair not taken went at least half along `y`, the Hessian is given `y` as an
        // eigenvector of its own curvature.
        if let (Some(y), Some(s)) = (
            self.seam.as_ref().and_then(|p| p.plane.get(1)),
            not_taken.as_ref(),
        ) {
            if self.coords.is_cartesian()
                && y.nrows() == self.hessian.nrows()
                && s.nrows() == y.nrows()
                && col_dot(s, y).abs() >= ALONG_THE_SECOND_DIRECTION * col_norm(s)
            {
                decouple(&mut self.hessian, y);
                update_debug.push(
                    "Hessian: the second direction of the branching plane made an eigenvector \
                     (a step along it gave a pair of negative curvature that the update does not \
                     take)"
                        .to_string(),
                );
            }
        }
        // How the constraints are kept at this iteration (before the step input borrows the
        // optimizer).
        // On a search for a crossing point by gradient projection without hard constraints, the
        // null space is that of the seam and of the rigid motions alone.
        let nothing_held = (cframe.is_none()
            && self.seam.is_some()
            && (self.settings.constraint_method_given || self.settings.null_space_seam)
            && self.settings.constraint_method == ConstraintMethod::NullSpace
            && self.coords.is_cartesian()
            && self.settings.fragments.is_empty())
        .then(|| ConstraintFrame::nothing_held(self.current.dof()));
        let method =
            self.constraint_method_here(cframe.is_some() || nothing_held.is_some(), &mut notes)?;
        let rigid = inertia_basis.or_else(|| self.internal_rigid_basis(&frame));
        let x = self.current.coords_flat_bohr();
        let step_hessian = match (&projection, &cframe) {
            (Some(p), Some(cf)) => p.hessian(&self.hessian, &frame.hessian_to_q(&cf.curvature)),
            _ => self.hessian.clone(),
        };
        let input = StepInput {
            iteration: self.iteration,
            cartesian: &x,
            energy: biased_energy,
            gradient: &g_q,
            raw_gradient: &raw_q,
            previous: self.previous.as_ref().map(|p| &p.point),
            hessian: &step_hessian,
            bias_hessian: bias_hessian_q.as_ref(),
            rigid_body_basis: rigid.as_ref(),
            project_updates: self.settings.project_updates,
            saddle_order: self.settings.saddle_order,
            system: Some(&self.current),
            cartesian_coordinates: self.coords.is_cartesian(),
            frame: Some(&frame),
            cartesian_gradient: Some(&free_grad),
            basis: None,
        };
        // -constraint_method nullspace: the methods with a Hessian take their step in the null
        // space of the constraints and of the rigid motions, with the Hessian of the
        // Lagrangian reduced to it (no stiffness across the constraints); the step comes back
        // through the basis. Methods without a Hessian keep the full coordinates (the same
        // steps). The enhancers see the full input and step.
        // On a search for a crossing point by gradient projection the basis leaves out the
        // branching plane as well: the energy is minimized within the seam, where the reduced
        // pseudo-gradient is the reduced mean gradient, and the gap is closed by a Newton step
        // along the difference gradient taken into the null space of the constraints alone.
        let seam_plane: Vec<Col<f64>> = match (&self.seam, method) {
            (Some(s), ConstraintMethod::NullSpace) => s.plane.clone(),
            _ => Vec::new(),
        };
        let reduced = match (cframe.as_ref().or(nothing_held.as_ref()), method) {
            (Some(cf), ConstraintMethod::NullSpace) => {
                let ns = self.null_space_basis(&frame, cf, g_q.nrows(), &seam_plane)?;
                let gap = match (&self.seam, seam_plane.first()) {
                    (Some(s), Some(x1)) => {
                        // Cartesian coordinates (`constraint_method_here`).
                        let within = self.null_space_basis(&frame, cf, g_q.nrows(), &[])?;
                        let x1q = frame.gradient_to_q(x1);
                        let xc = within.reduce(&x1q);
                        // `seam_within_constraints` has refused a difference gradient along
                        // the constraints and noted a small share of it within them.
                        let kept = xc.norm_l2();
                        // dE changes by |g1 - g2| x1 . u = |g1 - g2| |xc| along the unit u.
                        let u = within.expand(&xc) * faer::Scale(1.0 / kept);
                        // Right at the crossing both can vanish (the lower and the upper root
                        // of a cone have no difference gradient at its tip), and their quotient
                        // would throw the search off the seam again and again.
                        let slope = s.difference * kept;
                        let alpha = -s.gap * slope / (slope * slope + FLAT_GAP * FLAT_GAP);
                        // Judged by the mean gradient within the seam and the constraints, and
                        // the gap along u as the pseudo-gradient has it (2 dE): the projected
                        // pseudo-gradient does not vanish at the crossing point where the
                        // difference gradient is not orthogonal to the constraints.
                        let judged = ns.expand(&ns.reduce(&g_q)) + &u * faer::Scale(2.0 * s.gap);
                        Some((&u * faer::Scale(alpha), judged))
                    }
                    _ => None,
                };
                let (gap, seam_judged) = match gap {
                    Some((step, judged)) => (Some(step), Some(judged)),
                    None => (None, None),
                };
                // Said where the method was asked for; the default says nothing about it.
                for m in &self.methods {
                    if m.generator.null_space() == NullSpaceStep::SameAsProjection
                        && !self.null_space_said
                        && self.settings.constraint_method_given
                    {
                        notes.push(format!(
                            "-constraint_method nullspace: '{}' uses no Hessian, so its steps \
                             are those of the projection",
                            m.method
                        ));
                    }
                }
                if !self.null_space_said {
                    notes.push(format!(
                        "Null-space method: {} of {} coordinates free ({} pinned, {} independent \
                         constraint and rigid-motion directions, {} redundant); the step methods \
                         with a Hessian take the Hessian of the Lagrangian there",
                        ns.dimension(),
                        ns.coordinates(),
                        ns.pinned(),
                        ns.rank(),
                        ns.redundant()
                    ));
                    self.null_space_said = true;
                }
                if ns.nearly_parallel() && !self.parallel_said {
                    self.parallel_said = true;
                    notes.push(format!(
                        "Null-space method: two of the constraint and rigid-motion directions are \
                         nearly parallel (smallest singular value {:.1e} of the largest)",
                        ns.smallest_kept().unwrap_or(0.0)
                    ));
                }
                let lagrangian = &self.hessian - frame.hessian_to_q(&cf.curvature);
                Some(ReducedStep {
                    z: ns.full_basis(),
                    gradient: ns.reduce(&g_q),
                    raw_gradient: ns.reduce(&raw_q),
                    hessian: ns.reduce_matrix(&lagrangian),
                    bias_hessian: bias_hessian_q.as_ref().map(|b| ns.reduce_matrix(b)),
                    previous: self.previous.as_ref().map(|p| PreviousPoint {
                        energy: p.point.energy,
                        gradient: ns.reduce(&p.point.gradient),
                        raw_gradient: ns.reduce(&p.point.raw_gradient),
                        step: ns.reduce(&p.point.step),
                    }),
                    gap,
                    seam_judged,
                })
            }
            _ => None,
        };
        let mut proposals = Vec::with_capacity(self.methods.len());
        for m in &mut self.methods {
            let within_basis = reduced
                .as_ref()
                .filter(|_| m.generator.null_space() == NullSpaceStep::Reduced);
            let mut dq = match within_basis {
                // Nothing left to move (the constraints, the rigid motions and a seam take
                // every coordinate): no step within the basis, as the projection takes none.
                Some(r) if r.z.ncols() == 0 => Col::zeros(r.z.nrows()),
                Some(r) => {
                    let within = StepInput {
                        gradient: &r.gradient,
                        raw_gradient: &r.raw_gradient,
                        previous: r.previous.as_ref(),
                        hessian: &r.hessian,
                        bias_hessian: r.bias_hessian.as_ref(),
                        rigid_body_basis: None,
                        basis: Some(&r.z),
                        ..input
                    };
                    let t = m.generator.propose(&within).context(m.method.clone())?;
                    &r.z * &t
                }
                None => m.generator.propose(&input).context(m.method.clone())?,
            };
            for e in &mut m.enhancers {
                dq = e.enhance(&input, dq).context(e.name().to_string())?;
            }
            // The step that closes the gap of a crossing search joins the steps within the
            // basis, which leaves out the difference gradient; a method that takes the full
            // coordinates has the gap term `2 dE P_c x1` in its gradient and closes the gap
            // by it, as with the projection.
            if let Some(gap) = within_basis.and_then(|r| r.gap.as_ref()) {
                dq += gap;
            }
            proposals.push(dq);
        }
        let mut dq = blend(&proposals, &free_grad, &self.methods, &mut notes);
        if let Some(p) = &projection {
            dq = p.vector(&dq);
        }

        let dx = back_transform(
            self.coords.as_ref(),
            &self.current,
            &dq,
            &BackTransformOptions::default(),
        )?;
        let self_limited = self
            .methods
            .iter()
            .all(|m| m.generator.controls_step_length());
        let dx = if self_limited && self.settings.trust.max.is_none() {
            dx
        } else {
            self.trust.cap(dx)
        };
        ensure_finite_step(&dx, &self.settings.methods)?;
        let step_norm = Quantity::<Bohr>::new(col_norm(&dx));
        let moved = match &molecules {
            Some(m) => m.moved(&dx),
            None => &x + &dx,
        };
        let next = self.placed_on_constraints(&moved)?;
        if let Some(c) = &self.constraints {
            notes.extend(c.lenient_notes());
        }
        let displacement = {
            let whole = next.coords_flat_bohr() - &x;
            // The first iteration is judged by the step itself, unless the constraints move the
            // structure further than that (constraints that waited for the first Hessian: their
            // targets are met by no structure before): from a minimum the step is nothing, and the
            // run ended as converged with the targets unmet.
            let further = self.constraints.is_some()
                && col_norm(&whole) > (1.0 + 1e-6) * col_norm(&dx) + 1e-10;
            if self.iteration == 0 && !further {
                dx.clone()
            } else {
                whole
            }
        };
        // A search on two states that removes rigid-body motions is judged by its gradient
        // without them. The second direction of the branching plane of a MECI search is carried
        // over from the structures before (branching plane updating) and has a part along the
        // rigid-body motions of this one, which goes into the composite gradient, and no step
        // of the search can remove that part (measured on a model of two states of three atoms:
        // a search stood for 226 iterations at a composite gradient of 1.3e-4 Hartree/Bohr
        // whose part along the rigid-body motions was 99.99 % of its length). On one state, and
        // on the other combinations of two states, the gradient has no such part.
        let judged = if let Some(seam) = reduced.as_ref().and_then(|r| r.seam_judged.clone()) {
            seam
        } else if self.surface.is_two_state()
            && self.settings.rigid_body_invariant
            && !self.current.has_pbc()
        {
            project_out_basis_vec(&build_tr_rot_basis(&self.current, false), &free_grad)
        } else {
            free_grad.clone()
        };
        let mut convergence = self.settings.criteria.check(&judged, &displacement);
        // The check of a converged structure by a checked Hessian evaluates the same structure
        // again: it met every criterion at the iteration before, and this one judges its order.
        // Its forces must still meet theirs (the environment of the relaxed surface is relaxed
        // tighter for the check); the step that the exact Hessian proposes from it is not a
        // criterion again, since along the soft modes of a relaxed surface (curvatures of 3e-4
        // Hartree/Bohr^2 next to a gradient noise of 1e-5) it runs to several times the
        // displacement threshold however close the structure is (chorismate mutase: 4.7e-3
        // Bohr at a force of 1.2e-5, and the search wandered for 20 iterations after it).
        // The same holds for every check of the mode kill: on the relaxed surface of ONIOM
        // microiterations a minimization of the mapper (vinyl alcohol in two waters) ran its
        // 400 iterations between convergence and a check whose tighter environment changed
        // the proposed step, each time judged again on the displacement.
        let verified_by_forces = verifying
            && self.settings.mode_kill.is_some()
            && !convergence.converged
            && convergence.max_force < self.settings.criteria.max_force
            && convergence.rms_force < self.settings.criteria.rms_force;
        if verified_by_forces {
            convergence.converged = true;
            notes.push(format!(
                "The structure converged at the iteration before; its check meets the criteria of \
                 the forces (the step of {:.2e} Bohr that its exact Hessian proposes is not judged \
                 again).",
                convergence.max_displacement.value()
            ));
        }

        // Mode kill: a converged structure must not have more imaginary modes than asked.
        let mut after = AfterConvergence::Finish;
        if let Some(mk) = self.settings.mode_kill.filter(|_| convergence.converged) {
            let order = self.settings.saddle_order;
            // A surface whose Hessians for a check of stability differ from those for the
            // steps is judged by a checked one (`ModeKillSettings::checked_hessian`).
            let judged = exact_now && (verifying || !mk.checked_hessian);
            if judged {
                // The one criterion of an imaginary mode (`opt::mode_kill`): the mass-weighted
                // Hessian with the masses of the atoms. In Cartesian coordinates that of the
                // optimizer's surface; in other coordinates without constraints the Cartesian
                // Hessian of the surface, the step then in Cartesian coordinates; where
                // constraints or a projection shape the space of other coordinates, the
                // Hessian in them with unit masses.
                let masses: Vec<f64> = self
                    .current
                    .masses_amu()
                    .iter()
                    .flat_map(|&m| [m, m, m])
                    .collect();
                let cartesian_total = (!self.coords.is_cartesian()
                    && self.constraints.is_none()
                    && projection.is_none())
                .then(|| surf.total.hessian_bohr.clone())
                .flatten();
                let symmetries = self
                    .settings
                    .rigid_body_invariant
                    .then(|| build_tr_rot_basis(&self.current, false));
                let (h, g, weights, basis, in_cartesian) = match &cartesian_total {
                    Some(hx) => (
                        hx.clone(),
                        biased_grad.clone(),
                        Some(masses.as_slice()),
                        symmetries.as_ref(),
                        true,
                    ),
                    None => {
                        let mut h = match &bias_hessian_q {
                            Some(b) => &step_hessian + b,
                            None => step_hessian.clone(),
                        };
                        // The Hessian of the surface itself, without what it was given for
                        // steps that turn the molecules.
                        for c in [&raw_curvature, &bias_curvature].into_iter().flatten() {
                            h -= c;
                        }
                        let cartesian = self.coords.is_cartesian();
                        (
                            h,
                            g_q.clone(),
                            cartesian.then_some(masses.as_slice()),
                            if cartesian { rigid.as_ref() } else { None },
                            false,
                        )
                    }
                };
                let (verdict, retained) = mode_kill::examine_retaining(
                    &h,
                    &g,
                    order,
                    &mk.after(self.mode_kill_rounds),
                    weights,
                    basis,
                )?;
                match verdict {
                    ModeKillVerdict::Accept { negative } => {
                        if negative < order {
                            notes.push(format!(
                                "Mode kill: the converged structure has {negative} imaginary \
                                 mode(s), fewer than the order {order} asked for."
                            ));
                        }
                    }
                    ModeKillVerdict::Displace {
                        step,
                        negative,
                        killed,
                        left,
                    } if self.mode_kill_rounds < mk.max_rounds => {
                        let dx = if in_cartesian {
                            step
                        } else {
                            back_transform(
                                self.coords.as_ref(),
                                &self.current,
                                &step,
                                &BackTransformOptions::default(),
                            )?
                        };
                        let moved = self.placed_on_constraints(&(&x + &dx))?;
                        notes.push(format!(
                            "Mode kill: the converged structure has {negative} imaginary \
                             mode(s), order {order} was asked for; leaving it along {killed} \
                             mode(s) ({}) and going on.",
                            crate::opt::mode_kill::describe_left(&left)
                        ));
                        if self.hisd_mode_kill {
                            let retained = if in_cartesian {
                                retained
                                    .iter()
                                    .map(|d| frame.displacement_to_q(d))
                                    .collect()
                            } else {
                                retained
                            };
                            self.methods = vec![ResolvedMethod::mode_kill_hisd(&retained)?];
                            notes
                                .push(format!("Mode kill: continuing with HiSD at order {order}."));
                        }
                        after = AfterConvergence::Continue(Box::new(moved));
                    }
                    ModeKillVerdict::Displace { negative, .. } if self.hisd_mode_kill => {
                        return Err(MoptError::conv(format!(
                            "HiSD mode kill exhausted {} displacements with {negative} imaginary mode(s) remaining",
                            self.mode_kill_rounds
                        )));
                    }
                    ModeKillVerdict::Displace { negative, left, .. } => {
                        notes.push(format!(
                            "Mode kill: stopped after {} displacements; {negative} imaginary \
                             mode(s) remain ({}; order {order} was asked for).{}",
                            self.mode_kill_rounds,
                            crate::opt::mode_kill::describe_left(&left),
                            if mk.checked_hessian {
                                " The structure is not a stationary point of the order asked \
                                 for: the run ends without convergence."
                            } else {
                                ""
                            }
                        ));
                        if mk.checked_hessian {
                            after = AfterConvergence::WrongOrder;
                        }
                    }
                }
            } else if verifying {
                if self.hisd_mode_kill {
                    return Err(MoptError::conv(
                        "HiSD mode kill could not verify the final Hessian",
                    ));
                }
                notes.push(
                    "Mode kill: the surface returned no Hessian; the structure is accepted \
                     unchecked."
                        .to_string(),
                );
            } else {
                notes.push(
                    "Converged; the Hessian is requested here for the mode-kill check.".to_string(),
                );
                after = AfterConvergence::CheckHessian;
            }
        }

        // A converged search for a conical intersection: check its branching plane first.
        let mut probe_start = None;
        if let (true, AfterConvergence::Finish, Some(results)) =
            (convergence.converged, &after, for_crossing)
        {
            let ctx = TermContext::new(self.iteration, &self.initial, None);
            if let Some(crossing) =
                self.surface
                    .crossing_states(&self.current, &request, results, &ctx)?
            {
                if let [x, given] = &crossing.plane[..] {
                    let states = &crossing.states;
                    let mean = Col::from_fn(x.nrows(), |i| {
                        0.5 * (states.gradients[0][i] + states.gradients[1][i])
                    });
                    let difference = &states.gradients[0] - &states.gradients[1];
                    if let Some(direction) = self.probe_seed(x)? {
                        probe_start = Some((x.clone(), given.clone(), mean, difference, direction));
                    }
                }
            }
        }

        self.last_eval = Some(LastEvaluation {
            raw_energy,
            raw_gradient: surf.raw.gradient_bohr.clone(),
            energy: biased_energy,
            gradient: biased_grad.clone(),
            iteration: self.iteration,
        });
        let coordinates = if self.coords.is_cartesian() {
            None
        } else {
            Some(CoordinateValues {
                system: self.coords.name().to_string(),
                labels: self.coords.labels(),
                values: self.coords.values(&self.current)?.iter().copied().collect(),
            })
        };
        let mut debug_notes: Vec<String> = self
            .methods
            .iter_mut()
            .flat_map(|m| m.generator.take_debug_notes())
            .collect();
        notes.extend(
            self.methods
                .iter_mut()
                .flat_map(|m| m.generator.take_notes()),
        );
        debug_notes.extend(update_debug);
        let report = IterationReport {
            iteration: self.iteration,
            system: self.current.clone(),
            energy: raw_energy,
            biased_energy,
            gradient: biased_grad.clone(),
            raw_gradient: surf.raw.gradient_bohr.clone(),
            components: surf.components,
            convergence,
            step_norm,
            trust_radius: self.trust.radius(),
            notes,
            debug_notes,
            program_outputs,
            coordinates,
            spin_squares: spin_squares.clone(),
            hessian_eigenvalues,
            crossing: crossing_report,
            step_taken_back,
        };

        if convergence.converged {
            match after {
                AfterConvergence::Finish => match probe_start {
                    Some((x, given, mean_gradient, difference, direction))
                        if self.iteration + 1 < self.settings.max_iterations =>
                    {
                        self.probe = Some(Probe {
                            report: report.clone(),
                            x,
                            difference,
                            smooth: true,
                            mean_gradient,
                            given,
                            direction,
                            done: 0,
                        });
                    }
                    _ => self.termination = Some(Termination::Converged),
                },
                AfterConvergence::CheckHessian => {
                    self.verify_hessian = true;
                    self.previous = None;
                }
                // No variant of its own (the callers match the terminations exhaustively): the
                // run stopped short of a stationary point of the order asked for, as at the
                // limit of iterations; the note of the iteration says why.
                AfterConvergence::WrongOrder => {
                    self.termination = Some(Termination::MaxIterations);
                }
                AfterConvergence::Continue(moved) => {
                    self.mode_kill_rounds += 1;
                    self.start_anew_at(*moved);
                }
            }
            if self.termination.is_none() && self.iteration + 1 >= self.settings.max_iterations {
                self.termination = Some(Termination::MaxIterations);
            }
        } else if self.is_dissociated(&next) {
            self.termination = Some(Termination::Dissociated);
        } else {
            // A step that ends where the coordinates are no longer defined leaves no secant
            // pair; the next iteration sets the coordinates up anew.
            let step_here = match &molecules {
                Some(m) => m
                    .step_to(&next.coords_flat_bohr())
                    .map(|(s, motion)| (s, Some(motion))),
                None => self
                    .coords
                    .displacement(&next, &self.current)
                    .map(|s| (s, None)),
            };
            self.previous = match step_here {
                Ok((s_q, motion)) => Some(Previous {
                    system: self.current.clone(),
                    point: PreviousPoint {
                        energy: biased_energy,
                        gradient: g_q,
                        raw_gradient: raw_q,
                        step: s_q,
                    },
                    cartesian_step_norm: step_norm,
                    motion,
                    results: kept_results,
                    spin_squares,
                    bias_hessian: bias_hessian_q,
                }),
                Err(_) if self.coords.needs_reinitialization(&next) => None,
                Err(e) => return Err(e),
            };
            self.current = next;
            if self.iteration + 1 >= self.settings.max_iterations {
                self.termination = Some(Termination::MaxIterations);
            }
        }
        self.iteration += 1;
        if self.termination.is_none() {
            match &self.probe {
                Some(probe) => self.pending = self.probe_tasks(&probe.direction)?,
                None => self.refresh_pending()?,
            }
        }
        let mut report = report;
        if self.termination.is_some() {
            // The constraints held only with a warning, once more at the end of the run.
            if let Some(summary) = self.constraints.as_ref().and_then(|c| c.lenient_summary()) {
                report.notes.push(summary);
            }
        }
        Ok(report)
    }

    /// Set the coordinate system up anew at the current structure. The Hessian is carried
    /// over through Cartesian coordinates (the initial one when the old coordinates cannot be
    /// evaluated here); what refers to the old coordinates (the previous point, the histories
    /// of the methods and of the Hessian update) is dropped.
    ///
    /// MultiOptPy: no counterpart (new in mopt-rs).
    fn reinitialize_coordinates(&mut self, notes: &mut Vec<String>) -> MoptResult<()> {
        let cartesian_hessian = CoordinateFrame::new(self.coords.as_ref(), &self.current)
            .ok()
            .map(|frame| frame.hessian_to_cartesian(&self.hessian));
        self.coords
            .initialize(&self.current)
            .context("coordinate system setup")?;
        let frame = CoordinateFrame::new(self.coords.as_ref(), &self.current)?;
        self.hessian = match cartesian_hessian {
            Some(h) => frame.hessian_to_q(&h),
            None => {
                let scale = self
                    .methods
                    .iter()
                    .find_map(|m| m.generator.initial_hessian_scale())
                    .unwrap_or(1.0);
                let n = self.coords.dim(&self.current);
                Mat::<f64>::identity(n, n) * scale
            }
        };
        self.previous = None;
        for m in &mut self.methods {
            m.generator.reset();
            if let Some(up) = m.updater.as_mut() {
                up.reset();
            }
            for e in &mut m.enhancers {
                e.reset();
            }
        }
        notes.push(format!(
            "The coordinates were set up anew at this structure: {}.",
            self.coords.name()
        ));
        Ok(())
    }

    /// The structure at the Cartesian coordinates `x` (after the step, its trust-radius cap
    /// and back-transformation) as the next iterate: superposed on the current one when the
    /// optimizer removes rigid-body motions, and then restored onto the constraints. The
    /// restore is the last thing that changes the structure, so that the constraints hold to
    /// their rounding floor in every structure the optimizer hands out (a superposition after
    /// it would leave them off by the rounding of the rotation; the constraints of an
    /// optimizer that superposes are invariant to it, and the Newton steps of the restore
    /// move no centroid and turn nothing to first order).
    ///
    /// MultiOptPy: no counterpart (new in mopt-rs; MultiOptPy projects after superposing).
    fn placed_on_constraints(&self, x: &Col<f64>) -> MoptResult<MolecularSystem> {
        let moved = self.current.with_flat_coords_bohr(x)?;
        let moved = if self.settings.rigid_body_invariant && !moved.has_pbc() {
            align_unweighted_centered(&moved, &self.current)?
        } else {
            moved
        };
        match &self.constraints {
            Some(c) => c.restore(&moved),
            None => Ok(moved),
        }
    }

    fn is_dissociated(&self, sys: &MolecularSystem) -> bool {
        let Some(limit) = self.settings.dissociation_distance.map(Quantity::value) else {
            return false;
        };
        let conn = BondConnectivity::from_system(sys, 1.2);
        if conn.fragments.len() < 2 {
            return false;
        }
        let mut min_dist = f64::INFINITY;
        for (i, fa) in conn.fragments.iter().enumerate() {
            for fb in &conn.fragments[i + 1..] {
                for &a in fa {
                    for &b in fb {
                        min_dist = min_dist.min(sys.distance(a, b).value());
                    }
                }
            }
        }
        min_dist > limit
    }
}

/// MultiOptPy's switching between two methods: the first above an RMS force of 0.05, the second
/// below 0.005, and a logistic blend in between.
pub(crate) fn blend(
    proposals: &[Col<f64>],
    gradient: &Col<f64>,
    methods: &[ResolvedMethod],
    notes: &mut Vec<String>,
) -> Col<f64> {
    if proposals.len() == 1 {
        return proposals[0].clone();
    }
    let (hi, lo, steepness, offset) = (0.05, 0.005, 10.0, 0.5);
    let rms = rms_all(gradient);
    if rms > hi {
        notes.push(format!("Switching to {}", methods[0].method));
        proposals[0].clone()
    } else if rms > lo {
        let xj = (rms - lo) / (hi - lo);
        let f = 1.0 / (1.0 + libm::exp(-steepness * (xj - offset)));
        notes.push(format!(
            "Weighted switching: {f:.3} {} {}",
            methods[0].method, methods[1].method
        ));
        &proposals[0] * f + &proposals[1] * (1.0 - f)
    } else {
        notes.push(format!("Switching to {}", methods[1].method));
        proposals[1].clone()
    }
}
