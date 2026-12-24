//! Ask/tell optimizer over a plain vector of `n` variables.
//!
//! The same step generators, Hessian updaters, step enhancers, outer trust radius, method
//! blending, and convergence test as [`super::state_machine::GeometryOptimizer`], without what
//! belongs to atoms (coordinate systems, rigid-body motion, bias potentials, dissociation).
//! Equality constraints of the variables ([`super::vector_constraints`]) are held exactly
//! when given ([`VectorOptimizer::set_constraints`]). The objective is any function `x in R^n -> (E, dE/dx, d2E/dx2)`
//! ([`crate::pes::objective::Objective`]), for example the two-variable Muller-Brown surface;
//! `n` need not be a multiple of three. Thresholds and trust radii are in the units of the
//! variables and of the objective (they are compared with the same numbers as for molecules).
//!
//! MultiOptPy: no counterpart (new in mopt-rs; MultiOptPy optimizes atomic coordinates only).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use faer::{Col, Mat};

use super::convergence::{ConvergenceCriteria, ConvergenceReport};
use super::mode_kill::{self, ModeKillSettings, ModeKillVerdict};
use super::registry::{MethodContext, MethodRegistry, ResolvedMethod};
use super::state_machine::{blend, Termination};
use super::step::ccqn::CcqnSettings;
use super::step::dimer::{axis_line, guess_axis, AxisWanted};
use super::step::{ensure_finite_step, NullSpaceStep, PreviousPoint, StepInput};
use super::trust::{OuterTrustRadius, TrustSettings, TrustUpdateInput};
use super::update::{apply_update, project_out_rigid};
use super::vector_constraints::{VectorConstraintFrame, VectorConstraintSet};
use crate::domain::Quantity;
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::math::linalg::col_norm;
use crate::math::null_space::NullSpaceBasis;
use crate::path::dimer::rotation::AxisSearch;

/// Settings of a vector optimization (the subset of `optmain`'s that applies).
#[derive(Debug, Clone)]
pub struct VectorSettings {
    /// One method, or two blended by the RMS gradient (as `-opt`). Empty: the method
    /// for the saddle order ([`super::registry::default_methods`]).
    pub methods: Vec<String>,
    /// Number of negative-curvature directions (0 = minimization).
    pub saddle_order: usize,
    /// Maximum number of iterations.
    pub max_iterations: usize,
    /// Convergence thresholds.
    pub criteria: ConvergenceCriteria,
    /// Trust radius.
    pub trust: TrustSettings,
    /// Request the exact Hessian every this many iterations.
    pub exact_hessian_interval: Option<usize>,
    /// CCQN axis and parameters (`ccqn*` methods; the axis must be a direction of length `n`).
    pub ccqn: Option<CcqnSettings>,
    /// At convergence, leave a stationary point with more negative curvatures than
    /// `saddle_order` (see [`crate::opt::mode_kill`]); off by default.
    pub mode_kill: Option<ModeKillSettings>,
    /// Take the rigid motions of [`VectorOptimizer::set_rigid_modes`] out of the kept Hessian
    /// after every update (`-update_proj`; on by default). An exact Hessian is projected when
    /// it is given either way.
    pub project_updates: bool,
}

impl Default for VectorSettings {
    fn default() -> Self {
        Self {
            methods: Vec::new(),
            saddle_order: 0,
            max_iterations: 1000,
            criteria: ConvergenceCriteria::NORMAL,
            trust: TrustSettings::default(),
            exact_hessian_interval: None,
            ccqn: None,
            mode_kill: None,
            project_updates: true,
        }
    }
}

/// Next action of a [`VectorOptimizer`].
#[derive(Debug, Clone)]
pub enum VectorAction {
    /// Evaluate the objective at `x` (with the Hessian when `need_hessian`).
    Evaluate {
        /// Point.
        x: Col<f64>,
        /// Whether the Hessian is requested.
        need_hessian: bool,
    },
    /// The optimization has terminated.
    Finished(Termination),
}

/// Summary of one iteration.
#[derive(Debug, Clone)]
pub struct VectorReport {
    /// Iteration index.
    pub iteration: usize,
    /// Point that was evaluated.
    pub x: Col<f64>,
    /// Objective value.
    pub energy: f64,
    /// Gradient.
    pub gradient: Col<f64>,
    /// Convergence test.
    pub convergence: ConvergenceReport,
    /// Norm of the step taken.
    pub step_norm: f64,
    /// Outer trust radius.
    pub trust_radius: f64,
    /// Notes from method resolution and blending.
    pub notes: Vec<String>,
}

struct Previous {
    point: PreviousPoint,
    step_norm: f64,
}

/// Ask/tell optimizer of `n` variables.
pub struct VectorOptimizer {
    settings: VectorSettings,
    methods: Vec<ResolvedMethod>,
    x: Col<f64>,
    iteration: usize,
    hessian: Mat<f64>,
    /// Scale of the unit matrix a Hessian starts from (that of the methods, 1 without one).
    initial_scale: f64,
    previous: Option<Previous>,
    trust: OuterTrustRadius,
    termination: Option<Termination>,
    pending_notes: Vec<String>,
    last_hessian_update: Option<String>,
    last: Option<(f64, Col<f64>)>,
    /// The Hessian is requested at the current point for the mode-kill check.
    verify_hessian: bool,
    /// Displacements made by the mode kill so far.
    mode_kill_rounds: usize,
    hisd_mode_kill: bool,
    mode_kill_masses: Option<Vec<f64>>,
    /// Equality constraints held exactly (none by default).
    constraints: Option<VectorConstraintSet>,
    /// Steps within the null space of the constraints ([`VectorOptimizer::step_in_null_space`]).
    null_space: bool,
    /// Whether the dimension of the null space was said.
    null_space_said: bool,
    /// The rigid motions of the variables at a point (none by default: plain variables have
    /// none).
    rigid_modes: Option<RigidModes>,
    /// The rotations of a dimer axis under way ([`crate::opt::step::dimer`]).
    axis_turn: Option<Box<AxisTurn>>,
    /// The iteration whose axis was turned.
    axis_turned: Option<usize>,
}

/// The rotations of a dimer axis at the current point: its values wait while gradients at
/// displaced points are taken.
struct AxisTurn {
    energy: f64,
    gradient: Col<f64>,
    hessian: Option<Mat<f64>>,
    search: AxisSearch,
    separation: f64,
}

/// Orthonormal vectors along which the objective does not change at a point: the rigid motions
/// of variables that describe a structure (the atoms and the cell of a variable-cell
/// optimization). See [`VectorOptimizer::set_rigid_modes`].
pub type RigidModes = Box<dyn Fn(&Col<f64>) -> MoptResult<Vec<Col<f64>>> + Send + Sync>;

impl VectorOptimizer {
    /// Start at `x0` with the default method registry.
    pub fn new(settings: VectorSettings, x0: Col<f64>) -> MoptResult<Self> {
        Self::with_registry(settings, x0, &MethodRegistry::default())
    }

    /// Start at `x0`, resolving method names in `methods`.
    pub fn with_registry(
        settings: VectorSettings,
        x0: Col<f64>,
        methods: &MethodRegistry,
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
        if x0.nrows() == 0 {
            return Err(MoptError::config("no variables to optimize"));
        }
        if x0.iter().any(|v| !v.is_finite()) {
            return Err(MoptError::config("the starting point is not finite"));
        }
        let ctx = MethodContext {
            saddle_order: settings.saddle_order,
            trust: settings.trust,
            ccqn: settings.ccqn.clone().map(Arc::new),
        };
        let resolved: Vec<ResolvedMethod> = settings
            .methods
            .iter()
            .map(|m| methods.resolve(m, &ctx))
            .collect::<MoptResult<_>>()?;
        let pending_notes = resolved.iter().flat_map(|m| m.warnings.clone()).collect();
        let scale = resolved
            .iter()
            .find_map(|m| m.generator.initial_hessian_scale())
            .unwrap_or(1.0);
        let n = x0.nrows();
        let uses_hessian = resolved.iter().any(|m| m.generator.uses_hessian());
        // A Hessian is kept where something reads it: a method that steps with it, an
        // updater, an enhancer, mode kill, exact Hessians. Methods that move by the forces
        // alone (FIRE, the gradient methods) on many variables then need no `n x n` matrix.
        let keeps_hessian = uses_hessian
            || resolved
                .iter()
                .any(|m| m.updater.is_some() || !m.enhancers.is_empty())
            || settings.mode_kill.is_some()
            || settings.exact_hessian_interval.is_some();
        let hessian = if keeps_hessian {
            Mat::<f64>::identity(n, n) * scale
        } else {
            Mat::<f64>::zeros(0, 0)
        };
        let adaptive = uses_hessian && settings.exact_hessian_interval.is_some();
        let trust = OuterTrustRadius::new(settings.trust, settings.saddle_order, adaptive);
        Ok(Self {
            settings,
            methods: resolved,
            x: x0,
            iteration: 0,
            hessian,
            initial_scale: scale,
            previous: None,
            trust,
            termination: None,
            pending_notes,
            last_hessian_update: None,
            last: None,
            verify_hessian: false,
            mode_kill_rounds: 0,
            hisd_mode_kill: false,
            mode_kill_masses: None,
            constraints: None,
            null_space: false,
            null_space_said: false,
            rigid_modes: None,
            axis_turn: None,
            axis_turned: None,
        })
    }

    /// Take the rigid motions `modes` out of the Hessian that is kept, after every update and
    /// when an exact Hessian is given (as the optimizer of structures does with the
    /// translations and rotations): `modes` gives them at a point as orthonormal vectors.
    /// Without this call nothing is taken out, which is right for plain variables.
    pub fn set_rigid_modes(&mut self, modes: RigidModes) {
        self.rigid_modes = Some(modes);
    }

    /// `P H P` on the kept Hessian with the rigid motions at the current point.
    fn project_out_rigid_modes(&mut self) -> MoptResult<()> {
        let Some(modes) = &self.rigid_modes else {
            return Ok(());
        };
        let modes = modes(&self.x)?;
        let n = self.x.nrows();
        if modes.iter().any(|m| m.nrows() != n) {
            return Err(MoptError::config(format!(
                "a rigid motion does not have {n} components"
            )));
        }
        let basis = Mat::from_fn(n, modes.len(), |i, j| modes[j][i]);
        project_out_rigid(&mut self.hessian, Some(&basis));
        Ok(())
    }

    /// Follow `directions` (one per mode of the saddle order) from the start instead of the
    /// lowest modes of the first Hessian, as [`super::state_machine::GeometryOptimizer::
    /// follow_directions`] does; the method must follow modes (`mf_rsirfo_*`).
    pub fn follow_directions(&mut self, directions: &[Col<f64>]) -> MoptResult<()> {
        let n = self.x.nrows();
        if let Some(d) = directions.iter().find(|d| d.nrows() != n) {
            return Err(MoptError::config(format!(
                "a direction to follow has {} components for {n} variables",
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
                "a direction to follow needs a method that follows modes (mf_rsirfo_*) or the \
                 dimer method (dimer)",
            ))
        }
    }

    /// Hold `constraints` exactly from now on (before the first iteration): the starting
    /// point is moved onto them, and every step stays on them.
    pub fn set_constraints(&mut self, constraints: VectorConstraintSet) -> MoptResult<()> {
        if self.iteration > 0 {
            return Err(MoptError::config(
                "constraints are set before the first iteration",
            ));
        }
        self.x = constraints
            .restore(&self.x)
            .map_err(|e| e.context("constraints at the starting point"))?;
        self.constraints = (!constraints.is_empty()).then_some(constraints);
        // The constraints project the Hessian of a step: one is kept from here on.
        let n = self.x.nrows();
        if self.constraints.is_some() && self.hessian.nrows() != n {
            self.hessian = Mat::<f64>::identity(n, n);
        }
        Ok(())
    }

    /// Take the steps in the null space of the constraints and of the rigid motions
    /// (`-constraint_method nullspace`) instead of projecting them: the methods with a Hessian
    /// see the Hessian reduced to it, without the stiffness the projection puts across the
    /// constraints and without the zero curvatures of the rigid motions. Without constraints
    /// nothing changes. A method that cannot take a reduced basis is refused.
    pub fn step_in_null_space(&mut self) -> MoptResult<()> {
        for m in &self.methods {
            if let NullSpaceStep::Unavailable(why) = m.generator.null_space() {
                return Err(MoptError::config(format!(
                    "-constraint_method nullspace: the method '{}' cannot take it: {why}; use \
                     -constraint_method projection or another method",
                    m.method
                )));
            }
        }
        self.null_space = true;
        Ok(())
    }

    /// The null space at the current point of the constraints of `frame` and of the rigid
    /// motions.
    fn null_space_basis(&self, frame: &VectorConstraintFrame) -> MoptResult<NullSpaceBasis> {
        let n = self.x.nrows();
        let mut directions: Vec<Col<f64>> = (0..frame.basis.ncols())
            .map(|k| Col::from_fn(n, |i| frame.basis[(i, k)]))
            .collect();
        if let Some(modes) = &self.rigid_modes {
            directions.extend(modes(&self.x)?);
        }
        NullSpaceBasis::new(n, &[], &directions).context("-constraint_method nullspace")
    }

    /// Number of variables.
    pub fn dimension(&self) -> usize {
        self.x.nrows()
    }

    /// Current point (the last evaluated one after termination).
    pub fn current(&self) -> &Col<f64> {
        &self.x
    }

    /// Iterations performed so far.
    pub fn iterations(&self) -> usize {
        self.iteration
    }

    /// Termination reason, once finished.
    pub fn termination(&self) -> Option<Termination> {
        self.termination
    }

    /// Select the post-displacement method for an explicit standalone mode kill.
    pub(crate) fn configure_mode_kill(&mut self, downhill: bool, masses: Option<Vec<f64>>) {
        self.mode_kill_masses = masses;
        self.hisd_mode_kill = downhill && self.settings.mode_kill.is_some();
    }

    /// Scale of the unit matrix the Hessian of the methods starts from (also when none is
    /// kept: a caller that sets a Hessian of its own builds on it).
    pub fn initial_hessian_scale(&self) -> f64 {
        self.initial_scale
    }

    /// Whether a Hessian is kept (not for methods that move by the forces alone, without
    /// updater, enhancer, mode kill, exact Hessians, or constraints).
    pub fn keeps_hessian(&self) -> bool {
        self.hessian.nrows() == self.x.nrows()
    }

    /// Current (model, exact, or updated) Hessian; empty when none is kept
    /// ([`Self::keeps_hessian`]).
    pub fn hessian(&self) -> &Mat<f64> {
        &self.hessian
    }

    /// The Hessian kept after the last iteration with the line of the log that says what it
    /// is (as [`crate::opt::state_machine::GeometryOptimizer`] gives it); `None` for the
    /// methods that keep no Hessian.
    pub(crate) fn updated_hessian(&self) -> Option<(&str, &Mat<f64>)> {
        self.last_hessian_update
            .as_deref()
            .map(|line| (line, &self.hessian))
    }

    /// Replace the current Hessian by `hessian` (a model of the objective's curvature to
    /// start from, in place of the scaled unit matrix).
    pub fn set_hessian(&mut self, hessian: Mat<f64>) -> MoptResult<()> {
        let n = self.dimension();
        if hessian.nrows() != n || hessian.ncols() != n {
            return Err(MoptError::config(format!(
                "Hessian is {}x{}, expected {n}x{n}",
                hessian.nrows(),
                hessian.ncols()
            )));
        }
        if (0..n).any(|j| (0..n).any(|i| !hessian[(i, j)].is_finite())) {
            return Err(MoptError::config("the Hessian is not finite"));
        }
        self.hessian = hessian;
        Ok(())
    }

    /// Objective value and gradient of the last evaluated point.
    pub fn last_evaluation(&self) -> Option<&(f64, Col<f64>)> {
        self.last.as_ref()
    }

    fn need_hessian(&self) -> bool {
        // A method that reads the lowest mode of the Hessian at the start has an exact one.
        let at_the_start = self.iteration == 0
            && self
                .methods
                .iter()
                .any(|m| m.generator.needs_starting_curvature());
        at_the_start
            || self.verify_hessian
            || self
                .settings
                .exact_hessian_interval
                .is_some_and(|n| n > 0 && self.iteration.is_multiple_of(n))
    }

    /// Next action.
    pub fn ask(&self) -> VectorAction {
        match self.termination {
            Some(t) => VectorAction::Finished(t),
            None if self.end_point().is_some() => VectorAction::Evaluate {
                x: self.end_point().unwrap_or_else(|| self.x.clone()),
                need_hessian: false,
            },
            None => VectorAction::Evaluate {
                x: self.x.clone(),
                need_hessian: self.need_hessian(),
            },
        }
    }

    /// Consume the objective at the point of [`Self::ask`].
    pub fn tell(
        &mut self,
        energy: f64,
        gradient: Col<f64>,
        hessian: Option<Mat<f64>>,
    ) -> MoptResult<VectorReport> {
        if self.termination.is_some() {
            return Err(MoptError::config(
                "tell() called after the optimization finished",
            ));
        }
        let n = self.dimension();
        if gradient.nrows() != n {
            return Err(MoptError::config(format!(
                "gradient has {} components, expected {n}",
                gradient.nrows()
            )));
        }
        if let Some(h) = &hessian {
            if h.nrows() != n || h.ncols() != n {
                return Err(MoptError::config(format!(
                    "Hessian is {}x{}, expected {n}x{n}",
                    h.nrows(),
                    h.ncols()
                )));
            }
        }
        if !energy.is_finite() || gradient.iter().any(|v| !v.is_finite()) {
            return Err(MoptError::calc("the objective is not finite at this point"));
        }
        let it = self.iteration;
        if self.axis_turn.is_some() {
            return self
                .axis_step(gradient)
                .map_err(|e| e.context(format!("rotation of the dimer, iteration {it}")));
        }
        if let Some(wanted) = self.axis_due() {
            if let Some(turn) = self.start_axis(energy, &gradient, &hessian, wanted)? {
                self.axis_turn = Some(Box::new(turn));
                return Ok(self.waiting_report(energy, gradient));
            }
        }
        self.step(energy, gradient, hessian)
            .map_err(|e| e.context(format!("optimizer iteration {it}")))
    }

    /// Whether the last [`Self::tell`] asks for another gradient of a dimer at a displaced
    /// point: its report is that of the point before its iteration is made.
    pub fn turning_axis(&self) -> bool {
        self.axis_turn.is_some()
    }

    /// The displaced point of the rotation under way.
    fn end_point(&self) -> Option<Col<f64>> {
        let turn = self.axis_turn.as_ref()?;
        Some(&self.x + turn.search.asked()? * turn.separation)
    }

    /// The axis a method asks to have turned at this iteration; `None` where it was, or where a
    /// converged point is checked with its Hessian.
    fn axis_due(&self) -> Option<AxisWanted> {
        if self.axis_turned == Some(self.iteration) || self.verify_hessian {
            return None;
        }
        self.methods.iter().find_map(|m| m.generator.axis_wanted())
    }

    /// `v` at `x` without the rigid motions and within the constraints.
    fn free_part(&self, x: &Col<f64>, v: &Col<f64>) -> MoptResult<Col<f64>> {
        let mut out = match &self.constraints {
            Some(c) => c.frame(x)?.project(v),
            None => v.clone(),
        };
        if let Some(modes) = &self.rigid_modes {
            for m in modes(x)? {
                let along = crate::math::linalg::col_dot(&m, &out);
                out -= &m * along;
            }
        }
        Ok(out)
    }

    /// The rotations of the axis `wanted` at the current point; `None` where nothing is left to
    /// turn.
    fn start_axis(
        &self,
        energy: f64,
        gradient: &Col<f64>,
        hessian: &Option<Mat<f64>>,
        wanted: AxisWanted,
    ) -> MoptResult<Option<AxisTurn>> {
        let n = self.dimension();
        let free = self.free_part(&self.x, gradient)?;
        let start = match (wanted.axis, hessian) {
            (Some(axis), _) if axis.nrows() == n => Some(axis),
            (_, Some(h)) => guess_axis(h, None, &free, false)?,
            _ if self.keeps_hessian() => guess_axis(&self.hessian, None, &free, false)?,
            _ => Some(free.clone()),
        };
        let Some(axis) = start.map(|a| self.free_part(&self.x, &a)).transpose()? else {
            return Ok(None);
        };
        let size = col_norm(&axis);
        if size.is_nan() || size <= 1e-8 {
            return Ok(None);
        }
        Ok(Some(AxisTurn {
            energy,
            gradient: gradient.clone(),
            hessian: hessian.clone(),
            search: AxisSearch::new(wanted.settings, free, axis * (1.0 / size)),
            separation: wanted.settings.separation,
        }))
    }

    /// Consume the gradient at the end point of the dimer; when the rotations are done, the
    /// iteration of the current point is made with the axis.
    fn axis_step(&mut self, gradient: Col<f64>) -> MoptResult<VectorReport> {
        let (Some(there), Some(mut turn)) = (self.end_point(), self.axis_turn.take()) else {
            return Err(MoptError::config("no rotation of a dimer under way"));
        };
        // Within the constraints of the displaced point first: the difference then has the
        // curvature of the constraint surface.
        let end = match &self.constraints {
            Some(c) => c.frame(&there)?.project(&gradient),
            None => gradient,
        };
        turn.search.tell(self.free_part(&self.x, &end)?);
        if turn.search.asked().is_some() {
            let shown = self.waiting_report(turn.energy, turn.gradient.clone());
            self.axis_turn = Some(turn);
            return Ok(shown);
        }
        self.axis_turned = Some(self.iteration);
        for m in &mut self.methods {
            m.generator
                .take_axis(turn.search.axis().clone(), turn.search.curvature());
        }
        let line = axis_line(&turn.search);
        let mut report = self.step(turn.energy, turn.gradient, turn.hessian)?;
        report.notes.insert(0, line);
        Ok(report)
    }

    /// The report of the current point before its iteration is made.
    fn waiting_report(&self, energy: f64, gradient: Col<f64>) -> VectorReport {
        let mut convergence = self
            .settings
            .criteria
            .check(&gradient, &Col::zeros(gradient.nrows()));
        convergence.converged = false;
        VectorReport {
            iteration: self.iteration,
            x: self.x.clone(),
            energy,
            gradient,
            convergence,
            step_norm: 0.0,
            trust_radius: self.trust.radius().value(),
            notes: Vec::new(),
        }
    }

    fn step(
        &mut self,
        energy: f64,
        gradient: Col<f64>,
        hessian: Option<Mat<f64>>,
    ) -> MoptResult<VectorReport> {
        let mut notes = std::mem::take(&mut self.pending_notes);
        self.last_hessian_update = None;
        let e = Quantity::new(energy);
        let exact = hessian.is_some();
        let verifying = std::mem::take(&mut self.verify_hessian);
        if let Some(h) = hessian {
            self.hessian = h;
            self.project_out_rigid_modes()?;
        }
        // With constraints: the gradient without the constraint forces moves the point, is
        // learned from, and decides convergence; the objective's gradient is reported.
        let frame = self
            .constraints
            .as_ref()
            .map(|c| c.frame(&self.x))
            .transpose()?;
        let gradient = match &frame {
            Some(f) => f.project(&gradient),
            None => gradient,
        };
        let trust_input = self.previous.as_ref().map(|p| TrustUpdateInput {
            energy: e,
            prev_energy: p.point.energy,
            prev_gradient: &p.point.gradient,
            prev_step: &p.point.step,
            prev_cartesian_step_norm: Quantity::new(p.step_norm),
            hessian: &self.hessian,
            decrease: None,
        });
        self.trust.update(trust_input);
        let mut learned = false;
        let mut update_line: Option<String> = None;
        if let Some(prev) = &self.previous {
            let y = &gradient - &prev.point.raw_gradient;
            let learns = self
                .methods
                .iter()
                .any(|m| m.generator.learns_negative_curvature());
            let saddle = self.settings.saddle_order > 0;
            if let Some(up) = self.methods.iter_mut().find_map(|m| m.updater.as_mut()) {
                if exact {
                    up.reset();
                }
                let negative = learns || (saddle && up.learns_saddle_curvature());
                let skipped =
                    crate::opt::update::skip_reason(up.as_ref(), &prev.point.step, &y, negative);
                if apply_update(
                    up.as_mut(),
                    &mut self.hessian,
                    &prev.point.step,
                    &y,
                    negative,
                )? {
                    update_line = Some(crate::opt::update::updated_line(up.name()));
                } else if let Some(reason) = skipped {
                    update_line = Some(crate::opt::update::kept_line(reason));
                }
                learned = true;
            }
        }
        // An update puts curvature along the rigid motions of the newer point; a Hessian that
        // was not updated belongs to the point before and is brought to this one as well.
        if learned && self.settings.project_updates {
            self.project_out_rigid_modes()?;
        }
        // The line of the log about the Hessian that is kept (see `updated_hessian`).
        let keeps_hessian = self
            .methods
            .iter()
            .any(|m| m.updater.is_some() || m.generator.uses_hessian());
        self.last_hessian_update = if keeps_hessian {
            let mut lines: Vec<String> = Vec::new();
            if exact {
                lines.push("Hessian: exact, computed at this point".to_string());
            }
            match update_line {
                Some(line) => lines.push(line),
                None if lines.is_empty() && self.previous.is_none() => lines
                    .push("Hessian: the initial one (no update before the first step)".to_string()),
                None if lines.is_empty() => lines.push(crate::opt::update::kept_line(
                    "the method has no update formula",
                )),
                None => {}
            }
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
        let step_hessian = match &frame {
            Some(f) => f.step_hessian(&self.hessian),
            None => self.hessian.clone(),
        };
        let input = StepInput {
            iteration: self.iteration,
            cartesian: &self.x,
            energy: e,
            gradient: &gradient,
            raw_gradient: &gradient,
            previous: self.previous.as_ref().map(|p| &p.point),
            hessian: &step_hessian,
            bias_hessian: None,
            rigid_body_basis: None,
            project_updates: self.settings.project_updates,
            saddle_order: self.settings.saddle_order,
            system: None,
            cartesian_coordinates: true,
            frame: None,
            cartesian_gradient: Some(&gradient),
            basis: None,
        };
        // The same problem within the null space of the constraints and of the rigid motions.
        let reduced = match &frame {
            Some(f) if self.null_space => {
                let ns = self.null_space_basis(f)?;
                if !self.null_space_said {
                    self.null_space_said = true;
                    notes.push(format!(
                        "Null-space method: {} of {} variables free ({} independent constraint \
                         and rigid-motion directions, {} redundant); the step methods with a \
                         Hessian take the reduced Hessian there",
                        ns.dimension(),
                        ns.coordinates(),
                        ns.rank(),
                        ns.redundant()
                    ));
                }
                let previous = self.previous.as_ref().map(|p| PreviousPoint {
                    energy: p.point.energy,
                    gradient: ns.reduce(&p.point.gradient),
                    raw_gradient: ns.reduce(&p.point.raw_gradient),
                    step: ns.reduce(&p.point.step),
                });
                let g = ns.reduce(&gradient);
                let h = ns.reduce_matrix(&self.hessian);
                Some((ns.full_basis(), g, h, previous))
            }
            _ => None,
        };
        let mut proposals = Vec::with_capacity(self.methods.len());
        for m in &mut self.methods {
            let within = reduced
                .as_ref()
                .filter(|_| m.generator.null_space() == NullSpaceStep::Reduced);
            let mut dq = match within {
                // The constraints and the rigid motions take every variable.
                Some((z, ..)) if z.ncols() == 0 => Col::zeros(z.nrows()),
                Some((z, g, h, previous)) => {
                    let within = StepInput {
                        gradient: g,
                        raw_gradient: g,
                        previous: previous.as_ref(),
                        hessian: h,
                        basis: Some(z),
                        ..input
                    };
                    let t = m.generator.propose(&within).context(m.method.clone())?;
                    z * &t
                }
                None => m.generator.propose(&input).context(m.method.clone())?,
            };
            for enh in &mut m.enhancers {
                dq = enh.enhance(&input, dq).context(enh.name().to_string())?;
            }
            proposals.push(dq);
        }
        let mut dq = blend(&proposals, &gradient, &self.methods, &mut notes);
        notes.extend(
            self.methods
                .iter_mut()
                .flat_map(|m| m.generator.take_notes()),
        );
        if let Some(f) = &frame {
            dq = f.project(&dq);
        }
        let self_limited = self
            .methods
            .iter()
            .all(|m| m.generator.controls_step_length());
        let dx = if self_limited && self.settings.trust.max.is_none() {
            dq
        } else {
            self.trust.cap(dq)
        };
        ensure_finite_step(&dx, &self.settings.methods)?;
        // The next point, back on the constraints; the step is what it moves.
        let (next, dx) = match &self.constraints {
            Some(c) => {
                let next = c.restore(&(&self.x + &dx))?;
                let moved = &next - &self.x;
                (next, moved)
            }
            None => (&self.x + &dx, dx),
        };
        let step_norm = col_norm(&dx);
        let convergence = self.settings.criteria.check(&gradient, &dx);
        // Mode kill: a converged point must not have more negative curvatures than asked.
        let mut check_hessian = false;
        let mut leave: Option<Col<f64>> = None;
        if let Some(mk) = self.settings.mode_kill.filter(|_| convergence.converged) {
            let order = self.settings.saddle_order;
            if exact {
                // Plain variables use unit masses; a variable cell supplies its atom/strain masses.
                let (verdict, retained) = mode_kill::examine_retaining(
                    &step_hessian,
                    &gradient,
                    order,
                    &mk.after(self.mode_kill_rounds),
                    self.mode_kill_masses.as_deref(),
                    None,
                )?;
                match verdict {
                    ModeKillVerdict::Accept { negative } => {
                        if negative < order {
                            notes.push(format!(
                                "Mode kill: the converged point has {negative} imaginary \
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
                        notes.push(format!(
                            "Mode kill: the converged point has {negative} imaginary mode(s), \
                             order {order} was asked for; leaving it along {killed} mode(s) \
                             ({}) and going on.",
                            crate::opt::mode_kill::describe_left(&left)
                        ));
                        if self.hisd_mode_kill {
                            self.methods = vec![ResolvedMethod::mode_kill_hisd(&retained)?];
                            notes
                                .push(format!("Mode kill: continuing with HiSD at order {order}."));
                        }
                        leave = Some(step);
                    }
                    ModeKillVerdict::Displace { negative, .. } if self.hisd_mode_kill => {
                        return Err(MoptError::conv(format!(
                            "HiSD mode kill exhausted {} displacements with {negative} imaginary mode(s) remaining",
                            self.mode_kill_rounds
                        )));
                    }
                    ModeKillVerdict::Displace { negative, .. } => notes.push(format!(
                        "Mode kill: stopped after {} displacements; {negative} imaginary \
                         mode(s) remain (order {order} was asked for).",
                        self.mode_kill_rounds
                    )),
                }
            } else if verifying {
                if self.hisd_mode_kill {
                    return Err(MoptError::conv(
                        "HiSD mode kill could not verify the final Hessian",
                    ));
                }
                notes.push(
                    "Mode kill: the objective returned no Hessian; the point is accepted \
                     unchecked."
                        .to_string(),
                );
            } else {
                notes.push(
                    "Converged; the Hessian is requested here for the mode-kill check.".to_string(),
                );
                check_hessian = true;
            }
        }
        self.last = Some((energy, gradient.clone()));
        let report = VectorReport {
            iteration: self.iteration,
            x: self.x.clone(),
            energy,
            gradient: gradient.clone(),
            convergence,
            step_norm,
            trust_radius: self.trust.radius().value(),
            notes,
        };
        if convergence.converged {
            if let Some(step) = leave {
                self.x = match &self.constraints {
                    Some(c) => c.restore(&(&self.x + &step))?,
                    None => &self.x + &step,
                };
                self.previous = None;
                self.mode_kill_rounds += 1;
                for m in &mut self.methods {
                    m.generator.reset();
                    if let Some(up) = m.updater.as_mut() {
                        up.reset();
                    }
                    for enh in &mut m.enhancers {
                        enh.reset();
                    }
                }
            } else if check_hessian {
                self.verify_hessian = true;
                self.previous = None;
            } else {
                self.termination = Some(Termination::Converged);
            }
            if self.termination.is_none() && self.iteration + 1 >= self.settings.max_iterations {
                self.termination = Some(Termination::MaxIterations);
            }
        } else {
            self.previous = Some(Previous {
                point: PreviousPoint {
                    energy: e,
                    gradient: gradient.clone(),
                    raw_gradient: gradient,
                    step: dx.clone(),
                },
                step_norm,
            });
            self.x = next;
            if self.iteration + 1 >= self.settings.max_iterations {
                self.termination = Some(Termination::MaxIterations);
            }
        }
        self.iteration += 1;
        Ok(report)
    }
}
