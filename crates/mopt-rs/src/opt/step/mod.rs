//! Step generators (extension point).
//!
//! A step generator proposes a step `dq` in the optimizer's coordinate system from the current
//! point, the previous point, and the shared quasi-Newton Hessian. Generators never evaluate the
//! energy themselves; everything that needs another evaluation is expressed through the ask/tell
//! state machine.
//!
//! MultiOptPy: `Optimizer/` (one step generator per MultiOptPy optimizer).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

pub mod abc_fire;
pub mod adabelief;
pub mod adam;
pub mod ccqn;
pub mod cone;
pub mod conjugate_gradient;
pub mod dimer;
pub mod eve;
pub mod fire;
pub mod fire2;
pub mod gpmin;
pub mod gradient_descent;
pub mod hisd;
pub mod lbfgs;
pub mod mf_rsirfo;
pub mod mode_following;
pub mod newton;
pub mod prfo;
pub mod prodigy;
pub mod radam;
pub mod rfo_core;
pub mod rsirfo;
pub mod rsprfo;
pub mod tr_lbfgs;

use crate::coord::system::CoordinateFrame;
use crate::domain::{Hartree, MolecularSystem, Quantity};
use faer::{Col, Mat};

use crate::error::{MoptError, MoptResult};

/// Data of the previous optimizer iteration (all vectors in the optimizer's coordinates).
#[derive(Debug, Clone)]
pub struct PreviousPoint {
    /// Bias-including energy.
    pub energy: Quantity<Hartree>,
    /// Bias-including gradient.
    pub gradient: Col<f64>,
    /// Unbiased gradient.
    pub raw_gradient: Col<f64>,
    /// Step taken from the previous point to the current one.
    pub step: Col<f64>,
}

/// Input of one step proposal.
#[derive(Debug, Clone, Copy)]
pub struct StepInput<'a> {
    /// Iteration index (0-based).
    pub iteration: usize,
    /// Cartesian coordinates `x` (Bohr, length `3N`).
    pub cartesian: &'a Col<f64>,
    /// Bias-including energy.
    pub energy: Quantity<Hartree>,
    /// Bias-including gradient in the optimizer's coordinates.
    pub gradient: &'a Col<f64>,
    /// Unbiased gradient in the optimizer's coordinates.
    pub raw_gradient: &'a Col<f64>,
    /// Previous iteration, if any.
    pub previous: Option<&'a PreviousPoint>,
    /// Quasi-Newton (model / exact / updated) Hessian of the unbiased surface.
    pub hessian: &'a Mat<f64>,
    /// Exact Hessian of the bias potentials, if any.
    pub bias_hessian: Option<&'a Mat<f64>>,
    /// Orthonormal rigid-body modes to remove (Cartesian coordinates; in internal coordinates
    /// that have them only for a method that asks, [`StepGenerator::excludes_rigid_body`]).
    pub rigid_body_basis: Option<&'a Mat<f64>>,
    /// Whether a generator that keeps a Hessian of its own takes `rigid_body_basis` out of it
    /// after every update (`-update_proj`; see [`crate::opt::update::project_out_rigid`]).
    pub project_updates: bool,
    /// Number of negative-curvature directions to maximize along (0 = minimization).
    pub saddle_order: usize,
    /// Structure being optimized (elements, positions, cell), when available.
    pub system: Option<&'a MolecularSystem>,
    /// Whether the optimizer's coordinates are the Cartesian coordinates of `system`.
    pub cartesian_coordinates: bool,
    /// Linear map between Cartesian and optimizer coordinates at `system`, when available.
    pub frame: Option<&'a CoordinateFrame>,
    /// Bias-including Cartesian gradient (Hartree/Bohr), when available.
    pub cartesian_gradient: Option<&'a Col<f64>>,
    /// The orthonormal basis `Z` (optimizer coordinates x its columns) of the null space of the
    /// constraints when the input is reduced to it (`-constraint_method nullspace`): the
    /// vectors and matrices of this input are then coefficients along `Z`, the step comes back
    /// as such, and a method that needs a vector in the optimizer's coordinates (a step size per
    /// atom, the overlaps of followed modes) takes `Z v`. `None`: the full coordinates.
    pub basis: Option<&'a Mat<f64>>,
}

impl StepInput<'_> {
    /// `v` in the optimizer's coordinates: `Z v` with a null-space basis, `v` otherwise.
    pub fn in_coordinates(&self, v: &Col<f64>) -> Col<f64> {
        match self.basis {
            Some(z) => z * v,
            None => v.clone(),
        }
    }

    /// The number of the optimizer's coordinates (that of the full space with a null-space
    /// basis).
    pub fn coordinates(&self) -> usize {
        self.basis.map_or(self.gradient.nrows(), |z| z.nrows())
    }
}

/// What a step method does with `-constraint_method nullspace` (2.5.0).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NullSpaceStep {
    /// It takes the input reduced to the null space ([`StepInput::basis`]).
    Reduced,
    /// It takes the full coordinates, with the input of the projection: its steps are those of
    /// the projection. A method without a Hessian has no stiffness to leave out; the
    /// continuation of a mode kill by HiSD follows directions kept in the full coordinates.
    SameAsProjection,
    /// It cannot take a reduced input (the reason; it keeps a Hessian of its own across steps,
    /// or reads the structure itself).
    Unavailable(String),
}

/// Refuse a step with a component that is not finite (`methods` names its source).
///
/// MultiOptPy: no counterpart (new in mopt-rs). MultiOptPy checks only inside RS-I-RFO; a step
/// that is not finite from any other method moves the structure to NaN and the failure shows up
/// later, in the calculator.
pub fn ensure_finite_step(step: &Col<f64>, methods: &[String]) -> MoptResult<()> {
    if step.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(MoptError::conv(format!(
            "the step of '{}' is not finite",
            methods.join(" + ")
        )))
    }
}

/// Proposes optimization steps.
pub trait StepGenerator: Send {
    /// Canonical name (for logging).
    fn name(&self) -> &str;

    /// Whether the generator uses the quasi-Newton Hessian (MultiOptPy's `newton_tag`).
    fn uses_hessian(&self) -> bool {
        false
    }

    /// What the method does with `-constraint_method nullspace` ([`NullSpaceStep`]). The
    /// default: a method without a Hessian takes the same steps as with the projection; one with
    /// a Hessian is unavailable unless it says it takes a reduced input.
    fn null_space(&self) -> NullSpaceStep {
        if self.uses_hessian() {
            NullSpaceStep::Unavailable(
                "it has not been taught to take its steps in a reduced basis".to_string(),
            )
        } else {
            NullSpaceStep::SameAsProjection
        }
    }

    /// Whether [`Self::propose`] reads the exact Hessian of the bias potentials
    /// ([`StepInput::bias_hessian`]); the optimizer computes the Hessians of its terms only
    /// when a method or an enhancer reads them, or when the iteration asks for a Hessian
    /// anyway. The default: the methods that use the quasi-Newton Hessian.
    fn uses_bias_hessian(&self) -> bool {
        self.uses_hessian()
    }

    /// Whether the Hessian update must also learn from pairs with `s . y <= 0` (methods that
    /// rely on the quasi-Newton Hessian turning indefinite, such as CCQN). Saddle searches
    /// (`saddle_order > 0`) learn from them with every method.
    fn learns_negative_curvature(&self) -> bool {
        false
    }

    /// Scale `c` of the initial Hessian `c I` the method prefers (MultiOptPy uses `I`).
    fn initial_hessian_scale(&self) -> Option<f64> {
        None
    }

    /// Whether the method controls the step length itself, so that the optimizer's outer trust
    /// radius only applies when the user sets one (`-tr`).
    fn controls_step_length(&self) -> bool {
        false
    }

    /// Set the step factor of the method (`-d`, the `DELTA` of MultiOptPy's optimizers: the
    /// learning rate of the first-order methods, the factor on the Newton and L-BFGS
    /// steps); `false` if the method has none.
    fn set_step_factor(&mut self, _delta: f64) -> bool {
        false
    }

    /// What the method did inside its last step (the lines MultiOptPy's optimizers print
    /// while they work), for the debug level of the run log.
    fn take_debug_notes(&mut self) -> Vec<String> {
        Vec::new()
    }

    /// What went wrong inside the last step and was worked around (a Hessian whose
    /// eigenvalues could not be had, a step that was not finite): lines for the run log at
    /// its normal level, so that a fallback is never silent (new in 2.2.0).
    fn take_notes(&mut self) -> Vec<String> {
        Vec::new()
    }

    /// Whether the optimizer refines the lowest curvatures of the kept Hessian from gradients
    /// at displaced structures for this method, and how ([`crate::opt::lowest_mode`]; saddle
    /// searches in Cartesian coordinates). `None`: never.
    fn lowest_mode_refinement(&self) -> Option<crate::opt::lowest_mode::LowestModeSettings> {
        None
    }

    /// The axis that the method steps with, turned by the optimizer to the direction of lowest
    /// curvature at every structure with gradients at displaced structures (the dimer method,
    /// [`dimer`]). `None`: the method has none.
    fn axis_wanted(&self) -> Option<dimer::AxisWanted> {
        None
    }

    /// The axis of [`Self::axis_wanted`] (unit length) at the current structure and the curvature
    /// along it.
    fn take_axis(&mut self, _axis: Col<f64>, _curvature: f64) {}

    /// Whether the method reads the lowest mode of the Hessian at the start, so that a scaled
    /// identity does not do: without exact Hessians (`-fc`) and a model Hessian the optimizer
    /// then refines the lowest modes from gradients where it can
    /// ([`Self::lowest_mode_refinement`]) and asks for an exact Hessian at the start elsewhere.
    fn needs_starting_curvature(&self) -> bool {
        false
    }

    /// Whether the method is given the rigid-body modes of internal coordinates that have them
    /// (TRIC) in [`StepInput::rigid_body_basis`], as it is given those of Cartesian coordinates:
    /// a method that decides by the sign of the lowest curvature takes their small curvatures for
    /// those of the surface otherwise.
    fn excludes_rigid_body(&self) -> bool {
        false
    }

    /// Whether the optimizer may take a step of the method back when the energy rose by much
    /// more than the quadratic model allows ([`Self::step_taken_back`] then tells the method).
    fn gives_steps_back(&self) -> bool {
        false
    }

    /// The last step was taken back: the next proposal is at the point it started from, with a
    /// Hessian that has learned from it. `fraction` (below 1) is what the length of the next
    /// step is bounded by, relative to the length of that one.
    fn step_taken_back(&mut self, fraction: f64) {
        let _ = fraction;
    }

    /// Whether what the method keeps stays valid when the Hessian of a structure of several
    /// molecules is turned with them ([`crate::opt::molecules`]).
    fn follows_molecules(&self) -> bool {
        false
    }

    /// Propose a step `dq = q_{k+1} - q_k`.
    fn propose(&mut self, input: &StepInput<'_>) -> MoptResult<Col<f64>>;

    /// Forget internal history.
    fn reset(&mut self) {}

    /// Follow these directions (one per mode of the saddle order, in the coordinates of the
    /// optimization) from the start, instead of the lowest modes of the first Hessian; `false`
    /// for a method that does not follow modes.
    fn seed_followed_modes(&mut self, directions: &[Col<f64>]) -> bool {
        let _ = directions;
        false
    }
}
