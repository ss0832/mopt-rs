//! Hessian-based predictor-corrector (HPC): an LQA step predicts the next point, the surface
//! is evaluated there, and the step is taken again on the distance-weighted interpolant of
//! the surface between the last point and the predicted one ([`super::dwi`]). One
//! evaluation per step: the energy and the gradient at the corrected point come from the
//! interpolant, the Hessian from the predicted point.
//!
//! Everything is done in mass-weighted coordinates, as the method is published. MultiOptPy
//! builds the interpolant and integrates the corrector in Cartesian coordinates with
//! gradients that are not mass-weighted, and mass-weights its starting Hessian three times
//! (`docs/source/migration_paths.md`). As in MultiOptPy the corrector is integrated in 100 Euler
//! steps, the table shows the values of the surface at the predicted point, and the
//! structures are the corrected points.
//!
//! The Hessian is updated from point to point with Bofill's formula (from 2.5.0; MultiOptPy
//! and mopt-rs up to 2.4.1: BFGS where `s.y > 1e-10`). The path starts at a saddle point and
//! may cross regions where the curvature across it is negative; BFGS presumes a positive
//! definite Hessian, skipped the updates with `s.y <= 1e-10` and could not hold a negative
//! curvature, and the interpolant built on that Hessian ended the path where it is not
//! stationary: HCN (g-xTB) with its carbon or its nitrogen atom fixed "arrived" after 18 points
//! at -93.389 and -93.394 Eh (the minimum is at -93.4356), with its C-H distance held at the
//! energy of the transition state after 11 points. With Bofill's formula (SR1 and PSB, no
//! presumption of a definite Hessian) every case reaches the minima (test `irc_constraints`).
//!
//! References: H. P. Hratchian and H. B. Schlegel, J. Chem. Phys. 2004, 120, 9918 and
//! J. Chem. Theory Comput. 2005, 1, 61.
//!
//! MultiOptPy: `IRC/hpc.py:HPC` (`step`, `run`).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use faer::{Col, Mat};

use super::constraints::IrcConstraints;
use super::convergence::convergence_check;
use super::dwi::{DwiSurface, TaylorPoint};
use super::history::{HessianUpdate, PathHistory, SurfaceModel};
use super::integrator::{BranchAction, BranchStart, Integrator};
use super::lqa::lqa_step;
use super::settings::IrcSettings;
use super::space::IrcSpace;
use super::types::{rms, BranchEnd, PointRequest, PointRole, PointValue, StepRecord};
use crate::error::{MoptError, MoptResult};

/// MultiOptPy's number of Euler steps of the corrector.
pub const N_CORRECTOR: usize = 100;

/// The HPC integrator.
pub struct Hpc {
    space: Arc<IrcSpace>,
    settings: IrcSettings,
    /// Number of the point under evaluation (0: the start).
    step: usize,
    /// The point under evaluation: the start, then the predicted points.
    evaluated: Col<f64>,
    /// The last point of the path (corrected).
    x: Col<f64>,
    /// The last point of the path with the surface expanded about it.
    anchor: Option<TaylorPoint>,
    history: PathHistory,
    model: SurfaceModel,
    next: BranchAction,
    last_step: usize,
}

impl Hpc {
    /// A side from `start`.
    pub fn new(start: BranchStart) -> Self {
        // MultiOptPy: point 0, then `for iter in range(1, max_step)`.
        let last_step = start.settings.max_steps.saturating_sub(1);
        let next = BranchAction::Evaluate(PointRequest {
            x: start.x.clone(),
            need_hessian: start.settings.exact_hessian_at(0),
            role: PointRole::Path,
            step: 0,
        });
        Self {
            space: start.space,
            step: 0,
            evaluated: start.x.clone(),
            x: start.x,
            anchor: None,
            history: PathHistory::new(),
            model: SurfaceModel::new(start.hessian, HessianUpdate::Bofill),
            next,
            last_step,
            settings: start.settings,
        }
    }

    /// The corrected point on the interpolant between the last point and `predicted`.
    ///
    /// With hard constraints the interpolant is that of the surface within them: each
    /// expansion has its gradient and its Hessian on the surface at its own point, without the
    /// stiffness across it that the predictor takes, the descent stays in the tangent plane of
    /// the last point, the corrected point is put back onto the constraints, and its gradient
    /// is the one on the surface there. With the stiffness in the expansions, a held distance
    /// (a curved surface) gave a gradient across the surface of some 6e-4 (the offset of a step
    /// of 0.1 from the tangent plane) times the stiffness, ten times the gradient along the
    /// path of HCN: the descent spent its length going back and forth across the surface, the
    /// corrected points hardly moved, and the energies of the interpolant, with the energy of
    /// the stiffness in them, ended both sides by an oscillation (2.4.1 too).
    fn correct(
        &self,
        anchor: &TaylorPoint,
        predicted: TaylorPoint,
    ) -> MoptResult<(Col<f64>, TaylorPoint)> {
        let hessian = predicted.hessian.clone();
        let normals = |x: &Col<f64>| -> MoptResult<Option<Mat<f64>>> {
            self.space.constraints().map(|c| c.normals(x)).transpose()
        };
        let on_surface = |p: TaylorPoint, normals: &Option<Mat<f64>>| match normals {
            Some(q) => TaylorPoint {
                gradient: IrcConstraints::along_surface(&p.gradient, q),
                hessian: IrcConstraints::on_surface(&p.hessian, q, false),
                ..p
            },
            None => p,
        };
        let at_anchor = normals(&self.x)?;
        let at_predicted = normals(&self.evaluated)?;
        let surface = DwiSurface::new(
            on_surface(anchor.clone(), &at_anchor),
            on_surface(predicted, &at_predicted),
        );
        let reached = surface.descend_along(
            &anchor.x,
            self.settings.step_size,
            N_CORRECTOR,
            at_anchor.as_ref(),
        );
        let x = self.space.placed(&self.space.from_mw(&reached));
        let q = self.space.to_mw(&x);
        let gradient = match normals(&x)? {
            Some(n) => IrcConstraints::along_surface(&surface.gradient(&q), &n),
            None => surface.gradient(&q),
        };
        let point = TaylorPoint {
            energy: surface.energy(&q),
            gradient,
            hessian,
            x: q,
        };
        Ok((x, point))
    }
}

impl Integrator for Hpc {
    fn name(&self) -> &'static str {
        "hpc"
    }

    fn ask(&self) -> BranchAction {
        self.next.clone()
    }

    fn tell(&mut self, value: &PointValue) -> MoptResult<Option<StepRecord>> {
        if !value.is_finite() || value.gradient.nrows() != self.space.dimension() {
            return Err(MoptError::calc(format!(
                "IRC step {}: the surface returned a value that is not finite or of another size",
                self.step
            )));
        }
        self.model.observe(&self.space, &self.evaluated, value)?;
        let here = TaylorPoint {
            x: self.space.to_mw(&self.evaluated),
            energy: value.energy,
            gradient: self.space.gradient_to_mw(&value.gradient),
            // With hard constraints: the Hessian with the stiffness across them, for the
            // predictor (the same steps with both methods); the corrector takes it without the
            // stiffness (`correct`).
            hessian: self.model.total(&self.space, value),
        };
        let mut notes = Vec::new();
        let point = match self.anchor.take() {
            None => here,
            Some(anchor) => {
                let (x, point) = self.correct(&anchor, here)?;
                self.x = x;
                notes.push(format!(
                    "Bias Energy (corr) :  {}",
                    crate::core_infra::log::python_float(point.energy)
                ));
                point
            }
        };
        let bending_angle = self.history.push(point.x.clone(), point.energy);
        let record = StepRecord {
            step: self.step,
            x: self.x.clone(),
            energy: value.raw_energy,
            biased_energy: value.energy,
            rms_gradient: rms(&value.raw_gradient),
            rms_biased_gradient: rms(&value.gradient),
            arc_length: self.history.arc_length(),
            bending_angle,
            extras: Vec::new(),
            curvature: None,
            in_table: true,
            notes,
            curvature_across: super::integrator::across_path(&self.space, &self.evaluated, value)?,
        };
        let s = &self.settings;
        let arrived = self.step > s.min_points
            && convergence_check(
                &self.space.gradient_from_mw(&point.gradient),
                s.max_force,
                s.rms_force,
            );
        self.next = if self.history.reversals() >= s.oscillation_limit {
            BranchAction::Finished(BranchEnd::Oscillation)
        } else if s.stop_on_energy_rise && self.history.rose() {
            BranchAction::Finished(BranchEnd::EnergyRise)
        } else if arrived {
            BranchAction::Finished(BranchEnd::Converged)
        } else if self.step >= self.last_step {
            BranchAction::Finished(BranchEnd::MaxSteps)
        } else {
            // The predictor: an LQA step from the last point of the path (with the projected,
            // stiff Hessian with both methods; a predictor within the null space gave the same
            // minima, within 2e-5 Eh).
            let dq = lqa_step(&point.hessian, &point.gradient, s.step_size, 1e-6)?;
            self.evaluated = self.space.displaced(&self.x, &dq);
            self.step += 1;
            BranchAction::Evaluate(PointRequest {
                x: self.evaluated.clone(),
                need_hessian: s.exact_hessian_at(self.step),
                role: PointRole::Path,
                step: self.step,
            })
        };
        self.anchor = Some(point);
        Ok(Some(record))
    }

    fn current(&self) -> &Col<f64> {
        &self.x
    }
}
