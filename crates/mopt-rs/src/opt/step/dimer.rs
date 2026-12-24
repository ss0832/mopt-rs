//! The step of the dimer method: `-opt dimer` with `-order 1`.
//!
//! The search for a saddle point of order 1 without Hessians. At every structure the optimizer
//! turns the axis of the dimer to the direction of lowest curvature with gradients at displaced
//! structures ([`crate::path::dimer::rotation::AxisSearch`]) and hands axis and curvature to
//! this method, which moves the structure ([`crate::path::dimer::translation::Translation`]):
//! uphill along the axis (a Newton step where the curvature is negative) and by an L-BFGS step
//! downhill across it.
//!
//! G. Henkelman, H. Jonsson, J. Chem. Phys. 1999, 111, 7010; A. Heyden, A. T. Bell, F. J. Keil,
//! J. Chem. Phys. 2005, 123, 224101; J. Kastner, P. Sherwood, J. Chem. Phys. 2008, 128, 014106.
//!
//! The same method as a search of its own, over points and with a second structure for the
//! axis, is [`crate::path::dimer::Dimer`] (`ieipmain -dimer`).
//!
//! MultiOptPy: no counterpart as an optimization method (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use super::{StepGenerator, StepInput};
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::{col_dot, col_norm};
use crate::math::projection::project_out_basis_vec;
use crate::opt::lowest_mode::{LowestModeSearch, LowestModeSettings};
use crate::path::dimer::rotation::{AxisSearch, AxisSettings};
use crate::path::dimer::translation::Translation;

/// Settings of the method `dimer` (named after `:` in the method string, e.g.
/// `dimer:step0.2:rotations6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DimerStepSettings {
    /// The rotations at every structure.
    pub rotation: AxisSettings,
    /// Rotations at most at the first structure, where the axis is a guess.
    pub first_rotations: usize,
    /// Largest length of a step (the coordinates' units, Bohr for structures).
    pub max_step: f64,
    /// Pairs of the L-BFGS memory.
    pub memory: usize,
}

impl Default for DimerStepSettings {
    fn default() -> Self {
        Self {
            rotation: AxisSettings {
                separation: 0.01,
                trial_angle: std::f64::consts::PI / 32.0,
                max_rotations: 16,
                rotation_tolerance: 1.0_f64.to_radians(),
                force_tolerance: 1e-3,
                subspace: true,
            },
            first_rotations: 20,
            max_step: 0.2,
            memory: 20,
        }
    }
}

impl DimerStepSettings {
    /// The settings in a method string: `dimer` and, after `:`, `stepX`, `separationX`,
    /// `rotationsN`, `firstN`, `angleX` (degrees), and `memoryN`.
    pub fn from_method(method: &str) -> MoptResult<Self> {
        let mut s = Self::default();
        let lower = method.to_ascii_lowercase();
        for option in lower.split(':').skip(1).map(str::trim) {
            let at = option
                .find(|c: char| c.is_ascii_digit() || c == '.')
                .unwrap_or(option.len());
            let (key, value) = option.split_at(at);
            let bad = || {
                MoptError::parse(format!(
                    "-opt {method}: '{option}'; the options are stepX, separationX, rotationsN, \
                     firstN, angleX (degrees), and memoryN"
                ))
            };
            let real = || {
                value
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or_else(bad)
            };
            let count = || value.parse::<usize>().map_err(|_| bad());
            match key {
                "step" => s.max_step = real()?,
                "separation" => s.rotation.separation = real()?,
                "angle" => s.rotation.rotation_tolerance = real()?.to_radians(),
                "rotations" => s.rotation.max_rotations = count()?,
                "first" => s.first_rotations = count()?,
                "memory" => s.memory = count()?,
                _ => return Err(bad()),
            }
        }
        Ok(s)
    }
}

/// What a method that steps with a dimer axis asks of the optimizer
/// ([`StepGenerator::axis_wanted`]).
#[derive(Debug, Clone)]
pub struct AxisWanted {
    /// The rotations.
    pub settings: AxisSettings,
    /// The axis to start from (optimizer coordinates); `None`: the optimizer guesses one.
    pub axis: Option<Col<f64>>,
}

/// A first axis (unit length) from the curvatures `pre` (a model Hessian; without the `excluded`
/// motions): a combination of its modes, the softer the more (`all_modes`), or its lowest mode;
/// the gradient where the modes say nothing. A single mode of a symmetric structure would keep
/// the rotations within its symmetry.
pub(crate) fn guess_axis(
    pre: &Mat<f64>,
    excluded: Option<Mat<f64>>,
    gradient: &Col<f64>,
    all_modes: bool,
) -> MoptResult<Option<Col<f64>>> {
    let settings = LowestModeSettings {
        all_modes,
        ..LowestModeSettings::default()
    };
    Ok(LowestModeSearch::new(settings, 1, pre, excluded)?.first_direction(gradient))
}

/// The line of the run log about the rotations at a structure.
pub(crate) fn axis_line(search: &AxisSearch) -> String {
    format!(
        "Dimer: axis turned with {} gradient(s) at displaced structures; curvature along it \
         {:.6} Hartree/Bohr^2",
        search.gradients(),
        search.curvature()
    )
}

/// The dimer step.
#[derive(Debug, Clone)]
pub struct DimerStep {
    settings: DimerStepSettings,
    axis: Option<Col<f64>>,
    /// Curvature along the axis; NaN before the first rotation.
    curvature: f64,
    turned: bool,
    translation: Translation,
}

impl DimerStep {
    /// The method with `settings`.
    pub fn new(settings: DimerStepSettings) -> Self {
        Self {
            settings,
            axis: None,
            curvature: f64::NAN,
            turned: false,
            translation: Translation::default(),
        }
    }
}

impl StepGenerator for DimerStep {
    fn name(&self) -> &str {
        "dimer"
    }

    fn controls_step_length(&self) -> bool {
        true
    }

    fn axis_wanted(&self) -> Option<AxisWanted> {
        let mut settings = self.settings.rotation;
        if !self.turned {
            settings.max_rotations = settings.max_rotations.max(self.settings.first_rotations);
        }
        Some(AxisWanted {
            settings,
            axis: self.axis.clone(),
        })
    }

    fn take_axis(&mut self, axis: Col<f64>, curvature: f64) {
        self.axis = Some(axis);
        self.curvature = curvature;
        self.turned = true;
    }

    fn propose(&mut self, input: &StepInput<'_>) -> MoptResult<Col<f64>> {
        if input.saddle_order != 1 {
            return Err(MoptError::config(format!(
                "-opt dimer looks for a saddle point of order 1: -order {} was given",
                input.saddle_order
            )));
        }
        let axis =
            match &self.axis {
                Some(a) if self.turned && a.nrows() == input.gradient.nrows() => a.clone(),
                _ => return Err(MoptError::unsupported(
                    "-opt dimer needs gradients at displaced structures, which are not available \
                     here",
                )),
            };
        let mask = |v: &Col<f64>| match input.rigid_body_basis {
            Some(d) if d.nrows() == v.nrows() => project_out_basis_vec(d, v),
            _ => v.clone(),
        };
        let g = mask(input.gradient);
        let max = self.settings.max_step;
        Ok(self.translation.divided(
            input.cartesian,
            &g,
            &axis,
            self.curvature,
            self.settings.memory,
            max,
            &mask,
        ))
    }

    fn reset(&mut self) {
        self.translation.clear();
    }

    fn seed_followed_modes(&mut self, directions: &[Col<f64>]) -> bool {
        let Some(first) = directions.first() else {
            return false;
        };
        let size = col_dot(first, first).sqrt();
        if !(size.is_finite() && size > 0.0) || directions.len() > 1 {
            return false;
        }
        self.axis = Some(first * (1.0 / col_norm(first)));
        true
    }

    fn take_debug_notes(&mut self) -> Vec<String> {
        vec![format!(
            "dimer: curvature along the axis {:.4e}",
            self.curvature
        )]
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::opt::state_machine::Termination;
    use crate::opt::vector::{VectorOptimizer, VectorSettings};
    use crate::pes::native::muller_brown::MB_SADDLES;
    use crate::pes::objective::MullerBrown2D;
    use crate::workflow::driver::run_vector_optimization;

    fn settings(method: &str, order: usize) -> VectorSettings {
        VectorSettings {
            methods: vec![method.to_string()],
            saddle_order: order,
            ..VectorSettings::default()
        }
    }

    #[test]
    fn both_saddles_are_found_from_gradients_and_each_iteration_is_reported_once() {
        for saddle in MB_SADDLES {
            let start = Col::from_fn(2, |i| saddle[i] + [0.08, 0.05][i]);
            let mut opt = VectorOptimizer::new(settings("dimer:step0.1", 1), start).unwrap();
            let mut seen = Vec::new();
            let out = run_vector_optimization(&mut opt, &MullerBrown2D::default(), &mut |r| {
                seen.push(r.iteration);
                assert!(
                    r.notes[0].starts_with("Dimer: axis turned with "),
                    "{:?}",
                    r.notes
                );
                Ok(())
            })
            .unwrap();
            assert_eq!(out.termination, Some(Termination::Converged));
            for k in 0..2 {
                assert!(
                    (out.x[k] - saddle[k]).abs() < 2e-3,
                    "{:?} {saddle:?}",
                    out.x
                );
            }
            assert_eq!(seen, (0..out.iterations).collect::<Vec<_>>());
            assert!(!opt.keeps_hessian());
        }
    }

    #[test]
    fn a_direction_that_is_given_is_the_first_axis() {
        let mut step = DimerStep::new(DimerStepSettings::default());
        assert!(step.axis_wanted().unwrap().axis.is_none());
        assert!(step.seed_followed_modes(&[Col::from_fn(2, |i| [3.0, 4.0][i])]));
        let wanted = step.axis_wanted().unwrap();
        assert_eq!(wanted.settings.max_rotations, 20);
        assert!((wanted.axis.unwrap()[1] - 0.8).abs() < 1e-15);
        step.take_axis(Col::from_fn(2, |i| [1.0, 0.0][i]), -1.0);
        assert_eq!(step.axis_wanted().unwrap().settings.max_rotations, 16);
    }

    #[test]
    fn a_minimum_and_a_saddle_of_higher_order_are_refused() {
        for order in [0, 2] {
            let start = Col::from_fn(2, |i| MB_SADDLES[0][i]);
            let mut opt = VectorOptimizer::new(settings("dimer", order), start).unwrap();
            let e = run_vector_optimization(&mut opt, &MullerBrown2D::default(), &mut |_| Ok(()))
                .unwrap_err();
            assert!(e.to_string().contains("of order 1"), "{e}");
        }
    }

    #[test]
    fn the_options_of_the_method_are_read() {
        let s = DimerStepSettings::from_method("dimer:step0.3:rotations2:angle3").unwrap();
        assert_eq!(s.max_step, 0.3);
        assert_eq!(s.rotation.max_rotations, 2);
        assert!((s.rotation.rotation_tolerance.to_degrees() - 3.0).abs() < 1e-12);
        assert!(DimerStepSettings::from_method("dimer:speed3").is_err());
        assert!(DimerStepSettings::from_method("dimer:step").is_err());
    }
}
