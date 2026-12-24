//! The rotation of a dimer: the curvature along its axis and the rotation to the lowest
//! curvature by a trial rotation and a Fourier fit of the curvature, with the gradient at the
//! end point of the rotated dimer extrapolated (no evaluation).
//!
//! With the gradient `g0` at the centre `x`, `g1` at `x + dR N`, the curvature along `N` is
//! `C = (g1 - g0) . N / dR` and the rotational force (per length) `F = -(g1 - g0)_perp / dR`.
//! A trial rotation by `phi_t` in the plane of `N` and `Theta = F / |F|` gives `C(phi_t)`; with
//! `b1 = dC/dphi(0) / 2 = -|F|`, `a1 = (C(0) - C(phi_t) + b1 sin 2 phi_t) / (1 - cos 2 phi_t)`
//! and `a0 = 2 (C(0) - a1)`, the curvature is `C(phi) = a0 / 2 + a1 cos 2 phi + b1 sin 2 phi`
//! and its minimum lies at `phi = atan(b1 / a1) / 2` (or `pi/2` further). The gradient at the
//! end point after the rotation is
//! `g1(phi) = sin(phi_t - phi) / sin phi_t g1(0) + sin phi / sin phi_t g1(phi_t)
//! + (1 - cos phi - sin phi tan(phi_t / 2)) g0`.
//!
//! One plane after the other is a steepest descent of the curvature: with stiff modes in the
//! rotational force it stops at a soft mode above the lowest one. With
//! [`AxisSettings::subspace`] every direction evaluated at the centre is kept with its product
//! `H v = (g(x + dR v) - g0) / dR`, the axis is the lowest Ritz vector of them all, and the next
//! direction is its residual (the Lanczos method, which finds the lowest mode with the fewest
//! products; for the use in saddle searches R. Malek, N. Mousseau, Phys. Rev. E 2000, 62, 7723).
//!
//! G. Henkelman, H. Jonsson, J. Chem. Phys. 1999, 111, 7010 (the dimer); A. Heyden, A. T.
//! Bell, F. J. Keil, J. Chem. Phys. 2005, 123, 224101 (one end point, the curvature from the
//! Fourier fit); J. Kastner, P. Sherwood, J. Chem. Phys. 2008, 128, 014106 (the extrapolation
//! of the gradient).
//!
//! MultiOptPy: `OtherMethod/dimer.py:DimerMethod.dimer_rotate` (which rotates with forces of
//! the wrong sign; see the module documentation of the dimer).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use crate::math::linalg::{col_dot, col_norm, symmetric_eigen, symmetrize};

/// The curvature along `axis` and the rotational force from the gradients at the centre and
/// at the end point `separation` along `axis`.
pub fn curvature_and_force(
    g0: &Col<f64>,
    g1: &Col<f64>,
    axis: &Col<f64>,
    separation: f64,
) -> (f64, Col<f64>) {
    let d = g1 - g0;
    let along = col_dot(&d, axis);
    let force = (&d - axis * along) * (-1.0 / separation);
    (along / separation, force)
}

/// The result of one rotation.
#[derive(Debug, Clone)]
pub struct Rotation {
    /// The new axis (unit length).
    pub axis: Col<f64>,
    /// The curvature along it (from the fit).
    pub curvature: f64,
    /// The angle of the rotation (rad).
    pub angle: f64,
    /// The extrapolated gradient at the new end point.
    pub end_gradient: Col<f64>,
}

/// The trial axis: `axis` turned by `trial` towards `direction` (unit, perpendicular).
pub fn trial_axis(axis: &Col<f64>, direction: &Col<f64>, trial: f64) -> Col<f64> {
    let t = axis * libm::cos(trial) + direction * libm::sin(trial);
    let n = col_norm(&t);
    t * (1.0 / n)
}

/// The rotation to the lowest curvature in the plane of `axis` and `direction` from the
/// curvature `c0` and end gradient `g1` along `axis`, the size `force` of the rotational force,
/// and the curvature `c_trial` and end gradient `g_trial` along the trial axis turned by
/// `trial`.
#[allow(clippy::too_many_arguments)]
pub fn rotate(
    axis: &Col<f64>,
    direction: &Col<f64>,
    g0: &Col<f64>,
    c0: f64,
    g1: &Col<f64>,
    force: f64,
    c_trial: f64,
    g_trial: &Col<f64>,
    trial: f64,
) -> Rotation {
    let b1 = -force;
    let a1 = (c0 - c_trial + b1 * libm::sin(2.0 * trial)) / (1.0 - libm::cos(2.0 * trial));
    let a0 = 2.0 * (c0 - a1);
    let curvature = |phi: f64| 0.5 * a0 + a1 * libm::cos(2.0 * phi) + b1 * libm::sin(2.0 * phi);
    let mut phi = if a1 == 0.0 {
        0.25 * std::f64::consts::PI
    } else {
        0.5 * libm::atan(b1 / a1)
    };
    if curvature(phi) > c0 {
        phi += 0.5 * std::f64::consts::PI;
    }
    let new_axis = trial_axis(axis, direction, phi);
    let s = libm::sin(trial);
    let end_gradient = g1 * (libm::sin(trial - phi) / s)
        + g_trial * (libm::sin(phi) / s)
        + g0 * (1.0 - libm::cos(phi) - libm::sin(phi) * libm::tan(0.5 * trial));
    Rotation {
        axis: new_axis,
        curvature: curvature(phi),
        angle: phi,
        end_gradient,
    }
}

/// After a rotation by more than this multiple of the trial angle the gradient at the new
/// end point is evaluated instead of extrapolated: the extrapolation multiplies the error of
/// the one-sided difference by up to `sin(phi) / sin(phi_t)` (measured on HCN with GFN0-xTB:
/// three rotations of about 85 degrees each turned a curvature of 0.10 into -1.6).
pub const EXTRAPOLATION_LIMIT: f64 = 3.0;

/// Settings of the rotations at one centre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisSettings {
    /// Distance from the centre to the end point (Bohr).
    pub separation: f64,
    /// Angle of the trial rotation (rad).
    pub trial_angle: f64,
    /// Rotations at most.
    pub max_rotations: usize,
    /// The rotations stop when the last one turned the axis by less than this (rad).
    pub rotation_tolerance: f64,
    /// No rotation when the rotational force (per length) is below this.
    pub force_tolerance: f64,
    /// Keep every direction evaluated at the centre and take the lowest mode of them all,
    /// instead of one plane after the other.
    pub subspace: bool,
}

#[derive(Debug, Clone)]
enum AxisPhase {
    /// The end point of the axis: at the start, and after a large rotation.
    EndPoint,
    /// A trial rotation; `direction` is the plane of the rotation.
    Trial {
        direction: Col<f64>,
        force: f64,
        trial: Col<f64>,
    },
    Done,
}

/// The rotations of a dimer at one centre: ask/tell over the gradients at its end point.
#[derive(Debug, Clone)]
pub struct AxisSearch {
    settings: AxisSettings,
    g0: Col<f64>,
    g1: Col<f64>,
    axis: Col<f64>,
    curvature: f64,
    rotations: usize,
    gradients: usize,
    phase: AxisPhase,
    /// The orthonormal directions evaluated at the centre and their Hessian products
    /// ([`AxisSettings::subspace`]).
    known: Vec<(Col<f64>, Col<f64>)>,
}

impl AxisSearch {
    /// Start from `axis` (unit length) at a centre with the gradient `g0`.
    pub fn new(settings: AxisSettings, g0: Col<f64>, axis: Col<f64>) -> Self {
        Self {
            settings,
            g1: g0.clone(),
            g0,
            axis,
            curvature: f64::NAN,
            rotations: 0,
            gradients: 0,
            phase: AxisPhase::EndPoint,
            known: Vec::new(),
        }
    }

    /// The axis (unit length) whose end point is evaluated next; `None` when the rotations are
    /// done.
    pub fn asked(&self) -> Option<&Col<f64>> {
        match &self.phase {
            AxisPhase::EndPoint => Some(&self.axis),
            AxisPhase::Trial { trial, .. } => Some(trial),
            AxisPhase::Done => None,
        }
    }

    /// The gradient at the end point of [`Self::asked`]; returns the angle (rad) by which the
    /// axis was turned, if it was.
    pub fn tell(&mut self, gradient: Col<f64>) -> Option<f64> {
        if self.settings.subspace {
            return self.tell_subspace(gradient);
        }
        let separation = self.settings.separation;
        let mut rotation = None;
        match std::mem::replace(&mut self.phase, AxisPhase::Done) {
            AxisPhase::EndPoint => {
                self.g1 = gradient;
                self.gradients += 1;
            }
            AxisPhase::Trial {
                direction,
                force,
                trial,
            } => {
                self.gradients += 1;
                let (c_trial, _) = curvature_and_force(&self.g0, &gradient, &trial, separation);
                let r = rotate(
                    &self.axis,
                    &direction,
                    &self.g0,
                    self.curvature,
                    &self.g1,
                    force,
                    c_trial,
                    &gradient,
                    self.settings.trial_angle,
                );
                self.axis = r.axis;
                self.g1 = r.end_gradient;
                self.rotations += 1;
                rotation = Some(r.angle);
                if r.angle.abs() > EXTRAPOLATION_LIMIT * self.settings.trial_angle {
                    self.curvature = r.curvature;
                    self.phase = AxisPhase::EndPoint;
                    return rotation;
                }
            }
            AxisPhase::Done => return None,
        }
        // The curvature of the (extrapolated) end point, the fit's for a quadratic surface, so
        // that the next rotation starts from consistent values.
        let (curvature, force) = curvature_and_force(&self.g0, &self.g1, &self.axis, separation);
        self.curvature = curvature;
        let turned_enough = rotation.is_some_and(|a| a.abs() < self.settings.rotation_tolerance);
        let size = col_norm(&force);
        if !turned_enough
            && self.rotations < self.settings.max_rotations
            && size > self.settings.force_tolerance
        {
            let direction = &force * (1.0 / size);
            let trial = trial_axis(&self.axis, &direction, self.settings.trial_angle);
            self.phase = AxisPhase::Trial {
                direction,
                force: size,
                trial,
            };
        }
        rotation
    }

    /// [`Self::tell`] with the subspace of all directions evaluated so far.
    fn tell_subspace(&mut self, gradient: Col<f64>) -> Option<f64> {
        let separation = self.settings.separation;
        let (direction, first) = match std::mem::replace(&mut self.phase, AxisPhase::Done) {
            AxisPhase::EndPoint => (self.axis.clone(), true),
            AxisPhase::Trial { trial, .. } => (trial, false),
            AxisPhase::Done => return None,
        };
        self.gradients += 1;
        let product = (&gradient - &self.g0) * (1.0 / separation);
        self.known.push((direction, product));
        let k = self.known.len();
        let mut small = Mat::from_fn(k, k, |i, j| col_dot(&self.known[i].0, &self.known[j].1));
        symmetrize(&mut small);
        let Ok((values, vectors)) = symmetric_eigen(&small) else {
            return None;
        };
        let mut axis = Col::<f64>::zeros(self.axis.nrows());
        let mut along = Col::<f64>::zeros(self.axis.nrows());
        for (i, (v, hv)) in self.known.iter().enumerate() {
            axis += v * vectors[(i, 0)];
            along += hv * vectors[(i, 0)];
        }
        let overlap = col_dot(&axis, &self.axis);
        if overlap < 0.0 {
            axis *= -1.0;
            along *= -1.0;
        }
        let rotation = (!first).then(|| libm::acos(overlap.abs().min(1.0)));
        self.rotations += usize::from(!first);
        self.curvature = values[0];
        self.g1 = &self.g0 + &along * separation;
        self.axis = axis;
        let residual = &along - &self.axis * self.curvature;
        let turned_enough = rotation.is_some_and(|a| a < self.settings.rotation_tolerance);
        if turned_enough
            || self.rotations >= self.settings.max_rotations
            || col_norm(&residual) <= self.settings.force_tolerance
        {
            return rotation;
        }
        let mut next = residual;
        for _ in 0..2 {
            for (v, _) in &self.known {
                let c = col_dot(v, &next);
                next -= v * c;
            }
        }
        let size = col_norm(&next);
        if size > 0.1 * self.settings.force_tolerance {
            let trial = next * (1.0 / size);
            self.phase = AxisPhase::Trial {
                direction: trial.clone(),
                force: size,
                trial,
            };
        }
        rotation
    }

    /// The axis (unit length).
    pub fn axis(&self) -> &Col<f64> {
        &self.axis
    }

    /// The curvature along the axis.
    pub fn curvature(&self) -> f64 {
        self.curvature
    }

    /// Gradients at end points taken so far.
    pub fn gradients(&self) -> usize {
        self.gradients
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn one_rotation_finds_the_lowest_mode_of_a_quadratic() {
        // E = x^T A x / 2: gradients are exact, so a single rotation in the plane of the
        // lowest mode reaches it.
        let a = Mat::from_fn(3, 3, |i, j| {
            [[1.0, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 2.0]][i][j]
        });
        let x = Col::from_fn(3, |i| [0.1, 0.2, -0.1][i]);
        let g = |p: &Col<f64>| &a * p;
        let dr = 1e-3;
        let axis = Col::from_fn(3, |i| [libm::cos(0.4), libm::sin(0.4), 0.0][i]);
        let g0 = g(&x);
        let g1 = g(&(&x + &axis * dr));
        let (c0, f) = curvature_and_force(&g0, &g1, &axis, dr);
        assert!((c0 - (libm::cos(0.4).powi(2) - 0.5 * libm::sin(0.4).powi(2))).abs() < 1e-9);
        let size = col_norm(&f);
        let direction = &f * (1.0 / size);
        let trial = std::f64::consts::PI / 32.0;
        let t = trial_axis(&axis, &direction, trial);
        let gt = g(&(&x + &t * dr));
        let (ct, _) = curvature_and_force(&g0, &gt, &t, dr);
        let r = rotate(&axis, &direction, &g0, c0, &g1, size, ct, &gt, trial);
        assert!((r.curvature + 0.5).abs() < 1e-8, "{}", r.curvature);
        assert!((r.axis[1].abs() - 1.0).abs() < 1e-8, "{:?}", r.axis);
        let exact = g(&(&x + &r.axis * dr));
        assert!(col_norm(&(&exact - &r.end_gradient)) < 1e-10);
    }

    #[test]
    fn the_subspace_finds_a_soft_lowest_mode_below_stiff_ones() {
        // Three soft modes around zero below stiff ones, as in a molecule near a transition
        // state; the axis starts at the second one.
        let k = [-0.005, 0.002, 0.004, 0.06, 0.1, 0.25, 0.3, 0.33, 0.35, 0.5];
        let n = k.len();
        let start = Col::from_fn(n, |i| [0.12, 0.97, 0.1][..].get(i).map_or(0.06, |v| *v));
        let start = &start * (1.0 / col_norm(&start));
        let x = Col::from_fn(n, |i| 0.1 - 0.02 * i as f64);
        let g = |p: &Col<f64>| Col::from_fn(n, |i| k[i] * p[i]);
        let turned = |subspace: bool| {
            let settings = AxisSettings {
                separation: 1e-3,
                trial_angle: std::f64::consts::PI / 32.0,
                max_rotations: 9,
                rotation_tolerance: 1e-3,
                force_tolerance: 1e-7,
                subspace,
            };
            let mut s = AxisSearch::new(settings, g(&x), start.clone());
            while let Some(v) = s.asked().cloned() {
                s.tell(g(&(&x + &v * 1e-3)));
            }
            s
        };
        let (planes, all) = (turned(false), turned(true));
        assert!((all.curvature() - k[0]).abs() < 1e-5, "{}", all.curvature());
        assert!(all.axis()[0].abs() > 0.99, "{:?}", all.axis());
        assert!(all.gradients() <= n);
        assert!(planes.curvature() > all.curvature());
    }
}
