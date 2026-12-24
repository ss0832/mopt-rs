//! The translation of a dimer: the L-BFGS step on the effective gradient, or the climb.
//!
//! While the curvature along the axis `N` is negative the centre moves by an L-BFGS step on
//! `g_eff = g - 2 (g . N) N` (J. Kastner, P. Sherwood, J. Chem. Phys. 2008, 128, 014106), at
//! most the largest length long; while it is positive, uphill along the axis by a step of that
//! length (G. Henkelman, H. Jonsson, J. Chem. Phys. 1999, 111, 7010). The memory is cleared when
//! the curvature changes sign.
//!
//! That is the step of [`super::Dimer`]. The optimization method `dimer`
//! ([`crate::opt::step::dimer`]) takes [`Translation::divided`]: a Newton step along the axis,
//! whose curvature is known, and an L-BFGS step across it. The structure then relaxes across the
//! axis on the way uphill too; climbing alone goes on without an end where the axis has turned to a soft
//! mode, and the curvature that changes its sign costs the memory every time.
//!
//! MultiOptPy: `OtherMethod/dimer.py:DimerMethod` moves by a fixed length in every iteration.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::VecDeque;

use faer::Col;

use crate::math::linalg::{col_dot, col_norm};

/// The memory of the L-BFGS translation.
#[derive(Debug, Clone, Default)]
pub struct Translation {
    pairs: VecDeque<(Col<f64>, Col<f64>)>,
    /// Centre and effective gradient of the last step with a negative curvature.
    last: Option<(Col<f64>, Col<f64>)>,
}

impl Translation {
    /// Forget every pair.
    pub fn clear(&mut self) {
        self.pairs.clear();
        self.last = None;
    }

    /// The step uphill along `axis` (unit length) where the curvature is positive.
    pub fn climb(&mut self, gradient: &Col<f64>, axis: &Col<f64>, max_step: f64) -> Col<f64> {
        self.clear();
        let sign = if col_dot(gradient, axis) < 0.0 {
            -1.0
        } else {
            1.0
        };
        axis * (sign * max_step)
    }

    /// The L-BFGS step at the centre `x` with `gradient` and `axis` where the curvature is
    /// negative, from at most `memory` pairs and at most `max_step` long; `mask` takes the
    /// motions out that the centre does not make.
    pub fn lbfgs(
        &mut self,
        x: &Col<f64>,
        gradient: &Col<f64>,
        axis: &Col<f64>,
        memory: usize,
        max_step: f64,
        mask: &dyn Fn(&Col<f64>) -> Col<f64>,
    ) -> Col<f64> {
        let effective = gradient - axis * (2.0 * col_dot(gradient, axis));
        if let Some((x_old, g_old)) = self.last.take() {
            let s = x - &x_old;
            let y = &effective - &g_old;
            if col_dot(&s, &y) > 1e-12 {
                self.pairs.push_back((s, y));
                while self.pairs.len() > memory {
                    self.pairs.pop_front();
                }
            }
        }
        let mut step = two_loops(&self.pairs, &effective);
        if col_dot(&step, &effective) >= 0.0 {
            self.pairs.clear();
            step = &effective * -1.0;
        }
        let step = mask(&step);
        let length = col_norm(&step);
        let step = if length > max_step {
            step * (max_step / length)
        } else {
            step
        };
        self.last = Some((x.clone(), effective));
        step
    }
}

impl Translation {
    /// The step at the centre `x` with `gradient` in two parts, each at most `max_step` long and
    /// so is their sum: along `axis` the Newton step `-(g . N) / C` where the `curvature` `C` is
    /// negative, and `max_step` uphill where it is positive; across it an L-BFGS step from at most
    /// `memory` pairs, those of the gradient itself with the axis of now taken out of them.
    #[allow(clippy::too_many_arguments)]
    pub fn divided(
        &mut self,
        x: &Col<f64>,
        gradient: &Col<f64>,
        axis: &Col<f64>,
        curvature: f64,
        memory: usize,
        max_step: f64,
        mask: &dyn Fn(&Col<f64>) -> Col<f64>,
    ) -> Col<f64> {
        if let Some((x_old, g_old)) = self.last.take() {
            self.pairs.push_back((x - &x_old, gradient - &g_old));
            while self.pairs.len() > memory {
                self.pairs.pop_front();
            }
        }
        self.last = Some((x.clone(), gradient.clone()));
        let without = |v: &Col<f64>| v - axis * col_dot(v, axis);
        let pairs: VecDeque<(Col<f64>, Col<f64>)> = self
            .pairs
            .iter()
            .map(|(s, y)| (without(s), without(y)))
            .filter(|(s, y)| col_dot(s, y) > 1e-4 * col_dot(s, s))
            .collect();
        let gradient_across = without(gradient);
        let mut across = two_loops(&pairs, &gradient_across);
        if col_dot(&across, &gradient_across) >= 0.0 {
            across = &gradient_across * -1.0;
        }
        let slope = col_dot(gradient, axis);
        let along = if curvature < 0.0 {
            (slope / -curvature).clamp(-max_step, max_step)
        } else {
            max_step.copysign(slope)
        };
        let capped = |v: Col<f64>| {
            let length = col_norm(&v);
            if length > max_step {
                v * (max_step / length)
            } else {
                v
            }
        };
        capped(mask(&(capped(across) + axis * along)))
    }
}

/// The L-BFGS step `-H g` (two-loop recursion; the unit matrix without pairs).
fn two_loops(memory: &VecDeque<(Col<f64>, Col<f64>)>, g: &Col<f64>) -> Col<f64> {
    let Some((s_last, y_last)) = memory.back() else {
        return g * -1.0;
    };
    let k = memory.len();
    let rho: Vec<f64> = memory.iter().map(|(s, y)| 1.0 / col_dot(y, s)).collect();
    let mut alpha = vec![0.0; k];
    let mut q = g.clone();
    for i in (0..k).rev() {
        alpha[i] = rho[i] * col_dot(&memory[i].0, &q);
        q -= &memory[i].1 * alpha[i];
    }
    let mut r = q * (col_dot(s_last, y_last) / col_dot(y_last, y_last));
    for i in 0..k {
        let b = rho[i] * col_dot(&memory[i].1, &r);
        r += &memory[i].0 * (alpha[i] - b);
    }
    r * -1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(n: usize, i: usize) -> Col<f64> {
        Col::from_fn(n, |j| f64::from(u8::from(i == j)))
    }

    #[test]
    fn the_divided_step_climbs_along_the_axis_and_relaxes_across_it() {
        let mut t = Translation::default();
        let x = Col::<f64>::zeros(3);
        let g = Col::from_fn(3, |i| [0.02, 0.05, -0.03][i]);
        let free = |v: &Col<f64>| v.clone();
        let step = t.divided(&x, &g, &unit(3, 0), 0.004, 10, 0.2, &free);
        assert!(
            step[0] > 0.0 && step[1] < 0.0 && step[2] > 0.0,
            "uphill along x only: {step:?}"
        );
        assert!(col_norm(&step) <= 0.2 + 1e-12);
    }

    #[test]
    fn a_saddle_of_a_stiff_and_soft_quadratic_is_reached_although_the_sign_changes() {
        // f = sum k_i x_i^2 / 2; the curvature handed over is positive in every fourth step, as
        // it is where the axis turns to a soft mode for a while.
        let k = [-0.05, 0.8, 0.3, 0.01, 0.06];
        let gradient = |x: &Col<f64>| Col::from_fn(5, |i| k[i] * x[i]);
        let mut x = Col::from_fn(5, |i| [0.3, -0.2, 0.25, 0.4, -0.3][i]);
        let mut t = Translation::default();
        let free = |v: &Col<f64>| v.clone();
        for n in 0..60 {
            let axis = if n % 4 == 1 && n < 12 { 3 } else { 0 };
            let g = gradient(&x);
            x += t.divided(&x, &g, &unit(5, axis), k[axis], 10, 0.2, &free);
        }
        assert!(
            col_norm(&gradient(&x)) < 1e-5,
            "gradient left: {:e}",
            col_norm(&gradient(&x))
        );
    }
}
