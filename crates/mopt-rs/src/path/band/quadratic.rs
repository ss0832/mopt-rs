//! The chain relaxed on the quadratic models of its images between two calculations: the
//! quadratic string method (`-neb_opt quadratic=on`).
//!
//! The steps of [`ChainRfo::steps`] take one short step per calculation, however good the
//! Hessian of an image is. Here the calculated energy, gradient and Hessian of every image are
//! a model of the surface around it, and the whole chain is relaxed on these models until its
//! forces there are small or an image reaches the distance to which its model is trusted;
//! only then are the images calculated again. A good Hessian (an exact one, or an updated one
//! that has learned the surface) is therefore worth several steps, and a poor one costs trust.
//! That is the idea of the quadratic string method (S. K. Burger, W. Yang, J. Chem. Phys.
//! 2006, 124, 054109, doi:10.1063/1.2163875), which integrates the motion of the string on the
//! quadratic models within a trust radius of every image. What is different here:
//!
//! - **One surface along the chain.** An image slides along the chain when the images are
//!   spread again, away from the point its model belongs to. The energy at a point is the
//!   mean of the models of the image and of its two neighbours with the weights `1 / r^4` of
//!   the distances to their points (an interpolation that is exact, with its gradient, at every
//!   calculated point); its gradient is that of the mean, the change of the weights included.
//! - **The passes.** Every pass moves the images across the chain by the force there times
//!   the inverse of `|H| + G / h` (the absolute eigenvalues of the model Hessian of the image,
//!   with the stiffening of [`super::rfo`]) and puts them back to their shares of the length.
//!   Images that climb go up along the chain and stay where they are.
//! - **Trust.** The distance of an image from the chain that was calculated (its nearest
//!   point on it, so that sliding along the chain is free) stays within a radius per image.
//!   When the image is calculated, the error of the predicted gradient across the chain over
//!   that gradient (the larger of the one before and the one found) says how good the model
//!   was: the radius grows by half below 0.25 and is halved above 0.75.
//!
//! An end image that is not fixed is minimized on its own model within the same radius.
//! Fixed components (frozen atoms) do not move. Where constraints hold directions of an image
//! (distances, angles), its model has no curvature along them: the stiffness that a Newton step
//! needs there would enter the models of the neighbours, whose held values are others. Nothing here knows what the coordinates are:
//! structures, structures in a cell, the atoms and the cell together, and plain variables.
//!
//! MultiOptPy: no counterpart (its `-qsm` and `-qsmv2` are force rules).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use super::redistribute::at_shares;
use super::rfo::{learns, Along, ChainRfo};
use super::trust::FixedEnds;
use super::ChainKind;
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::{col_dot, col_max_abs, col_norm, symmetric_eigen};
use crate::math::projection::build_tr_rot_basis;
use crate::opt::update::{apply_update, project_out_rigid};

/// Settings of [`ChainRfo::relax_on_models`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadraticSettings {
    /// The radius (Bohr) to which the model of an image is trusted at first.
    pub trust: f64,
    /// The longest radius.
    pub longest: f64,
    /// The shortest radius.
    pub shortest: f64,
    /// Passes over the chain at most between two calculations.
    pub passes: usize,
}

impl Default for QuadraticSettings {
    fn default() -> Self {
        Self {
            trust: 0.2,
            longest: 0.3,
            shortest: 0.02,
            passes: 200,
        }
    }
}

/// The smallest curvature a step is divided by (Hartree/Bohr^2).
const SOFTEST: f64 = 0.02;
/// Share of the Newton step that one pass takes.
const DAMPING: f64 = 0.6;
/// The longest move of an image in one pass (Bohr).
const PASS_STEP: f64 = 0.1;
/// The passes end when the largest move of an image is below this share of the first one, or
/// below [`AT_REST`] ...
const SLOW: f64 = 0.01;
const AT_REST: f64 = 1e-7;
/// ... or the largest force on the models is below this share of the calculated one.
const SMALL_SHARE: f64 = 0.02;

/// The quadratic model of the surface around one calculated point.
struct Model {
    point: Col<f64>,
    energy: f64,
    gradient: Col<f64>,
    hessian: Mat<f64>,
}

impl Model {
    fn at(&self, x: &Col<f64>) -> (f64, Col<f64>) {
        let d = x - &self.point;
        let h = &self.hessian * &d;
        (
            self.energy + col_dot(&self.gradient, &d) + 0.5 * col_dot(&d, &h),
            &self.gradient + h,
        )
    }
}

/// The mean of the models of image `i` and its neighbours at `x`, and its gradient.
fn blended(models: &[Model], i: usize, x: &Col<f64>) -> (f64, Col<f64>) {
    let own = x - &models[i].point;
    // At the point itself its model alone counts.
    if col_dot(&own, &own) < 1e-16 {
        return models[i].at(x);
    }
    let around = i.saturating_sub(1)..(i + 2).min(models.len());
    let mut total = 0.0;
    let mut energy = 0.0;
    let mut parts = Vec::with_capacity(3);
    // Energies relative to the model of the image keep the sums small.
    let base = models[i].energy;
    for model in &models[around] {
        let d = x - &model.point;
        let r2 = col_dot(&d, &d).max(1e-16);
        let weight = 1.0 / (r2 * r2);
        let (e, g) = model.at(x);
        total += weight;
        energy += weight * (e - base);
        parts.push((d, r2, weight, e - base, g));
    }
    let energy = energy / total;
    let mut gradient = Col::<f64>::zeros(x.nrows());
    for (d, r2, weight, e, g) in parts {
        gradient += g * (weight / total);
        gradient += d * (-4.0 * weight / r2 * (e - energy) / total);
    }
    (base + energy, gradient)
}

/// The point of the polyline `chain` nearest to `x`.
fn nearest_on(chain: &[Col<f64>], x: &Col<f64>) -> Col<f64> {
    let mut best = (f64::INFINITY, chain[0].clone());
    for pair in chain.windows(2) {
        let along = &pair[1] - &pair[0];
        let length = col_dot(&along, &along);
        let t = if length > 0.0 {
            (col_dot(&(x - &pair[0]), &along) / length).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let point = &pair[0] + along * t;
        let d = x - &point;
        let distance = col_dot(&d, &d);
        if distance < best.0 {
            best = (distance, point);
        }
    }
    best.1
}

/// `hessian` without the directions (orthonormal columns) that constraints hold.
fn within(hessian: Mat<f64>, held: Option<&Mat<f64>>) -> Mat<f64> {
    match held {
        Some(q) if q.ncols() > 0 => {
            let n = hessian.nrows();
            let p = Mat::<f64>::identity(n, n) - q * q.transpose();
            &p * hessian * &p
        }
        _ => hessian,
    }
}

/// The inverse of the absolute model Hessian of an image, by its eigenvectors.
struct Inverse {
    values: Vec<f64>,
    vectors: Mat<f64>,
}

impl Inverse {
    fn new(hessian: &Mat<f64>, rigid: Option<&Mat<f64>>) -> MoptResult<Self> {
        let n = hessian.nrows();
        let mut h = Mat::from_fn(n, n, |r, c| 0.5 * (hessian[(r, c)] + hessian[(c, r)]));
        project_out_rigid(&mut h, rigid);
        let (values, vectors) = symmetric_eigen(&h)?;
        Ok(Self {
            values: values.iter().map(|v| v.abs()).collect(),
            vectors,
        })
    }

    /// `(|H| + extra)^-1 v`.
    fn apply(&self, v: &Col<f64>, extra: f64) -> Col<f64> {
        let mut c = self.vectors.transpose() * v;
        for (k, value) in self.values.iter().enumerate() {
            c[k] /= (value + extra).max(SOFTEST);
        }
        &self.vectors * c
    }
}

/// What [`ChainRfo::relax_on_models`] found.
pub struct OnModels {
    /// The relaxed chain.
    pub chain: Vec<Col<f64>>,
    /// The energies of the models at its images.
    pub energies: Vec<f64>,
    /// Their gradients.
    pub gradients: Vec<Col<f64>>,
    /// Passes that were made.
    pub passes: usize,
    /// The radius of trust of every image.
    pub trust: Vec<f64>,
}

impl ChainRfo {
    /// The calculated chain relaxed on the models of its images (see the module
    /// documentation). `fixed` are the components of the images that do not move, `ends` the
    /// ends that stay, `held` the directions that constraints hold at the images.
    #[allow(clippy::too_many_arguments)]
    pub fn relax_on_models(
        &mut self,
        chain: &[Col<f64>],
        energies: &[f64],
        gradients: &[Col<f64>],
        iteration: usize,
        kind: ChainKind,
        ends: FixedEnds,
        fixed: &[usize],
        held: &[Option<Mat<f64>>],
        settings: &QuadraticSettings,
    ) -> MoptResult<OnModels> {
        let count = self.images.len();
        if chain.len() != count || energies.len() != count || gradients.len() != count {
            return Err(MoptError::config(format!(
                "the quasi-Newton steps were set up for {count} images"
            )));
        }
        let before = self.models_before()?;
        self.judge_models(&before, chain, energies, gradients, settings);
        drop(before);
        // The Hessians learn from the last step, and the models are made.
        let mut models = Vec::with_capacity(count);
        let mut inverses = Vec::with_capacity(count);
        for i in 0..count {
            let rigid = match &self.template {
                Some(template) if fixed.is_empty() => Some(build_tr_rot_basis(
                    &template.with_flat_coords_bohr(&chain[i])?,
                    false,
                )),
                _ => None,
            };
            let slot = &mut self.images[i];
            let mut surface = slot.hessian.take()?;
            if let Some((x, g)) = slot.last.take() {
                let (step, y) = (&chain[i] - &x, &gradients[i] - &g);
                if self.template.is_none() || learns(&surface, &step, &y) {
                    apply_update(slot.updater.as_mut(), &mut surface, &step, &y, false)?;
                }
                if self.settings.project_updates {
                    project_out_rigid(&mut surface, rigid.as_ref());
                }
            }
            let model = within(surface.clone(), held.get(i).and_then(Option::as_ref));
            inverses.push(Inverse::new(&model, rigid.as_ref())?);
            models.push(Model {
                point: chain[i].clone(),
                energy: energies[i],
                gradient: gradients[i].clone(),
                hessian: model,
            });
            slot.hessian.put(surface)?;
            slot.last = Some((chain[i].clone(), gradients[i].clone()));
            slot.iteration += 1;
        }
        self.model_energies = energies.to_vec();
        self.model_held = held.to_vec();

        let shares = shares_of(chain, kind);
        let moves = |i: usize| !((i == 0 && ends.first) || (i == count - 1 && ends.last));
        let mut y = chain.to_vec();
        let (mut calculated, mut first_move) = (0.0_f64, 0.0_f64);
        let mut passes = 0;
        let evaluate = |y: &[Col<f64>]| -> (Vec<f64>, Vec<Col<f64>>) {
            y.iter()
                .enumerate()
                .map(|(i, x)| {
                    let (e, mut g) = blended(&models, i, x);
                    for &k in fixed {
                        g[k] = 0.0;
                    }
                    (e, g)
                })
                .unzip()
        };
        let mut values = evaluate(&y);
        while passes < settings.passes {
            let found = self
                .rule
                .forces_held(&y, &values.0, &values.1, iteration, None, held)?;
            let mut largest = 0.0_f64;
            let mut next = y.clone();
            for i in (0..count).filter(|&i| moves(i)) {
                let mut force = found.forces[i].clone();
                for &k in fixed {
                    force[k] = 0.0;
                }
                let end = i == 0 || i == count - 1;
                let climbing = found.climbing.contains(&i);
                let mut step = if end || climbing {
                    inverses[i].apply(&force, 0.0)
                } else {
                    let frame = Along::new(&found.directions[i], self.rule.block);
                    let e = &values.0;
                    let rising = e[i - 1] < e[i] && e[i] < e[i + 1];
                    let falling = e[i - 1] > e[i] && e[i] > e[i + 1];
                    let extra = if rising || falling {
                        frame
                            .stiffening(&values.1[i], rising)
                            .into_iter()
                            .fold(0.0, f64::max)
                    } else {
                        0.0
                    };
                    let step = inverses[i].apply(&force, extra);
                    &step - frame.part(&step)
                } * DAMPING;
                for &k in fixed {
                    step[k] = 0.0;
                }
                let length = col_norm(&step);
                if length > PASS_STEP {
                    step *= PASS_STEP / length;
                }
                let mut moved = &y[i] + step;
                let home = if end {
                    chain[i].clone()
                } else {
                    nearest_on(chain, &moved)
                };
                let away = &moved - &home;
                let distance = col_norm(&away);
                let radius = self.model_trust[i];
                if distance > radius {
                    moved = &home + away * (radius / distance);
                } else {
                    largest = largest.max(col_max_abs(&force));
                }
                next[i] = moved;
            }
            if passes == 0 {
                calculated = largest;
            }
            next = at_shares(&next, kind, &shares, &found.climbing);
            for (image, start) in next.iter_mut().zip(chain) {
                for &k in fixed {
                    image[k] = start[k];
                }
            }
            passes += 1;
            let moved = next
                .iter()
                .zip(&y)
                .map(|(a, b)| col_norm(&(a - b)))
                .fold(0.0, f64::max);
            let next_values = evaluate(&next);
            if next_values.0.iter().any(|e| !e.is_finite()) {
                break;
            }
            y = next;
            values = next_values;
            if passes == 1 {
                first_move = moved;
            }
            if moved < AT_REST.max(SLOW * first_move) || largest < SMALL_SHARE * calculated {
                break;
            }
        }
        Ok(OnModels {
            chain: y,
            energies: values.0,
            gradients: values.1,
            passes,
            trust: self.model_trust.clone(),
        })
    }

    /// The models of the last iteration where every image still has its own.
    fn models_before(&self) -> MoptResult<Vec<Model>> {
        let count = self.images.len();
        if self.model_energies.len() != count || self.images.iter().any(|s| s.last.is_none()) {
            return Ok(Vec::new());
        }
        self.images
            .iter()
            .zip(&self.model_energies)
            .enumerate()
            .filter_map(|(i, (slot, &energy))| {
                slot.last.as_ref().map(|last| (i, slot, energy, last))
            })
            .map(|(i, slot, energy, (x, g))| {
                Ok(Model {
                    point: x.clone(),
                    energy,
                    gradient: g.clone(),
                    hessian: within(
                        slot.hessian.copy()?,
                        self.model_held.get(i).and_then(Option::as_ref),
                    ),
                })
            })
            .collect()
    }

    /// The radii of trust after the models `before` were checked by the calculated values.
    fn judge_models(
        &mut self,
        before: &[Model],
        chain: &[Col<f64>],
        energies: &[f64],
        gradients: &[Col<f64>],
        settings: &QuadraticSettings,
    ) {
        let count = energies.len();
        if self.model_trust.len() != count {
            self.model_trust = vec![settings.trust; count];
        }
        for i in 0..before.len() {
            let change = col_norm(&(&gradients[i] - &before[i].gradient));
            if change < 1e-5 {
                continue;
            }
            let (_, predicted) = blended(before, i, &chain[i]);
            let along = &chain[(i + 1).min(count - 1)] - &chain[i.saturating_sub(1)];
            let along = &along * (1.0 / col_norm(&along).max(1e-12));
            let across = |v: &Col<f64>| v - &along * col_dot(v, &along);
            let size = col_norm(&across(&before[i].gradient))
                .max(col_norm(&across(&gradients[i])))
                .max(1e-6);
            let error = col_norm(&across(&(&gradients[i] - predicted))) / size;
            let radius = &mut self.model_trust[i];
            if error < 0.25 {
                *radius *= 1.5;
            } else if error > 0.75 {
                *radius *= 0.5;
            }
            *radius = radius.clamp(settings.shortest, settings.longest);
        }
    }
}

/// The share of the length of `chain` at every image.
fn shares_of(chain: &[Col<f64>], kind: ChainKind) -> Vec<f64> {
    let lengths = super::path_lengths(chain, kind);
    let total = lengths.last().copied().unwrap_or(0.0).max(1e-300);
    lengths.iter().map(|s| s / total).collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn models() -> Vec<Model> {
        (0..3)
            .map(|k| {
                let t = f64::from(k);
                Model {
                    point: Col::from_fn(2, |i| if i == 0 { t } else { 0.1 * t * t }),
                    energy: 0.3 * t - 0.1 * t * t,
                    gradient: Col::from_fn(2, |i| 0.2 - 0.1 * t + 0.05 * i as f64),
                    hessian: Mat::from_fn(2, 2, |r, c| if r == c { 0.4 + 0.1 * t } else { 0.05 }),
                }
            })
            .collect()
    }

    /// The mean of the models has the calculated values at their points, and its gradient is
    /// its derivative elsewhere.
    #[test]
    fn the_blended_surface_interpolates_and_its_gradient_is_exact() {
        let m = models();
        for i in 0..3 {
            let (e, g) = blended(&m, i, &m[i].point);
            assert!((e - m[i].energy).abs() < 1e-14);
            assert!(col_norm(&(g - &m[i].gradient)) < 1e-14);
            let near = Col::from_fn(2, |k| m[i].point[k] + 1e-5);
            let (e, _) = blended(&m, i, &near);
            assert!((e - m[i].energy).abs() < 1e-5);
        }
        let x = Col::from_fn(2, |k| [1.3, 0.35][k]);
        let (_, g) = blended(&m, 1, &x);
        for k in 0..2 {
            let h = 1e-5;
            let at = |s: f64| {
                let mut y = x.clone();
                y[k] += s;
                blended(&m, 1, &y).0
            };
            let slope = (at(h) - at(-h)) / (2.0 * h);
            assert!((slope - g[k]).abs() < 1e-8, "{slope} {}", g[k]);
        }
    }

    #[test]
    fn the_nearest_point_of_a_chain_is_on_it() {
        let chain: Vec<Col<f64>> = (0..3).map(|k| models()[k].point.clone()).collect();
        let x = Col::from_fn(2, |k| [0.5, 1.0][k]);
        let p = nearest_on(&chain, &x);
        assert!((p[1] - 0.1 * p[0]).abs() < 1e-12 || p[0] > 1.0);
        assert!(col_norm(&(nearest_on(&chain, &chain[1]) - &chain[1])) < 1e-14);
    }
}
