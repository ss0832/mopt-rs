//! Minimization of a function of a few parameters inside their ranges with logarithmic barrier
//! functions (an interior-point method).
//!
//! The parameters `p` stay strictly inside `lower < p < upper`, and every inequality
//! `c_i(p) < 0` stays satisfied, by minimizing
//!
//! `phi_mu(p) = f(p) - mu sum_k [ln(p_k - lower_k) + ln(upper_k - p_k)] - mu sum_i ln(-c_i(p))`
//!
//! for a decreasing sequence of `mu` (A. V. Fiacco, G. P. McCormick, Nonlinear Programming:
//! Sequential Unconstrained Minimization Techniques, Wiley, 1968). A bound that is infinite has
//! no barrier. Each step is a Newton step of `phi_mu`: with the Hessian of `f` where the
//! function gives one, otherwise with a BFGS approximation of it built from the gradients of
//! `f` alone (the barrier terms are known exactly and are added to it); the matrix is made
//! positive definite through its eigenvalues. A step goes at most the fraction 0.995 of the
//! way to a bound (the fraction-to-the-boundary rule) and is halved until `phi_mu` decreases
//! (Armijo); a point where the function cannot be evaluated (a stationary point of the model
//! that no longer exists) counts as a failed trial and halves the step as well.
//!
//! The function is expensive here (every evaluation re-optimizes the stationary points of the
//! model), so the method is written for few evaluations: one evaluation per accepted step in
//! the regular case, and `mu` is reduced as soon as the gradient of `phi_mu` is small against
//! `mu` itself.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use super::domain::Domain;
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::symmetric_eigen;

/// A function at a point: its value, gradient, and (optionally) Hessian.
#[derive(Debug, Clone)]
pub struct Sample {
    /// The value.
    pub value: f64,
    /// The gradient.
    pub gradient: Col<f64>,
    /// The Hessian, when it is known exactly.
    pub hessian: Option<Mat<f64>>,
}

/// The objective and the inequalities `c_i <= 0` at a point.
#[derive(Debug, Clone)]
pub struct Evaluation {
    /// The objective.
    pub objective: Sample,
    /// The inequalities.
    pub inequalities: Vec<Sample>,
}

/// Settings of [`minimize`].
#[derive(Debug, Clone)]
pub struct BarrierSettings {
    /// Lower bounds (`-inf`: none).
    pub lower: Vec<f64>,
    /// Upper bounds (`inf`: none).
    pub upper: Vec<f64>,
    /// The part of the parameter space the parameters stay in, one more inequality; it is looked
    /// at before the objective is evaluated.
    pub domain: Option<Domain>,
    /// The first barrier weight `mu`; `None`: one hundredth of the largest component of the
    /// first gradient times the smallest distance of the start from a bound.
    pub mu: Option<f64>,
    /// The factor `mu` is multiplied by when the subproblem has converged (0.2).
    pub shrink: f64,
    /// The barrier weight below which the barriers are taken as gone (1e-7: far below that,
    /// the barrier term of an inequality that holds as an equality is lost in the rounding
    /// of its value).
    pub mu_min: f64,
    /// The largest component of the gradient of `phi_mu`, scaled by the distances to the
    /// bounds, at which the last subproblem has converged.
    pub tolerance: f64,
    /// The largest number of evaluations.
    pub max_evaluations: usize,
    /// The largest step of a parameter, as a fraction of its range (or of `max(|p|, 1)` for a
    /// parameter without a range).
    pub max_step: f64,
}

impl BarrierSettings {
    /// The defaults for the bounds `lower` and `upper`.
    pub fn new(lower: Vec<f64>, upper: Vec<f64>) -> Self {
        Self {
            lower,
            upper,
            domain: None,
            mu: None,
            shrink: 0.2,
            mu_min: 1e-7,
            tolerance: 1e-6,
            max_evaluations: 60,
            max_step: 0.3,
        }
    }
}

/// One accepted point of [`minimize`].
#[derive(Debug, Clone)]
pub struct BarrierIteration {
    /// The number of evaluations so far.
    pub evaluations: usize,
    /// The barrier weight.
    pub mu: f64,
    /// The parameters.
    pub parameters: Vec<f64>,
    /// The objective.
    pub objective: f64,
    /// The largest inequality (`None` without inequalities).
    pub largest_inequality: Option<f64>,
    /// The largest scaled component of the gradient of `phi_mu`.
    pub gradient: f64,
    /// Whether the step used the exact Hessian of the objective.
    pub exact_hessian: bool,
}

/// The result of [`minimize`].
#[derive(Debug, Clone)]
pub struct BarrierResult {
    /// The best parameters.
    pub parameters: Vec<f64>,
    /// The evaluation there.
    pub evaluation: Evaluation,
    /// Whether the last subproblem converged with the barriers gone.
    pub converged: bool,
    /// The number of evaluations (failed trials included).
    pub evaluations: usize,
    /// Why it ended.
    pub reason: String,
}

struct Problem<'a> {
    settings: &'a BarrierSettings,
}

impl Problem<'_> {
    fn inside(&self, p: &[f64]) -> bool {
        let s = self.settings;
        p.iter()
            .zip(s.lower.iter().zip(&s.upper))
            .all(|(v, (l, u))| v.is_finite() && v > l && v < u)
            && s.domain
                .as_ref()
                .is_none_or(|d| d.inequality(p).value < 0.0)
    }

    /// The scale of parameter `k` at `p`: its distance to the nearer bound, or `max(|p|, 1)`.
    fn scale(&self, p: &[f64], k: usize) -> f64 {
        let (l, u) = (self.settings.lower[k], self.settings.upper[k]);
        let d = (p[k] - l).min(u - p[k]);
        if d.is_finite() {
            d
        } else {
            p[k].abs().max(1.0)
        }
    }

    /// `phi_mu`, or `None` where an inequality is violated.
    fn merit(&self, p: &[f64], e: &Evaluation, mu: f64) -> Option<f64> {
        let s = self.settings;
        let mut phi = e.objective.value;
        if mu > 0.0 {
            for (k, v) in p.iter().enumerate() {
                if s.lower[k].is_finite() {
                    phi -= mu * (v - s.lower[k]).ln();
                }
                if s.upper[k].is_finite() {
                    phi -= mu * (s.upper[k] - v).ln();
                }
            }
        }
        for c in &e.inequalities {
            if c.value >= 0.0 {
                return None;
            }
            if mu > 0.0 {
                phi -= mu * (-c.value).ln();
            }
        }
        phi.is_finite().then_some(phi)
    }

    /// The gradient of `phi_mu` and the Hessian of its barrier terms (for the inequalities:
    /// the exact one where they give their Hessian, the outer product otherwise).
    fn barrier_parts(&self, p: &[f64], e: &Evaluation, mu: f64) -> (Col<f64>, Mat<f64>) {
        let s = self.settings;
        let n = p.len();
        let mut g = e.objective.gradient.clone();
        let mut h = Mat::<f64>::zeros(n, n);
        if mu <= 0.0 {
            return (g, h);
        }
        for k in 0..n {
            if s.lower[k].is_finite() {
                let d = p[k] - s.lower[k];
                g[k] -= mu / d;
                h[(k, k)] += mu / (d * d);
            }
            if s.upper[k].is_finite() {
                let d = s.upper[k] - p[k];
                g[k] += mu / d;
                h[(k, k)] += mu / (d * d);
            }
        }
        for c in &e.inequalities {
            // -mu ln(-c): gradient -mu c'/c, Hessian mu c' c'^T / c^2 - mu c'' / c.
            let w = mu / c.value;
            for i in 0..n {
                g[i] -= w * c.gradient[i];
                for j in 0..n {
                    h[(i, j)] += w * w / mu * c.gradient[i] * c.gradient[j];
                    if let Some(second) = &c.hessian {
                        h[(i, j)] -= w * second[(i, j)];
                    }
                }
            }
        }
        (g, h)
    }
}

/// `-M^-1 g` with `M` made positive definite: the eigenvalues of its symmetric part are
/// replaced by their absolute values and raised to `floor` times the largest one.
fn newton_step(m: &Mat<f64>, g: &Col<f64>) -> MoptResult<Col<f64>> {
    let n = g.nrows();
    let sym = Mat::from_fn(n, n, |i, j| 0.5 * (m[(i, j)] + m[(j, i)]));
    let (values, vectors) = symmetric_eigen(&sym)?;
    let largest = values.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let floor = (1e-8 * largest).max(1e-12);
    let mut step = Col::<f64>::zeros(n);
    for k in 0..n {
        let v = vectors.col(k);
        let along = v.transpose() * g;
        step -= v * faer::Scale(along / values[k].abs().max(floor));
    }
    Ok(step)
}

/// The BFGS update of `b` with the step `s` and the change `y` of the gradient; skipped when
/// the curvature `s . y` is not positive.
fn bfgs(b: &mut Mat<f64>, s: &Col<f64>, y: &Col<f64>) {
    let sy = s.transpose() * y;
    let bs = &*b * s;
    let sbs = s.transpose() * &bs;
    if sy <= 1e-12 * s.norm_l2() * y.norm_l2() || sbs <= 0.0 {
        return;
    }
    let n = s.nrows();
    for i in 0..n {
        for j in 0..n {
            b[(i, j)] += y[i] * y[j] / sy - bs[i] * bs[j] / sbs;
        }
    }
}

/// Minimize the objective of `evaluate` from `start` inside the bounds of `settings` and the
/// inequalities, calling `report` at every accepted point. `evaluate` may fail at a point (the
/// model has no such stationary point any more); the step is then shortened.
pub fn minimize(
    start: &[f64],
    settings: &BarrierSettings,
    evaluate: &mut dyn FnMut(&[f64]) -> MoptResult<Evaluation>,
    report: &mut dyn FnMut(&BarrierIteration) -> MoptResult<()>,
) -> MoptResult<BarrierResult> {
    let n = start.len();
    if settings.lower.len() != n || settings.upper.len() != n {
        return Err(MoptError::config(format!(
            "{n} parameters need {n} lower and upper bounds (got {} and {})",
            settings.lower.len(),
            settings.upper.len()
        )));
    }
    let problem = Problem { settings };
    if !problem.inside(start) {
        return Err(MoptError::config(
            "the start must be strictly inside the ranges of the parameters and their domain",
        ));
    }
    if !(settings.shrink > 0.0 && settings.shrink < 1.0) || settings.max_step <= 0.0 {
        return Err(MoptError::config(
            "the barrier needs a shrink factor between 0 and 1 and a positive largest step",
        ));
    }
    // The domain is an inequality like those of the model.
    let mut evaluate = |p: &[f64]| -> MoptResult<Evaluation> {
        let mut e = evaluate(p)?;
        e.inequalities
            .extend(settings.domain.as_ref().map(|d| d.inequality(p)));
        Ok(e)
    };
    let mut p = start.to_vec();
    let mut current = evaluate(&p)?;
    let mut evaluations = 1;
    if current.inequalities.iter().any(|c| c.value >= 0.0) {
        return Err(MoptError::config(
            "the start violates an inequality; the barrier needs a start that satisfies all \
             of them strictly",
        ));
    }
    let bounded = (0..n).any(|k| settings.lower[k].is_finite() || settings.upper[k].is_finite())
        || !current.inequalities.is_empty();
    let mut mu = if bounded {
        settings.mu.unwrap_or_else(|| {
            let g = current.objective.gradient.norm_max();
            let d = (0..n)
                .map(|k| problem.scale(&p, k))
                .fold(f64::INFINITY, f64::min);
            (1e-2 * g * d).max(settings.mu_min)
        })
    } else {
        0.0
    };
    // The approximation of the Hessian of the objective, for the steps without an exact one.
    let mut approx = Mat::<f64>::identity(n, n);
    let mut scaled_start = false;
    // Whether the last line search failed and the barrier weight was reduced for it.
    let mut stalled = false;
    let scaled = |problem: &Problem<'_>, p: &[f64], g: &Col<f64>| {
        (0..n)
            .map(|k| (g[k] * problem.scale(p, k).min(1.0)).abs())
            .fold(0.0_f64, f64::max)
    };
    let record =
        |evaluations: usize, mu: f64, p: &[f64], e: &Evaluation, g: f64| BarrierIteration {
            evaluations,
            mu,
            parameters: p.to_vec(),
            objective: e.objective.value,
            largest_inequality: e
                .inequalities
                .iter()
                .map(|c| c.value)
                .fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.max(v)))),
            gradient: g,
            exact_hessian: e.objective.hessian.is_some(),
        };
    let finish = |p: Vec<f64>, e: Evaluation, converged: bool, evaluations: usize, why: &str| {
        Ok(BarrierResult {
            parameters: p,
            evaluation: e,
            converged,
            evaluations,
            reason: why.to_string(),
        })
    };
    {
        let (g, _) = problem.barrier_parts(&p, &current, mu);
        report(&record(
            evaluations,
            mu,
            &p,
            &current,
            scaled(&problem, &p, &g),
        ))?;
    }
    loop {
        let (g, barrier_hessian) = problem.barrier_parts(&p, &current, mu);
        let size = scaled(&problem, &p, &g);
        // The subproblem has converged: reduce the barrier, or end.
        if size <= settings.tolerance.max(mu) {
            if mu <= settings.mu_min {
                if size <= settings.tolerance {
                    return finish(p, current, true, evaluations, "converged");
                }
            } else {
                mu = (mu * settings.shrink).max(settings.mu_min);
                continue;
            }
        }
        if evaluations >= settings.max_evaluations {
            return finish(
                p,
                current,
                false,
                evaluations,
                "the largest number of evaluations was reached",
            );
        }
        let exact = current.objective.hessian.clone();
        if exact.is_none() && !scaled_start {
            // A first curvature for the approximation: a step of the largest allowed length
            // along the gradient would be one Newton step.
            let g0 = current.objective.gradient.norm_max();
            let d = (0..n)
                .map(|k| problem.scale(&p, k))
                .fold(f64::INFINITY, f64::min);
            if let Some(h) = settings
                .domain
                .as_ref()
                .and_then(|d| d.curvature(&current.objective.gradient, settings.max_step))
            {
                approx = h;
            } else if g0 > 0.0 && d.is_finite() {
                approx = Mat::<f64>::identity(n, n) * faer::Scale(g0 / (settings.max_step * d));
            }
            scaled_start = true;
        }
        let model = match &exact {
            Some(h) => h + &barrier_hessian,
            None => &approx + &barrier_hessian,
        };
        let mut step = newton_step(&model, &g)?;
        // The largest step of a parameter, and the fraction to the boundary.
        let mut alpha: f64 = 1.0;
        for k in 0..n {
            let (l, u) = (settings.lower[k], settings.upper[k]);
            let range = if (u - l).is_finite() {
                u - l
            } else {
                p[k].abs().max(1.0)
            };
            let limit = settings.max_step * range;
            if step[k].abs() > limit {
                alpha = alpha.min(limit / step[k].abs());
            }
            if step[k] < 0.0 && l.is_finite() {
                alpha = alpha.min(0.995 * (p[k] - l) / -step[k]);
            }
            if step[k] > 0.0 && u.is_finite() {
                alpha = alpha.min(0.995 * (u - p[k]) / step[k]);
            }
        }
        // The same for the inequalities, to first order: `c + alpha c' . step` stays below
        // zero by the same fraction.
        for c in &current.inequalities {
            let along = c.gradient.transpose() * &step;
            if along > 0.0 {
                alpha = alpha.min(0.995 * -c.value / along);
            }
        }
        step *= faer::Scale(alpha);
        let slope = g.transpose() * &step;
        let Some(phi) = problem.merit(&p, &current, mu) else {
            return Err(MoptError::calc(
                "the merit function is not defined at the current point",
            ));
        };
        let mut accepted = None;
        let mut t = 1.0;
        for _ in 0..12 {
            if evaluations >= settings.max_evaluations {
                break;
            }
            let trial: Vec<f64> = (0..n).map(|k| p[k] + t * step[k]).collect();
            if problem.inside(&trial) {
                evaluations += 1;
                match evaluate(&trial) {
                    Ok(e) => {
                        if let Some(value) = problem.merit(&trial, &e, mu) {
                            if value <= phi + 1e-4 * t * slope {
                                accepted = Some((trial, e));
                                break;
                            }
                        }
                    }
                    // Stopped by its user: not a point where the model fails.
                    Err(e) if e.is_interrupted() => return Err(e),
                    // The model cannot be evaluated there: a shorter step.
                    Err(_) => {}
                }
            }
            t *= 0.5;
        }
        let Some((trial, e)) = accepted else {
            if evaluations >= settings.max_evaluations {
                return finish(
                    p,
                    current,
                    false,
                    evaluations,
                    "the largest number of evaluations was reached",
                );
            }
            // No shorter step lowers this merit function: the subproblem is as solved as
            // the accuracy of the function allows. Go on with the next barrier weight once;
            // a second failure in a row ends the run.
            if mu > settings.mu_min && !stalled {
                stalled = true;
                mu = (mu * settings.shrink).max(settings.mu_min);
                continue;
            }
            return finish(
                p,
                current,
                false,
                evaluations,
                "no step decreased the merit function (the model may have lost a stationary \
                 point, or the function is not accurate enough for the tolerance)",
            );
        };
        stalled = false;
        if exact.is_none() {
            let s = Col::from_fn(n, |k| trial[k] - p[k]);
            let y = &e.objective.gradient - &current.objective.gradient;
            bfgs(&mut approx, &s, &y);
        }
        let moved = (0..n)
            .map(|k| (trial[k] - p[k]).abs() / problem.scale(&p, k).clamp(1e-12, 1.0))
            .fold(0.0_f64, f64::max);
        p = trial;
        current = e;
        let (g, _) = problem.barrier_parts(&p, &current, mu);
        report(&record(
            evaluations,
            mu,
            &p,
            &current,
            scaled(&problem, &p, &g),
        ))?;
        if moved < 1e-12 {
            return finish(p, current, false, evaluations, "the step became too small");
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample(value: f64, gradient: &[f64], hessian: Option<&[f64]>) -> Sample {
        let n = gradient.len();
        Sample {
            value,
            gradient: Col::from_fn(n, |i| gradient[i]),
            hessian: hessian.map(|h| Mat::from_fn(n, n, |i, j| h[n * i + j])),
        }
    }

    /// `(x - 2)^2 + 2 (y + 1)^2 + x y` in the box `0 < x < 1`, `-0.5 < y < 3`.
    fn quadratic(p: &[f64], exact: bool) -> Evaluation {
        let (x, y) = (p[0], p[1]);
        Evaluation {
            objective: sample(
                (x - 2.0).powi(2) + 2.0 * (y + 1.0).powi(2) + x * y,
                &[2.0 * (x - 2.0) + y, 4.0 * (y + 1.0) + x],
                exact.then_some(&[2.0, 1.0, 1.0, 4.0][..]),
            ),
            inequalities: Vec::new(),
        }
    }

    #[test]
    fn the_minimum_at_two_bounds_is_found_with_and_without_the_hessian() {
        // The free minimum is outside the box; inside, it is at the corner (1, -0.5).
        for exact in [true, false] {
            let mut settings = BarrierSettings::new(vec![0.0, -0.5], vec![1.0, 3.0]);
            settings.max_evaluations = 300;
            let mut count = 0;
            let out = minimize(
                &[0.4, 1.0],
                &settings,
                &mut |p| Ok(quadratic(p, exact)),
                &mut |it| {
                    count += 1;
                    assert!(it.parameters[0] > 0.0 && it.parameters[0] < 1.0);
                    assert!(it.parameters[1] > -0.5 && it.parameters[1] < 3.0);
                    Ok(())
                },
            )
            .unwrap();
            assert!(out.converged, "exact {exact}: {}", out.reason);
            assert!(
                (out.parameters[0] - 1.0).abs() < 1e-5,
                "{:?}",
                out.parameters
            );
            assert!(
                (out.parameters[1] + 0.5).abs() < 1e-5,
                "{:?}",
                out.parameters
            );
            assert!(count > 1 && out.evaluations < 300, "{}", out.evaluations);
        }
    }

    #[test]
    fn a_free_minimum_inside_the_box_is_reached() {
        let settings = BarrierSettings::new(vec![-5.0, -5.0], vec![5.0, f64::INFINITY]);
        let out = minimize(
            &[0.0, 0.0],
            &settings,
            &mut |p| Ok(quadratic(p, true)),
            &mut |_| Ok(()),
        )
        .unwrap();
        // 2 (x - 2) + y = 0 and 4 (y + 1) + x = 0: x = 20/7, y = -12/7.
        assert!(out.converged, "{}", out.reason);
        assert!(
            (out.parameters[0] - 20.0 / 7.0).abs() < 1e-4,
            "{:?}",
            out.parameters
        );
        assert!(
            (out.parameters[1] + 12.0 / 7.0).abs() < 1e-4,
            "{:?}",
            out.parameters
        );
    }

    #[test]
    fn an_inequality_is_kept_and_a_failed_evaluation_shortens_the_step() {
        // Minimize x + y with x^2 + y^2 <= 1 (the minimum at -(1, 1) / sqrt 2); the first trial
        // step cannot be evaluated.
        let mut settings = BarrierSettings::new(vec![f64::NEG_INFINITY; 2], vec![f64::INFINITY; 2]);
        settings.max_evaluations = 300;
        let mut calls = 0;
        let out = minimize(
            &[0.1, 0.2],
            &settings,
            &mut |p| {
                calls += 1;
                if calls == 2 {
                    return Err(MoptError::calc("no stationary point"));
                }
                Ok(Evaluation {
                    objective: sample(p[0] + p[1], &[1.0, 1.0], Some(&[0.0; 4])),
                    inequalities: vec![sample(
                        p[0] * p[0] + p[1] * p[1] - 1.0,
                        &[2.0 * p[0], 2.0 * p[1]],
                        Some(&[2.0, 0.0, 0.0, 2.0]),
                    )],
                })
            },
            &mut |it| {
                assert!(it.largest_inequality.unwrap() < 0.0);
                Ok(())
            },
        )
        .unwrap();
        let want = -(0.5_f64.sqrt());
        assert!(
            (out.parameters[0] - want).abs() < 1e-3,
            "{:?}",
            out.parameters
        );
        assert!(
            (out.parameters[1] - want).abs() < 1e-3,
            "{:?}",
            out.parameters
        );
        assert!(out.converged, "{}", out.reason);
        assert_eq!(out.evaluations, calls);
    }

    #[test]
    fn bad_input_is_refused() {
        let ok = BarrierSettings::new(vec![0.0], vec![1.0]);
        let mut f = |p: &[f64]| {
            Ok(Evaluation {
                objective: sample(p[0], &[1.0], None),
                inequalities: Vec::new(),
            })
        };
        assert!(minimize(&[1.5], &ok, &mut f, &mut |_| Ok(())).is_err());
        assert!(minimize(&[0.5, 0.5], &ok, &mut f, &mut |_| Ok(())).is_err());
        let mut bad = ok.clone();
        bad.shrink = 1.5;
        assert!(minimize(&[0.5], &bad, &mut f, &mut |_| Ok(())).is_err());
    }
}
