//! The part of the parameter space that known species fill, as ranges and one inequality of the
//! barrier method ([`super::barrier`]).
//!
//! A model is only tested where its parameters are like those of the species it was made from.
//! An objective that falls on beyond them drives the parameters away: each alone is kept by a
//! range, and all together by an ellipsoid around the mean `m` of the species,
//!
//! `c(p) = (p - m)^T C^-1 (p - m) / L^2 - 1 <= 0`,
//!
//! `C` the covariance of the species, so that parameters which go together in the species have to
//! go together in the search. `L` is the distance of the farthest species, a margin wider. Both are
//! smooth, and the parameters stay free to move apart from each other inside.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use super::barrier::Sample;
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::symmetric_eigen;

/// The smallest eigenvalue of the correlation matrix that counts: a direction in which the species
/// hardly differ is as wide as a tenth of the spread of a parameter, not of no width.
const SMALLEST: f64 = 0.01;

/// What the species of a table fill.
#[derive(Debug, Clone)]
pub struct Domain {
    /// The lower end of every parameter.
    pub lower: Vec<f64>,
    /// The upper end of every parameter.
    pub upper: Vec<f64>,
    /// The mean of the species.
    centre: Vec<f64>,
    /// `C^-1 / L^2`.
    metric: Mat<f64>,
    /// Its inverse.
    widths: Mat<f64>,
}

impl Domain {
    /// The domain of `species` (a row each, a column per parameter `names`), wider by the fraction
    /// `margin`. A parameter that is not negative in any species does not become negative.
    pub fn of(names: &[String], species: &[Vec<f64>], margin: f64) -> MoptResult<Self> {
        let (n, k) = (species.len(), names.len());
        if n < 3 {
            return Err(MoptError::config(format!(
                "a domain needs three species or more, the table has {n}"
            )));
        }
        if !(margin.is_finite() && margin >= 0.0) {
            return Err(MoptError::config(
                "the margin of a domain must not be negative",
            ));
        }
        let column = |j: usize| species.iter().map(move |s| s[j]);
        let (mut lower, mut upper) = (Vec::with_capacity(k), Vec::with_capacity(k));
        let (mut centre, mut spread) = (Vec::with_capacity(k), Vec::with_capacity(k));
        for (j, name) in names.iter().enumerate() {
            let least = column(j).fold(f64::INFINITY, f64::min);
            let most = column(j).fold(f64::NEG_INFINITY, f64::max);
            let mean = column(j).sum::<f64>() / n as f64;
            let sd = (column(j).map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
            if !(sd.is_finite() && sd > 1e-12 * least.abs().max(most.abs())) {
                return Err(MoptError::config(format!(
                    "every species has the same '{name}': it has no domain (fix it)"
                )));
            }
            let wider = margin * (most - least);
            let low = least - wider;
            lower.push(if least >= 0.0 { low.max(0.0) } else { low });
            upper.push(most + wider);
            centre.push(mean);
            spread.push(sd);
        }
        let correlation = Mat::from_fn(k, k, |i, j| {
            species
                .iter()
                .map(|s| (s[i] - centre[i]) / spread[i] * (s[j] - centre[j]) / spread[j])
                .sum::<f64>()
                / n as f64
        });
        let (values, vectors) = symmetric_eigen(&correlation)?;
        let built = |of: &dyn Fn(f64) -> f64, i: usize, j: usize| {
            (0..k)
                .map(|q| vectors[(i, q)] * vectors[(j, q)] * of(values[q].max(SMALLEST)))
                .sum::<f64>()
        };
        let inverse = Mat::from_fn(k, k, |i, j| {
            built(&|v| 1.0 / v, i, j) / (spread[i] * spread[j])
        });
        let widths = Mat::from_fn(k, k, |i, j| built(&|v| v, i, j) * spread[i] * spread[j]);
        let mut out = Self {
            lower,
            upper,
            centre,
            metric: inverse,
            widths,
        };
        let farthest = species
            .iter()
            .map(|s| out.form(s))
            .fold(0.0_f64, f64::max)
            .sqrt();
        let limit = (1.0 + margin) * farthest;
        out.metric = &out.metric * faer::Scale(1.0 / (limit * limit));
        out.widths = &out.widths * faer::Scale(limit * limit);
        Ok(out)
    }

    /// The mean of the species.
    pub fn centre(&self) -> &[f64] {
        &self.centre
    }

    /// `(p - m)^T M (p - m)`.
    fn form(&self, p: &[f64]) -> f64 {
        let d = Col::from_fn(p.len(), |i| p[i] - self.centre[i]);
        d.transpose() * &self.metric * &d
    }

    /// A first Hessian for an objective with the gradient `g`: the metric of the domain, so large that
    /// the Newton step goes the fraction `reach` of the way from the mean to the edge. The parameters
    /// of a table can have scales that differ by a factor of a thousand, which it takes out.
    pub fn curvature(&self, g: &Col<f64>, reach: f64) -> Option<Mat<f64>> {
        let length = (g.transpose() * &self.widths * g).sqrt();
        (length.is_finite() && length > 0.0).then(|| &self.metric * faer::Scale(length / reach))
    }

    /// The inequality at `p`: below zero inside, with its gradient and its Hessian.
    pub fn inequality(&self, p: &[f64]) -> Sample {
        let d = Col::from_fn(p.len(), |i| p[i] - self.centre[i]);
        Sample {
            value: self.form(p) - 1.0,
            gradient: &self.metric * &d * faer::Scale(2.0),
            hessian: Some(&self.metric * faer::Scale(2.0)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::barrier::{minimize, BarrierSettings, Evaluation};
    use super::*;

    fn names(k: usize) -> Vec<String> {
        (0..k).map(|i| format!("p{i}")).collect()
    }

    /// Two parameters that go together: `p1 = 2 p0` with a little scatter.
    fn table() -> Vec<Vec<f64>> {
        vec![
            vec![0.0, 0.1],
            vec![1.0, 1.9],
            vec![2.0, 4.1],
            vec![3.0, 5.9],
        ]
    }

    #[test]
    fn species_are_inside_and_an_unusual_combination_is_not() {
        let d = Domain::of(&names(2), &table(), 0.1).unwrap();
        for s in table() {
            assert!(d.inequality(&s).value < 0.0, "{s:?}");
        }
        assert!((d.lower[0], d.upper[0]) == (0.0, 3.3));
        // Each value is that of a species, but no species has them together.
        assert!(d.inequality(&[0.2, 5.8]).value > 1.0);
        let (x, h) = ([1.3, 2.0], 1e-5);
        let g = d.inequality(&x).gradient;
        for i in 0..2 {
            let at = |t: f64| {
                let mut y = x;
                y[i] += t;
                d.inequality(&y).value
            };
            assert!(((at(h) - at(-h)) / (2.0 * h) - g[i]).abs() < 1e-7);
        }
    }

    /// An objective without a minimum: the parameters stop at the edge of the domain.
    #[test]
    fn an_objective_that_falls_forever_does_not_carry_the_parameters_away() {
        let d = Domain::of(&names(2), &table(), 0.1).unwrap();
        let mut settings = BarrierSettings::new(d.lower.clone(), d.upper.clone());
        settings.max_evaluations = 200;
        settings.domain = Some(d.clone());
        let mut evaluate = |p: &[f64]| {
            assert!(d.inequality(p).value < 0.0, "evaluated outside: {p:?}");
            Ok(Evaluation {
                objective: Sample {
                    value: p[0] - p[1],
                    gradient: Col::from_fn(2, |i| if i == 0 { 1.0 } else { -1.0 }),
                    hessian: Some(Mat::zeros(2, 2)),
                },
                inequalities: Vec::new(),
            })
        };
        let out = minimize(&[1.5, 3.0], &settings, &mut evaluate, &mut |_| Ok(())).unwrap();
        let edge = d.inequality(&out.parameters).value;
        assert!(edge < 0.0 && edge > -1e-3, "{edge} {:?}", out.parameters);
        assert!(out.parameters[1] < 6.7);
    }

    /// The first step does not depend on the units of the parameters.
    #[test]
    fn the_first_curvature_takes_the_scales_out() {
        let scale = [1.0, 1000.0];
        let step = |f: f64| {
            let rows: Vec<Vec<f64>> = table().iter().map(|r| vec![r[0], r[1] * f]).collect();
            let d = Domain::of(&names(2), &rows, 0.1).unwrap();
            let g = Col::from_fn(2, |i| if i == 0 { 1.0 } else { -0.4 / f });
            let h = d.curvature(&g, 0.3).unwrap();
            let s = &d.widths * &g;
            // `H s` is along `g`: `widths` is the inverse of the metric.
            let hs = &h * &s;
            assert!((hs[0] / g[0] - hs[1] / g[1]).abs() < 1e-9 * (hs[0] / g[0]).abs());
            let c = hs[0] / g[0];
            [s[0] / c, s[1] / c / f]
        };
        let (a, b) = (step(scale[0]), step(scale[1]));
        assert!(
            (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9,
            "{a:?} {b:?}"
        );
    }

    #[test]
    fn a_domain_is_refused_where_there_is_none() {
        assert!(Domain::of(&names(2), &table()[..2], 0.1).is_err());
        let same = vec![vec![1.0], vec![1.0], vec![1.0]];
        assert!(Domain::of(&names(1), &same, 0.1).is_err());
        assert!(Domain::of(&names(2), &table(), -0.1).is_err());
    }
}
