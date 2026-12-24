//! Uniform manifold approximation and projection (L. McInnes, J. Healy, J. Melville,
//! arXiv:1802.03426, 2018): the fuzzy graph of the `k` nearest neighbours of every point
//! (`w_ij = exp(-(d_ij - rho_i) / sigma_i)` with `rho_i` the distance to the nearest neighbour
//! and `sigma_i` from `sum_j w_ij = log2 k` by bisection), made symmetric by the fuzzy union
//! `w_ij + w_ji - w_ij w_ji`; the map minimizes the fuzzy cross entropy against the curve
//! `1 / (1 + a d^2b)`, whose `a` and `b` are fitted (K. Levenberg,
//! Q. Appl. Math. 1944, 2, 164; D. W. Marquardt, J. Soc. Ind. Appl. Math. 1963, 11, 431) to `1`
//! below `min_dist` and `exp(-(d - min_dist))` above it, by stochastic gradient descent: every
//! edge is drawn in proportion to its weight over the epochs, both its ends move (gradients cut
//! off at 4), five other points drawn at random push the first end away, and the step falls
//! linearly from 1 to 0. The start is the classical scaling of the same distances scaled to 10,
//! and the random draws come from a seeded generator in a fixed order (one thread), so that the
//! map is the same every time.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// The neighbours of a point read best with their indices.
#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use faer::Mat;

use super::check_distances;
use crate::core_infra::rng::Rng;
use crate::error::{MoptError, MoptResult};

/// Settings of UMAP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UmapSettings {
    /// The neighbours of every point.
    pub neighbours: usize,
    /// The smallest distance of points in the map.
    pub min_dist: f64,
    /// Epochs of the descent.
    pub epochs: usize,
    /// Negative samples per positive one.
    pub negatives: usize,
    /// The seed of the draws.
    pub seed: u64,
}

impl Default for UmapSettings {
    fn default() -> Self {
        Self {
            neighbours: 15,
            min_dist: 0.1,
            epochs: 500,
            negatives: 5,
            seed: 1,
        }
    }
}

/// `a` and `b` of the curve `1 / (1 + a d^2b)` fitted to `1` below `min_dist` and
/// `exp(-(d - min_dist))` above it on `[0, 3]` (300 points).
pub fn curve(min_dist: f64) -> (f64, f64) {
    let xs: Vec<f64> = (0..300).map(|k| 3.0 * k as f64 / 299.0).collect();
    let target: Vec<f64> = xs
        .iter()
        .map(|&x| {
            if x < min_dist {
                1.0
            } else {
                (-(x - min_dist)).exp()
            }
        })
        .collect();
    let residual = |a: f64, b: f64| -> f64 {
        xs.iter()
            .zip(&target)
            .map(|(&x, &t)| (1.0 / (1.0 + a * x.powf(2.0 * b)) - t).powi(2))
            .sum()
    };
    let (mut a, mut b, mut lambda) = (1.0, 1.0, 1e-3);
    let mut now = residual(a, b);
    for _ in 0..500 {
        // The normal equations of Gauss-Newton, damped.
        let (mut jj, mut jr) = ([[0.0; 2]; 2], [0.0; 2]);
        for (&x, &t) in xs.iter().zip(&target) {
            let p = if x > 0.0 { x.powf(2.0 * b) } else { 0.0 };
            let f = 1.0 / (1.0 + a * p);
            let da = -p * f * f;
            let db = if x > 0.0 {
                -a * p * 2.0 * x.ln() * f * f
            } else {
                0.0
            };
            let r = f - t;
            let g = [da, db];
            for u in 0..2 {
                jr[u] += g[u] * r;
                for v in 0..2 {
                    jj[u][v] += g[u] * g[v];
                }
            }
        }
        let m = [
            [jj[0][0] * (1.0 + lambda), jj[0][1]],
            [jj[1][0], jj[1][1] * (1.0 + lambda)],
        ];
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        if det.abs() < 1e-300 {
            break;
        }
        let step = [
            -(m[1][1] * jr[0] - m[0][1] * jr[1]) / det,
            -(m[0][0] * jr[1] - m[1][0] * jr[0]) / det,
        ];
        let (na, nb) = (a + step[0], b + step[1]);
        let next = if na > 0.0 && nb > 0.0 {
            residual(na, nb)
        } else {
            f64::INFINITY
        };
        if next < now {
            let done = now - next < 1e-15 * now.max(1e-300);
            a = na;
            b = nb;
            now = next;
            lambda *= 0.3;
            if done {
                break;
            }
        } else {
            lambda *= 10.0;
            if lambda > 1e12 {
                break;
            }
        }
    }
    (a, b)
}

/// The places of the points of the distances `distances` in a plane by UMAP, from the start
/// `start` (one place per point).
pub fn umap(
    distances: &Mat<f64>,
    start: &[[f64; 2]],
    s: &UmapSettings,
) -> MoptResult<Vec<[f64; 2]>> {
    let n = check_distances(distances, 3, "UMAP")?;
    if start.len() != n {
        return Err(MoptError::config("UMAP: one start place per point"));
    }
    let k = s.neighbours.min(n - 1).max(1);
    let target = (k as f64).log2();
    // The fuzzy graph of the neighbours.
    let mut weights: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for i in 0..n {
        let mut others: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        others.sort_by(|&p, &q| {
            distances[(i, p)]
                .total_cmp(&distances[(i, q)])
                .then(p.cmp(&q))
        });
        others.truncate(k);
        let d: Vec<f64> = others.iter().map(|&j| distances[(i, j)]).collect();
        let rho = d.iter().copied().find(|&v| v > 0.0).unwrap_or(0.0);
        let mean = d.iter().sum::<f64>() / k as f64;
        let (mut lo, mut hi, mut sigma) = (0.0, f64::INFINITY, 1.0_f64);
        for _ in 0..64 {
            let sum: f64 = d.iter().map(|&v| (-(v - rho).max(0.0) / sigma).exp()).sum();
            if (sum - target).abs() < 1e-5 {
                break;
            }
            if sum > target {
                hi = sigma;
                sigma = 0.5 * (lo + hi);
            } else {
                lo = sigma;
                sigma = if hi.is_finite() {
                    0.5 * (lo + hi)
                } else {
                    2.0 * sigma
                };
            }
        }
        let sigma = sigma.max(1e-3 * mean).max(1e-300);
        for (&j, &v) in others.iter().zip(&d) {
            weights.insert((i, j), (-(v - rho).max(0.0) / sigma).exp());
        }
    }
    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    for (&(i, j), &w) in &weights {
        let back = weights.get(&(j, i)).copied().unwrap_or(0.0);
        let u = w + back - w * back;
        if u > 0.0 {
            edges.push((i, j, u));
        }
        if back == 0.0 && u > 0.0 {
            // The reverse direction, which the neighbours of j lack.
            edges.push((j, i, u));
        }
    }
    edges.sort_by(|p, q| p.0.cmp(&q.0).then(p.1.cmp(&q.1)));
    let (a, b) = curve(s.min_dist);
    let largest = edges.iter().map(|e| e.2).fold(0.0, f64::max);
    if largest.is_nan() || largest <= 0.0 {
        return Err(MoptError::config("UMAP: the points have no neighbours"));
    }
    let epochs = s.epochs.max(1);
    let per_sample: Vec<f64> = edges
        .iter()
        .map(|e| {
            let v = largest / e.2;
            if v > epochs as f64 {
                f64::INFINITY
            } else {
                v
            }
        })
        .collect();
    let per_negative: Vec<f64> = per_sample
        .iter()
        .map(|v| v / s.negatives.max(1) as f64)
        .collect();
    let mut next_sample = per_sample.clone();
    let mut next_negative = per_negative.clone();
    let reach = start
        .iter()
        .flat_map(|p| [p[0].abs(), p[1].abs()])
        .fold(0.0, f64::max);
    let factor = if reach > 0.0 { 10.0 / reach } else { 1.0 };
    let mut y: Vec<[f64; 2]> = start
        .iter()
        .map(|p| [p[0] * factor, p[1] * factor])
        .collect();
    let mut rng = Rng::from_seed(s.seed);
    let clip = |v: f64| v.clamp(-4.0, 4.0);
    for epoch in 0..epochs {
        let alpha = 1.0 - epoch as f64 / epochs as f64;
        let now = epoch as f64;
        for (e, &(i, j, _)) in edges.iter().enumerate() {
            if next_sample[e] > now {
                continue;
            }
            let dx = [y[i][0] - y[j][0], y[i][1] - y[j][1]];
            let d2 = dx[0] * dx[0] + dx[1] * dx[1];
            if d2 > 0.0 {
                let c = -2.0 * a * b * d2.powf(b - 1.0) / (1.0 + a * d2.powf(b));
                for q in 0..2 {
                    let g = clip(c * dx[q]) * alpha;
                    y[i][q] += g;
                    y[j][q] -= g;
                }
            }
            next_sample[e] += per_sample[e];
            let draws = ((now - next_negative[e]) / per_negative[e])
                .floor()
                .max(0.0) as usize;
            for _ in 0..draws {
                let other = rng.gen_range_usize(n);
                if other == i {
                    continue;
                }
                let dx = [y[i][0] - y[other][0], y[i][1] - y[other][1]];
                let d2 = dx[0] * dx[0] + dx[1] * dx[1];
                if d2 > 0.0 {
                    let c = 2.0 * b / ((0.001 + d2) * (1.0 + a * d2.powf(b)));
                    for q in 0..2 {
                        y[i][q] += clip(c * dx[q]) * alpha;
                    }
                }
            }
            next_negative[e] += draws as f64 * per_negative[e];
        }
    }
    Ok(y)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::test_points::{separated, three_clusters};
    use super::*;

    #[test]
    fn the_curve_is_fitted_and_clusters_stay_apart() {
        // The fit for min_dist = 0.1: a ~ 1.58, b ~ 0.90.
        let (a, b) = curve(0.1);
        assert!(
            (a - 1.577).abs() < 0.02 && (b - 0.895).abs() < 0.01,
            "{a} {b}"
        );
        let (data, d) = three_clusters(12, 9);
        // A start of the first two coordinates of the points.
        let start: Vec<[f64; 2]> = (0..d.nrows())
            .map(|i| [data[(i, 0)], data[(i, 1)]])
            .collect();
        let s = UmapSettings {
            epochs: 200,
            neighbours: 8,
            ..UmapSettings::default()
        };
        let y = umap(&d, &start, &s).unwrap();
        assert!(separated(&y, 12));
        assert_eq!(y, umap(&d, &start, &s).unwrap());
        assert!(umap(&d, &start[..3], &s).is_err());
    }
}
