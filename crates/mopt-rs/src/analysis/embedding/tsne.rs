//! Exact t-distributed stochastic neighbour embedding (L. van der Maaten, G. Hinton, J. Mach.
//! Learn. Res. 2008, 9, 2579): the similarities `p_j|i` of the points from Gaussians of the
//! distances whose widths give every point the perplexity asked for (bisection on the precision),
//! symmetrized `p_ij = (p_j|i + p_i|j) / 2n`; a map whose Student-t similarities `q_ij ~ (1 +
//! |y_i - y_j|^2)^-1` come close to them in the Kullback-Leibler divergence, by gradient descent
//! with momentum (0.5, then 0.8), the gains of the authors' optimizer, and the early exaggeration
//! of `p` by 12 for the first 250 steps; the step is `n / 12` (at least 10), the number of points
//! over the exaggeration (A. C. Belkina, C. O. Ciccolella, R. Anno, R. Halpert, J. Spidlen,
//! J. E. Snyder-Cappione, Nat. Commun. 2019, 10, 5415, DOI 10.1038/s41467-019-13055-y), which
//! keeps the few points of a small network from being thrown out; the start is Gaussian with a
//! standard deviation of `1e-4` from a seeded generator. Every step is O(n^2) (no approximation of the forces), so the
//! report offers it up to about 2000 points; one pass over the pairs gives the attraction, the
//! repulsion, and the normalization of a step together. The rows of the gradient are computed in
//! parallel and their sums taken in order, so that the map does not depend on the threads.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// The pairs of points read best with their indices.
#![allow(clippy::needless_range_loop)]

use faer::Mat;
use rayon::prelude::*;

use super::check_distances;
use crate::core_infra::rng::Rng;
use crate::error::MoptResult;

/// Settings of t-SNE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsneSettings {
    /// The perplexity (at most a third of the points less one is used).
    pub perplexity: f64,
    /// Steps of the gradient descent.
    pub iterations: usize,
    /// The seed of the start.
    pub seed: u64,
}

impl Default for TsneSettings {
    fn default() -> Self {
        Self {
            perplexity: 30.0,
            iterations: 1000,
            seed: 1,
        }
    }
}

/// The conditional similarities of row `i` (the squared distances `d2`) of the perplexity whose
/// logarithm is `target` (nats).
fn row_similarities(d2: &[f64], i: usize, target: f64) -> Vec<f64> {
    let n = d2.len();
    let least = (0..n)
        .filter(|&j| j != i)
        .map(|j| d2[j])
        .fold(f64::INFINITY, f64::min);
    let (mut beta, mut lo, mut hi) = (1.0, 0.0, f64::INFINITY);
    let mut p = vec![0.0; n];
    for _ in 0..100 {
        let mut sum = 0.0;
        let mut weighted = 0.0;
        for j in 0..n {
            p[j] = if j == i {
                0.0
            } else {
                (-beta * (d2[j] - least)).exp()
            };
            sum += p[j];
            weighted += p[j] * (d2[j] - least);
        }
        // H = ln(sum) + beta <d2 - least>.
        let entropy = sum.ln() + beta * weighted / sum;
        let miss = entropy - target;
        if miss.abs() < 1e-6 {
            break;
        }
        if miss > 0.0 {
            lo = beta;
            beta = if hi.is_finite() {
                0.5 * (beta + hi)
            } else {
                2.0 * beta
            };
        } else {
            hi = beta;
            beta = 0.5 * (beta + lo);
        }
    }
    let sum: f64 = p.iter().sum();
    p.iter().map(|v| v / sum).collect()
}

/// The places of the points of the distances `distances` in a plane by exact t-SNE.
pub fn tsne(distances: &Mat<f64>, s: &TsneSettings) -> MoptResult<Vec<[f64; 2]>> {
    let n = check_distances(distances, 4, "t-SNE")?;
    let perplexity = s.perplexity.min((n - 1) as f64 / 3.0).max(1.0);
    let target = perplexity.ln();
    // The scale of the distances is taken out (the perplexity sets the widths anyway), so that
    // the bisection starts near its answer.
    let mut mean = 0.0;
    for i in 0..n {
        for j in 0..n {
            mean += distances[(i, j)];
        }
    }
    mean /= (n * (n - 1)) as f64;
    let unit = if mean > 0.0 { 1.0 / mean } else { 1.0 };
    let conditional: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let d2: Vec<f64> = (0..n).map(|j| (distances[(i, j)] * unit).powi(2)).collect();
            row_similarities(&d2, i, target)
        })
        .collect();
    let mut p = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                p[i * n + j] =
                    ((conditional[i][j] + conditional[j][i]) / (2.0 * n as f64)).max(1e-12);
            }
        }
    }
    let mut rng = Rng::from_seed(s.seed);
    let mut y: Vec<[f64; 2]> = (0..n)
        .map(|_| [rng.normal(0.0, 1e-4), rng.normal(0.0, 1e-4)])
        .collect();
    let mut update = vec![[0.0_f64; 2]; n];
    let mut gains = vec![[1.0_f64; 2]; n];
    let eta = (n as f64 / 12.0).max(10.0);
    for step in 0..s.iterations {
        let exaggeration = if step < 250 { 12.0 } else { 1.0 };
        let momentum = if step < 250 { 0.5 } else { 0.8 };
        // One pass over the pairs: with the kernel k_ij = (1 + |y_i - y_j|^2)^-1 and Z its sum,
        // the gradient 4 sum_j (p_ij - k_ij / Z) k_ij (y_i - y_j) is 4 (A_i - R_i / Z) with the
        // attraction A_i = sum_j p_ij k_ij (y_i - y_j) and the repulsion R_i = sum_j k_ij^2
        // (y_i - y_j), which need Z only at the end.
        let rows: Vec<([f64; 2], [f64; 2], f64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (mut attract, mut repel, mut sum) = ([0.0; 2], [0.0; 2], 0.0);
                let row = &p[i * n..(i + 1) * n];
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let dx = y[i][0] - y[j][0];
                    let dy = y[i][1] - y[j][1];
                    let k = 1.0 / (1.0 + dx * dx + dy * dy);
                    sum += k;
                    let a = exaggeration * row[j] * k;
                    attract[0] += a * dx;
                    attract[1] += a * dy;
                    let r = k * k;
                    repel[0] += r * dx;
                    repel[1] += r * dy;
                }
                (attract, repel, sum)
            })
            .collect();
        let z: f64 = rows.iter().map(|r| r.2).sum();
        let gradient: Vec<[f64; 2]> = rows
            .iter()
            .map(|(a, r, _)| [4.0 * (a[0] - r[0] / z), 4.0 * (a[1] - r[1] / z)])
            .collect();
        for i in 0..n {
            for c in 0..2 {
                let same = (gradient[i][c] > 0.0) == (update[i][c] > 0.0);
                gains[i][c] = if same {
                    (gains[i][c] * 0.8).max(0.01)
                } else {
                    gains[i][c] + 0.2
                };
                update[i][c] = momentum * update[i][c] - eta * gains[i][c] * gradient[i][c];
                y[i][c] += update[i][c];
            }
        }
        let centre = [
            y.iter().map(|q| q[0]).sum::<f64>() / n as f64,
            y.iter().map(|q| q[1]).sum::<f64>() / n as f64,
        ];
        for q in &mut y {
            q[0] -= centre[0];
            q[1] -= centre[1];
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
    fn clusters_stay_apart_and_the_seed_fixes_the_map() {
        let (_, d) = three_clusters(12, 5);
        let s = TsneSettings {
            iterations: 400,
            ..TsneSettings::default()
        };
        let y = tsne(&d, &s).unwrap();
        assert!(separated(&y, 12));
        assert_eq!(y, tsne(&d, &s).unwrap());
        let other = tsne(&d, &TsneSettings { seed: 2, ..s }).unwrap();
        assert_ne!(y, other);
        assert!(tsne(&Mat::zeros(3, 3), &s).is_err());
    }
}
