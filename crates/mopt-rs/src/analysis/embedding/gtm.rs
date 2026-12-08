//! The generative topographic mapping (C. M. Bishop, M. Svensén, C. K. I. Williams, Neural
//! Comput. 1998, 10, 215, DOI 10.1162/089976698300017953): a square grid of `K` points `u_k` in
//! a latent plane is mapped into the space of the data by `y_k = W^T phi(u_k)`, Gaussian basis
//! functions on a coarser grid of centres (their width `width` times the spacing of the
//! centres) and a constant; the data are a mixture of isotropic Gaussians of precision `beta`
//! around the `y_k`. `W` and `beta` start from the first two principal components of the data
//! (the grid laid on them, `1 / beta` the third variance or the square of half the spacing of the
//! grid there, whichever is larger) and are fitted by expectation-maximization with a small
//! regularization `alpha` of `W` (eqs. 12 and 14 of the paper). A point of the data is placed at
//! the mean of the latent points under its responsibilities. Nothing is random.
//!
//! The report gives it the principal coordinates of the classical scaling of the distances of
//! the structures (the same distances as the map), as the mapping needs vectors.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Dense linear algebra reads best with its indices.
#![allow(clippy::needless_range_loop)]

use faer::Mat;
use rayon::prelude::*;

use crate::error::{MoptError, MoptResult};
use crate::math::linalg::{symmetric_eigen, DenseLu};

/// Settings of the mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GtmSettings {
    /// Points on a side of the latent grid.
    pub grid: usize,
    /// Centres of the basis functions on a side.
    pub centres: usize,
    /// The width of a basis function in spacings of the centres.
    pub width: f64,
    /// The regularization `alpha` of the weights.
    pub alpha: f64,
    /// Steps of expectation-maximization at most.
    pub iterations: usize,
}

impl Default for GtmSettings {
    fn default() -> Self {
        Self {
            grid: 12,
            centres: 4,
            width: 1.0,
            alpha: 1e-3,
            iterations: 200,
        }
    }
}

/// Points on a square `[-1, 1]^2` grid of `side` points a side, row after row.
fn square(side: usize) -> Vec<[f64; 2]> {
    let at = |k: usize| {
        if side > 1 {
            -1.0 + 2.0 * k as f64 / (side - 1) as f64
        } else {
            0.0
        }
    };
    (0..side * side)
        .map(|k| [at(k % side), at(k / side)])
        .collect()
}

/// Solve `a x = b` (columns of `b`).
fn solve(a: &Mat<f64>, b: &Mat<f64>) -> MoptResult<Mat<f64>> {
    Ok(DenseLu::new(a.as_ref())?.solve(b.as_ref()))
}

/// The places of the points `data` (a row per point) in the latent plane.
pub fn gtm(data: &Mat<f64>, s: &GtmSettings) -> MoptResult<Vec<[f64; 2]>> {
    let (n, dim) = (data.nrows(), data.ncols());
    if n < 3 || dim == 0 {
        return Err(MoptError::config(
            "GTM: at least three points of one coordinate are needed",
        ));
    }
    if (0..n).any(|i| (0..dim).any(|c| !data[(i, c)].is_finite())) {
        return Err(MoptError::config("GTM: a coordinate is not finite"));
    }
    let means: Vec<f64> = (0..dim)
        .map(|c| (0..n).map(|i| data[(i, c)]).sum::<f64>() / n as f64)
        .collect();
    let t = Mat::from_fn(n, dim, |i, c| data[(i, c)] - means[c]);
    let latent = square(s.grid.max(2));
    let k_count = latent.len();
    let centres = square(s.centres.max(2));
    let spacing = 2.0 / (s.centres.max(2) - 1) as f64;
    let sigma = s.width * spacing;
    let m1 = centres.len() + 1;
    let phi = Mat::from_fn(k_count, m1, |k, m| {
        if m == centres.len() {
            1.0
        } else {
            let dx = latent[k][0] - centres[m][0];
            let dy = latent[k][1] - centres[m][1];
            (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp()
        }
    });
    // The principal components of the data.
    let cov = Mat::from_fn(dim, dim, |a, b| {
        (0..n).map(|i| t[(i, a)] * t[(i, b)]).sum::<f64>() / n as f64
    });
    let (values, vectors) = symmetric_eigen(&cov)?;
    let order: Vec<usize> = (0..dim).rev().collect();
    let lambda = |r: usize| order.get(r).map_or(0.0, |&c| values[c].max(0.0));
    if lambda(0).is_nan() || lambda(0) <= 0.0 {
        return Err(MoptError::config("GTM: the points do not spread"));
    }
    let axis = |r: usize, c: usize| order.get(r).map_or(0.0, |&k| vectors[(c, k)]);
    let target = Mat::from_fn(k_count, dim, |k, c| {
        latent[k][0] * lambda(0).sqrt() * axis(0, c) + latent[k][1] * lambda(1).sqrt() * axis(1, c)
    });
    let ptp = phi.transpose() * &phi;
    let ridge = Mat::from_fn(m1, m1, |a, b| {
        ptp[(a, b)]
            + if a == b {
                1e-8 * (1.0 + ptp[(a, a)])
            } else {
                0.0
            }
    });
    let mut w = solve(&ridge, &(phi.transpose() * &target))?;
    let y0 = &phi * &w;
    // Half the spacing of the grid in the space of the data.
    let side = s.grid.max(2);
    let mut gap = 0.0;
    let mut pairs = 0;
    for k in 0..k_count {
        if k % side + 1 < side {
            gap += (0..dim)
                .map(|c| (y0[(k, c)] - y0[(k + 1, c)]).powi(2))
                .sum::<f64>()
                .sqrt();
            pairs += 1;
        }
    }
    let half = 0.5 * gap / pairs.max(1) as f64;
    let mut beta = 1.0 / lambda(2).max(half * half).max(1e-12);
    let mut previous = f64::NEG_INFINITY;
    let mut responsibilities = Mat::<f64>::zeros(n, k_count);
    for _ in 0..s.iterations.max(1) {
        let y = &phi * &w;
        // Expectation: the responsibilities of every latent point for every data point.
        let rows: Vec<(Vec<f64>, f64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let logs: Vec<f64> = (0..k_count)
                    .map(|k| {
                        -0.5 * beta
                            * (0..dim)
                                .map(|c| (t[(i, c)] - y[(k, c)]).powi(2))
                                .sum::<f64>()
                    })
                    .collect();
                let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = logs.iter().map(|l| (l - top).exp()).sum();
                let r: Vec<f64> = logs.iter().map(|l| (l - top).exp() / sum).collect();
                (r, top + sum.ln())
            })
            .collect();
        let mut likelihood = 0.0;
        for (i, (r, l)) in rows.iter().enumerate() {
            likelihood += l;
            for k in 0..k_count {
                responsibilities[(i, k)] = r[k];
            }
        }
        likelihood += n as f64
            * (0.5 * dim as f64 * (beta / (2.0 * std::f64::consts::PI)).ln()
                - (k_count as f64).ln());
        // Maximization: W from (Phi^T G Phi + alpha / beta) W = Phi^T R T, then beta.
        let g: Vec<f64> = (0..k_count)
            .map(|k| (0..n).map(|i| responsibilities[(i, k)]).sum())
            .collect();
        let left = Mat::from_fn(m1, m1, |a, b| {
            (0..k_count)
                .map(|k| phi[(k, a)] * g[k] * phi[(k, b)])
                .sum::<f64>()
                + if a == b { s.alpha / beta } else { 0.0 }
        });
        let rt = responsibilities.transpose() * &t;
        let right = phi.transpose() * &rt;
        w = solve(&left, &right)?;
        let y = &phi * &w;
        let mut spread = 0.0;
        for i in 0..n {
            for k in 0..k_count {
                let r = responsibilities[(i, k)];
                if r > 0.0 {
                    spread += r
                        * (0..dim)
                            .map(|c| (y[(k, c)] - t[(i, c)]).powi(2))
                            .sum::<f64>();
                }
            }
        }
        beta = (n * dim) as f64 / spread.max(1e-300);
        if (likelihood - previous).abs() <= 1e-7 * likelihood.abs() {
            break;
        }
        previous = likelihood;
    }
    Ok((0..n)
        .map(|i| {
            let mut p = [0.0; 2];
            for k in 0..k_count {
                p[0] += responsibilities[(i, k)] * latent[k][0];
                p[1] += responsibilities[(i, k)] * latent[k][1];
            }
            p
        })
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::test_points::{separated, three_clusters};
    use super::*;

    #[test]
    fn clusters_stay_apart_and_the_map_is_the_same_every_time() {
        let (data, _) = three_clusters(12, 4);
        let s = GtmSettings::default();
        let y = gtm(&data, &s).unwrap();
        assert!(separated(&y, 12));
        assert_eq!(y, gtm(&data, &s).unwrap());
        assert!(y
            .iter()
            .all(|p| p[0].abs() <= 1.0 + 1e-12 && p[1].abs() <= 1.0 + 1e-12));
        assert!(gtm(&Mat::zeros(5, 2), &s).is_err());
    }
}
