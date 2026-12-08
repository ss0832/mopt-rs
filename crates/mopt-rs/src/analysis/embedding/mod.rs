//! Maps of points in a plane from their distances, for the report of `run_mapper` (beside the
//! classical scaling and the principal components of [`crate::analysis::path_map`]): exact
//! t-SNE ([`tsne`]), UMAP ([`umap`]), and the generative topographic mapping ([`gtm`]). Each is
//! deterministic: what is random comes from a seeded generator, and the parallel parts add up
//! in a fixed order, so that the same distances and seed give the same map.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

pub mod gtm;
pub mod tsne;
pub mod umap;

use faer::Mat;

use crate::error::{MoptError, MoptResult};

/// Check that `d` is a square matrix of finite distances of at least `least` points.
pub(crate) fn check_distances(d: &Mat<f64>, least: usize, what: &str) -> MoptResult<usize> {
    let n = d.nrows();
    if d.ncols() != n {
        return Err(MoptError::config(format!(
            "{what}: the distances must be a square matrix"
        )));
    }
    if n < least {
        return Err(MoptError::config(format!(
            "{what}: at least {least} points are needed"
        )));
    }
    for i in 0..n {
        for j in 0..n {
            if !(d[(i, j)].is_finite() && d[(i, j)] >= 0.0) {
                return Err(MoptError::config(format!(
                    "{what}: the distances must be finite and not negative"
                )));
            }
        }
    }
    Ok(n)
}

#[cfg(test)]
pub(crate) mod test_points {
    //! Points of three clusters in five dimensions, for the tests of the maps.
    use faer::Mat;

    /// `per` points around each of three centres far apart, and their distances.
    pub fn three_clusters(per: usize, seed: u64) -> (Mat<f64>, Mat<f64>) {
        let mut rng = crate::core_infra::rng::Rng::from_seed(seed);
        let centres = [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 3.0, 0.0],
        ];
        let n = 3 * per;
        let data = Mat::from_fn(n, 5, |_, _| 0.0);
        let mut data = data;
        for i in 0..n {
            for k in 0..5 {
                data[(i, k)] = centres[i / per][k] + rng.normal(0.0, 0.7);
            }
        }
        let d = Mat::from_fn(n, n, |i, j| {
            (0..5)
                .map(|k| (data[(i, k)] - data[(j, k)]).powi(2))
                .sum::<f64>()
                .sqrt()
        });
        (data, d)
    }

    /// Whether every point is nearer (in the plane) to the centroid of its own cluster than to
    /// those of the others.
    pub fn separated(places: &[[f64; 2]], per: usize) -> bool {
        let centre = |c: usize| {
            let pts = &places[c * per..(c + 1) * per];
            let m = pts.len() as f64;
            [
                pts.iter().map(|p| p[0]).sum::<f64>() / m,
                pts.iter().map(|p| p[1]).sum::<f64>() / m,
            ]
        };
        let cs = [centre(0), centre(1), centre(2)];
        places.iter().enumerate().all(|(i, p)| {
            let d = |c: [f64; 2]| (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2);
            let own = d(cs[i / per]);
            (0..3).all(|c| c == i / per || d(cs[c]) > own)
        })
    }
}
