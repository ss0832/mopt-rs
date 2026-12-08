//! Two-dimensional autocorrelations of atomic weights over the topological distances, and the
//! BCUT eigenvalues of the Burden matrix.
//!
//! With the weights `w_i` of the `A` atoms of the hydrogen-filled graph, `d_ij` the topological
//! distance, `Delta_d` the number of pairs of atoms at distance `d` and `w_mean` the mean weight:
//!
//! - Moreau-Broto: `ATS_d = sum_{i<j, d_ij = d} w_i w_j` for `d >= 1` and `ATS_0 = sum_i w_i^2`
//!   (every atom with itself) (G. Moreau, P. Broto, Nouv. J. Chim. 1980, 4, 359 and 757).
//! - Moran's coefficient: `I_d = [(1/Delta_d) sum_{i<j, d_ij = d} (w_i - w_mean)(w_j - w_mean)] /
//!   [(1/A) sum_i (w_i - w_mean)^2]` (P. A. P. Moran, Biometrika 1950, 37, 17-23, DOI:
//!   10.1093/biomet/37.1-2.17).
//! - Geary's coefficient: `c_d = [(1/(2 Delta_d)) sum_{i<j, d_ij = d} (w_i - w_j)^2] /
//!   [(1/(A - 1)) sum_i (w_i - w_mean)^2]` (R. C. Geary, The Incorporated Statistician 1954, 5,
//!   115, DOI: 10.2307/2986645).
//!
//! (Both coefficients as their papers define them for a symmetric weight matrix of the pairs at
//! distance `d`.) Moran's and Geary's coefficients are not defined where no pair is at
//! distance `d` or all weights are equal (NaN).
//!
//! **BCUT** (F. R. Burden, J. Chem. Inf. Comput. Sci. 1989, 29, 225-227, DOI:
//! 10.1021/ci00063a011; with atomic properties on the diagonal, R. S. Pearlman, K. M. Smith,
//! Perspect. Drug Discov. Des. 1998, 9-11, 339-353, DOI: 10.1023/A:1027232610247): the
//! highest and lowest eigenvalues of the symmetric matrix of the hydrogen-depleted graph with
//! the weight of every atom on the diagonal, `0.1` times the conventional bond order (single 1,
//! double 2, triple 3, aromatic 1.5) for bonded pairs, increased by `0.01` for a bond to a
//! terminal atom, and `0.001` for every other pair. These off-diagonal values are Burden's as
//! the descriptor literature reproduces them; not checked against the 1989 paper.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::error::{DescriptorError, Result};
use crate::graph::{HeavyGraph, UNREACHABLE};
use crate::matrix::{symmetric_eigen, Matrix};

/// The largest lag of the autocorrelations.
pub const MAX_LAG: usize = 8;

/// The Moreau-Broto autocorrelations of lags 0 to [`MAX_LAG`] of the weights `w` over the
/// distances `dist`.
pub fn moreau_broto(w: &[f64], dist: &[Vec<u32>]) -> Vec<f64> {
    let mut out = vec![0.0; MAX_LAG + 1];
    for (i, row) in dist.iter().enumerate() {
        out[0] += w[i] * w[i];
        for j in i + 1..row.len() {
            let d = row[j];
            if d != UNREACHABLE && (1..=MAX_LAG as u32).contains(&d) {
                out[d as usize] += w[i] * w[j];
            }
        }
    }
    out
}

/// Moran's and Geary's coefficients of lags 1 to [`MAX_LAG`] of the weights `w` over the
/// distances `dist`.
pub fn moran_geary(w: &[f64], dist: &[Vec<u32>]) -> (Vec<f64>, Vec<f64>) {
    let a = w.len();
    let mean = w.iter().sum::<f64>() / a.max(1) as f64;
    let var: f64 = w.iter().map(|x| (x - mean) * (x - mean)).sum();
    let mut pairs = [0usize; MAX_LAG + 1];
    let mut cross = [0.0; MAX_LAG + 1];
    let mut diff = [0.0; MAX_LAG + 1];
    for (i, row) in dist.iter().enumerate() {
        for j in i + 1..row.len() {
            let d = row[j];
            if d != UNREACHABLE && (1..=MAX_LAG as u32).contains(&d) {
                let d = d as usize;
                pairs[d] += 1;
                cross[d] += (w[i] - mean) * (w[j] - mean);
                diff[d] += (w[i] - w[j]) * (w[i] - w[j]);
            }
        }
    }
    let scale = 1e-14 * (1.0 + w.iter().fold(0.0f64, |m, x| m.max(x.abs()))).powi(2);
    let mut moran = Vec::with_capacity(MAX_LAG);
    let mut geary = Vec::with_capacity(MAX_LAG);
    for d in 1..=MAX_LAG {
        if pairs[d] == 0 || var <= scale * a as f64 || a < 2 {
            moran.push(f64::NAN);
            geary.push(f64::NAN);
            continue;
        }
        let p = pairs[d] as f64;
        moran.push((cross[d] / p) / (var / a as f64));
        geary.push((diff[d] / (2.0 * p)) / (var / (a as f64 - 1.0)));
    }
    (moran, geary)
}

/// The highest and lowest eigenvalues of the Burden matrix of `g` with the weights `w` of its
/// atoms on the diagonal.
pub fn bcut(g: &HeavyGraph, w: &[f64]) -> Result<[f64; 2]> {
    let n = g.len();
    if n == 0 || w.len() != n {
        return Err(DescriptorError::new(
            "BCUT needs a weight for every atom other than hydrogen",
        ));
    }
    let degree = g.degrees();
    let mut b = Matrix::from_fn(n, n, |i, j| if i == j { w[i] } else { 0.001 });
    for (i, l) in g.adj.iter().enumerate() {
        for &(j, k) in l {
            let terminal = if degree[i] == 1 || degree[j] == 1 {
                0.01
            } else {
                0.0
            };
            b.set(i, j, 0.1 * k.conventional_order() + terminal);
        }
    }
    let (values, _) = symmetric_eigen(&b)?;
    let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    Ok([hi, lo])
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::graph::{distances, BondKind, GraphAtom, MolGraph};

    /// Lag 0 of Moreau-Broto is the sum of the squared weights; a lag beyond the graph is 0;
    /// Moran's and Geary's coefficients of an alternating pattern on a chain are -1 and 1.5 at lag
    /// 1, and do not depend on the unit of the weights.
    #[test]
    fn autocorrelations_of_a_chain() {
        let adj: Vec<Vec<usize>> = (0..4)
            .map(|i| {
                let mut v = Vec::new();
                if i > 0 {
                    v.push(i - 1);
                }
                if i < 3 {
                    v.push(i + 1);
                }
                v
            })
            .collect();
        let d = distances(&adj);
        let w = [1.0, 2.0, 1.0, 2.0];
        let ats = moreau_broto(&w, &d);
        assert_eq!(ats[0], 10.0);
        assert_eq!(ats[1], 6.0);
        assert_eq!(ats[2], 1.0 + 4.0);
        assert_eq!(ats[3], 2.0);
        assert_eq!(ats[4], 0.0);
        let (moran, geary) = moran_geary(&w, &d);
        assert!((moran[0] + 1.0).abs() < 1e-12, "{}", moran[0]);
        // Geary at lag 1: three pairs differing by 1, the sum of squared deviations 1:
        // (3 / (2 * 3)) / (1 / 3) = 1.5.
        assert!((geary[0] - 1.5).abs() < 1e-12, "{}", geary[0]);
        assert!(moran[4].is_nan());
        let scaled: Vec<f64> = w.iter().map(|x| 7.0 * x).collect();
        let (m2, g2) = moran_geary(&scaled, &d);
        assert!((m2[1] - moran[1]).abs() < 1e-12 && (g2[1] - geary[1]).abs() < 1e-12);
    }

    /// Ethane's two carbons: the eigenvalues of [[w, 0.11], [0.11, w]] are w +- 0.11.
    #[test]
    fn bcut_of_ethane() {
        let mut g = MolGraph::default();
        g.atoms.push(GraphAtom::new(6));
        g.atoms.push(GraphAtom::new(6));
        g.bonds.push((0, 1, BondKind::Single));
        let h = g.heavy();
        let [hi, lo] = bcut(&h, &[12.0, 12.0]).unwrap();
        assert!((hi - 12.11).abs() < 1e-12 && (lo - 11.89).abs() < 1e-12);
        assert!(bcut(&h, &[1.0]).is_err());
    }
}
