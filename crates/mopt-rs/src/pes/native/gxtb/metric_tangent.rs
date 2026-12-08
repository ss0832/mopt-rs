//! The first, second and third derivatives of the floored SCF metric `S' = U f(l) U^T` with
//! respect to the overlap `S = U l U^T` ([`super::metric_floor`] has `f`: the identity from `2 tau`
//! on, the constant `tau` below zero, between them `f' = smootherstep(l / 2 tau)`, so that `f` has
//! three continuous derivatives). Used by the Hessian and the third derivatives.
//!
//! With `A, B, C` symmetric changes of `S`, all in the eigenbasis of `S`, and the divided
//! differences of `f` over the eigenvalues (Daleckii-Krein):
//!
//! - `(Df[A])_ij = f[l_i, l_j] A_ij`;
//! - `(D^2 f[A, B])_ij = sum_k f[l_i, l_k, l_j] (A_ik B_kj + B_ik A_kj)`;
//! - `(D^3 f[A, B, C])_ij = sum_km f[l_i, l_k, l_m, l_j] sum_perm A_ik B_km C_mj`.
//!
//! These maps are self-adjoint: `Tr(W Df[A]) = Tr(Df[W] A)` and `Tr(W D^2 f[A, B]) =
//! Tr(D^2 f[W, A] B)`, so that the weight of `S` that belongs to a weight `W` of `S'` is `Df[W]` and
//! changes by `Df[dW] + D^2 f[dS, W]` ([`super::metric_floor::MetricFloor::transform`] is `Df`).
//!
//! **Divided differences** ([`divided_difference`]): with `t = l / 2 tau` the function is
//! `F(t) = f/tau = 1 + K(t) = 2 t + K(1 - t)` with one function `K` (zero below 0, `5 w^4 - 6 w^5 +
//! 2 w^6` up to 1, `2 w - 1` beyond). The first form is used where arguments straddle `t = 0`, the
//! second everywhere else, so that nothing is lost to cancellation however close the arguments
//! are: those of `K` are exact inside its polynomial (complete homogeneous symmetric
//! polynomials, no subtraction) and by recursion across its border, where `K` vanishes with its
//! fourth power; arguments on both sides of the whole interval are taken apart by the recursion
//! over their ends, which are far from each other.
//!
//! An ordinary structure has no eigenvalue below `2 tau` and no [`MetricFloor`]: the metric and
//! its derivatives are those of `S`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over eigenvectors read clearer here.
#![allow(clippy::needless_range_loop)]

use faer::Mat;

use super::metric_floor::MetricFloor;
use crate::math::linalg::mul;

/// `K(w)` on `0 <= w <= 1`.
const PIECE: [f64; 7] = [0.0, 0.0, 0.0, 0.0, 5.0, -6.0, 2.0];

/// The complete homogeneous symmetric polynomial `h_order(t)`.
fn homogeneous(t: &[f64], order: usize) -> f64 {
    let mut h = vec![0.0; order + 1];
    h[0] = 1.0;
    for &x in t {
        for k in 1..=order {
            h[k] += x * h[k - 1];
        }
    }
    h[order]
}

/// The divided difference of `K` over sorted arguments (module documentation).
fn divided_k(w: &[f64]) -> f64 {
    let n = w.len() - 1;
    let (first, last) = (w[0], w[n]);
    if last <= 0.0 {
        0.0
    } else if first >= 0.0 && last <= 1.0 {
        PIECE
            .iter()
            .enumerate()
            .skip(n.max(4))
            .map(|(k, c)| c * homogeneous(w, k - n))
            .sum()
    } else if first >= 1.0 {
        match n {
            0 => 2.0 * first - 1.0,
            1 => 2.0,
            _ => 0.0,
        }
    } else {
        (divided_k(&w[..n]) - divided_k(&w[1..])) / (first - last)
    }
}

/// The divided difference of `F` over sorted arguments.
fn divided_f(t: &[f64]) -> f64 {
    let n = t.len() - 1;
    let (first, last) = (t[0], t[n]);
    if first < 0.0 && last > 1.0 {
        (divided_f(&t[..n]) - divided_f(&t[1..])) / (first - last)
    } else if first < 0.0 {
        divided_k(t) + if n == 0 { 1.0 } else { 0.0 }
    } else {
        let w: Vec<f64> = t.iter().rev().map(|x| 1.0 - x).collect();
        let sign = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
        let linear = match n {
            0 => 2.0 * first,
            1 => 2.0,
            _ => 0.0,
        };
        sign * divided_k(&w) + linear
    }
}

/// The divided difference `f[l_0, ..., l_k]` of the floor function with the floor `tau`.
pub fn divided_difference(l: &[f64], tau: f64) -> f64 {
    let mut t: Vec<f64> = l.iter().map(|x| x / (2.0 * tau)).collect();
    t.sort_by(f64::total_cmp);
    divided_f(&t) * tau / (2.0 * tau).powi(t.len() as i32 - 1)
}

/// The derivatives of the floored metric of one overlap.
#[derive(Debug, Clone)]
pub struct MetricTangent {
    u: Mat<f64>,
    l: Vec<f64>,
    /// Whether an eigenvalue lies below `2 tau`.
    low: Vec<bool>,
    tau: f64,
}

impl MetricTangent {
    /// The derivatives at the overlap of `floor`.
    pub fn new(floor: &MetricFloor) -> Self {
        Self {
            u: floor.vectors.clone(),
            l: floor.values.clone(),
            low: floor.values.iter().map(|&x| x < 2.0 * floor.tau).collect(),
            tau: floor.tau,
        }
    }

    fn to_basis(&self, a: &Mat<f64>) -> Mat<f64> {
        let n = a.nrows();
        let s = Mat::from_fn(n, n, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]));
        mul(
            mul(self.u.transpose(), s.as_ref()).as_ref(),
            self.u.as_ref(),
        )
    }

    fn out_of_basis(&self, a: &Mat<f64>) -> Mat<f64> {
        let x = mul(
            mul(self.u.as_ref(), a.as_ref()).as_ref(),
            self.u.transpose(),
        );
        Mat::from_fn(x.nrows(), x.ncols(), |i, j| 0.5 * (x[(i, j)] + x[(j, i)]))
    }

    /// `f[...]` of the eigenvalues with these indices (zero, or one for a pair, without a low
    /// one).
    fn f(&self, index: &[usize]) -> f64 {
        if index.iter().any(|&i| self.low[i]) {
            let l: Vec<f64> = index.iter().map(|&i| self.l[i]).collect();
            divided_difference(&l, self.tau)
        } else if index.len() == 2 {
            1.0
        } else {
            0.0
        }
    }

    /// `Df[a]` (the symmetric part of `a`).
    pub fn first(&self, a: &Mat<f64>) -> Mat<f64> {
        let n = a.nrows();
        let x = self.to_basis(a);
        self.out_of_basis(&Mat::from_fn(n, n, |i, j| self.f(&[i, j]) * x[(i, j)]))
    }

    /// `D^2 f[a, b]`.
    pub fn second(&self, a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
        let n = a.nrows();
        let (x, y) = (self.to_basis(a), self.to_basis(b));
        self.out_of_basis(&Mat::from_fn(n, n, |i, j| {
            (0..n)
                .filter(|&k| self.low[i] || self.low[k] || self.low[j])
                .map(|k| self.f(&[i, k, j]) * (x[(i, k)] * y[(k, j)] + y[(i, k)] * x[(k, j)]))
                .sum()
        }))
    }

    /// `D^3 f[a, b, c]`.
    pub fn third(&self, a: &Mat<f64>, b: &Mat<f64>, c: &Mat<f64>) -> Mat<f64> {
        let n = a.nrows();
        let m = [self.to_basis(a), self.to_basis(b), self.to_basis(c)];
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        self.out_of_basis(&Mat::from_fn(n, n, |i, j| {
            let mut s = 0.0;
            for k in 0..n {
                for q in 0..n {
                    if !(self.low[i] || self.low[k] || self.low[q] || self.low[j]) {
                        continue;
                    }
                    let f = self.f(&[i, k, q, j]);
                    for p in permutations {
                        s += f * m[p[0]][(i, k)] * m[p[1]][(k, q)] * m[p[2]][(q, j)];
                    }
                }
            }
            s
        }))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::density::tests::Rng;
    use super::super::metric_floor;
    use super::*;
    use crate::math::linalg::symmetric_eigen;

    /// The divided differences against the recursion from well separated points (exact
    /// arithmetic not needed there), their symmetry, and their continuity where arguments
    /// coincide or straddle a border.
    #[test]
    fn the_divided_differences_are_stable() {
        let tau = 1e-2;
        let f = |l: f64| divided_difference(&[l], tau);
        assert!((f(-0.5) - tau).abs() < 1e-16 && (f(0.0) - tau).abs() < 1e-16);
        assert!((f(0.02) - 0.02).abs() < 1e-16 && (f(0.3) - 0.3).abs() < 1e-16);
        assert!((f(0.01) - tau * (1.0 + 5.0 / 16.0 - 6.0 / 32.0 + 2.0 / 64.0)).abs() < 1e-16);
        fn naive(l: &[f64], f: &dyn Fn(f64) -> f64) -> f64 {
            let n = l.len() - 1;
            if n == 0 {
                f(l[0])
            } else {
                (naive(&l[..n], f) - naive(&l[1..], f)) / (l[0] - l[n])
            }
        }
        for points in [
            vec![0.003, 0.018],
            vec![-0.02, 0.013],
            vec![0.004, 0.3, 0.9],
            vec![-0.01, 0.006, 0.017],
            vec![0.002, 0.011, 0.019, 0.6],
            vec![-0.03, 0.008, 0.05, 0.4],
        ] {
            let expected = naive(&points, &f);
            let mut reversed = points.clone();
            reversed.reverse();
            for p in [&points, &reversed] {
                let v = divided_difference(p, tau);
                assert!(
                    (v - expected).abs() <= 1e-9 * expected.abs().max(1.0),
                    "{p:?}: {v} {expected}"
                );
            }
        }
        // The first ones and the value are those of the floor itself.
        for (x, y) in [
            (0.003, 0.018),
            (-0.02, 0.013),
            (0.004, 0.3),
            (0.0199, 0.0201),
        ] {
            let own = metric_floor::divided_difference(x, y, tau);
            assert!((divided_difference(&[x, y], tau) - own).abs() <= 1e-13);
            assert!((f(x) - metric_floor::derivatives(x, tau)[0]).abs() <= 1e-16);
        }
        // Close arguments, inside and across both borders: the limits of f', f''/2, f'''/6.
        for center in [0.011, 2.0 * tau, 0.0] {
            for n in 1..4 {
                let at = |width: f64| {
                    let l: Vec<f64> = (0..=n)
                        .map(|k| center + width * (k as f64 - 0.4 * n as f64))
                        .collect();
                    divided_difference(&l, tau)
                };
                let (a, b) = (at(1e-7), at(1e-9));
                let scale = 1.0 / tau.powi(n - 1);
                assert!((a - b).abs() <= 1e-4 * scale, "{center} {n}: {a} {b}");
                let same = divided_difference(&vec![center; n as usize + 1], tau);
                assert!((same - b).abs() <= 1e-4 * scale, "{center} {n}: {same} {b}");
            }
        }
    }

    /// The derivatives of `f(S)` along three directions against central differences of the next
    /// lower order, for an overlap with eigenvalues below, inside and above the floor's interval.
    #[test]
    fn the_derivatives_of_the_floored_metric() {
        let tau = 1e-2;
        let n = 6;
        let mut rng = Rng(99);
        let (_, u) = symmetric_eigen(&rng.symmetric(n)).unwrap();
        let l = [-0.004, 0.003, 0.012, 0.0195, 0.6, 1.7];
        let s = Mat::from_fn(n, n, |i, j| {
            (0..n).map(|k| u[(i, k)] * l[k] * u[(j, k)]).sum::<f64>()
        });
        let (a, b, c) = (rng.symmetric(n), rng.symmetric(n), rng.symmetric(n));
        let moved = |d: &Mat<f64>, t: f64| Mat::from_fn(n, n, |i, j| s[(i, j)] + t * d[(i, j)]);
        let floor = |d: &Mat<f64>, t: f64| MetricFloor::of(&moved(d, t), tau).unwrap().unwrap();
        let at = |d: &Mat<f64>, t: f64| MetricTangent::new(&floor(d, t));
        let h = 1e-6;
        let check = |x: &Mat<f64>, p: &Mat<f64>, m: &Mat<f64>, limit: f64| {
            let mut dev = 0.0_f64;
            let mut scale = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    dev = dev.max((x[(i, j)] - (p[(i, j)] - m[(i, j)]) / (2.0 * h)).abs());
                    scale = scale.max(x[(i, j)].abs());
                }
            }
            println!("floored metric: {dev:.1e} of {scale:.1e}");
            assert!(dev <= limit * scale.max(1.0), "{dev:e} {scale:e}");
        };
        let t = at(&a, 0.0);
        check(
            &t.first(&a),
            &floor(&a, h).metric,
            &floor(&a, -h).metric,
            1e-7,
        );
        check(
            &t.second(&a, &b),
            &at(&b, h).first(&a),
            &at(&b, -h).first(&a),
            1e-5,
        );
        check(
            &t.third(&a, &b, &c),
            &at(&c, h).second(&a, &b),
            &at(&c, -h).second(&a, &b),
            1e-3,
        );
        // Self-adjoint: Tr(W D^2 f[A, B]) = Tr(D^2 f[W, A] B).
        let tr = |x: &Mat<f64>, y: &Mat<f64>| -> f64 {
            (0..n)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .map(|(i, j)| x[(i, j)] * y[(j, i)])
                .sum()
        };
        let left = tr(&c, &t.second(&a, &b));
        let right = tr(&t.second(&c, &a), &b);
        assert!((left - right).abs() <= 1e-10 * left.abs().max(1.0));
        // Df is the floor's own map.
        let own = floor(&a, 0.0).transform(&b);
        let ours = t.first(&b);
        for i in 0..n {
            for j in 0..n {
                assert!((own[(i, j)] - ours[(i, j)]).abs() <= 1e-12);
            }
        }
    }
}
