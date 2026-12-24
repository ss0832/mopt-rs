//! Refinement of the lowest curvatures of the kept Hessian from gradients at displaced
//! structures (iterative partial diagonalization), for saddle-point searches.
//!
//! A quasi-Newton update learns the curvature along the steps only. Near a transition state
//! the mode that the search climbs along is the one that matters, and the updated Hessian can
//! lose it (its lowest eigenvalue turns positive) or turn a soft mode negative. Sella (E. D.
//! Hermes, K. Sargsyan, H. N. Najm, J. Zador, J. Chem. Theory Comput. 2019, 15, 6536; 2022,
//! 18, 6974) diagonalizes the Hessian iteratively instead: Hessian-vector products are taken
//! from gradient differences, `H v ~ (g(x + eta v) - g(x)) / eta`, the lowest Ritz pairs of the
//! products are found in a growing subspace whose new direction is the Jacobi-Davidson
//! correction preconditioned with the approximate Hessian, the search stops when every Ritz
//! pair of interest has a residual below `gamma |theta|`, and the products are imposed on the
//! approximate Hessian by a multi-secant update. It does so at the start and again whenever
//! the approximate Hessian has lost the negative curvatures the search needs, at least a few
//! steps after the last diagonalization.
//!
//! This module is the numerical part (subspace, Ritz pairs, correction vector, update); the
//! optimizer ([`crate::opt::state_machine`]) asks for the gradients. Written for mopt-rs from
//! the published method; no code of Sella is used.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use crate::error::MoptResult;
use crate::math::linalg::{col_dot, col_norm, symmetric_eigen, symmetrize};
use crate::math::projection::project_out_basis_vec;

/// Settings of the refinement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LowestModeSettings {
    /// Relative residual of a Ritz pair at which it counts as converged (Sella's `gamma`).
    pub gamma: f64,
    /// Length of the displacement of a finite difference (Bohr).
    pub eta: f64,
    /// Gradients at displaced structures per refinement at most.
    pub max_products: usize,
    /// Steps after a refinement before the next one may be made.
    pub min_interval: usize,
    /// Start from all modes of the preconditioner, soft ones with the larger weight, instead of
    /// its lowest one. A search that starts from one mode of a symmetric structure finds the
    /// lowest mode of that symmetry only.
    pub all_modes: bool,
}

impl Default for LowestModeSettings {
    fn default() -> Self {
        Self {
            gamma: 0.1,
            eta: 1e-3,
            max_products: 20,
            min_interval: 3,
            all_modes: false,
        }
    }
}

/// Smallest length of a new direction after orthogonalization, relative to its length
/// before, for it to be added to the subspace.
const NEW_DIRECTION: f64 = 1e-6;

/// Curvature, relative to the largest of the preconditioner, below which the modes of a start
/// from all modes have the same weight.
const SOFT: f64 = 0.02;

/// The subspace of a refinement: orthonormal directions `v_k` and their Hessian products.
#[derive(Debug, Clone)]
pub struct LowestModeSearch {
    settings: LowestModeSettings,
    order: usize,
    /// Orthonormal basis of the directions without curvature (rigid motions), if any.
    excluded: Option<Mat<f64>>,
    /// The approximate Hessian (preconditioner), in its eigenbasis.
    pre_values: Col<f64>,
    pre_vectors: Mat<f64>,
    directions: Vec<Col<f64>>,
    products: Vec<Col<f64>>,
}

/// The lowest Ritz pairs of the subspace.
#[derive(Debug, Clone)]
pub struct RitzPairs {
    /// Ritz values, ascending.
    pub values: Vec<f64>,
    /// Ritz vectors (unit length).
    pub vectors: Vec<Col<f64>>,
    /// Norms of the residuals `H x - theta x`.
    pub residuals: Vec<f64>,
    /// The residuals `H x - theta x`.
    pub residual_vectors: Vec<Col<f64>>,
}

impl LowestModeSearch {
    /// A search for the `order` lowest modes (at least one) with the approximate Hessian
    /// `preconditioner`; `excluded`: orthonormal columns that the directions are kept
    /// orthogonal to.
    pub fn new(
        settings: LowestModeSettings,
        order: usize,
        preconditioner: &Mat<f64>,
        excluded: Option<Mat<f64>>,
    ) -> MoptResult<Self> {
        let mut p = preconditioner.clone();
        symmetrize(&mut p);
        let (pre_values, pre_vectors) = symmetric_eigen(&p)?;
        Ok(Self {
            settings,
            order: order.max(1),
            excluded,
            pre_values,
            pre_vectors,
            directions: Vec::new(),
            products: Vec::new(),
        })
    }

    /// Products taken so far.
    pub fn len(&self) -> usize {
        self.directions.len()
    }

    /// Whether no product has been taken.
    pub fn is_empty(&self) -> bool {
        self.directions.is_empty()
    }

    /// `v` without its parts along the excluded directions and the subspace, normalized; `None`
    /// if too little of it is left.
    pub(crate) fn orthonormal(&self, v: &Col<f64>) -> Option<Col<f64>> {
        let before = col_norm(v);
        if !before.is_finite() || before == 0.0 {
            return None;
        }
        let mut w = match &self.excluded {
            Some(d) if d.nrows() == v.nrows() => project_out_basis_vec(d, v),
            _ => v.clone(),
        };
        // Twice, for the orthogonality lost to rounding.
        for _ in 0..2 {
            for u in &self.directions {
                let c = col_dot(u, &w);
                w -= u * c;
            }
        }
        let after = col_norm(&w);
        (after > NEW_DIRECTION * before).then(|| w * (1.0 / after))
    }

    /// The first direction: the lowest mode of the preconditioner among those not excluded, or
    /// `fallback` (the gradient) where the preconditioner has no distinct lowest mode.
    /// With [`LowestModeSettings::all_modes`] a combination of all of them, the softer the more.
    pub fn first_direction(&self, fallback: &Col<f64>) -> Option<Col<f64>> {
        let n = self.pre_values.nrows();
        let distinct = n > 1 && self.pre_values[n - 1] - self.pre_values[0] > 1e-8;
        if self.settings.all_modes {
            if let Some(u) = self.soft_combination() {
                return Some(u);
            }
        }
        if distinct {
            for k in 0..n {
                let v = self.pre_vectors.col(k).to_owned();
                if let Some(u) = self.orthonormal(&v) {
                    // A mode that was mostly an excluded direction says nothing.
                    if col_dot(&u, &v).abs() > 0.5 {
                        return Some(u);
                    }
                }
            }
        }
        self.orthonormal(fallback)
    }

    /// A new direction made of all modes of the preconditioner, the softer the more; `None` where
    /// the subspace has it.
    pub(crate) fn soft_combination(&self) -> Option<Col<f64>> {
        let n = self.pre_values.nrows();
        let top = (0..n)
            .fold(0.0_f64, |m, k| m.max(self.pre_values[k].abs()))
            .max(f64::MIN_POSITIVE);
        let mut v = Col::<f64>::zeros(n);
        for k in 0..n {
            // Without a preconditioner of use all weights are the same.
            let c = self.pre_values[k].max(SOFT * top).max(f64::MIN_POSITIVE);
            v += self.pre_vectors.col(k) * (top / c);
        }
        self.orthonormal(&v)
    }

    /// Add the product `h v` of the direction `v` (as returned by this search).
    pub fn push(&mut self, v: Col<f64>, hv: Col<f64>) {
        let hv = match &self.excluded {
            Some(d) if d.nrows() == hv.nrows() => project_out_basis_vec(d, &hv),
            _ => hv,
        };
        self.directions.push(v);
        self.products.push(hv);
    }

    /// The share of the unit vector `v` that lies in the subspace (its squared length there).
    pub(crate) fn share(&self, v: &Col<f64>) -> f64 {
        self.directions.iter().map(|d| col_dot(d, v).powi(2)).sum()
    }

    /// The projected matrix `V^T (H V)`, symmetrized.
    fn projected(&self) -> Mat<f64> {
        let k = self.directions.len();
        let mut a = Mat::from_fn(k, k, |i, j| col_dot(&self.directions[i], &self.products[j]));
        symmetrize(&mut a);
        a
    }

    /// Ritz pairs of the subspace (all of them, ascending).
    pub fn ritz(&self) -> MoptResult<RitzPairs> {
        let k = self.directions.len();
        if k == 0 {
            return Ok(RitzPairs {
                values: Vec::new(),
                vectors: Vec::new(),
                residuals: Vec::new(),
                residual_vectors: Vec::new(),
            });
        }
        let (theta, c) = symmetric_eigen(&self.projected())?;
        let n = self.directions[0].nrows();
        let mut values = Vec::with_capacity(k);
        let mut vectors = Vec::with_capacity(k);
        let mut residuals = Vec::with_capacity(k);
        let mut residual_vectors = Vec::with_capacity(k);
        for j in 0..k {
            let mut x = Col::<f64>::zeros(n);
            let mut hx = Col::<f64>::zeros(n);
            for i in 0..k {
                x += &self.directions[i] * c[(i, j)];
                hx += &self.products[i] * c[(i, j)];
            }
            let r = &hx - &x * theta[j];
            values.push(theta[j]);
            residuals.push(col_norm(&r));
            residual_vectors.push(r);
            vectors.push(x);
        }
        Ok(RitzPairs {
            values,
            vectors,
            residuals,
            residual_vectors,
        })
    }

    /// Number of Ritz pairs that must converge: the order of the saddle point, or the number
    /// of negative Ritz values if that is larger.
    fn wanted(&self, ritz: &RitzPairs) -> usize {
        let negative = ritz.values.iter().filter(|v| **v < 0.0).count();
        self.order.max(negative).min(ritz.values.len())
    }

    /// Whether every wanted Ritz pair has converged.
    pub fn converged(&self, ritz: &RitzPairs) -> bool {
        let wanted = self.wanted(ritz);
        wanted > 0
            && wanted >= self.order.min(ritz.values.len())
            && ritz.values.len() >= self.order
            && (0..wanted).all(|j| ritz.residuals[j] <= self.settings.gamma * ritz.values[j].abs())
    }

    /// The next direction (Jacobi-Davidson correction of the first wanted pair that has not
    /// converged, preconditioned with the approximate Hessian), or `None` when the search is
    /// done: converged, out of products, or without a new direction.
    pub fn next_direction(&self) -> MoptResult<Option<Col<f64>>> {
        if self.directions.len() >= self.settings.max_products {
            return Ok(None);
        }
        let ritz = self.ritz()?;
        if self.directions.len() >= self.order && self.converged(&ritz) {
            return Ok(None);
        }
        // Fewer directions than modes wanted: the next mode of the preconditioner.
        let wanted = self.wanted(&ritz).max(self.order.min(ritz.values.len()));
        let target = (0..wanted)
            .find(|&j| ritz.residuals[j] > self.settings.gamma * ritz.values[j].abs())
            .unwrap_or(0);
        let mut candidates: Vec<Col<f64>> = Vec::new();
        if let (Some(x), Some(&theta), Some(r)) = (
            ritz.vectors.get(target),
            ritz.values.get(target),
            ritz.residual_vectors.get(target),
        ) {
            candidates.push(self.correction(x, r, theta));
            candidates.push(r.clone());
        }
        for k in 0..self.pre_values.nrows() {
            candidates.push(self.pre_vectors.col(k).to_owned());
        }
        Ok(candidates.iter().find_map(|c| self.orthonormal(c)))
    }

    /// The correction `t` orthogonal to `x` that solves `(P - theta) t = -r` up to a multiple
    /// of `x` (Jacobi-Davidson with the preconditioner `P` for the Hessian).
    fn correction(&self, x: &Col<f64>, r: &Col<f64>, theta: f64) -> Col<f64> {
        let n = x.nrows();
        let scale = self
            .pre_values
            .iter()
            .fold(theta.abs(), |m, v| m.max(v.abs()))
            .max(1e-12);
        let floor = 1e-4 * scale;
        // (P - theta)^-1 applied in the eigenbasis of P, with the denominators kept away from 0.
        let solve = |b: &Col<f64>| -> Col<f64> {
            let mut out = Col::<f64>::zeros(n);
            for k in 0..n {
                let v = self.pre_vectors.col(k);
                let c: f64 = (0..n).map(|i| v[i] * b[i]).sum();
                let mut d = self.pre_values[k] - theta;
                if d.abs() < floor {
                    d = if d < 0.0 { -floor } else { floor };
                }
                for i in 0..n {
                    out[i] += v[i] * c / d;
                }
            }
            out
        };
        let pr = solve(r);
        let px = solve(x);
        let denom = col_dot(x, &px);
        if denom.abs() < 1e-14 {
            return -pr;
        }
        let mu = col_dot(x, &pr) / denom;
        &px * mu - pr
    }

    /// Impose the products on `h` by the symmetric multi-secant (Powell-symmetric-Broyden)
    /// update: afterwards `h v_k` is the product of `v_k` within the subspace, up to the
    /// antisymmetric part of `V^T (H V)` that finite differences leave, and `h` is unchanged
    /// on the directions orthogonal to the subspace and to `h V`.
    pub fn update(&self, h: &mut Mat<f64>) {
        let k = self.directions.len();
        if k == 0 || h.nrows() != self.directions[0].nrows() {
            return;
        }
        let n = h.nrows();
        let v = Mat::from_fn(n, k, |i, j| self.directions[j][i]);
        let y = Mat::from_fn(n, k, |i, j| self.products[j][i]);
        let vty = v.transpose() * &y;
        let sym = Mat::from_fn(k, k, |i, j| 0.5 * (vty[(i, j)] + vty[(j, i)]));
        // Y with V^T Y made symmetric.
        let ys = &y + &v * (&sym - &vty);
        let r = &ys - &*h * &v;
        let vtr = v.transpose() * &r;
        let delta = &r * v.transpose() + &v * r.transpose() - &v * &vtr * v.transpose();
        *h += delta;
        symmetrize(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagonal_hessian(values: &[f64]) -> Mat<f64> {
        let n = values.len();
        Mat::from_fn(n, n, |i, j| if i == j { values[i] } else { 0.0 })
    }

    /// A rotated Hessian with the given eigenvalues.
    fn rotated(values: &[f64]) -> Mat<f64> {
        use crate::core_infra::rng::Rng;
        use crate::math::linalg::orthonormalize_columns;
        let n = values.len();
        let mut rng = Rng::from_seed(3);
        let cols: Vec<Col<f64>> = (0..n)
            .map(|_| Col::from_fn(n, |_| rng.standard_normal()))
            .collect();
        let q = orthonormalize_columns(n, &cols, 1e-10);
        Mat::from_fn(n, n, |r, c| {
            (0..n).map(|k| q[(r, k)] * values[k] * q[(c, k)]).sum()
        })
    }

    fn run(h: &Mat<f64>, pre: &Mat<f64>, order: usize) -> (LowestModeSearch, usize) {
        let n = h.nrows();
        let mut search =
            LowestModeSearch::new(LowestModeSettings::default(), order, pre, None).unwrap();
        let mut v = search
            .first_direction(&Col::from_fn(n, |i| 1.0 + i as f64))
            .unwrap();
        let mut count = 0;
        loop {
            let hv = h * &v;
            search.push(v, hv);
            count += 1;
            match search.next_direction().unwrap() {
                Some(next) => v = next,
                None => break,
            }
        }
        (search, count)
    }

    #[test]
    fn the_lowest_mode_is_found_from_a_poor_preconditioner() {
        // True Hessian: one negative curvature among positive ones. The preconditioner, like
        // an updated Hessian that lost the transition mode, has a positive lowest curvature
        // and vectors that are off by a perturbation.
        let h = rotated(&[-0.05, 0.02, 0.3, 0.5, 0.7, 1.1, 1.5, 2.0]);
        let mut pre = rotated(&[0.01, 0.05, 0.3, 0.5, 0.7, 1.1, 1.5, 2.0]);
        for i in 0..8 {
            for j in 0..8 {
                if i != j {
                    pre[(i, j)] += 0.01 * (((i * 7 + j * 7) % 5) as f64 - 2.0);
                }
            }
        }
        let (search, count) = run(&h, &pre, 1);
        let ritz = search.ritz().unwrap();
        assert!(search.converged(&ritz), "{ritz:?}");
        assert!((ritz.values[0] + 0.05).abs() < 0.01, "{:?}", ritz.values);
        assert!(count <= 4, "{count} products");
        // Without a preconditioner (the unit matrix) the search still converges, in more
        // products.
        let (plain, plain_count) = run(&h, &diagonal_hessian(&[1.0; 8]), 1);
        assert!(plain.converged(&plain.ritz().unwrap()));
        assert!(plain_count <= 8, "{plain_count}");
        // The update makes the approximate Hessian's lowest eigenpair that of the subspace.
        let mut b = pre.clone();
        search.update(&mut b);
        let (values, _) = symmetric_eigen(&b).unwrap();
        assert!(values[0] < -0.04, "{values:?}");
    }

    #[test]
    fn a_start_from_all_modes_leaves_the_symmetry_of_the_preconditioner() {
        // Two blocks that do not couple; the lowest mode of the Hessian is in the block where
        // the preconditioner does not have its own.
        let h = diagonal_hessian(&[0.3, 0.9, 0.05, 1.2]);
        let pre = diagonal_hessian(&[0.1, 0.8, 0.4, 1.0]);
        let lowest = |all_modes: bool| {
            let settings = LowestModeSettings {
                gamma: 0.01,
                all_modes,
                ..LowestModeSettings::default()
            };
            let mut search = LowestModeSearch::new(settings, 1, &pre, None).unwrap();
            let mut v = search.first_direction(&Col::zeros(4)).unwrap();
            loop {
                let hv = &h * &v;
                search.push(v, hv);
                match search.next_direction().unwrap() {
                    Some(next) => v = next,
                    None => break search.ritz().unwrap().values[0],
                }
            }
        };
        assert!((lowest(false) - 0.3).abs() < 1e-6, "{}", lowest(false));
        assert!((lowest(true) - 0.05).abs() < 1e-3, "{}", lowest(true));
    }

    #[test]
    fn the_update_reproduces_the_products_and_keeps_the_rest() {
        let h = rotated(&[-0.3, 0.2, 0.9, 1.4, 2.0]);
        let pre = diagonal_hessian(&[1.0, 1.0, 1.0, 1.0, 1.0]);
        let mut search =
            LowestModeSearch::new(LowestModeSettings::default(), 1, &pre, None).unwrap();
        let e = |k: usize| Col::from_fn(5, |i| if i == k { 1.0 } else { 0.0 });
        for k in 0..2 {
            let v = search.orthonormal(&e(k)).unwrap();
            let hv = &h * &v;
            search.push(v, hv);
        }
        let mut b = pre.clone();
        search.update(&mut b);
        for k in 0..2 {
            let diff = &b * &e(k) - &h * &e(k);
            assert!(col_norm(&diff) < 1e-12, "{k}: {}", col_norm(&diff));
        }
        // Directions orthogonal to the subspace keep their curvature.
        let u = Col::from_fn(5, |i| if i >= 2 { 1.0 + i as f64 } else { 0.0 });
        let before = col_dot(&u, &(&pre * &u));
        let after = col_dot(&u, &(&b * &u));
        assert!((before - after).abs() < 1e-10, "{before} {after}");
    }

    #[test]
    fn excluded_directions_never_enter_the_subspace() {
        let h = rotated(&[-0.2, 0.1, 0.4, 0.8, 1.3, 1.9]);
        let d = Mat::from_fn(6, 1, |i, _| if i == 0 { 1.0 } else { 0.0 });
        let pre = diagonal_hessian(&[0.1, 0.1, 0.4, 0.8, 1.3, 1.9]);
        let mut search =
            LowestModeSearch::new(LowestModeSettings::default(), 1, &pre, Some(d)).unwrap();
        let mut v = search.first_direction(&Col::from_fn(6, |_| 1.0)).unwrap();
        for _ in 0..6 {
            assert!(v[0].abs() < 1e-12);
            let hv = &h * &v;
            search.push(v, hv);
            match search.next_direction().unwrap() {
                Some(next) => v = next,
                None => break,
            }
        }
    }
}
