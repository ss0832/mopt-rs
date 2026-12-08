//! Derivatives with respect to the constants of bias potentials (a force constant, an
//! equilibrium distance or angle, the collision energy of AFIR, a wall radius, ...), and the
//! response of a stationary point of the biased surface to them.
//!
//! At a structure `x` the derivatives of the bias energy `dE/dp`, of its gradient `dg/dp`, and
//! of its Hessian `dH/dp`, and the second derivatives `d^2 E / dp dp'`, are exact: every term
//! gives them in its own constants ([`PesTerm::constant_derivatives`], automatic
//! differentiation over the constants and the positions together, or the closed form of AFIR),
//! and [`terms_derivatives`] sums them with the slopes of those constants in the constants `p`
//! that are asked for (the factor of a unit, the two ends of a ramp). Up to 2.1.1 they were
//! central differences of the terms built with the constant moved up and down; that is kept as
//! [`difference_derivative`] for the tests that check the exact ones.
//!
//! A stationary point `x*(p)` of the surface with the bias keeps `g(x*(p), p) = 0`, so that
//!
//! - `dx*/dp = -H^+ dg/dp` (`H` the Hessian of the whole surface at `x*`; the rigid motions are
//!   taken out where the surface does not depend on them),
//! - `dE*/dp = dE/dp` for the energy with the bias (its gradient vanishes at `x*`),
//! - `d^2 E* / dp dp' = d^2 E / dp dp' + dg/dp . dx*/dp'` for that energy
//!   ([`stationary_second_derivatives`]): exact as well, since the third derivatives of the
//!   surface cancel at a stationary point,
//! - `dE0*/dp = g0 . dx*/dp` for the energy without the bias (`g0` its gradient at `x*`): how
//!   much the energy of the optimized structure itself changes with the constant.
//!
//! `dH/dp` here is the derivative of the Hessian at a fixed structure (the bias terms alone
//! depend on `p`). The Hessian at the stationary point changes by `sum_i dH/dx_i dx_i*/dp` in
//! addition, which needs the third derivatives of the whole surface and is not computed.
//!
//! The response is that of linear perturbation theory: it holds while the stationary point
//! moves smoothly with `p`; near a constant where the minimum disappears (a small eigenvalue of
//! `H`) it grows without bound, which [`StationaryResponse::smallest_curvature`] shows.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use faer::{Col, Mat};

use crate::domain::MolecularSystem;
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::math::linalg::symmetric_eigen;
use crate::pes::term::{PesTerm, TermContext};

/// Eigenvalues of the Hessian below this share of the largest one are left out of its
/// inverse (they belong to motions the surface does not depend on).
pub const RESPONSE_CUTOFF: f64 = 1e-10;

/// The derivatives of a bias energy and its gradient in one constant at a structure.
#[derive(Debug, Clone)]
pub struct ConstantDerivative {
    /// `dE/dp` (Hartree per unit of the constant).
    pub d_energy: f64,
    /// `dg/dp` (Hartree / Bohr per unit of the constant).
    pub d_gradient: Col<f64>,
}

/// The exact derivatives of a sum of terms in a set of constants `p` at a structure.
#[derive(Debug, Clone)]
pub struct TermsDerivatives {
    /// `dE/dp` and `dg/dp` of every constant.
    pub first: Vec<ConstantDerivative>,
    /// `d^2 E / dp dp'`.
    pub d2_energy: Mat<f64>,
    /// `dH/dp` of every constant at the fixed structure, when asked for.
    pub d_hessian: Option<Vec<Mat<f64>>>,
}

/// The exact derivatives at `sys` of the sum of `terms` in the constants `p`.
/// `slopes[t][m][j]` is the derivative of constant `j` of term `m` (in the order of
/// [`PesTerm::constants`]) in `p_t`; the constants of the terms must be linear in `p` (the
/// second derivatives carry no curvature of that map). A term whose slopes are all zero is not
/// evaluated.
pub fn terms_derivatives(
    terms: &[Arc<dyn PesTerm>],
    slopes: &[Vec<Vec<f64>>],
    sys: &MolecularSystem,
    ctx: &TermContext<'_>,
    need_hessian: bool,
) -> MoptResult<TermsDerivatives> {
    let (dof, count) = (sys.dof(), slopes.len());
    let mut first: Vec<ConstantDerivative> = (0..count)
        .map(|_| ConstantDerivative {
            d_energy: 0.0,
            d_gradient: Col::zeros(dof),
        })
        .collect();
    let mut d2_energy = Mat::<f64>::zeros(count, count);
    let mut d_hessian = need_hessian.then(|| vec![Mat::<f64>::zeros(dof, dof); count]);
    for (m, term) in terms.iter().enumerate() {
        let of_term = |t: usize| slopes[t].get(m).map_or(&[][..], Vec::as_slice);
        if (0..count).all(|t| of_term(t).iter().all(|s| *s == 0.0)) {
            continue;
        }
        let Some(d) = term
            .constant_derivatives(sys, ctx, need_hessian)
            .context(term.name().to_string())?
        else {
            return Err(MoptError::config(format!(
                "term '{}' has no exact derivatives in its constants",
                term.name()
            )));
        };
        let n = d.values.len();
        for t in 0..count {
            let s = of_term(t);
            if s.len() != n {
                return Err(MoptError::config(format!(
                    "term '{}' has {n} constants, the slopes {}",
                    term.name(),
                    s.len()
                )));
            }
            for (j, &sj) in s.iter().enumerate() {
                if sj == 0.0 {
                    continue;
                }
                first[t].d_energy += sj * d.d_energy[j];
                first[t].d_gradient += d.gradient_in(j, dof) * faer::Scale(sj);
                if let (Some(out), Some(h)) = (d_hessian.as_mut(), d.hessian_in(j, dof)) {
                    out[t] += h * faer::Scale(sj);
                }
            }
            for u in 0..count {
                let su = of_term(u);
                if su.len() != n {
                    continue;
                }
                let mut sum = 0.0;
                for (j, &sj) in s.iter().enumerate() {
                    for (k, &sk) in su.iter().enumerate() {
                        sum += sj * sk * d.d2_energy[(j, k)];
                    }
                }
                d2_energy[(t, u)] += sum;
            }
        }
    }
    Ok(TermsDerivatives {
        first,
        d2_energy,
        d_hessian,
    })
}

/// `d^2 E* / dp dp'` of the energy with the bias at a stationary point: the second
/// derivatives `d2_energy` at the fixed structure and the gradients `dg/dp` of `first` with
/// the responses `dx*/dp'` of the structure (in the order of `first`), symmetrized.
pub fn stationary_second_derivatives(
    d2_energy: &Mat<f64>,
    first: &[ConstantDerivative],
    responses: &[StationaryResponse],
) -> MoptResult<Mat<f64>> {
    let n = first.len();
    if d2_energy.nrows() != n || d2_energy.ncols() != n || responses.len() != n {
        return Err(MoptError::config(format!(
            "the second derivatives need a matrix and a response per constant ({}x{}, {}, {n})",
            d2_energy.nrows(),
            d2_energy.ncols(),
            responses.len()
        )));
    }
    let raw = Mat::from_fn(n, n, |t, u| {
        d2_energy[(t, u)] + first[t].d_gradient.transpose() * &responses[u].d_structure
    });
    Ok(Mat::from_fn(n, n, |t, u| 0.5 * (raw[(t, u)] + raw[(u, t)])))
}

/// The energy and gradient of `terms` at `sys`.
pub fn terms_value(
    terms: &[Arc<dyn PesTerm>],
    sys: &MolecularSystem,
    ctx: &TermContext<'_>,
) -> MoptResult<(f64, Col<f64>)> {
    let mut energy = 0.0;
    let mut gradient = Col::<f64>::zeros(3 * sys.n_atoms());
    for term in terms {
        let out = term
            .evaluate(sys, ctx, false)
            .context(term.name().to_string())?;
        energy += out.energy.value();
        gradient += &out.gradient_bohr;
    }
    Ok((energy, gradient))
}

/// The step of the differences for a constant of `value`: 1e-4 of it, at least 1e-6.
pub fn default_step(value: f64) -> f64 {
    1e-4 * value.abs().max(1e-2)
}

/// The derivatives at `sys` in the constant whose value is `value` by central differences:
/// `build(v)` makes the terms with the constant at `v`, and the error is of order `step^2`.
/// The check of the exact derivatives of [`terms_derivatives`] in the tests; the commands do
/// not use it.
pub fn difference_derivative(
    build: &dyn Fn(f64) -> MoptResult<Vec<Arc<dyn PesTerm>>>,
    value: f64,
    step: f64,
    sys: &MolecularSystem,
    ctx: &TermContext<'_>,
) -> MoptResult<ConstantDerivative> {
    if !(step.is_finite() && step > 0.0 && value.is_finite()) {
        return Err(MoptError::config(format!(
            "the derivative in a constant needs a finite value and a positive step (got {value} \
             and {step})"
        )));
    }
    let (up_e, up_g) = terms_value(&build(value + step)?, sys, ctx)?;
    let (down_e, down_g) = terms_value(&build(value - step)?, sys, ctx)?;
    let scale = 0.5 / step;
    Ok(ConstantDerivative {
        d_energy: (up_e - down_e) * scale,
        d_gradient: (&up_g - &down_g) * faer::Scale(scale),
    })
}

/// An orthonormal basis of the span of the columns of `vectors` (modified Gram-Schmidt;
/// columns within `1e-10` of the span of the earlier ones are left out). `None` when there are
/// none.
pub fn orthonormal_columns(vectors: &Mat<f64>) -> Option<Mat<f64>> {
    let n = vectors.nrows();
    let mut kept: Vec<Col<f64>> = Vec::new();
    for k in 0..vectors.ncols() {
        let mut v: Col<f64> = vectors.col(k).to_owned();
        let size = v.norm_l2();
        for _ in 0..2 {
            for q in &kept {
                let c = q.transpose() * &v;
                v -= q * faer::Scale(c);
            }
        }
        let left = v.norm_l2();
        if size > 0.0 && left > 1e-10 * size {
            kept.push(v * faer::Scale(1.0 / left));
        }
    }
    if kept.is_empty() {
        return None;
    }
    Some(Mat::from_fn(n, kept.len(), |i, j| kept[j][i]))
}

/// How a stationary point moves with a constant.
#[derive(Debug, Clone)]
pub struct StationaryResponse {
    /// `dx*/dp` (Bohr per unit of the constant).
    pub d_structure: Col<f64>,
    /// `dE*/dp` of the energy with the bias (Hartree per unit).
    pub d_energy: f64,
    /// `dE0*/dp` of the energy without the bias (Hartree per unit).
    pub d_unbiased_energy: f64,
    /// Whether the rigid motions were taken out.
    pub rigid_removed: bool,
    /// The smallest absolute eigenvalue of the Hessian that was kept (Hartree / Bohr^2).
    pub smallest_curvature: f64,
}

/// The response of the stationary point with the Hessian `hessian` of the whole surface and the
/// gradient `unbiased_gradient` of the surface without the bias there, to the constant of
/// `derivative`. The orthonormal columns of `removed` (the rigid motions) are taken out of the
/// Hessian and of `dg/dp` when given.
pub fn stationary_response(
    hessian: &Mat<f64>,
    derivative: &ConstantDerivative,
    unbiased_gradient: &Col<f64>,
    removed: Option<&Mat<f64>>,
) -> MoptResult<StationaryResponse> {
    let n = hessian.nrows();
    if hessian.ncols() != n || derivative.d_gradient.nrows() != n || unbiased_gradient.nrows() != n
    {
        return Err(MoptError::config(format!(
            "the response needs a square Hessian and gradients of its size ({}x{}, {}, {})",
            n,
            hessian.ncols(),
            derivative.d_gradient.nrows(),
            unbiased_gradient.nrows()
        )));
    }
    // P = I - R R^T on the Hessian and the derivative of the gradient.
    let project = |v: &Col<f64>| -> Col<f64> {
        match removed {
            Some(r) => {
                let c = r.transpose() * v;
                v - r * &c
            }
            None => v.clone(),
        }
    };
    let h = match removed {
        Some(r) => {
            let p = Mat::<f64>::identity(n, n) - r * r.transpose();
            &p * hessian * &p
        }
        None => hessian.clone(),
    };
    let sym = Mat::from_fn(n, n, |i, j| 0.5 * (h[(i, j)] + h[(j, i)]));
    let (values, vectors) = symmetric_eigen(&sym)?;
    let largest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let cutoff = RESPONSE_CUTOFF * largest.max(f64::MIN_POSITIVE);
    let dg = project(&derivative.d_gradient);
    let mut dx = Col::<f64>::zeros(n);
    let mut smallest = f64::INFINITY;
    for k in 0..n {
        let lambda = values[k];
        if lambda.abs() <= cutoff {
            continue;
        }
        let v = vectors.col(k);
        let along = v.transpose() * &dg;
        dx -= v * faer::Scale(along / lambda);
        smallest = smallest.min(lambda.abs());
    }
    if !smallest.is_finite() {
        return Err(MoptError::linalg(
            "the Hessian of the stationary point has no curvature to respond with",
        ));
    }
    let dx = project(&dx);
    let d_unbiased_energy = unbiased_gradient.transpose() * &dx;
    Ok(StationaryResponse {
        d_structure: dx,
        d_energy: derivative.d_energy,
        d_unbiased_energy,
        rigid_removed: removed.is_some(),
        smallest_curvature: smallest,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::AtomId;
    use crate::domain::{positions, Bohr, Element, SpinCharge};
    use crate::math::projection::build_tr_rot_basis;
    use crate::pes::bias::{AdBias, KeepDistance, Ramp};

    fn spring(k: f64, r0: f64) -> Arc<dyn PesTerm> {
        Arc::new(AdBias::new(KeepDistance {
            a: vec![AtomId::new(0)],
            b: vec![AtomId::new(1)],
            k: Ramp::constant(k),
            r0: Ramp::constant(r0),
        }))
    }

    fn dimer(r: f64) -> MolecularSystem {
        MolecularSystem::new(
            vec![Element::H, Element::H],
            &positions::<Bohr>(&[[0.0, 0.0, 0.0], [r, 0.0, 0.0]]),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    }

    /// Two springs on one distance: the surface `K/2 (r - a)^2` and the bias `k/2 (r - r0)^2`,
    /// whose minimum `r* = (K a + k r0) / (K + k)` moves by `k / (K + k)` with `r0` and by
    /// `(r0 - r*) / (K + k)` with `k`.
    #[test]
    fn the_minimum_of_two_springs_moves_as_the_formula_says() {
        let (big_k, a, k, r0) = (0.4, 1.4, 0.1, 2.0);
        let r_star = (big_k * a + k * r0) / (big_k + k);
        let sys = dimer(r_star);
        let ctx = TermContext::at_iteration(0, &sys);
        let surface = spring(big_k, a);
        let surface_out = surface.evaluate(&sys, &ctx, true).unwrap();
        let bias_out = spring(k, r0).evaluate(&sys, &ctx, true).unwrap();
        let hessian = surface_out.hessian_bohr.unwrap() + bias_out.hessian_bohr.unwrap();
        let removed = build_tr_rot_basis(&sys, false);
        // The constants of the spring are (k, r0): one slope each.
        let slopes = vec![vec![vec![1.0, 0.0]], vec![vec![0.0, 1.0]]];
        let all = terms_derivatives(&[spring(k, r0)], &slopes, &sys, &ctx, true).unwrap();
        let (in_k, in_r0) = (&all.first[0], &all.first[1]);
        // dE/dr0 = -k (r* - r0), dE/dk = (r* - r0)^2 / 2: exact, not to the error of a step.
        assert!((in_r0.d_energy + k * (r_star - r0)).abs() < 1e-15);
        assert!((in_k.d_energy - 0.5 * (r_star - r0).powi(2)).abs() < 1e-15);
        // The differences agree to their own error.
        let by_r0 = difference_derivative(
            &|v| Ok(vec![spring(k, v)]),
            r0,
            default_step(r0),
            &sys,
            &ctx,
        )
        .unwrap();
        assert!((by_r0.d_energy - in_r0.d_energy).abs() < 1e-9);
        assert!((&by_r0.d_gradient - &in_r0.d_gradient).norm_max() < 1e-9);
        let resp_r0 =
            stationary_response(&hessian, in_r0, &surface_out.gradient_bohr, Some(&removed))
                .unwrap();
        let dr = resp_r0.d_structure[3] - resp_r0.d_structure[0];
        assert!((dr - k / (big_k + k)).abs() < 1e-12, "{dr}");
        // dE0*/dr0 = K (r* - a) dr*/dr0.
        let want = big_k * (r_star - a) * k / (big_k + k);
        assert!((resp_r0.d_unbiased_energy - want).abs() < 1e-12);
        let resp_k =
            stationary_response(&hessian, in_k, &surface_out.gradient_bohr, Some(&removed))
                .unwrap();
        let dr = resp_k.d_structure[3] - resp_k.d_structure[0];
        assert!((dr - (r0 - r_star) / (big_k + k)).abs() < 1e-12, "{dr}");
        assert!(resp_k.rigid_removed);
        // The second derivatives of E*(k, r0) = K k (a - r0)^2 / (2 (K + k)).
        let second =
            stationary_second_derivatives(&all.d2_energy, &all.first, &[resp_k, resp_r0]).unwrap();
        let s = big_k + k;
        let want_kk = -big_k * big_k * (a - r0).powi(2) / s.powi(3);
        let want_k_r0 = -big_k * big_k * (a - r0) / (s * s);
        let want_r0_r0 = big_k * k / s;
        assert!(
            (second[(0, 0)] - want_kk).abs() < 1e-12,
            "{}",
            second[(0, 0)]
        );
        assert!(
            (second[(0, 1)] - want_k_r0).abs() < 1e-12,
            "{}",
            second[(0, 1)]
        );
        assert!(
            (second[(1, 1)] - want_r0_r0).abs() < 1e-12,
            "{}",
            second[(1, 1)]
        );
        // dH/dk of a spring is its Hessian at k = 1; dH/dr0 against a difference of Hessians.
        let dh = all.d_hessian.unwrap();
        let unit = spring(1.0, r0).evaluate(&sys, &ctx, true).unwrap();
        assert!((&dh[0] - unit.hessian_bohr.as_ref().unwrap()).norm_max() < 1e-12);
        let h = 1e-5;
        let up = spring(k, r0 + h).evaluate(&sys, &ctx, true).unwrap();
        let down = spring(k, r0 - h).evaluate(&sys, &ctx, true).unwrap();
        let by = (up.hessian_bohr.unwrap() - down.hessian_bohr.unwrap()) * faer::Scale(0.5 / h);
        assert!((&dh[1] - &by).norm_max() < 1e-8);
    }

    #[test]
    fn bad_input_is_refused() {
        let sys = dimer(1.4);
        let ctx = TermContext::at_iteration(0, &sys);
        assert!(
            difference_derivative(&|v| Ok(vec![spring(v, 1.0)]), 1.0, 0.0, &sys, &ctx).is_err()
        );
        let d =
            difference_derivative(&|v| Ok(vec![spring(v, 1.0)]), 1.0, 1e-4, &sys, &ctx).unwrap();
        assert!(stationary_response(&Mat::zeros(3, 3), &d, &Col::zeros(6), None).is_err());
        assert!(stationary_response(&Mat::zeros(6, 6), &d, &Col::zeros(6), None).is_err());
        // Slopes that do not fit the constants of a term.
        let wrong = vec![vec![vec![1.0]]];
        assert!(terms_derivatives(&[spring(1.0, 1.0)], &wrong, &sys, &ctx, false).is_err());
    }
}
