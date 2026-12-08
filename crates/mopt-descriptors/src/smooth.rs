//! Smooth replacements of the maxima, minima and steps in the definitions of descriptors.
//!
//! A descriptor defined by a maximum (the widest atom of a cone, the longest extent of a
//! substituent), a minimum (the narrowest width of Sterimol B1) or a cutoff (an atom inside or
//! outside a sphere) is not differentiable where the maximum changes hands or an atom crosses the
//! cutoff. Here each has a smooth version with one parameter, which converges to the sharp one:
//!
//! - [`smooth_max`]: the log-sum-exp `m + (1/beta) ln sum_i exp(beta (x_i - m))` (`m` the largest
//!   value, a constant that does not change the function), which lies between `max x_i` and
//!   `max x_i + ln(n) / beta` and tends to the maximum as `beta -> infinity`; [`smooth_min`] the
//!   same for the minimum (`min - ln(n)/beta` to `min`).
//! - [`logistic`]: the step `1 / (1 + exp(-x / w))`, which tends to the Heaviside step as
//!   `w -> 0`; an occupancy "inside a sphere of radius `R`" is `logistic(R - r, w)`.
//!
//! The tests of each descriptor that uses them check that the smooth value converges to the
//! sharp one as the parameter is sharpened.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::real::Real;

/// The log-sum-exp maximum of `x` with sharpness `beta` (> 0; the units of `1/x`). `None` for
/// no values. With `beta = f64::INFINITY` the sharp maximum.
pub fn smooth_max<R: Real>(x: &[R], beta: f64) -> Option<R> {
    let m = x.iter().map(|v| v.val()).fold(f64::NEG_INFINITY, f64::max);
    if x.is_empty() {
        return None;
    }
    if !beta.is_finite() {
        return x.iter().copied().find(|v| v.val() == m);
    }
    let mut sum = R::zero();
    for v in x {
        sum += (R::from_f64(beta) * (*v - R::from_f64(m))).exp();
    }
    Some(R::from_f64(m) + sum.ln() / R::from_f64(beta))
}

/// The log-sum-exp minimum of `x` with sharpness `beta` (see [`smooth_max`]).
pub fn smooth_min<R: Real>(x: &[R], beta: f64) -> Option<R> {
    let negated: Vec<R> = x.iter().map(|v| -*v).collect();
    smooth_max(&negated, beta).map(|v| -v)
}

/// The logistic step `1 / (1 + exp(-x / w))` of width `w` (> 0); `w = 0` gives the sharp step
/// (1 for `x > 0`, 1/2 at 0, 0 below).
pub fn logistic<R: Real>(x: R, w: f64) -> R {
    if w <= 0.0 {
        let v = x.val();
        return R::from_f64(if v > 0.0 {
            1.0
        } else if v < 0.0 {
            0.0
        } else {
            0.5
        });
    }
    let t = x.val() / w;
    // exp of the negative side only, so that nothing overflows.
    if t >= 0.0 {
        R::one() / (R::one() + (-x / R::from_f64(w)).exp())
    } else {
        let e = (x / R::from_f64(w)).exp();
        e / (R::one() + e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_extrema_converge_to_the_sharp_ones() {
        let x = [0.3, 1.2, 1.1, -4.0];
        for beta in [10.0, 100.0, 1000.0, 1e5] {
            let m = smooth_max(&x, beta).unwrap_or(f64::NAN);
            assert!(m >= 1.2 && m <= 1.2 + 4f64.ln() / beta, "{beta}: {m}");
            let n = smooth_min(&x, beta).unwrap_or(f64::NAN);
            assert!(n <= -4.0 && n >= -4.0 - 4f64.ln() / beta, "{beta}: {n}");
        }
        assert_eq!(smooth_max(&x, f64::INFINITY), Some(1.2));
        assert!(smooth_max::<f64>(&[], 1.0).is_none());
        assert!((logistic(0.0, 0.1) - 0.5).abs() < 1e-15);
        assert!(logistic(-800.0, 1.0) >= 0.0 && logistic(800.0, 1.0) <= 1.0);
        assert_eq!(logistic(0.2, 0.0), 1.0);
        assert!((logistic(0.2, 1e-3) - 1.0).abs() < 1e-12);
    }
}
