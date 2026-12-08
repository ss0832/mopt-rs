//! The scalars of mopt-rs as the scalar of the descriptor crate: [`Ad`] wraps any [`Scalar`]
//! (`f64`, [`super::Dual`], [`super::HyperDual`], [`super::Nested`]) and implements
//! [`mopt_descriptors::Real`], so that the descriptors of `mopt-descriptors`, written once over
//! that trait, give values, exact gradients and exact Hessians with the automatic
//! differentiation of mopt-rs (the bias expressions of `-ubias`, `run_descriptors`).
//!
//! A wrapper rather than an implementation of the trait on each type: a generic bias is written
//! over [`Scalar`] alone ([`crate::pes::bias::GeometricBias::energy`]), and the wrapper turns any
//! such scalar into the crate's one without a second bound or a clash of the method names of
//! the two traits. Every operation forwards to [`Scalar`], so the numbers are those of the
//! scalar itself.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use mopt_descriptors::Real;

use super::scalar::Scalar;

/// A [`Scalar`] of mopt-rs as a [`Real`] of the descriptor crate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ad<T>(pub T);

impl<T: Scalar> Add for Ad<T> {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0)
    }
}

impl<T: Scalar> Sub for Ad<T> {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0)
    }
}

impl<T: Scalar> Mul for Ad<T> {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0)
    }
}

impl<T: Scalar> Div for Ad<T> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        Self(self.0 / o.0)
    }
}

impl<T: Scalar> Neg for Ad<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl<T: Scalar> AddAssign for Ad<T> {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.0 += o.0;
    }
}

impl<T: Scalar> SubAssign for Ad<T> {
    #[inline]
    fn sub_assign(&mut self, o: Self) {
        self.0 -= o.0;
    }
}

impl<T: Scalar> Real for Ad<T> {
    #[inline]
    fn zero() -> Self {
        Self(T::zero())
    }
    #[inline]
    fn one() -> Self {
        Self(T::one())
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        Self(T::from_f64(v))
    }
    #[inline]
    fn val(self) -> f64 {
        self.0.val()
    }
    #[inline]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }
    #[inline]
    fn sqrt(self) -> Self {
        Self(self.0.sqrt())
    }
    #[inline]
    fn exp(self) -> Self {
        Self(self.0.exp())
    }
    #[inline]
    fn ln(self) -> Self {
        Self(self.0.ln())
    }
    #[inline]
    fn powf(self, p: f64) -> Self {
        Self(self.0.powf(p))
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        Self(self.0.powi(n))
    }
    #[inline]
    fn sin(self) -> Self {
        Self(self.0.sin())
    }
    #[inline]
    fn cos(self) -> Self {
        Self(self.0.cos())
    }
    #[inline]
    fn asin(self) -> Self {
        Self(self.0.asin())
    }
    #[inline]
    fn acos(self) -> Self {
        Self(self.0.acos())
    }
    #[inline]
    fn atan2(self, x: Self) -> Self {
        Self(self.0.atan2(x.0))
    }
    #[inline]
    fn tanh(self) -> Self {
        Self(self.0.tanh())
    }
}

/// A position of scalars of mopt-rs as one of the descriptor crate.
#[inline]
pub fn ad3<T: Scalar>(p: [T; 3]) -> [Ad<T>; 3] {
    [Ad(p[0]), Ad(p[1]), Ad(p[2])]
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::math::ad::{Dual, HyperDual};

    /// The wrapper carries the derivative parts through a descriptor: the distance of the
    /// centroid of a ring of three atoms from a point.
    #[test]
    fn derivatives_pass_through_the_wrapper() {
        let x = Ad(Dual::variable(2.0));
        let y = (x * x + Ad::from_f64(5.0)).sqrt();
        assert!((y.0.re - 3.0).abs() < 1e-15 && (y.0.eps - 2.0 / 3.0).abs() < 1e-15);
        let h = Ad(HyperDual {
            f0: 0.5,
            f1: 1.0,
            f2: 1.0,
            f12: 0.0,
        });
        let s = h.sin();
        assert!((s.0.f12 + 0.5f64.sin()).abs() < 1e-15);
        assert_eq!(Ad(1.5f64).val(), 1.5);
    }
}
