//! A dual number over another differentiable scalar, for one more order of differentiation.
//!
//! [`Nested<T>`] is `f + df * eps` (`eps^2 = 0`) whose two parts are themselves scalars `T`.
//! Over [`HyperDual`](super::HyperDual) it carries a third direction next to the two of the
//! hyper-dual number: seeding `eps` on a constant `p` of a potential and the hyper-dual parts
//! on two coordinates gives `d^3 E / dx_i dx_j dp` exactly, the derivative of a Hessian in a
//! constant. Over [`Dual`](super::Dual) it gives a mixed second derivative with a gradient part
//! on each side.
//!
//! Every elementary function is `f(re)` with the derivative part `eps * f'(re)`, where `f'` is
//! evaluated in `T`, so that the inner derivative parts follow by the rules of `T`. The points
//! where a derivative does not exist are treated as [`Dual`](super::Dual) treats them (the
//! derivative part is zero at the square root of zero and at `atan2(0, 0)`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use super::scalar::Scalar;

/// `re + eps * e` with `e^2 = 0` over the scalar `T`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nested<T> {
    /// Value part.
    pub re: T,
    /// Derivative part along the direction of this number.
    pub eps: T,
}

impl<T: Scalar> Nested<T> {
    /// A constant: no derivative part.
    #[inline]
    pub fn constant(re: T) -> Self {
        Self { re, eps: T::zero() }
    }

    /// The independent variable of this direction (unit derivative part).
    #[inline]
    pub fn variable(re: T) -> Self {
        Self { re, eps: T::one() }
    }

    /// `f(self)` from the value `value` and the derivative `slope` of `f` at `self.re`.
    #[inline]
    fn chain(self, value: T, slope: T) -> Self {
        Self {
            re: value,
            eps: self.eps * slope,
        }
    }
}

impl<T: Scalar> PartialOrd for Nested<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.re.partial_cmp(&other.re)
    }
}

impl<T: Scalar> Add for Nested<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            eps: self.eps + rhs.eps,
        }
    }
}

impl<T: Scalar> AddAssign for Nested<T> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.eps += rhs.eps;
    }
}

impl<T: Scalar> Sub for Nested<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            eps: self.eps - rhs.eps,
        }
    }
}

impl<T: Scalar> SubAssign for Nested<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.eps -= rhs.eps;
    }
}

impl<T: Scalar> Mul for Nested<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re,
            eps: self.eps * rhs.re + self.re * rhs.eps,
        }
    }
}

impl<T: Scalar> Div for Nested<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = T::one() / rhs.re;
        Self {
            re: self.re * inv,
            eps: (self.eps * rhs.re - self.re * rhs.eps) * inv * inv,
        }
    }
}

impl<T: Scalar> Neg for Nested<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            eps: -self.eps,
        }
    }
}

impl<T: Scalar> Scalar for Nested<T> {
    #[inline]
    fn zero() -> Self {
        Self::constant(T::zero())
    }
    #[inline]
    fn one() -> Self {
        Self::constant(T::one())
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        Self::constant(T::from_f64(v))
    }
    #[inline]
    fn val(self) -> f64 {
        self.re.val()
    }
    #[inline]
    fn abs(self) -> Self {
        let sign = if self.re.val() >= 0.0 { 1.0 } else { -1.0 };
        self.chain(self.re.abs(), T::from_f64(sign))
    }
    #[inline]
    fn sqrt(self) -> Self {
        let r = self.re.sqrt();
        let slope = if r.val() > 1e-30 {
            T::from_f64(0.5) / r
        } else {
            T::zero()
        };
        self.chain(r, slope)
    }
    #[inline]
    fn cbrt(self) -> Self {
        let r = self.re.cbrt();
        let slope = if r.val().abs() > 1e-30 {
            T::one() / (T::from_f64(3.0) * r * r)
        } else {
            T::zero()
        };
        self.chain(r, slope)
    }
    #[inline]
    fn exp(self) -> Self {
        let e = self.re.exp();
        self.chain(e, e)
    }
    #[inline]
    fn ln(self) -> Self {
        self.chain(self.re.ln(), T::one() / self.re)
    }
    #[inline]
    fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return Self::one();
        }
        self.chain(self.re.powf(p), T::from_f64(p) * self.re.powf(p - 1.0))
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        match n {
            0 => Self::one(),
            1 => self,
            2 => self * self,
            _ => self.powf(f64::from(n)),
        }
    }
    #[inline]
    fn sin(self) -> Self {
        self.chain(self.re.sin(), self.re.cos())
    }
    #[inline]
    fn cos(self) -> Self {
        self.chain(self.re.cos(), -self.re.sin())
    }
    #[inline]
    fn tan(self) -> Self {
        let c = self.re.cos();
        self.chain(self.re.tan(), T::one() / (c * c))
    }
    #[inline]
    fn asin(self) -> Self {
        self.chain(
            self.re.asin(),
            T::one() / (T::one() - self.re * self.re).sqrt(),
        )
    }
    #[inline]
    fn acos(self) -> Self {
        self.chain(
            self.re.acos(),
            -(T::one() / (T::one() - self.re * self.re).sqrt()),
        )
    }
    #[inline]
    fn atan2(self, x: Self) -> Self {
        let denom = self.re * self.re + x.re * x.re;
        let eps = if denom.val() > 1e-30 {
            (x.re * self.eps - self.re * x.eps) / denom
        } else {
            T::zero()
        };
        Self {
            re: self.re.atan2(x.re),
            eps,
        }
    }
    #[inline]
    fn sinh(self) -> Self {
        self.chain(self.re.sinh(), self.re.cosh())
    }
    #[inline]
    fn cosh(self) -> Self {
        self.chain(self.re.cosh(), self.re.sinh())
    }
    #[inline]
    fn tanh(self) -> Self {
        let t = self.re.tanh();
        self.chain(t, T::one() - t * t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::ad::{Dual, HyperDual};

    /// A function with every kind of elementary operation.
    fn f<T: Scalar>(x: T, y: T, p: T) -> T {
        let r = (x * x + y * y + T::from_f64(0.3)).sqrt();
        (p * r).sin() * (x / (y + T::from_f64(2.0))).exp() + (p * p * x).tanh() * r.ln()
            - y.atan2(x + p)
            + (r + p).powf(1.7)
            + (x * p).cbrt()
            + (y - p).powi(3)
            + (x * T::from_f64(0.2)).acos() * (y * T::from_f64(0.1)).asin()
            + (p * x).cosh() / (y.abs() + T::one())
            + (x - y).sinh() * p.tan()
            + (x * y * p).cos()
    }

    /// `d^3 f / dx dy dp` from a hyper-dual number inside a nested one, against the difference
    /// of the exact mixed second derivative in `p`.
    #[test]
    fn the_third_mixed_derivative_matches_the_difference_of_the_second() {
        let (x, y, p) = (0.7, 0.4, 0.9);
        let hyper = |x: f64, y: f64| {
            (
                HyperDual {
                    f0: x,
                    f1: 1.0,
                    f2: 0.0,
                    f12: 0.0,
                },
                HyperDual {
                    f0: y,
                    f1: 0.0,
                    f2: 1.0,
                    f12: 0.0,
                },
            )
        };
        let (hx, hy) = hyper(x, y);
        let out = f(
            Nested::constant(hx),
            Nested::constant(hy),
            Nested::variable(HyperDual::constant(p)),
        );
        // The parts that the hyper-dual number alone gives.
        let plain = f(hx, hy, HyperDual::constant(p));
        assert!((out.re.f0 - plain.f0).abs() < 1e-14);
        assert!((out.re.f12 - plain.f12).abs() < 1e-13);
        let second = |p: f64| f(hx, hy, HyperDual::constant(p)).f12;
        let h = 1e-5;
        let want = (second(p + h) - second(p - h)) / (2.0 * h);
        assert!(
            (out.eps.f12 - want).abs() < 1e-8 * want.abs().max(1.0),
            "{} against {want}",
            out.eps.f12
        );
        // The first derivative in p and its derivative in x.
        let first = |p: f64| f(hx, hy, HyperDual::constant(p));
        let (up, down) = (first(p + h), first(p - h));
        assert!((out.eps.f0 - (up.f0 - down.f0) / (2.0 * h)).abs() < 1e-8);
        assert!((out.eps.f1 - (up.f1 - down.f1) / (2.0 * h)).abs() < 1e-8);
        assert!((out.eps.f2 - (up.f2 - down.f2) / (2.0 * h)).abs() < 1e-8);
    }

    /// Over a dual number the derivative part holds the mixed second derivative.
    #[test]
    fn over_a_dual_number_it_is_a_hyper_dual_number() {
        let (x, y, p) = (0.7, 0.4, 0.9);
        let nested = f(
            Nested::constant(Dual::variable(x)),
            Nested::constant(Dual::constant(y)),
            Nested::variable(Dual::constant(p)),
        );
        let hyper = f(
            HyperDual {
                f0: x,
                f1: 1.0,
                f2: 0.0,
                f12: 0.0,
            },
            HyperDual::constant(y),
            HyperDual {
                f0: p,
                f1: 0.0,
                f2: 1.0,
                f12: 0.0,
            },
        );
        assert!((nested.re.re - hyper.f0).abs() < 1e-14);
        assert!((nested.re.eps - hyper.f1).abs() < 1e-13);
        assert!((nested.eps.re - hyper.f2).abs() < 1e-13);
        assert!((nested.eps.eps - hyper.f12).abs() < 1e-12);
    }

    #[test]
    fn the_points_without_a_derivative_give_zero() {
        let zero = Nested::variable(Dual::constant(0.0));
        assert_eq!(zero.sqrt().eps.re, 0.0);
        assert_eq!(zero.atan2(zero).eps.re, 0.0);
        assert_eq!(zero.cbrt().eps.re, 0.0);
        assert_eq!(zero.powi(0).eps.re, 0.0);
    }
}
