//! Jets of order three: numbers and matrices over three nilpotent units.
//!
//! [`Jet3`] holds `x = sum_S x_S e_S` over the subsets `S` of three units `e1, e2, e3` with
//! `e_i^2 = 0` (index: the bits of the subset). A function evaluated at `R + e1 a + e2 b + e3 c`
//! has the third derivative along `a, b, c` as the coefficient of `e1 e2 e3`, the second ones as
//! those of the pairs; all exact. [`JetMat`] are matrices of them, kept as eight matrices so that
//! products are sums of ordinary matrix products. Used by [`super::cubic`].
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::cmp::Ordering;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use faer::Mat;

use super::response::Field;
use super::scalar::{GxtbScalar, TWO_OVER_SQRT_PI};
use crate::math::ad::Scalar;

/// Coefficients of a jet.
pub const JET: usize = 8;
/// The coefficient of `e1 e2 e3`.
pub const TOP: usize = 7;

/// A number over three nilpotent units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Jet3(pub [f64; JET]);

impl Jet3 {
    /// `value + sum_i e_i d_i`.
    pub fn linear(value: f64, d: [f64; 3]) -> Self {
        Self([value, d[0], d[1], 0.0, d[2], 0.0, 0.0, 0.0])
    }

    /// `f(self)` from `f` and its three derivatives at the value.
    pub fn compose(self, f: [f64; 4]) -> Self {
        let x = &self.0;
        Self([
            f[0],
            f[1] * x[1],
            f[1] * x[2],
            f[1] * x[3] + f[2] * x[1] * x[2],
            f[1] * x[4],
            f[1] * x[5] + f[2] * x[1] * x[4],
            f[1] * x[6] + f[2] * x[2] * x[4],
            f[1] * x[7]
                + f[2] * (x[1] * x[6] + x[2] * x[5] + x[4] * x[3])
                + f[3] * x[1] * x[2] * x[4],
        ])
    }

    /// `1 - erf(self)`, accurate in the tail.
    pub fn erfc(self) -> Self {
        let x = self.0[0];
        let g = TWO_OVER_SQRT_PI * libm::exp(-x * x);
        self.compose([libm::erfc(x), -g, 2.0 * x * g, (2.0 - 4.0 * x * x) * g])
    }

    fn recip(self) -> Self {
        let i = 1.0 / self.0[0];
        self.compose([i, -i * i, 2.0 * i * i * i, -6.0 * i * i * i * i])
    }
}

impl PartialOrd for Jet3 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.0[0].partial_cmp(&other.0[0])
    }
}

impl Add for Jet3 {
    type Output = Self;

    #[inline]
    fn add(mut self, o: Self) -> Self {
        for (a, b) in self.0.iter_mut().zip(o.0) {
            *a += b;
        }
        self
    }
}

impl Sub for Jet3 {
    type Output = Self;

    #[inline]
    fn sub(mut self, o: Self) -> Self {
        for (a, b) in self.0.iter_mut().zip(o.0) {
            *a -= b;
        }
        self
    }
}

impl Mul for Jet3 {
    type Output = Self;

    #[inline]
    fn mul(self, o: Self) -> Self {
        let (a, b) = (&self.0, &o.0);
        Self([
            a[0] * b[0],
            a[0] * b[1] + a[1] * b[0],
            a[0] * b[2] + a[2] * b[0],
            a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0],
            a[0] * b[4] + a[4] * b[0],
            a[0] * b[5] + a[1] * b[4] + a[4] * b[1] + a[5] * b[0],
            a[0] * b[6] + a[2] * b[4] + a[4] * b[2] + a[6] * b[0],
            a[0] * b[7]
                + a[1] * b[6]
                + a[2] * b[5]
                + a[3] * b[4]
                + a[4] * b[3]
                + a[5] * b[2]
                + a[6] * b[1]
                + a[7] * b[0],
        ])
    }
}

impl Div for Jet3 {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, o: Self) -> Self {
        self * o.recip()
    }
}

impl Neg for Jet3 {
    type Output = Self;

    #[inline]
    fn neg(mut self) -> Self {
        for a in &mut self.0 {
            *a = -*a;
        }
        self
    }
}

impl AddAssign for Jet3 {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}

impl SubAssign for Jet3 {
    #[inline]
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o;
    }
}

impl Scalar for Jet3 {
    fn zero() -> Self {
        Self([0.0; JET])
    }

    fn one() -> Self {
        Self::from_f64(1.0)
    }

    fn from_f64(v: f64) -> Self {
        let mut c = [0.0; JET];
        c[0] = v;
        Self(c)
    }

    fn val(self) -> f64 {
        self.0[0]
    }

    fn abs(self) -> Self {
        if self.0[0] < 0.0 {
            -self
        } else {
            self
        }
    }

    fn sqrt(self) -> Self {
        let x = self.0[0];
        let s = x.sqrt();
        self.compose([s, 0.5 / s, -0.25 / (s * x), 0.375 / (s * x * x)])
    }

    fn cbrt(self) -> Self {
        let x = self.0[0];
        let s = x.cbrt();
        let d = s / (3.0 * x);
        self.compose([s, d, -2.0 / 3.0 * d / x, 10.0 / 9.0 * d / (x * x)])
    }

    fn exp(self) -> Self {
        let e = self.0[0].exp();
        self.compose([e; 4])
    }

    fn ln(self) -> Self {
        let i = 1.0 / self.0[0];
        self.compose([self.0[0].ln(), i, -i * i, 2.0 * i * i * i])
    }

    fn powf(self, p: f64) -> Self {
        let x = self.0[0];
        self.compose([
            x.powf(p),
            p * x.powf(p - 1.0),
            p * (p - 1.0) * x.powf(p - 2.0),
            p * (p - 1.0) * (p - 2.0) * x.powf(p - 3.0),
        ])
    }

    fn powi(self, n: i32) -> Self {
        let x = self.0[0];
        let p = f64::from(n);
        // The factors vanish before the negative powers do.
        let term = |f: f64, k: i32| if f == 0.0 { 0.0 } else { f * x.powi(n - k) };
        self.compose([
            x.powi(n),
            term(p, 1),
            term(p * (p - 1.0), 2),
            term(p * (p - 1.0) * (p - 2.0), 3),
        ])
    }

    fn sin(self) -> Self {
        let (s, c) = self.0[0].sin_cos();
        self.compose([s, c, -s, -c])
    }

    fn cos(self) -> Self {
        let (s, c) = self.0[0].sin_cos();
        self.compose([c, -s, -c, s])
    }

    fn tan(self) -> Self {
        let t = self.0[0].tan();
        let d = 1.0 + t * t;
        self.compose([t, d, 2.0 * t * d, 2.0 * d * (1.0 + 3.0 * t * t)])
    }

    fn asin(self) -> Self {
        let x = self.0[0];
        let r = 1.0 / (1.0 - x * x);
        let s = r.sqrt();
        self.compose([x.asin(), s, x * s * r, (1.0 + 2.0 * x * x) * s * r * r])
    }

    fn acos(self) -> Self {
        let x = self.0[0];
        let r = 1.0 / (1.0 - x * x);
        let s = r.sqrt();
        self.compose([x.acos(), -s, -x * s * r, -(1.0 + 2.0 * x * x) * s * r * r])
    }

    fn atan2(self, x: Self) -> Self {
        let value = self.0[0].atan2(x.0[0]);
        // The derivatives of atan(t), t = y/x, or of -atan(x/y) where |y| is the larger.
        let direct = x.0[0].abs() >= self.0[0].abs();
        let t = if direct { self / x } else { -(x / self) };
        let v = t.0[0];
        let d = 1.0 / (1.0 + v * v);
        let mut out = t.compose([0.0, d, -2.0 * v * d * d, (6.0 * v * v - 2.0) * d * d * d]);
        out.0[0] = value;
        out
    }

    fn sinh(self) -> Self {
        let (s, c) = (self.0[0].sinh(), self.0[0].cosh());
        self.compose([s, c, s, c])
    }

    fn cosh(self) -> Self {
        let (s, c) = (self.0[0].sinh(), self.0[0].cosh());
        self.compose([c, s, c, s])
    }

    fn tanh(self) -> Self {
        let t = self.0[0].tanh();
        let d = 1.0 - t * t;
        self.compose([t, d, -2.0 * t * d, -2.0 * d * (1.0 - 3.0 * t * t)])
    }
}

impl GxtbScalar for Jet3 {
    fn erf(self) -> Self {
        let x = self.0[0];
        let g = TWO_OVER_SQRT_PI * libm::exp(-x * x);
        self.compose([libm::erf(x), g, -2.0 * x * g, (4.0 * x * x - 2.0) * g])
    }
}

/// The subsets of `s` (with their complements in `s`).
fn splits(s: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..=s)
        .filter(move |u| u & s == *u)
        .map(move |u| (u, s ^ u))
}

/// A matrix over three nilpotent units.
#[derive(Debug, Clone)]
pub struct JetMat<E> {
    /// The coefficient matrices.
    pub c: Vec<Mat<E>>,
}

#[allow(private_bounds)]
impl<E: Field> JetMat<E> {
    /// From the coefficient matrices.
    pub fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize, usize) -> E) -> Self {
        Self {
            c: (0..JET)
                .map(|s| Mat::from_fn(rows, cols, |i, j| f(s, i, j)))
                .collect(),
        }
    }

    /// `value + sum_i e_i d_i`.
    pub fn linear(value: &Mat<E>, d: [&Mat<E>; 3]) -> Self {
        let zero = E::new(0.0, 0.0);
        Self::from_fn(value.nrows(), value.ncols(), |s, i, j| match s {
            0 => value[(i, j)],
            1 => d[0][(i, j)],
            2 => d[1][(i, j)],
            4 => d[2][(i, j)],
            _ => zero,
        })
    }

    /// `a b`.
    pub fn mul(&self, o: &Self) -> Self {
        let (r, n) = (self.c[0].nrows(), o.c[0].ncols());
        let mut c: Vec<Mat<E>> = Vec::with_capacity(JET);
        for s in 0..JET {
            let mut acc = Mat::from_fn(r, n, |_, _| E::new(0.0, 0.0));
            for (u, v) in splits(s) {
                let p = E::product(self.c[u].as_ref(), o.c[v].as_ref());
                for j in 0..n {
                    for i in 0..r {
                        acc[(i, j)] = acc[(i, j)] + p[(i, j)];
                    }
                }
            }
            c.push(acc);
        }
        Self { c }
    }

    /// `a^dagger`.
    pub fn adjoint(&self) -> Self {
        Self {
            c: self
                .c
                .iter()
                .map(|m| Mat::from_fn(m.ncols(), m.nrows(), |i, j| m[(j, i)].conj()))
                .collect(),
        }
    }

    /// `a + f b`.
    pub fn plus(&self, o: &Self, f: f64) -> Self {
        Self {
            c: self
                .c
                .iter()
                .zip(&o.c)
                .map(|(a, b)| Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] + b[(i, j)] * f))
                .collect(),
        }
    }

    /// `1 + a d + b d^2 + c d^3` of a matrix `1 + d` whose value is the identity.
    fn series(&self, a: f64, b: f64, c: f64) -> Self {
        let n = self.c[0].nrows();
        let zero = E::new(0.0, 0.0);
        let d = Self::from_fn(
            n,
            n,
            |s, i, j| if s == 0 { zero } else { self.c[s][(i, j)] },
        );
        let d2 = d.mul(&d);
        let d3 = d2.mul(&d);
        let one = Self::from_fn(n, n, |s, i, j| {
            E::new(if s == 0 && i == j { 1.0 } else { 0.0 }, 0.0)
        });
        one.plus(&d, a).plus(&d2, b).plus(&d3, c)
    }

    /// The inverse of a matrix whose value is the identity.
    pub fn inverse_near_identity(&self) -> Self {
        self.series(-1.0, 1.0, -1.0)
    }

    /// The inverse square root of a matrix whose value is the identity.
    pub fn inverse_sqrt_near_identity(&self) -> Self {
        self.series(-0.5, 0.375, -0.3125)
    }
}

impl JetMat<f64> {
    /// Entry `(i, j)` as a number.
    #[inline]
    pub fn at(&self, i: usize, j: usize) -> Jet3 {
        Jet3(std::array::from_fn(|s| self.c[s][(i, j)]))
    }

    /// From numbers.
    pub fn of(rows: usize, cols: usize, f: impl Fn(usize, usize) -> Jet3) -> Self {
        let mut c = vec![Mat::zeros(rows, cols); JET];
        for j in 0..cols {
            for i in 0..rows {
                let x = f(i, j);
                for (m, v) in c.iter_mut().zip(x.0) {
                    m[(i, j)] = v;
                }
            }
        }
        Self { c }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every function against nested differences of the exact lower orders: the third
    /// derivative along one direction from the second of [`crate::math::ad::HyperDual`].
    #[test]
    fn the_third_derivatives_of_the_functions() {
        use crate::math::ad::HyperDual;
        type F<T> = fn(T) -> T;
        let jets: Vec<(&str, F<Jet3>, F<HyperDual>)> = vec![
            ("exp", Scalar::exp, Scalar::exp),
            ("sqrt", Scalar::sqrt, Scalar::sqrt),
            ("cbrt", Scalar::cbrt, Scalar::cbrt),
            ("ln", Scalar::ln, Scalar::ln),
            ("sin", Scalar::sin, Scalar::sin),
            ("cos", Scalar::cos, Scalar::cos),
            ("tan", Scalar::tan, Scalar::tan),
            ("asin", Scalar::asin, Scalar::asin),
            ("acos", Scalar::acos, Scalar::acos),
            ("tanh", Scalar::tanh, Scalar::tanh),
            ("sinh", Scalar::sinh, Scalar::sinh),
            ("erf", GxtbScalar::erf, GxtbScalar::erf),
            ("powf", |x| x.powf(1.7), |x| x.powf(1.7)),
            ("powi", |x| x.powi(2), |x| x.powi(2)),
            (
                "atan2",
                |x| x.atan2(Jet3::from_f64(0.4)),
                |x| x.atan2(HyperDual::constant(0.4)),
            ),
            (
                "quotient",
                |x| (x * x + Jet3::one()) / (x + Jet3::from_f64(2.0)),
                |x| (x * x + HyperDual::constant(1.0)) / (x + HyperDual::constant(2.0)),
            ),
        ];
        let x = 0.63;
        let h = 1e-4;
        for (name, j, f) in jets {
            let y = j(Jet3::linear(x, [1.0, 1.0, 1.0]));
            let second = |t: f64| {
                f(HyperDual {
                    f0: t,
                    f1: 1.0,
                    f2: 1.0,
                    f12: 0.0,
                })
            };
            let s = second(x);
            let third = (second(x + h).f12 - second(x - h).f12) / (2.0 * h);
            assert!((y.0[0] - s.f0).abs() < 1e-14, "{name}");
            assert!((y.0[1] - s.f1).abs() < 1e-13, "{name}");
            assert!((y.0[3] - s.f12).abs() < 1e-12, "{name}");
            assert!(
                (y.0[7] - third).abs() < 1e-5 * (1.0 + third.abs()),
                "{name}: {} {third}",
                y.0[7]
            );
        }
        let y = Jet3::linear(1.3, [1.0, 1.0, 1.0]).erfc();
        let z = Jet3::one() - Jet3::linear(1.3, [1.0, 1.0, 1.0]).erf();
        for k in 0..JET {
            assert!((y.0[k] - z.0[k]).abs() < 1e-15);
        }
    }
}
