//! The scalar of the g-xTB kernels: mopt-rs's [`Scalar`] with the error function.
//!
//! Every geometry-layer kernel (counting functions, pair kernels, damping functions) and every
//! population term is generic over [`GxtbScalar`], implemented for `f64` (values), [`Dual`]
//! (first derivatives along one direction) and [`HyperDual`] (second derivatives along two
//! directions). `erf` is the only function g-xTB needs beyond [`Scalar`]; it is added here
//! rather than to [`Scalar`] so that the AD module of mopt-rs is unchanged.
//!
//! `d erf(x)/dx = 2/sqrt(pi) exp(-x^2)`, `d^2 erf(x)/dx^2 = -2x d erf(x)/dx`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::math::ad::{Dual, HyperDual, Scalar};

/// `2 / sqrt(pi)`.
pub const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

/// [`Scalar`] with the error function.
pub trait GxtbScalar: Scalar + Send + Sync {
    /// The error function.
    fn erf(self) -> Self;
}

impl GxtbScalar for f64 {
    #[inline]
    fn erf(self) -> Self {
        libm::erf(self)
    }
}

impl GxtbScalar for Dual {
    #[inline]
    fn erf(self) -> Self {
        let d = TWO_OVER_SQRT_PI * libm::exp(-self.re * self.re);
        Dual {
            re: libm::erf(self.re),
            eps: self.eps * d,
        }
    }
}

impl GxtbScalar for HyperDual {
    #[inline]
    fn erf(self) -> Self {
        let x = self.f0;
        let d1 = TWO_OVER_SQRT_PI * libm::exp(-x * x);
        let d2 = -2.0 * x * d1;
        HyperDual {
            f0: libm::erf(x),
            f1: d1 * self.f1,
            f2: d1 * self.f2,
            f12: d1 * self.f12 + d2 * self.f1 * self.f2,
        }
    }
}

/// The value and the partial derivatives of `f` at dual numbers `x`, all with their changes
/// along the direction of the dual parts: one hyper-dual pass per variable.
pub fn dual_partials<const N: usize>(
    x: [Dual; N],
    f: impl Fn([HyperDual; N]) -> HyperDual,
) -> (Dual, [Dual; N]) {
    let mut value = Dual { re: 0.0, eps: 0.0 };
    let partials = std::array::from_fn(|v| {
        let y = f(std::array::from_fn(|k| HyperDual {
            f0: x[k].re,
            f1: if k == v { 1.0 } else { 0.0 },
            f2: x[k].eps,
            f12: 0.0,
        }));
        value = Dual {
            re: y.f0,
            eps: y.f2,
        };
        Dual {
            re: y.f1,
            eps: y.f12,
        }
    });
    (value, partials)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_partials_are_gradients_with_their_change() {
        let x = [Dual { re: 0.7, eps: 0.3 }, Dual { re: 1.9, eps: -0.4 }];
        // f = x^2 y: f_x = 2 x y, f_y = x^2.
        let (v, g) = dual_partials(x, |t| t[0] * t[0] * t[1]);
        assert!((v.re - 0.49 * 1.9).abs() < 1e-14);
        assert!((g[0].re - 2.0 * 0.7 * 1.9).abs() < 1e-14);
        assert!((g[1].re - 0.49).abs() < 1e-14);
        assert!((v.eps - (g[0].re * 0.3 + g[1].re * -0.4)).abs() < 1e-14);
        assert!((g[0].eps - 2.0 * (0.3 * 1.9 + 0.7 * -0.4)).abs() < 1e-14);
        assert!((g[1].eps - 2.0 * 0.7 * 0.3).abs() < 1e-14);
    }

    #[test]
    fn the_derivatives_of_erf_are_exact() {
        let x = 0.37;
        let h = 1e-5;
        let fd = (libm::erf(x + h) - libm::erf(x - h)) / (2.0 * h);
        assert!((Dual::variable(x).erf().eps - fd).abs() < 1e-9);
        let hd = HyperDual {
            f0: x,
            f1: 1.0,
            f2: 1.0,
            f12: 0.0,
        }
        .erf();
        let fd2 = (libm::erf(x + h) - 2.0 * libm::erf(x) + libm::erf(x - h)) / (h * h);
        assert!((hd.f12 - fd2).abs() < 1e-5);
        assert!((hd.f1 - fd).abs() < 1e-9);
    }
}
