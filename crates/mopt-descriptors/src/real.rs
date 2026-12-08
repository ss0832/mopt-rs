//! The scalar of the descriptors ([`Real`]) and the vector algebra of three components over it.
//!
//! Every geometric descriptor of this crate is written once, generic over [`Real`]: with `f64` it
//! gives the value; with the dual and hyper-dual numbers of mopt-rs (which implements [`Real`] for
//! its automatic-differentiation types) the same code gives exact gradients and Hessians in the
//! Cartesian coordinates. Branches (a sign, a maximum, the choice of a frame) are taken on the
//! values ([`Real::val`]) and are therefore constants of the derivatives; where such a branch
//! makes a descriptor not differentiable, the registry says so ([`crate::registry`]).
//!
//! The functions of `f64` are those of `libm`, as in mopt-rs (`math::ad::scalar`), so that values
//! agree to the bit with the same formulas there.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// A real number with the elementary functions the descriptors need.
pub trait Real:
    Copy
    + Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
{
    /// Zero.
    fn zero() -> Self;
    /// One.
    fn one() -> Self;
    /// A constant (no derivative parts).
    fn from_f64(v: f64) -> Self;
    /// The value (the real part).
    fn val(self) -> f64;
    /// Absolute value.
    fn abs(self) -> Self;
    /// Square root.
    fn sqrt(self) -> Self;
    /// Exponential.
    fn exp(self) -> Self;
    /// Natural logarithm.
    fn ln(self) -> Self;
    /// `self^p` for a constant `p`.
    fn powf(self, p: f64) -> Self;
    /// `self^n`.
    fn powi(self, n: i32) -> Self;
    /// Sine.
    fn sin(self) -> Self;
    /// Cosine.
    fn cos(self) -> Self;
    /// Arc sine (the argument clamped to `[-1, 1]`).
    fn asin(self) -> Self;
    /// Arc cosine (the argument clamped to `[-1, 1]`).
    fn acos(self) -> Self;
    /// `atan2(self, x)`.
    fn atan2(self, x: Self) -> Self;
    /// Hyperbolic tangent.
    fn tanh(self) -> Self;
}

impl Real for f64 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn one() -> Self {
        1.0
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline]
    fn val(self) -> f64 {
        self
    }
    #[inline]
    fn abs(self) -> Self {
        libm::fabs(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        libm::sqrt(self)
    }
    #[inline]
    fn exp(self) -> Self {
        libm::exp(self)
    }
    #[inline]
    fn ln(self) -> Self {
        libm::log(self)
    }
    #[inline]
    fn powf(self, p: f64) -> Self {
        libm::pow(self, p)
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        libm::pow(self, f64::from(n))
    }
    #[inline]
    fn sin(self) -> Self {
        libm::sin(self)
    }
    #[inline]
    fn cos(self) -> Self {
        libm::cos(self)
    }
    #[inline]
    fn asin(self) -> Self {
        libm::asin(self.clamp(-1.0, 1.0))
    }
    #[inline]
    fn acos(self) -> Self {
        libm::acos(self.clamp(-1.0, 1.0))
    }
    #[inline]
    fn atan2(self, x: Self) -> Self {
        libm::atan2(self, x)
    }
    #[inline]
    fn tanh(self) -> Self {
        libm::tanh(self)
    }
}

/// A vector of three components.
pub type V3<R> = [R; 3];

/// `a + b`.
#[inline]
pub fn add<R: Real>(a: V3<R>, b: V3<R>) -> V3<R> {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// `a - b`.
#[inline]
pub fn sub<R: Real>(a: V3<R>, b: V3<R>) -> V3<R> {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `s a`.
#[inline]
pub fn scale<R: Real>(a: V3<R>, s: R) -> V3<R> {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// `a . b`.
#[inline]
pub fn dot<R: Real>(a: V3<R>, b: V3<R>) -> R {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `a x b`.
#[inline]
pub fn cross<R: Real>(a: V3<R>, b: V3<R>) -> V3<R> {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `|a|^2`.
#[inline]
pub fn norm2<R: Real>(a: V3<R>) -> R {
    dot(a, a)
}

/// `|a|`.
#[inline]
pub fn norm<R: Real>(a: V3<R>) -> R {
    norm2(a).sqrt()
}

/// `a / |a|` (a zero vector stays zero).
#[inline]
pub fn unit<R: Real>(a: V3<R>) -> V3<R> {
    let n = norm(a);
    if n.val() == 0.0 {
        return a;
    }
    scale(a, R::one() / n)
}

/// A constant vector.
#[inline]
pub fn constant<R: Real>(v: [f64; 3]) -> V3<R> {
    [R::from_f64(v[0]), R::from_f64(v[1]), R::from_f64(v[2])]
}

/// The values of a vector.
#[inline]
pub fn values<R: Real>(v: V3<R>) -> [f64; 3] {
    [v[0].val(), v[1].val(), v[2].val()]
}

/// The mean of `points` (zero for none).
pub fn centroid<R: Real>(points: &[V3<R>]) -> V3<R> {
    let mut c = [R::zero(); 3];
    for p in points {
        c = add(c, *p);
    }
    if points.is_empty() {
        return c;
    }
    scale(c, R::one() / R::from_f64(points.len() as f64))
}

/// The angle (rad, in `[0, pi]`) between `a` and `b` as `atan2(|a x b|, a . b)`, accurate up to
/// 0 and pi; where the two are parallel the angle is not differentiable (a cone), and the
/// derivative parts of the norm of the cross product are taken as zero there.
pub fn angle<R: Real>(a: V3<R>, b: V3<R>) -> R {
    let c = cross(a, b);
    let s2 = norm2(c);
    let scale2 = norm2(a).val() * norm2(b).val();
    let s = if s2.val() <= 1e-28 * scale2 {
        R::from_f64(s2.val().max(0.0).sqrt())
    } else {
        s2.sqrt()
    };
    s.atan2(dot(a, b))
}

/// The angle `a-b-c` at `b` (rad).
pub fn bond_angle<R: Real>(a: V3<R>, b: V3<R>, c: V3<R>) -> R {
    angle(sub(a, b), sub(c, b))
}

/// The dihedral angle `a-b-c-d` (rad, in `(-pi, pi]`, the sign of IUPAC: positive when, seen
/// along `b -> c`, the bond `b-a` turns clockwise onto `c-d`), as mopt-rs's dihedral restraint
/// computes it; not differentiable where three consecutive points are collinear.
pub fn dihedral<R: Real>(a: V3<R>, b: V3<R>, c: V3<R>, d: V3<R>) -> R {
    let (b1, b2, b3) = (sub(b, a), sub(c, b), sub(d, c));
    let n1 = cross(b1, b2);
    let n2 = cross(b2, b3);
    let b2n = norm(b2);
    let y = dot(cross(n1, n2), b2) / b2n;
    let x = dot(n1, n2);
    y.atan2(x)
}

/// A right-handed orthonormal frame `[e1, e2, e3]` with `e3` along `axis` and `e1` along the
/// part of the first of `references` that is not parallel to the axis (a relative position in
/// the molecule, so that a quadrature in this frame turns with the molecule and the descriptor
/// is exactly invariant under rotations). Where every reference lies on the axis, `e1` is taken
/// from the Cartesian axis least parallel to it (then the integrand is symmetric about the axis).
pub fn frame_about<R: Real>(axis: V3<R>, references: &[V3<R>]) -> [V3<R>; 3] {
    let e3 = unit(axis);
    let mut e1 = None;
    for r in references {
        let perp = sub(*r, scale(e3, dot(*r, e3)));
        if norm2(perp).val() > 1e-12 * (1.0 + norm2(*r).val()) {
            e1 = Some(unit(perp));
            break;
        }
    }
    let e1 = e1.unwrap_or_else(|| {
        let v = values(e3);
        let k = (0..3)
            .min_by(|&i, &j| v[i].abs().total_cmp(&v[j].abs()))
            .unwrap_or(0);
        let mut c = [0.0; 3];
        c[k] = 1.0;
        let c: V3<R> = constant(c);
        unit(sub(c, scale(e3, dot(c, e3))))
    });
    let e2 = cross(e3, e1);
    [e1, e2, e3]
}

/// The point `origin + a e1 + b e2 + c e3` of the frame `f`.
#[inline]
pub fn in_frame<R: Real>(origin: V3<R>, f: &[V3<R>; 3], local: [f64; 3]) -> V3<R> {
    let mut p = origin;
    for (k, e) in f.iter().enumerate() {
        p = add(p, scale(*e, R::from_f64(local[k])));
    }
    p
}

/// `n` points on the unit sphere spread evenly (the golden spiral: `z = 1 - (2k + 1)/n`, the
/// azimuth turning by the golden angle `pi (3 - sqrt 5)`), each standing for `4 pi / n` of solid
/// angle.
pub fn sphere_points(n: usize) -> Vec<[f64; 3]> {
    let golden = core::f64::consts::PI * (3.0 - libm::sqrt(5.0));
    (0..n)
        .map(|k| {
            let z = 1.0 - (2.0 * k as f64 + 1.0) / n as f64;
            let rho = libm::sqrt((1.0 - z * z).max(0.0));
            let phi = golden * k as f64;
            [rho * libm::cos(phi), rho * libm::sin(phi), z]
        })
        .collect()
}

/// `x` if `cond`, else `y` (a branch on values).
#[inline]
pub fn pick<R: Real>(cond: bool, x: R, y: R) -> R {
    if cond {
        x
    } else {
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angles_and_dihedrals_have_their_conventions() {
        let a = bond_angle([1.0, 0.0, 0.0], [0.0; 3], [0.0, 1.0, 0.0]);
        assert!((a - core::f64::consts::FRAC_PI_2).abs() < 1e-15);
        // Trans: pi; a right-handed turn: +90 degrees.
        let t = dihedral(
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, -1.0, 0.0],
        );
        assert!((t.abs() - core::f64::consts::PI).abs() < 1e-14);
        let g = dihedral(
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
        );
        assert!((g - core::f64::consts::FRAC_PI_2).abs() < 1e-14, "{g}");
        assert_eq!(centroid::<f64>(&[]), [0.0; 3]);
        assert!((angle([1.0, 0.0, 0.0], [2.0, 0.0, 0.0])).abs() < 1e-15);
    }
}
