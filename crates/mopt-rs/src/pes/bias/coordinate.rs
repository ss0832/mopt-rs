//! Coordinates and scalar shapes of the artificial-force terms (`-af`, `-pull`).
//!
//! The artificial force induced reaction method (Maeda et al., Chem. Rec. 2016, 16, 2232;
//! J. Comput. Chem. 2018, 39, 233) adds `alpha s(x)` to the surface, with `s` the weighted mean
//! distance of two fragments. Here `s` is one of several coordinates, each written once over
//! [`Scalar`]: the weighted mean distance with an exponent `p` and a smooth cutoff, the
//! distance of two centroids, a coordination number, and the signed height of a centre over
//! the plane of three neighbours. The functions of one pair distance ([`weight`], [`count`])
//! are shared by the automatic derivatives ([`super::engine::AdBias`]) and the analytic path
//! ([`super::pair_kernel`]).
//!
//! The parameters of an atom pair are the covalent radii of AFIR (Pyykko and Atsumi, Chem.
//! Eur. J. 2009, 15, 186) and, for a force per pair of elements, the van der Waals distance
//! and well depth of UFF (Rappe et al., J. Am. Chem. Soc. 1992, 114, 10024), scaled so that
//! two argon atoms have the `R0` and `eps` of AFIR.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::OnceLock;

use super::afir::{AFIR_EPS_KJ_MOL, AFIR_R0_ANGSTROM};
use super::engine::{norm, Geom};
use crate::domain::{AtomId, Element, Units};
use crate::error::{MoptError, MoptResult};
use crate::math::ad::Scalar;
use crate::math::stable::{logistic, softplus};
use crate::parameters::covalent::covalent_radius_bohr;
use crate::parameters::forcefield::{uff_vdw_distance_bohr, uff_vdw_well_depth_hartree};

/// `eps` of the argon pair of AFIR (Hartree).
pub fn argon_eps() -> f64 {
    AFIR_EPS_KJ_MOL * Units::KJ_MOL_TO_HARTREE
}

/// `R0` of the argon pair of AFIR (Bohr).
pub fn argon_r0() -> f64 {
    AFIR_R0_ANGSTROM * Units::ANGSTROM_TO_BOHR
}

/// `alpha` (Hartree/Bohr) of the collision energy `gamma` (kJ/mol) for a Lennard-Jones pair
/// with the well depth `eps` (Hartree) and the distance of the minimum `r0` (Bohr):
/// `gamma / ((2^(-1/6) - (1 + sqrt(1 + |gamma| / eps))^(-1/6)) r0)`, the formula of
/// [`super::afir::afir_alpha_of`] with the pair as an argument. Zero at `gamma = 0`.
pub fn lj_alpha_of<T: Scalar>(gamma_kj_mol: T, eps: f64, r0: f64) -> T {
    if gamma_kj_mol.val() == 0.0 {
        return T::zero();
    }
    let g = gamma_kj_mol * T::from_f64(Units::KJ_MOL_TO_HARTREE);
    let inner = (T::one() + (T::one() + g.abs() / T::from_f64(eps)).sqrt()).powf(-1.0 / 6.0);
    g / ((T::from_f64(2.0_f64.powf(-1.0 / 6.0)) - inner) * T::from_f64(r0))
}

/// An atom pair of two fragments with the parameters of its elements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtomPair {
    /// Atom of the first fragment.
    pub i: AtomId,
    /// Atom of the second fragment.
    pub j: AtomId,
    /// Sum of the covalent radii (Bohr).
    pub rho: f64,
    /// Well depth of the pair for a force per pair (Hartree).
    pub eps: f64,
    /// Distance of the minimum of the pair for a force per pair (Bohr).
    pub r0: f64,
}

impl AtomPair {
    /// The pair `i`, `j` with the parameters of `elements`.
    pub fn new(elements: &[Element], i: AtomId, j: AtomId) -> MoptResult<Self> {
        let of = |a: AtomId| {
            elements.get(a.index()).copied().ok_or_else(|| {
                MoptError::config(format!(
                    "atom {} is not in the structure ({} atoms)",
                    a.index() + 1,
                    elements.len()
                ))
            })
        };
        let (ei, ej) = (of(i)?, of(j)?);
        let argon = Element::from_atomic_number(18)?;
        let distance = (uff_vdw_distance_bohr(ei) * uff_vdw_distance_bohr(ej)).sqrt()
            / uff_vdw_distance_bohr(argon);
        let depth = (uff_vdw_well_depth_hartree(ei) * uff_vdw_well_depth_hartree(ej)).sqrt()
            / uff_vdw_well_depth_hartree(argon);
        Ok(Self {
            i,
            j,
            rho: covalent_radius_bohr(ei) + covalent_radius_bohr(ej),
            eps: argon_eps() * depth,
            r0: argon_r0() * distance,
        })
    }
}

/// Which periodic images of a pair count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Images {
    /// The minimum image alone (as `-ma`).
    Minimum,
    /// Every image within the cutoff.
    All,
}

/// The atom pairs of two fragments, with the cutoff and the images they are taken with.
#[derive(Debug, Clone, PartialEq)]
pub struct PairSet {
    /// The pairs.
    pub pairs: Vec<AtomPair>,
    /// `[r_on, r_off]` of the smooth cutoff (Bohr); `None`: no cutoff.
    pub cut: Option<[f64; 2]>,
    /// The images.
    pub images: Images,
}

impl PairSet {
    /// Every pair of `a` and `b`.
    pub fn new(
        elements: &[Element],
        a: &[AtomId],
        b: &[AtomId],
        cut: Option<[f64; 2]>,
        images: Images,
    ) -> MoptResult<Self> {
        let mut pairs = Vec::with_capacity(a.len() * b.len());
        for &i in a {
            for &j in b {
                pairs.push(AtomPair::new(elements, i, j)?);
            }
        }
        Ok(Self { pairs, cut, images })
    }

    /// The vectors `r_i - r_j` of the images of `pair` that count: the minimum image, or
    /// every image nearer than `r_off`.
    pub fn vectors<T: Scalar>(&self, g: &Geom<'_, T>, pair: &AtomPair) -> Vec<[T; 3]> {
        match (self.images, self.cut) {
            (Images::All, Some([_, off])) => g.d_images(pair.i, pair.j, off),
            _ => vec![g.d(pair.i, pair.j)],
        }
    }

    /// The atoms of the pairs.
    pub fn atoms(&self) -> Vec<AtomId> {
        self.pairs.iter().flat_map(|p| [p.i, p.j]).collect()
    }
}

/// The switch `S(r)`: 1 up to `r_on`, `1 - 10 t^3 + 15 t^4 - 6 t^5` with
/// `t = (r - r_on) / (r_off - r_on)` between, 0 from `r_off` on (value, first, and second
/// derivative continuous); 1 without a cutoff.
pub fn switch<T: Scalar>(r: T, cut: Option<[T; 2]>) -> T {
    let Some([on, off]) = cut else {
        return T::one();
    };
    if r.val() <= on.val() {
        T::one()
    } else if r.val() >= off.val() {
        T::zero()
    } else {
        let t = (r - on) / (off - on);
        let t3 = t * t * t;
        T::one() - t3 * (T::from_f64(10.0) - T::from_f64(15.0) * t + T::from_f64(6.0) * t * t)
    }
}

/// The weight `S(r) (rho / r)^p` of a pair at the distance `r`.
pub fn weight<T: Scalar>(r: T, rho: f64, p: f64, cut: Option<[T; 2]>) -> T {
    switch(r, cut) * (T::from_f64(rho) / r).powf(p)
}

/// The count `S(r) / (1 + exp(beta (r - r0)))` of a pair at the distance `r`.
pub fn count<T: Scalar>(r: T, r0: T, beta: T, cut: Option<[T; 2]>) -> T {
    switch(r, cut) * logistic(beta * (r0 - r))
}

/// `soft ln(1 + exp(x / soft))`: `x` far above zero, `soft exp(-|x| / soft)` far below.
pub fn soft_plus<T: Scalar>(x: T, soft: T) -> T {
    soft * softplus(x / soft)
}

/// The wall `k/2 sp(lower - s)^2 + k/2 sp(s - upper)^2` (each side where it is given).
pub fn wall<T: Scalar>(s: T, lower: Option<T>, upper: Option<T>, k: T, soft: T) -> T {
    let mut e = T::zero();
    if let Some(lower) = lower {
        let x = soft_plus(lower - s, soft);
        e += x * x;
    }
    if let Some(upper) = upper {
        let x = soft_plus(s - upper, soft);
        e += x * x;
    }
    T::from_f64(0.5) * k * e
}

/// `sqrt((s - s0)^2 + delta^2) - delta`: `|s - s0|` with the corner at `s0` rounded.
pub fn soft_abs<T: Scalar>(s: T, s0: T, delta: T) -> T {
    let d = s - s0;
    (d * d + delta * delta).sqrt() - delta
}

/// How the `r0` of a coordination number is given.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CountRadius {
    /// One distance for every pair (Bohr).
    Fixed(f64),
    /// A multiple of the sum of the covalent radii of each pair.
    Scale(f64),
}

impl CountRadius {
    /// The number of the option.
    pub fn value(self) -> f64 {
        match self {
            Self::Fixed(v) | Self::Scale(v) => v,
        }
    }

    /// `r0` of `pair` with the number `value` in place of the own one.
    pub fn of<T: Scalar>(self, value: T, pair: &AtomPair) -> T {
        match self {
            Self::Fixed(_) => value,
            Self::Scale(_) => value * T::from_f64(pair.rho),
        }
    }
}

/// The weighted mean `sum a_k w_k r_k / sum w_k` over the pairs and images of `set`, with
/// `w = S(r) (rho / r)^p` and the coefficients `a_k` of `coefficient` (1 for the coordinate
/// itself). Where every weight is zero (all pairs beyond the cutoff) it is `a r` of the
/// nearest pair, which the weighted mean tends to when the last pair leaves the cutoff.
pub fn weighted_mean<T: Scalar>(
    g: &Geom<'_, T>,
    set: &PairSet,
    p: f64,
    cut: Option<[T; 2]>,
    coefficient: &dyn Fn(&AtomPair) -> T,
) -> T {
    let (mut f, mut w_sum) = (T::zero(), T::zero());
    for pair in &set.pairs {
        let a = coefficient(pair);
        for d in set.vectors(g, pair) {
            let r = norm(d);
            let w = weight(r, pair.rho, p, cut);
            f += a * w * r;
            w_sum += w;
        }
    }
    if w_sum.val() == 0.0 {
        return nearest(g, set, coefficient);
    }
    f / w_sum
}

/// `a r` of the pair of `set` with the smallest minimum-image distance.
pub fn nearest<T: Scalar>(
    g: &Geom<'_, T>,
    set: &PairSet,
    coefficient: &dyn Fn(&AtomPair) -> T,
) -> T {
    let mut best: Option<(T, &AtomPair)> = None;
    for pair in &set.pairs {
        let r = norm(g.d(pair.i, pair.j));
        if best.is_none_or(|(b, _)| r.val() < b.val()) {
            best = Some((r, pair));
        }
    }
    best.map_or_else(T::zero, |(r, pair)| coefficient(pair) * r)
}

/// The coordination number `sum S(r) / (1 + exp(beta (r - r0)))` over the pairs and images.
pub fn coordination<T: Scalar>(
    g: &Geom<'_, T>,
    set: &PairSet,
    radius: CountRadius,
    r0: T,
    beta: T,
    cut: Option<[T; 2]>,
) -> T {
    let mut total = T::zero();
    for pair in &set.pairs {
        for d in set.vectors(g, pair) {
            total += count(norm(d), radius.of(r0, pair), beta, cut);
        }
    }
    total
}

/// Squared norm of the normal of the neighbour plane (Bohr^4) below which the three
/// neighbours of an out-of-plane coordinate count as collinear.
pub const NO_PLANE: f64 = 1e-10;

/// The signed height `h = n . (r_c - r_1)` of the centre over the plane of three neighbours,
/// `n = (r_2 - r_1) x (r_3 - r_1) / |...|` (groups stand for their centroids). Not a number
/// where the neighbours are collinear.
pub fn out_of_plane_height<T: Scalar>(
    g: &Geom<'_, T>,
    centre: &[AtomId],
    neighbours: &[Vec<AtomId>; 3],
) -> T {
    let [n1, n2, n3] = neighbours;
    let u = T::cross3(g.d_centroids(n2, n1), g.d_centroids(n3, n1));
    let uu = T::dot3(u, u);
    if uu.val() <= NO_PLANE {
        return T::from_f64(f64::NAN);
    }
    T::dot3(u, g.d_centroids(centre, n1)) / uu.sqrt()
}

/// The mean angle `(1/3) sum_j atan2(h, sqrt(d_j^2 - h^2))` of the three bonds of a centre to
/// the plane of its neighbours (`h`: [`out_of_plane_height`], `d_j`: the distance of the
/// centre to neighbour `j`): zero and smooth at the planar structure, with the sign of `h`.
/// Not a number where the neighbours are collinear or the centre stands straight above one.
pub fn out_of_plane_angle<T: Scalar>(
    g: &Geom<'_, T>,
    centre: &[AtomId],
    neighbours: &[Vec<AtomId>; 3],
) -> T {
    let h = out_of_plane_height(g, centre, neighbours);
    // Every point at its image nearest the first neighbour, as the plane is.
    let first = &neighbours[0];
    let above = g.d_centroids(centre, first);
    let mut sum = T::zero();
    for (k, n) in neighbours.iter().enumerate() {
        let from_first = if k == 0 {
            [T::zero(); 3]
        } else {
            g.d_centroids(n, first)
        };
        let d: [T; 3] = std::array::from_fn(|c| from_first[c] - above[c]);
        let in_plane = T::dot3(d, d) - h * h;
        if in_plane.val().is_nan() || in_plane.val() <= NO_PLANE.sqrt() * 1e-3 {
            return T::from_f64(f64::NAN);
        }
        sum += h.atan2(in_plane.sqrt());
    }
    sum / T::from_f64(3.0)
}

/// `e` of [`rounded_angle`]: about 1.1 degrees.
pub const ANGLE_ROUNDING: f64 = 0.02;

/// The angle between `a` and `b` with its two cones rounded,
/// `atan2(sqrt(|a x b|^2 + e^2 |a|^2 |b|^2), a . b)`: in the true angle `theta` it is
/// `atan2(sqrt(sin^2 theta + e^2), cos theta)`, with the slope
/// `sin(theta) / sqrt(sin^2(theta) + e^2)`. The angle itself (`e = 0`) has no gradient at 0
/// and 180 degrees and a second derivative that grows as `1 / sin(theta)`; this form is
/// smooth for every pair of vectors that are not zero, and the collinear arrangements are
/// its stationary points. It is the angle to 0.1 degrees between 8 and 172 degrees (to 0.02
/// between 30 and 150), and its slope is within 1 % of one there.
pub fn rounded_angle<T: Scalar>(a: [T; 3], b: [T; 3]) -> T {
    let c = T::cross3(a, b);
    let lengths = T::dot3(a, a) * T::dot3(b, b);
    if lengths.val() <= 0.0 {
        return T::from_f64(f64::NAN);
    }
    let e2 = T::from_f64(ANGLE_ROUNDING * ANGLE_ROUNDING);
    (T::dot3(c, c) + e2 * lengths).sqrt().atan2(T::dot3(a, b))
}

/// The turn of a dihedral angle `phi` from `reference`, bent back before the opposite point:
/// with `x = phi - reference` wrapped into `(-pi, pi]` and `w = edge`,
///
/// `s = x` for `|x| <= pi - w`, and beyond
/// `s = sign(x) ((pi - w) + w u - 2 pi u^3 + pi u^4)`, `u = (|x| - (pi - w)) / w`.
///
/// `alpha phi` is not a function on the circle (a full turn changes it by `2 pi alpha`).
/// This one is: odd about the reference, periodic, and twice continuously differentiable
/// everywhere, also where the polynomial starts and across `x = +-pi` (value 0, the same
/// slope and no second derivative on both sides). Within `pi - w` of the reference its slope
/// is exactly one. Its extremum is about `0.88 w` before the opposite point; a force on it
/// turns the dihedral that far and no farther.
pub fn turn<T: Scalar>(phi: T, reference: T, edge: T) -> T {
    use std::f64::consts::PI;
    let wraps = ((phi.val() - reference.val()) / (2.0 * PI)).round();
    let x = phi - reference - T::from_f64(2.0 * PI * wraps);
    let linear = T::from_f64(PI) - edge;
    if x.val().abs() <= linear.val() {
        return x;
    }
    let u = (x.abs() - linear) / edge;
    let u3 = u * u * u;
    let back = linear + edge * u - T::from_f64(2.0 * PI) * u3 + T::from_f64(PI) * u3 * u;
    if x.val() < 0.0 {
        -back
    } else {
        back
    }
}

/// A factor given at knots `(x, f)`, constant before the first and after the last.
#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    knots: Vec<(f64, f64)>,
}

impl Schedule {
    /// The schedule through `knots`, whose positions must increase.
    pub fn new(knots: Vec<(f64, f64)>) -> MoptResult<Self> {
        let finite = knots.iter().all(|(x, f)| x.is_finite() && f.is_finite());
        let rising = knots.windows(2).all(|w| w[0].0 < w[1].0);
        if knots.is_empty() || !finite || !rising {
            return Err(MoptError::config(
                "a schedule is one or more knots POSITION:VALUE with increasing positions",
            ));
        }
        Ok(Self { knots })
    }

    /// `"x:f,x:f,..."`.
    pub fn parse(text: &str) -> MoptResult<Self> {
        let knots = text
            .split(',')
            .map(|knot| {
                let number = |t: &str| t.trim().parse::<f64>().ok();
                knot.split_once(':')
                    .and_then(|(x, f)| Some((number(x)?, number(f)?)))
                    .ok_or_else(|| {
                        MoptError::parse(format!(
                            "'{knot}' is not a knot POSITION:VALUE of a schedule (as \
                             0:0,100:1,200:1,300:0)"
                        ))
                    })
            })
            .collect::<MoptResult<Vec<_>>>()?;
        Self::new(knots)
    }

    /// The knots.
    pub fn knots(&self) -> &[(f64, f64)] {
        &self.knots
    }

    /// Whether the factor is the same everywhere.
    pub fn is_constant(&self) -> bool {
        self.knots.windows(2).all(|w| w[0].1 == w[1].1)
    }

    /// The knots around `x`: `None` before the first and after the last (with its value).
    fn interval(&self, x: f64) -> Result<((f64, f64), (f64, f64)), f64> {
        let (first, last) = (self.knots[0], self.knots[self.knots.len() - 1]);
        if x <= first.0 {
            return Err(first.1);
        }
        if x >= last.0 {
            return Err(last.1);
        }
        let k = self.knots.partition_point(|knot| knot.0 <= x);
        Ok((self.knots[k - 1], self.knots[k]))
    }

    /// The factor at `x`, linear between the knots (over the iterations).
    pub fn linear(&self, x: f64) -> f64 {
        match self.interval(x) {
            Err(v) => v,
            Ok((a, b)) => a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0),
        }
    }

    /// The factor at `x`, following `10 t^3 - 15 t^4 + 6 t^5` between two knots: twice
    /// continuously differentiable (over a coordinate).
    pub fn smooth<T: Scalar>(&self, x: T) -> T {
        match self.interval(x.val()) {
            Err(v) => T::from_f64(v),
            Ok((a, b)) => {
                let t = (x - T::from_f64(a.0)) / T::from_f64(b.0 - a.0);
                let t3 = t * t * t;
                let step =
                    t3 * (T::from_f64(10.0) - T::from_f64(15.0) * t + T::from_f64(6.0) * t * t);
                T::from_f64(a.1) + T::from_f64(b.1 - a.1) * step
            }
        }
    }
}

/// Points of the Gauss-Legendre rule of [`integral`].
const QUADRATURE_POINTS: usize = 16;
/// Equal parts that [`integral`] cuts every piece between two breaks into.
const QUADRATURE_PARTS: usize = 4;

/// The nodes and weights of the Gauss-Legendre rule on `[-1, 1]` (Newton's method on the
/// Legendre polynomial from the Chebyshev guess, to rounding).
fn gauss_legendre() -> &'static [(f64, f64); QUADRATURE_POINTS] {
    static RULE: OnceLock<[(f64, f64); QUADRATURE_POINTS]> = OnceLock::new();
    RULE.get_or_init(|| {
        let n = QUADRATURE_POINTS as f64;
        // P_n and its derivative at x by the three-term recurrence.
        let legendre = |x: f64| {
            let (mut below, mut p) = (1.0, x);
            for k in 2..=QUADRATURE_POINTS {
                let k = k as f64;
                let next = ((2.0 * k - 1.0) * x * p - (k - 1.0) * below) / k;
                below = p;
                p = next;
            }
            (p, n * (x * p - below) / (x * x - 1.0))
        };
        std::array::from_fn(|i| {
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n + 0.5)).cos();
            for _ in 0..50 {
                let (p, dp) = legendre(x);
                x -= p / dp;
            }
            let (_, dp) = legendre(x);
            (x, 2.0 / ((1.0 - x * x) * dp * dp))
        })
    })
}

/// `integral_0^s f(u) du` for an integrand that is smooth between the points `breaks`
/// (increasing): a 16-point Gauss-Legendre rule on each of four equal parts of every piece,
/// exact for the polynomials of a schedule and to rounding for the smooth integrands here
/// (a test measures it). The upper limit is the
/// variable, so the derivatives in `s` are those of the rule (`f(s)` to the same accuracy).
pub fn integral<T: Scalar>(s: T, breaks: &[f64], f: &dyn Fn(T) -> T) -> T {
    let end = s.val();
    let (low, high) = (end.min(0.0), end.max(0.0));
    let mut inner: Vec<f64> = breaks
        .iter()
        .copied()
        .filter(|b| *b > low && *b < high)
        .collect();
    if end < 0.0 {
        inner.reverse();
    }
    let mut points = vec![T::zero()];
    points.extend(inner.into_iter().map(T::from_f64));
    points.push(s);
    let half = T::from_f64(0.5);
    let mut total = T::zero();
    let parts = QUADRATURE_PARTS as f64;
    for piece in points.windows(2) {
        let width = (piece[1] - piece[0]) / T::from_f64(parts);
        let radius = width * half;
        for part in 0..QUADRATURE_PARTS {
            let centre = piece[0] + width * T::from_f64(part as f64 + 0.5);
            let mut sum = T::zero();
            for (node, w) in gauss_legendre() {
                sum += T::from_f64(*w) * f(centre + radius * T::from_f64(*node));
            }
            total += sum * radius;
        }
    }
    total
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::math::ad::HyperDual;
    use crate::pes::bias::afir::afir_alpha;

    fn seeded(x: f64) -> HyperDual {
        HyperDual {
            f0: x,
            f1: 1.0,
            f2: 1.0,
            f12: 0.0,
        }
    }

    #[test]
    fn the_pair_force_of_argon_is_that_of_afir() {
        for gamma in [100.0, -60.0, 1e-6, 0.0] {
            let found: f64 = lj_alpha_of(gamma, argon_eps(), argon_r0());
            let expected = afir_alpha(gamma);
            assert!(
                (found - expected).abs() <= 1e-15 * expected.abs(),
                "{gamma}: {found} {expected}"
            );
        }
        let argon = Element::from_atomic_number(18).unwrap();
        let elements = [argon, argon, Element::H];
        let pair = AtomPair::new(&elements, AtomId::new(0), AtomId::new(1)).unwrap();
        assert!((pair.eps - argon_eps()).abs() < 1e-18 && (pair.r0 - argon_r0()).abs() < 1e-14);
        // Another element: a shorter distance, which raises the force, and a shallower
        // well, which lowers it. Two hydrogen atoms end within a third of argon.
        let small = AtomPair::new(&elements, AtomId::new(2), AtomId::new(2)).unwrap();
        assert!(small.r0 < pair.r0 && small.eps < pair.eps);
        let (a, b): (f64, f64) = (
            lj_alpha_of(100.0, pair.eps, pair.r0),
            lj_alpha_of(100.0, small.eps, small.r0),
        );
        assert!(
            (b / a - 1.0).abs() > 0.01 && (b / a - 1.0).abs() < 0.33,
            "{}",
            b / a
        );
        assert!(AtomPair::new(&elements, AtomId::new(0), AtomId::new(7)).is_err());
        // For a small gamma alpha tends to 24 * 2^(1/6) eps / R0 with the sign of gamma.
        let limit = 24.0 * 2.0_f64.powf(1.0 / 6.0) * argon_eps() / argon_r0();
        assert!((afir_alpha(1e-7) - limit).abs() < 1e-6 * limit);
        assert!((afir_alpha(-1e-7) + limit).abs() < 1e-6 * limit);
    }

    #[test]
    fn the_switch_joins_with_two_continuous_derivatives() {
        let cut = Some([HyperDual::constant(4.0), HyperDual::constant(6.0)]);
        let at = |r: f64| switch(seeded(r), cut);
        for (r, value) in [(3.0, 1.0), (4.0, 1.0), (6.0, 0.0), (7.5, 0.0)] {
            let s = at(r);
            assert!((s.f0 - value).abs() < 1e-15 && s.f1 == 0.0 && s.f12 == 0.0);
        }
        // Just inside the ends the derivatives go to zero.
        for r in [4.0 + 1e-6, 6.0 - 1e-6] {
            let s = at(r);
            assert!(s.f1.abs() < 1e-10 && s.f12.abs() < 1e-4, "{r}: {s:?}");
        }
        let mid = at(5.0);
        assert!((mid.f0 - 0.5).abs() < 1e-15 && (mid.f1 + 15.0 / 16.0).abs() < 1e-14);
        assert!(switch(2.0, None::<[f64; 2]>) == 1.0);
    }

    #[test]
    fn schedules_follow_their_knots() {
        let s = Schedule::parse("0:0,100:1,200:1,300:0").unwrap();
        for (x, f) in [
            (-5.0, 0.0),
            (0.0, 0.0),
            (50.0, 0.5),
            (150.0, 1.0),
            (250.0, 0.5),
            (900.0, 0.0),
        ] {
            assert!((s.linear(x) - f).abs() < 1e-15, "{x}");
            assert!((s.smooth(x) - f).abs() < 1e-15, "{x}");
        }
        // The smooth form has no slope and no curvature at a knot.
        let near: HyperDual = s.smooth(seeded(100.0 - 1e-7));
        assert!(near.f1.abs() < 1e-12 && near.f12.abs() < 1e-6);
        assert!(!s.is_constant() && Schedule::parse("3:2").unwrap().is_constant());
        assert!(Schedule::parse("0:1,0:2").is_err());
        assert!(Schedule::parse("1,2").is_err());
        assert!(Schedule::parse("").is_err());
    }

    #[test]
    fn the_integral_has_the_integrand_as_its_derivative() {
        let schedule = Schedule::parse("2.0:1,3.5:0.2").unwrap();
        let breaks: Vec<f64> = schedule.knots().iter().map(|k| k.0).collect();
        let alpha = |u: HyperDual| lj_alpha_of(schedule.smooth(u) * 80.0.into_h(), 3e-4, 7.0);
        for s in [0.7, 2.0, 2.9, 3.5, 5.1, -1.3] {
            let w = integral(seeded(s), &breaks, &alpha);
            let force = alpha(seeded(s));
            assert!(
                (w.f1 - force.f0).abs() < 1e-13 * force.f0.abs(),
                "{s}: {} {}",
                w.f1,
                force.f0
            );
            assert!((w.f12 - force.f1).abs() < 1e-11 * force.f0.abs(), "{s}");
        }
        // A polynomial is integrated exactly, also downwards.
        let cube = |u: f64| u * u * u;
        assert!((integral(2.0, &[0.5, 1.0], &cube) - 4.0).abs() < 1e-14);
        assert!((integral(-2.0, &[-1.0], &cube) - 4.0).abs() < 1e-14);
        let total: f64 = gauss_legendre().iter().map(|(_, w)| w).sum();
        assert!((total - 2.0).abs() < 1e-14);
    }

    trait IntoH {
        fn into_h(self) -> HyperDual;
    }

    impl IntoH for f64 {
        fn into_h(self) -> HyperDual {
            HyperDual::constant(self)
        }
    }

    #[test]
    fn walls_and_rounded_corners() {
        // Ten widths inside a wall there is nothing, ten outside the parabola.
        let (k, soft) = (0.3, 0.05);
        let inside: f64 = wall(2.0 + 10.0 * soft, Some(2.0), None, k, soft);
        assert!(inside < 1e-9 * k);
        let outside: f64 = wall(2.0 - 10.0 * soft, Some(2.0), None, k, soft);
        assert!((outside - 0.5 * k * 0.25).abs() < 1e-4 * k);
        let above: f64 = wall(3.0 + 10.0 * soft, None, Some(3.0), k, soft);
        assert!((above - outside).abs() < 1e-15);
        assert!((soft_abs(1.5, 1.0, 0.0) - 0.5_f64).abs() < 1e-15);
        let rounded: HyperDual = soft_abs(seeded(1.0), 1.0.into_h(), 0.05.into_h());
        assert!(rounded.f0 == 0.0 && rounded.f1 == 0.0 && (rounded.f12 - 20.0).abs() < 1e-12);
    }
}
