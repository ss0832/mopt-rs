//! Check of the branching plane when a search for a conical intersection has converged.
//!
//! Gradient projection with branching plane updating (Maeda, Ohno, Morokuma, J. Chem.
//! Theory Comput. 2010, 6, 1538) has no derivative coupling and estimates the second
//! direction of the branching plane from the steps of the search, starting from the mean
//! gradient. The estimate is right when the difference gradient has turned through the
//! plane on the way. It is wrong when it has not: in a search that keeps the symmetry of
//! its start, the coupling direction is not totally symmetric and never shows up in the
//! gradients, and the search takes a totally symmetric direction out of its gradient
//! instead, so that it stops where the energy still falls along the seam.
//!
//! The check needs gradients only. Around a conical intersection the difference of the
//! gradients of the two states, `d(q) = g_1 - g_2`, depends on the direction from the
//! intersection and not on the distance: along a displacement `v` it is
//! `2 (g (g.v) + h (h.v)) / |...|`, a vector in the branching plane. So
//!
//! ```text
//! w = (d(x + delta v) - d(x - delta v)) / (2 delta)
//! ```
//!
//! lies in the branching plane for any `v` with a component along the coupling direction
//! `h`, and its part orthogonal to the difference gradient is the second direction. (It is
//! the Hessian difference applied to `v`, whose large part next to the cusp has the
//! branching plane as its range.) The product is repeated once with the direction found.
//! With that direction the mean gradient within the seam is tested against the convergence
//! criteria of the search; if it fails, the search takes the direction as its branching
//! plane and goes on.
//!
//! **A crossing without a cone.** Two states that do not interact anywhere (a model of two
//! smooth states, for instance) cross on a seam of `N - 1` dimensions, and the branching
//! plane has the difference gradient alone, as for a crossing of states of different spin in
//! the gradient projection of Bearpark, Robb, and Schlegel (Chem. Phys. Lett. 1994, 223,
//! 269). Branching plane updating then has no second direction
//! to converge to: its `y` is a direction of the seam, the mean gradient along it is taken
//! out, and the search converges where the energy still falls along the seam (measured on a
//! model of two uncoupled states of three atoms: the whole mean gradient within the seam,
//! 1.05e-2 Hartree/Bohr, lay along `y`). The products tell the two cases apart. Next to a
//! conical intersection the difference gradient depends on the direction from the cusp:
//! at the structures displaced by `+-delta v` it turns towards `+-v` (for `v` with a part
//! along the coupling direction) and its change is not odd in `delta`, since `d` is
//! homogeneous of degree zero in the distance from the cusp. For two smooth states `d` is
//! differentiable: `d(+-delta v) = d_0 +- delta (H_1 - H_2) v + O(delta^2)`, which keeps the
//! direction of `d_0` to a few degrees (the difference of the Hessians times 0.01 Bohr,
//! against a difference gradient of the size of the slopes that cross). A product counts as
//! smooth when the part of `d(+delta v) + d(-delta v) - 2 d_0` is at most
//! [`SMOOTH_EVEN_RATIO`] of `d(+delta v) - d(-delta v)` and neither displaced difference
//! gradient has a part orthogonal to `d_0` of more than [`SMOOTH_TURN`] of its part along it
//! ([`changes_smoothly`]). When every product of a check is smooth, the branching plane is
//! the difference gradient alone: the mean gradient is tested without its component along
//! it, and if that fails the search goes on with the plane of one direction (a crossing
//! search as for states of different spin). At a distance `e` from a cusp the cone adds
//! about `|h|^2 / (|g| e)` per Bohr to the change of the difference gradient (`g` and `h` the
//! slopes of the gap along the two directions of the plane); while `delta` is small against
//! `e`, the even part of that change is `delta / (2 e)` times its odd part, and where `delta`
//! is not, the difference gradient turns towards `v`. A search that converged next to a cusp
//! has `e` well below 0.01 Bohr (its gap closed to the force threshold), so that a conical
//! intersection is not taken for a crossing without a cone unless its coupling is so weak
//! that this term is small against the difference of the Hessians of the two states: then
//! the two states cross as smooth surfaces at the scale of the displacement.
//!
//! Cost: four evaluations of both states per check (two displacements, twice).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Col;

use crate::math::linalg::{col_dot, col_norm};

/// Settings of the check.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossingCheckSettings {
    /// Displacement of the two structures of a product (Bohr).
    pub displacement: f64,
    /// Products per check: the first along a direction without symmetry, the others along
    /// the direction found before.
    pub products: usize,
    /// Largest number of times the search is sent on with a corrected branching plane.
    pub max_restarts: usize,
}

impl Default for CrossingCheckSettings {
    fn default() -> Self {
        Self {
            displacement: DEFAULT_DISPLACEMENT_BOHR,
            products: 2,
            max_restarts: 5,
        }
    }
}

/// Default displacement; see `docs/source/migration_surfaces.md` ("Check of the branching plane") for
/// the measurement (the direction found does not depend on it between 0.002 and 0.05 Bohr).
pub const DEFAULT_DISPLACEMENT_BOHR: f64 = 0.01;

/// `v - (x . v) x`, normalized; `None` if nothing is left.
pub(crate) fn orthogonal_unit(v: &Col<f64>, x: &Col<f64>) -> Option<Col<f64>> {
    let along = col_dot(v, x);
    let rest = Col::from_fn(v.nrows(), |i| v[i] - along * x[i]);
    let length = col_norm(&rest);
    (length > 1e-10 && length.is_finite()).then(|| Col::from_fn(v.nrows(), |i| rest[i] / length))
}

/// A direction of `n` coordinates without any symmetry, for the first product.
pub(crate) fn seed(n: usize) -> Col<f64> {
    Col::from_fn(n, |i| ((i * 37 + 11) % 17) as f64 / 17.0 - 0.5)
}

/// The largest ratio of the even part of the change of the difference gradient over a product
/// to its odd part for the product to count as smooth (see the module documentation).
pub const SMOOTH_EVEN_RATIO: f64 = 0.1;

/// The largest ratio of the part of a displaced difference gradient orthogonal to the
/// difference gradient of the structure to its part along it for a product to count as
/// smooth (see the module documentation).
pub const SMOOTH_TURN: f64 = 0.1;

/// The two measures of a product from the difference gradients `plus` and `minus` of the two
/// states at the structures displaced by `+delta v` and `-delta v` from a structure with the
/// difference gradient `d0`: the ratio of the even to the odd part of their change, and the
/// larger ratio of the part of `plus` or `minus` orthogonal to `d0` to its part along it
/// (infinite where one points away from `d0`). `None` where `d0` has no direction.
pub(crate) fn smoothness(d0: &Col<f64>, plus: &Col<f64>, minus: &Col<f64>) -> Option<(f64, f64)> {
    let length = col_norm(d0);
    if !(length > 1e-10 && length.is_finite()) {
        return None;
    }
    let n = d0.nrows();
    let turn = |d: &Col<f64>| {
        let along = col_dot(d, d0) / length;
        let across = Col::from_fn(n, |i| d[i] - along * d0[i] / length);
        if along > 0.0 {
            col_norm(&across) / along
        } else {
            f64::INFINITY
        }
    };
    let odd = col_norm(&Col::from_fn(n, |i| 0.5 * (plus[i] - minus[i])));
    let even = col_norm(&Col::from_fn(n, |i| 0.5 * (plus[i] + minus[i]) - d0[i]));
    let ratio = if even == 0.0 { 0.0 } else { even / odd };
    Some((ratio, turn(plus).max(turn(minus))))
}

/// Whether a product ([`smoothness`]) is that of two states that cross without a cone: the
/// change of the difference gradient is odd in the displacement to [`SMOOTH_EVEN_RATIO`], and
/// neither displaced difference gradient turns from `d0` by more than [`SMOOTH_TURN`] (see the
/// module documentation). `false` where `d0` has no direction.
pub(crate) fn changes_smoothly(d0: &Col<f64>, plus: &Col<f64>, minus: &Col<f64>) -> bool {
    smoothness(d0, plus, minus)
        .is_some_and(|(even, turn)| even <= SMOOTH_EVEN_RATIO && turn <= SMOOTH_TURN)
}

/// The mean gradient without its components along the unit vectors `x` and `y` (orthogonal
/// to each other).
pub(crate) fn within_seam(mean_gradient: &Col<f64>, x: &Col<f64>, y: &Col<f64>) -> Col<f64> {
    let (a, b) = (col_dot(mean_gradient, x), col_dot(mean_gradient, y));
    Col::from_fn(mean_gradient.nrows(), |i| {
        mean_gradient[i] - a * x[i] - b * y[i]
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_difference_of_the_gradient_difference_lies_in_the_branching_plane() {
        // A cone E_1,2 = -+ sqrt((g.q)^2 + (h.q)^2) in five dimensions.
        let g = Col::from_fn(5, |i| [0.3, 0.1, 0.0, -0.2, 0.05][i]);
        let h = Col::from_fn(5, |i| [0.0, 0.2, 0.1, 0.1, -0.3][i]);
        let difference = |q: &Col<f64>| -> Col<f64> {
            let (u, v) = (col_dot(&g, q), col_dot(&h, q));
            let root = (u * u + v * v).sqrt();
            Col::from_fn(5, |i| -2.0 * (g[i] * u + h[i] * v) / root)
        };
        // At a point next to the tip, the difference gradient is x.
        let at = Col::from_fn(5, |i| [1e-4, -2e-4, 5e-5, 1e-4, 0.0][i]);
        let d0 = difference(&at);
        let x = Col::from_fn(5, |i| d0[i] / col_norm(&d0));
        let delta = 0.01;
        let v = orthogonal_unit(&seed(5), &x).unwrap();
        let plus = difference(&Col::from_fn(5, |i| at[i] + delta * v[i]));
        let minus = difference(&Col::from_fn(5, |i| at[i] - delta * v[i]));
        let w = Col::from_fn(5, |i| (plus[i] - minus[i]) / (2.0 * delta));
        let y = orthogonal_unit(&w, &x).unwrap();
        // x and y span the plane of g and h: both g and h are combinations of them.
        for vector in [&g, &h] {
            let rest = within_seam(vector, &x, &y);
            assert!(
                col_norm(&rest) < 1e-3 * col_norm(vector),
                "{}",
                col_norm(&rest)
            );
        }
        // A gradient along another direction is kept.
        let other = Col::from_fn(5, |i| f64::from(u8::from(i == 2)));
        assert!(col_norm(&within_seam(&other, &x, &y)) > 0.5);
        assert!(orthogonal_unit(&x, &x).is_none());
    }

    #[test]
    fn a_cone_is_told_from_a_crossing_of_two_smooth_states() {
        let delta = 0.01;
        let shifted = |q: &Col<f64>, v: &Col<f64>, s: f64| Col::from_fn(5, |i| q[i] + s * v[i]);
        // A cone (as above) with a weaker and a stronger coupling, from points next to the cusp
        // whose gaps are those a converged search leaves.
        let g = Col::from_fn(5, |i| [0.3, 0.1, 0.0, -0.2, 0.05][i]);
        for scale in [0.05, 1.0, 5.0] {
            let h = Col::from_fn(5, |i| scale * [0.0, 0.2, 0.1, 0.1, -0.3][i]);
            let difference = |q: &Col<f64>| -> Col<f64> {
                let (u, v) = (col_dot(&g, q), col_dot(&h, q));
                let root = (u * u + v * v).sqrt();
                Col::from_fn(5, |i| -2.0 * (g[i] * u + h[i] * v) / root)
            };
            for distance in [1e-5, 1e-4, 1e-3] {
                let at = Col::from_fn(5, |i| distance * g[i] / col_norm(&g));
                let d0 = difference(&at);
                let x = Col::from_fn(5, |i| d0[i] / col_norm(&d0));
                // Along a direction without symmetry (the first product) and along the
                // direction that product gives (the second).
                let first = orthogonal_unit(&seed(5), &x).unwrap();
                let (up, down) = (
                    difference(&shifted(&at, &first, delta)),
                    difference(&shifted(&at, &first, -delta)),
                );
                let w = Col::from_fn(5, |i| (up[i] - down[i]) / (2.0 * delta));
                for v in [first, orthogonal_unit(&w, &x).unwrap()] {
                    let plus = difference(&shifted(&at, &v, delta));
                    let minus = difference(&shifted(&at, &v, -delta));
                    assert!(
                        !changes_smoothly(&d0, &plus, &minus),
                        "coupling x{scale}, {distance} Bohr from the cusp"
                    );
                }
            }
        }
        // The difference gradient of two smooth states, d(q) = a + S q + 0.4 |q|^2 q with S
        // the symmetric part of B, the gradient of a quartic difference of the energies with
        // a slope of 0.1 Hartree/Bohr.
        let a = Col::from_fn(5, |i| [0.08, -0.05, 0.02, 0.03, 0.0][i]);
        let b = faer::Mat::from_fn(5, 5, |i, j| {
            if i == j {
                [0.4, -0.3, 0.2, 0.1, 0.5][i]
            } else {
                0.05 * ((i + 2 * j) % 3) as f64
            }
        });
        let difference = |q: &Col<f64>| -> Col<f64> {
            let (bq, btq) = (&b * q, b.transpose() * q);
            let r2 = col_dot(q, q);
            Col::from_fn(5, |i| a[i] + 0.5 * (bq[i] + btq[i]) + 0.4 * r2 * q[i])
        };
        let at = Col::from_fn(5, |i| [0.1, 0.2, -0.1, 0.0, 0.05][i]);
        let d0 = difference(&at);
        let x = Col::from_fn(5, |i| d0[i] / col_norm(&d0));
        let v = orthogonal_unit(&seed(5), &x).unwrap();
        let plus = difference(&shifted(&at, &v, delta));
        let minus = difference(&shifted(&at, &v, -delta));
        assert!(changes_smoothly(&d0, &plus, &minus));
        // No direction at all: not judged smooth.
        assert!(!changes_smoothly(&Col::zeros(5), &plus, &minus));
    }
}
