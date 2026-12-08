//! Orientation terms (`-orient`): from where one group approaches another.
//!
//! **Experimental**: an extension by the author of mopt-rs, not a published method. The
//! derivatives are tested; the terms are not validated on reactions.
//!
//! A distance (the coordinate of the AFIR method, Maeda et al., Chem. Rec. 2016, 16, 2232)
//! does not say from which side a fragment comes. With `v = c_A - c_B` (the direction from
//! the group `B` to the group `A`) and the unit vector `u` from the centroid of `P` to that
//! of `Q` (an axis made of atoms, so that the terms do not depend on where the structure is):
//!
//! - [`Cone`]: `Kc/2 sp(cos Theta - cos theta)^2` with `cos theta = u . v / |v|`,
//!   `Kc = K / sin^2 Theta`, and `sp` a soft `max(0, x)`. It is zero inside the cone of the
//!   half angle `Theta` about the axis and `K/2 (theta - Theta)^2` just outside. It is
//!   written in the cosine because the angle itself has no gradient at `theta = 0`, the
//!   middle of the cone.
//! - [`Axis`]: `K/2 |v x u|^2`, the squared distance of `c_A` from the line through `c_B`
//!   along `u`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs; its `-cp` is a Lennard-Jones cone).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use super::coordinate::soft_plus;
use super::engine::{lift, Clock, Geom, GeometricBias};
use crate::domain::AtomId;
use crate::math::ad::Scalar;
use crate::pes::term::{Frame, History};

/// The groups of an orientation term: `a` approaches `b`, the axis runs from `p` to `q`.
#[derive(Debug, Clone, PartialEq)]
pub struct Approach {
    /// The approaching group.
    pub a: Vec<AtomId>,
    /// The group it approaches.
    pub b: Vec<AtomId>,
    /// Where the axis starts.
    pub p: Vec<AtomId>,
    /// Where the axis points.
    pub q: Vec<AtomId>,
}

impl Approach {
    fn atoms(&self) -> Vec<AtomId> {
        [&self.a, &self.b, &self.p, &self.q]
            .into_iter()
            .flatten()
            .copied()
            .collect()
    }

    /// `v = c_A - c_B` and the axis `c_Q - c_P` (not normalized).
    fn vectors<T: Scalar>(&self, g: &Geom<'_, T>) -> ([T; 3], [T; 3]) {
        (
            g.d_centroids(&self.a, &self.b),
            g.d_centroids(&self.q, &self.p),
        )
    }
}

/// Keeps the direction from `b` to `a` within a cone about the axis.
#[derive(Debug, Clone, PartialEq)]
pub struct Cone {
    /// The groups.
    pub groups: Approach,
    /// Force constant `K` (Hartree/rad^2, at the edge of the cone).
    pub k: f64,
    /// Half angle `Theta` of the cone (rad).
    pub theta: f64,
    /// Softness of the edge (rad).
    pub soft: f64,
}

impl GeometricBias for Cone {
    fn name(&self) -> &str {
        "orientation_cone"
    }
    fn atoms(&self) -> Vec<AtomId> {
        self.groups.atoms()
    }
    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, clock: Clock) -> T {
        self.energy_with(g, clock, &lift(&self.constants(clock)))
    }
    /// `K`, `Theta`, and the softness.
    fn constants(&self, _clock: Clock) -> Vec<f64> {
        vec![self.k, self.theta, self.soft]
    }
    fn energy_with<T: Scalar>(&self, g: &Geom<'_, T>, _clock: Clock, c: &[T]) -> T {
        let (k, theta, soft) = (c[0], c[1], c[2]);
        let (v, u) = self.groups.vectors(g);
        let cosine = T::dot3(u, v) / (T::dot3(u, u) * T::dot3(v, v)).sqrt();
        let sine = theta.sin();
        let x = soft_plus(theta.cos() - cosine, soft * sine);
        T::from_f64(0.5) * k / (sine * sine) * x * x
    }
    fn frame(&self) -> Frame {
        Frame::Invariant
    }
    fn history(&self) -> History {
        History::Static
    }
    fn diagnose(&self, g: &Geom<'_, f64>, _clock: Clock) -> Option<String> {
        degenerate(&self.groups, g)
    }
}

/// Keeps `a` on the line through `b` along the axis.
#[derive(Debug, Clone, PartialEq)]
pub struct Axis {
    /// The groups.
    pub groups: Approach,
    /// Force constant `K` (Hartree/Bohr^2).
    pub k: f64,
}

impl GeometricBias for Axis {
    fn name(&self) -> &str {
        "orientation_axis"
    }
    fn atoms(&self) -> Vec<AtomId> {
        self.groups.atoms()
    }
    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, clock: Clock) -> T {
        self.energy_with(g, clock, &lift(&self.constants(clock)))
    }
    /// `K`.
    fn constants(&self, _clock: Clock) -> Vec<f64> {
        vec![self.k]
    }
    fn energy_with<T: Scalar>(&self, g: &Geom<'_, T>, _clock: Clock, c: &[T]) -> T {
        let (v, u) = self.groups.vectors(g);
        let w = T::cross3(v, u);
        T::from_f64(0.5) * c[0] * T::dot3(w, w) / T::dot3(u, u)
    }
    fn frame(&self) -> Frame {
        Frame::Invariant
    }
    fn history(&self) -> History {
        History::Static
    }
    fn diagnose(&self, g: &Geom<'_, f64>, _clock: Clock) -> Option<String> {
        degenerate(&self.groups, g)
    }
}

/// Why an orientation term has no value: its axis has no length, or its two groups coincide.
fn degenerate(groups: &Approach, g: &Geom<'_, f64>) -> Option<String> {
    let (v, u) = groups.vectors(g);
    if f64::dot3(u, u) == 0.0 {
        return Some("the two groups of the axis are at the same place".to_string());
    }
    (f64::dot3(v, v) == 0.0).then(|| "the two groups are at the same place".to_string())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::{positions, Angstrom, Element, MolecularSystem, SpinCharge, Units};
    use crate::pes::bias::AdBias;
    use crate::pes::term::{PesTerm, TermContext};
    use crate::pes::term_check::check_term;

    fn ids(v: &[usize]) -> Vec<AtomId> {
        v.iter().map(|&i| AtomId::new(i)).collect()
    }

    /// Atoms: 0 the nucleophile, 1 the carbon, 2 the leaving group, 3 a spectator.
    fn system(nucleophile: [f64; 3]) -> MolecularSystem {
        MolecularSystem::new(
            vec![Element::N, Element::C, Element::O, Element::H],
            &positions::<Angstrom>(&[
                nucleophile,
                [0.0, 0.0, 0.0],
                [1.8, 0.0, 0.0],
                [0.3, 1.0, 0.2],
            ]),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    }

    fn approach() -> Approach {
        // The axis from the leaving group to the carbon: the backside direction.
        Approach {
            a: ids(&[0]),
            b: ids(&[1]),
            p: ids(&[2]),
            q: ids(&[1]),
        }
    }

    fn at(theta: f64) -> MolecularSystem {
        let r = 2.4;
        system([-r * theta.cos(), r * theta.sin(), 0.0])
    }

    #[test]
    fn the_cone_is_empty_inside_and_harmonic_at_its_edge() {
        let (k, big) = (0.5, 30.0 * Units::DEG_TO_RAD);
        let cone = AdBias::new(Cone {
            groups: approach(),
            k,
            theta: big,
            soft: 0.5 * Units::DEG_TO_RAD,
        });
        let energy = |theta: f64| {
            let sys = at(theta);
            let out = cone
                .evaluate(&sys, &TermContext::at_iteration(0, &sys), true)
                .unwrap();
            (out.energy.value(), out.gradient_bohr.norm_l2())
        };
        // Exactly on the axis: finite, nothing there.
        let (e, g) = energy(0.0);
        assert!(e.abs() < 1e-30 && g < 1e-20, "{e} {g}");
        assert!(energy(20.0 * Units::DEG_TO_RAD).0 < 1e-12);
        // Just outside the edge: K/2 (theta - Theta)^2 to second order.
        for extra in [3.0, 6.0] {
            let d = extra * Units::DEG_TO_RAD;
            let e = energy(big + d).0;
            let harmonic = 0.5 * k * d * d;
            assert!(
                (e - harmonic).abs() < 0.25 * harmonic,
                "{extra}: {e} {harmonic}"
            );
        }
        for theta in [0.0, 0.4, 0.55, 1.2, 3.0] {
            let c = check_term(&cone, &at(theta), 1e-5).unwrap();
            assert!(c.passes(1e-6), "{theta}: {c:?}");
        }
    }

    #[test]
    fn the_axis_term_is_the_squared_distance_from_the_line() {
        let k = 0.3;
        let axis = AdBias::new(Axis {
            groups: approach(),
            k,
        });
        // The nucleophile 0.7 Angstrom off the line through the carbon along the axis.
        let sys = system([-2.0, 0.7, 0.0]);
        let e = axis
            .evaluate(&sys, &TermContext::at_iteration(0, &sys), false)
            .unwrap()
            .energy
            .value();
        let d = 0.7 * Units::ANGSTROM_TO_BOHR;
        assert!((e - 0.5 * k * d * d).abs() < 1e-14);
        let c = check_term(&axis, &system([-2.0, 0.7, 0.4]), 1e-5).unwrap();
        assert!(c.passes(1e-6), "{c:?}");
        let on_the_line = system([-2.0, 0.0, 0.0]);
        let c = check_term(&axis, &on_the_line, 1e-5).unwrap();
        assert!(c.passes(1e-6), "{c:?}");
    }
}
