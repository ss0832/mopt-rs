//! Lennard-Jones type repulsive potentials (MultiOptPy `-rp`, `-rpv2`, `-rpg`, `-cp`).
//!
//! Per-atom parameters are UFF van der Waals distances and well depths (Rappe et al., J. Am.
//! Chem. Soc. 1992, 114, 10024), resolved when the term is built. Each term keeps the well
//! depth and the distance of its option apart from the factors of the atoms, so that the energy
//! is a function of those two constants (and has exact derivatives in them).
//!
//! MultiOptPy: `Potential/LJ_repulsive_potential.py` (`LJRepulsivePotentialScale`, `...Value`,
//!  `...v2Scale`, `...v2Value`, `...Gaussian`, `...Cone`).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use super::engine::{lift, norm, real_sqrt, Clock, Geom, GeometricBias};
use crate::domain::{AtomId, Element, Units};
use crate::math::ad::{angle_between, Scalar};
use crate::parameters::forcefield::{uff_vdw_distance_bohr, uff_vdw_well_depth_hartree};
use crate::pes::term::{Frame, History};

/// `eps [(sigma/r)^12 - 2 (sigma/r)^6]`.
fn lj<T: Scalar>(r: T, eps: T, sigma: T) -> T {
    let s6 = (sigma / r).powi(6);
    eps * (s6 * s6 - T::from_f64(2.0) * s6)
}

fn element(elements: &[Element], a: AtomId) -> Element {
    elements.get(a.index()).copied().unwrap_or(Element::H)
}

/// How the LJ parameters of a pair are chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LjParameters {
    /// UFF combination scaled: `eps = s_eps sqrt(eps_i eps_j)`, `sigma = s_sigma sqrt(sigma_i
    /// sigma_j)` (MultiOptPy's `scale`).
    Scale {
        /// Well-depth scale.
        well: f64,
        /// Distance scale.
        distance: f64,
    },
    /// The same `eps` (Hartree) and `sigma` (Bohr) for every pair (MultiOptPy's `value`).
    Value {
        /// Well depth (Hartree).
        well: f64,
        /// Distance (Bohr).
        distance: f64,
    },
}

impl LjParameters {
    /// The well depth and the distance (scales or values).
    fn pair(self) -> (f64, f64) {
        match self {
            Self::Scale { well, distance } | Self::Value { well, distance } => (well, distance),
        }
    }
}

/// LJ potential between every atom of fragment 1 and every atom of fragment 2 (MultiOptPy `-rp`).
#[derive(Debug, Clone)]
pub struct LjRepulsive {
    /// `(a, b, f_eps, f_sigma)` per pair: `eps = well f_eps`, `sigma = distance f_sigma`.
    pub pairs: Vec<(AtomId, AtomId, f64, f64)>,
    /// The well depth of the option (a scale, or Hartree).
    pub well: f64,
    /// The distance of the option (a scale, or Bohr).
    pub distance: f64,
}

impl LjRepulsive {
    /// Pairs between `a` and `b` with parameters from `params`.
    pub fn new(elements: &[Element], a: &[AtomId], b: &[AtomId], params: LjParameters) -> Self {
        let mut pairs = Vec::new();
        for &i in a {
            for &j in b.iter().filter(|&&j| j != i) {
                let (ei, ej) = (element(elements, i), element(elements, j));
                let (f_eps, f_sigma) = match params {
                    LjParameters::Scale { .. } => (
                        (uff_vdw_well_depth_hartree(ei) * uff_vdw_well_depth_hartree(ej)).sqrt(),
                        (uff_vdw_distance_bohr(ei) * uff_vdw_distance_bohr(ej)).sqrt(),
                    ),
                    LjParameters::Value { .. } => (1.0, 1.0),
                };
                pairs.push((i, j, f_eps, f_sigma));
            }
        }
        let (well, distance) = params.pair();
        Self {
            pairs,
            well,
            distance,
        }
    }
}

impl GeometricBias for LjRepulsive {
    fn name(&self) -> &str {
        "repulsive_potential"
    }
    fn atoms(&self) -> Vec<AtomId> {
        self.pairs.iter().flat_map(|p| [p.0, p.1]).collect()
    }
    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, clock: Clock) -> T {
        self.energy_with(g, clock, &lift(&self.constants(clock)))
    }
    /// The well depth and the distance of the option.
    fn constants(&self, _clock: Clock) -> Vec<f64> {
        vec![self.well, self.distance]
    }
    fn energy_with<T: Scalar>(&self, g: &Geom<'_, T>, _clock: Clock, c: &[T]) -> T {
        self.pairs
            .iter()
            .fold(T::zero(), |e, &(a, b, f_eps, f_sigma)| {
                e + lj(
                    norm(g.d(a, b)),
                    c[0] * T::from_f64(f_eps),
                    c[1] * T::from_f64(f_sigma),
                )
            })
    }
    fn frame(&self) -> Frame {
        Frame::Invariant
    }
    fn history(&self) -> History {
        History::Static
    }
}

/// Generalized LJ potential centered at a point on the extension of a bond:
/// `eps [|A| (sigma/r)^n - |B| (sigma/r)^m]` for target atoms around
/// `c = r_1 + L (r_1 - r_0) / |r_1 - r_0|` (MultiOptPy `-rpv2`).
#[derive(Debug, Clone)]
pub struct LjCenter {
    /// Atoms `(r_0, r_1)` defining the center.
    pub center: [AtomId; 2],
    /// Distance `L` of the center beyond `r_1` (Bohr).
    pub length: f64,
    /// `(atom, f_eps, f_sigma)` per target: `eps = sqrt(well f_eps)`,
    /// `sigma = sqrt(distance f_sigma)`.
    pub targets: Vec<(AtomId, f64, f64)>,
    /// The well depth of the option (a scale, or Hartree).
    pub well: f64,
    /// The distance of the option (a scale, or Bohr).
    pub distance: f64,
    /// Repulsive constant `A`.
    pub rep_const: f64,
    /// Attractive constant `B`.
    pub attr_const: f64,
    /// Repulsive order `n`.
    pub rep_order: f64,
    /// Attractive order `m`.
    pub attr_order: f64,
}

impl LjCenter {
    /// Target parameters as in MultiOptPy: with `Scale`, `eps = sqrt(s_eps eps_c eps_t)` and
    /// `sigma = sqrt(s_sigma sigma_c sigma_t)` (`c`: the atom `r_1`); with `Value`,
    /// `eps = sqrt(eps_v eps_t)` and `sigma = sqrt(sigma_v sigma_t)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        elements: &[Element],
        center: [AtomId; 2],
        length: f64,
        targets: &[AtomId],
        params: LjParameters,
        constants: [f64; 2],
        orders: [f64; 2],
    ) -> Self {
        let ec = element(elements, center[1]);
        let targets = targets
            .iter()
            .map(|&t| {
                let et = element(elements, t);
                let (wt, dt) = (uff_vdw_well_depth_hartree(et), uff_vdw_distance_bohr(et));
                match params {
                    LjParameters::Scale { .. } => (
                        t,
                        uff_vdw_well_depth_hartree(ec) * wt,
                        uff_vdw_distance_bohr(ec) * dt,
                    ),
                    LjParameters::Value { .. } => (t, wt, dt),
                }
            })
            .collect();
        let (well, distance) = params.pair();
        Self {
            center,
            length,
            targets,
            well,
            distance,
            rep_const: constants[0],
            attr_const: constants[1],
            rep_order: orders[0],
            attr_order: orders[1],
        }
    }
}

impl GeometricBias for LjCenter {
    fn name(&self) -> &str {
        "repulsive_potential_v2"
    }
    fn atoms(&self) -> Vec<AtomId> {
        let mut v = self.center.to_vec();
        v.extend(self.targets.iter().map(|t| t.0));
        v
    }
    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, clock: Clock) -> T {
        self.energy_with(g, clock, &lift(&self.constants(clock)))
    }
    /// `L`, the well depth and the distance of the option, `A`, `B`.
    fn constants(&self, _clock: Clock) -> Vec<f64> {
        vec![
            self.length,
            self.well,
            self.distance,
            self.rep_const,
            self.attr_const,
        ]
    }
    fn energy_with<T: Scalar>(&self, g: &Geom<'_, T>, _clock: Clock, c: &[T]) -> T {
        let [c0, c1] = self.center;
        let b = g.d(c1, c0);
        let s = c[0] / norm(b);
        let mut e = T::zero();
        for &(t, f_eps, f_sigma) in &self.targets {
            let d = g.d(t, c1);
            let r = norm(std::array::from_fn(|k| d[k] - s * b[k]));
            let eps = real_sqrt(c[1] * T::from_f64(f_eps));
            let sigma = real_sqrt(c[2] * T::from_f64(f_sigma));
            let x = sigma / r;
            e += eps * (c[3].abs() * x.powf(self.rep_order) - c[4].abs() * x.powf(self.attr_order));
        }
        e
    }
    fn frame(&self) -> Frame {
        Frame::Invariant
    }
    fn history(&self) -> History {
        History::Static
    }
}

/// LJ potential plus a Gaussian well between two fragments:
/// `eps_LJ [(s/r)^12 - 2 (s/r)^6] - eps_G exp(-(r - r_G)^2 / (0.03 b^2))` (MultiOptPy `-rpg`;
/// the factor 0.03 is MultiOptPy's `gau_range_const`).
#[derive(Debug, Clone)]
pub struct LjGaussian {
    /// Atom pairs.
    pub pairs: Vec<(AtomId, AtomId)>,
    /// LJ well depth (Hartree).
    pub lj_well: f64,
    /// LJ distance (Bohr).
    pub lj_distance: f64,
    /// Gaussian depth (Hartree).
    pub gauss_well: f64,
    /// Gaussian center (Bohr).
    pub gauss_distance: f64,
    /// Gaussian range `b` (Bohr).
    pub gauss_range: f64,
}

/// MultiOptPy's `gau_range_const`.
const GAUSS_RANGE_CONST: f64 = 0.03;

impl GeometricBias for LjGaussian {
    fn name(&self) -> &str {
        "repulsive_potential_gaussian"
    }
    fn atoms(&self) -> Vec<AtomId> {
        self.pairs.iter().flat_map(|p| [p.0, p.1]).collect()
    }
    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, clock: Clock) -> T {
        self.energy_with(g, clock, &lift(&self.constants(clock)))
    }
    /// The LJ well depth and distance, the Gaussian depth, center, and range.
    fn constants(&self, _clock: Clock) -> Vec<f64> {
        vec![
            self.lj_well,
            self.lj_distance,
            self.gauss_well,
            self.gauss_distance,
            self.gauss_range,
        ]
    }
    fn energy_with<T: Scalar>(&self, g: &Geom<'_, T>, _clock: Clock, c: &[T]) -> T {
        let w = T::from_f64(GAUSS_RANGE_CONST) * c[4] * c[4];
        self.pairs.iter().fold(T::zero(), |e, &(a, b)| {
            let r = norm(g.d(a, b));
            let x = r - c[3];
            e + lj(r, c[0], c[1]) - c[2] * (T::zero() - x * x / w).exp()
        })
    }
    fn frame(&self) -> Frame {
        Frame::Invariant
    }
    fn history(&self) -> History {
        History::Static
    }
}

/// Cone-shaped LJ repulsion around a center atom bonded to three atoms (W. Matsuoka, Y. Harabuchi,
/// S. Maeda, ACS Catal. 2022, 12, 3752; MultiOptPy `-cp`).
///
/// The apex lies 2.28 Angstrom from the center, opposite to the sum of the bonds to the three
/// atoms. A target seen at angle `theta` from the apex axis is at distance
/// `l = d sin(theta - alpha/2)` from the cone surface (`l = d` once `theta - alpha/2 > pi/2`), and
/// `E = 4 eps [(sigma / (l + sigma))^12 - (sigma / (l + sigma))^6]`.
#[derive(Debug, Clone)]
pub struct ConeRepulsive {
    /// Center atom.
    pub center: AtomId,
    /// The three atoms defining the axis.
    pub three: [AtomId; 3],
    /// `(atom, eps_t, sigma_t)` per target (`eps = sqrt(eps_v eps_t)`, `sigma = sqrt(sigma_v
    /// sigma_t)` with the well depth `eps_v` and the distance `sigma_v` of the option).
    pub targets: Vec<(AtomId, f64, f64)>,
    /// The well depth `eps_v` of the option (Hartree).
    pub well: f64,
    /// The distance `sigma_v` of the option (Bohr).
    pub distance: f64,
    /// Full cone angle `alpha` (rad).
    pub cone_angle: f64,
}

/// Apex distance from the center (MultiOptPy: 2.28 Angstrom).
const CONE_APEX_ANGSTROM: f64 = 2.28;

impl ConeRepulsive {
    /// Cone with MultiOptPy's parameter combination.
    pub fn new(
        elements: &[Element],
        center: AtomId,
        three: [AtomId; 3],
        targets: &[AtomId],
        well: f64,
        distance: f64,
        cone_angle: f64,
    ) -> Self {
        let targets = targets
            .iter()
            .map(|&t| {
                let et = element(elements, t);
                (t, uff_vdw_well_depth_hartree(et), uff_vdw_distance_bohr(et))
            })
            .collect();
        Self {
            center,
            three,
            targets,
            well,
            distance,
            cone_angle,
        }
    }
}

impl GeometricBias for ConeRepulsive {
    fn name(&self) -> &str {
        "cone_potential"
    }
    fn atoms(&self) -> Vec<AtomId> {
        let mut v = vec![self.center];
        v.extend(self.three);
        v.extend(self.targets.iter().map(|t| t.0));
        v
    }
    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, clock: Clock) -> T {
        self.energy_with(g, clock, &lift(&self.constants(clock)))
    }
    /// The well depth and the distance of the option, the cone angle.
    fn constants(&self, _clock: Clock) -> Vec<f64> {
        vec![self.well, self.distance, self.cone_angle]
    }
    fn energy_with<T: Scalar>(&self, g: &Geom<'_, T>, _clock: Clock, k: &[T]) -> T {
        let c = self.center;
        let mut s = [T::zero(); 3];
        for &atom in &self.three {
            let d = g.d(atom, c);
            s = std::array::from_fn(|i| s[i] + d[i]);
        }
        let apex = T::from_f64(CONE_APEX_ANGSTROM * Units::ANGSTROM_TO_BOHR) / norm(s);
        // Vectors from the apex: to the center (`ca`) and to a target (`ta`).
        let ca: [T; 3] = std::array::from_fn(|i| apex * s[i]);
        let half = T::from_f64(0.5) * k[2];
        let mut e = T::zero();
        for &(t, eps_t, sigma_t) in &self.targets {
            let dt = g.d(t, c);
            let ta: [T; 3] = std::array::from_fn(|i| dt[i] + ca[i]);
            let dist = norm(ta);
            let theta = angle_between(ca, ta);
            let l = if (theta - half).val() <= std::f64::consts::FRAC_PI_2 {
                dist * (theta - half).sin()
            } else {
                dist
            };
            let eps = real_sqrt(k[0] * T::from_f64(eps_t));
            let sigma = real_sqrt(k[1] * T::from_f64(sigma_t));
            let x = sigma / (l + sigma);
            let x6 = x.powi(6);
            e += T::from_f64(4.0) * eps * (x6 * x6 - x6);
        }
        e
    }
    fn frame(&self) -> Frame {
        Frame::Invariant
    }
    fn history(&self) -> History {
        History::Static
    }
}
