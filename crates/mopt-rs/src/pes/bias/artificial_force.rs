//! Artificial forces on a coordinate (`-af`) and the explicit pulling force (`-pull`).
//!
//! **Experimental.** Apart from the weighted mean distance with its defaults, which is the
//! AFIR function, the terms of this file are an extension by the author of mopt-rs and not a
//! published method. Their derivatives are tested, and their behaviour on model barriers and
//! on small molecules; they are not validated on reactions.
//!
//! The artificial force induced reaction method (Maeda et al., Chem. Rec. 2016, 16, 2232;
//! J. Comput. Chem. 2018, 39, 233; WIREs Comput. Mol. Sci. 2021, 11, e1538) adds
//! `alpha s(x)` to the surface: a coordinate `s` pushed with a constant generalized force.
//! There `s` is the weighted mean distance of two fragments and `alpha` follows from a
//! collision energy `gamma`. Here the coordinate is one of several ([`Coordinate`]: also
//! the distance of two centroids, a coordination number, an angle, the turn of a dihedral
//! angle, and the height or the angle of a centre over the plane of three neighbours), and
//! the force is given by `gamma` with a model that says what it means for the coordinate
//! ([`Calibration`]), or directly. With `alpha > 0` the term lowers `s`, for every
//! coordinate.
//!
//! A bias is a sum of components `n_c F_c(s_c) + wall_c(s_c)`:
//!
//! - `F(s) = alpha s`, or `alpha (sqrt((s - s0)^2 + delta^2) - delta)` towards a target
//!   `s0`, or, with a schedule over the coordinate, `integral_0^s alpha(gamma f(u)) du`
//!   (the force at `s` is that of `gamma f(s)`, and the bias stays a potential);
//! - `wall(s) = k/2 sp(lower - s)^2 + k/2 sp(s - upper)^2`, `sp` a soft `max(0, x)`;
//! - `n_c` is 1, `1 / (N - 1)` for `N` fragments, or a weight normalized to a sum of one
//!   ([`Norm`]);
//! - a schedule over the iterations multiplies `gamma` (or `alpha`). It is given before the
//!   run; nothing in the run changes it.
//!
//! For a barrier of the height `B` whose top is the distance `D` from the minimum, the
//! tilted barrier disappears when `|alpha|` reaches its largest slope. For the cosine
//! `B/2 (1 - cos(pi (s - s_min) / D))` that slope is `pi B / (2 D)`, so
//! `alpha = (pi / 2) gamma / D` makes `gamma` the barrier that the force just removes
//! (`n gamma / 2` for a torsion `B/2 (1 - cos n phi)`). For a symmetric quartic double well
//! the largest slope is `8 B / (3 sqrt(3) D)`, 2 % less, so the same force removes its
//! barrier at `gamma = 0.98 B`.
//!
//! The pulling force is the constant external force of the EFEI approach (Ribas-Arino,
//! Shiga, and Marx, Angew. Chem. Int. Ed. 2009, 48, 4190), `-F |c_A - c_B|`: the component
//! `alpha s` on the distance of two atoms or centroids with `alpha = -F`.
//!
//! Every component is written once over [`Scalar`] ([`ForceBias`]), which gives the exact
//! gradient, Hessian, stress, derivatives in the constants, and third derivatives through
//! [`AdBias`]. The components over many atom pairs are also evaluated analytically
//! ([`super::pair_kernel`]).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use faer::Col;

use super::coordinate::{
    argon_eps, argon_r0, coordination, count, integral, lj_alpha_of, out_of_plane_angle,
    out_of_plane_height, rounded_angle, soft_abs, switch, turn, wall, weight, weighted_mean,
    AtomPair, CountRadius, Images, PairSet, Schedule,
};
use super::engine::{lift, local_coordinates, norm, AdBias, Clock, Geom, GeometricBias};
use super::pair_kernel::{add_output, add_piece, empty_output, jet, seeded, PairImage, Piece};
use super::restraints::dihedral;
use crate::domain::{AtomId, EvalOutput, MolecularSystem, Units};
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{HyperDual, Scalar};
use crate::pes::term::{
    check_term_output, ConstantDerivatives, Frame, History, PesTerm, TermContext,
};

/// The kinds of coordinate, as the options name them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `wmean`: the weighted mean distance of two fragments (the AFIR function).
    WeightedMean,
    /// `centroid`: the distance of two centroids.
    Centroid,
    /// `pair`: the distance of two atoms.
    Pair,
    /// `cn`: the coordination number of two fragments.
    Coordination,
    /// `pairs`: every atom pair of two fragments on its own (walls only).
    Pairs,
    /// `oop`: the signed height of a centre over the plane of three neighbours.
    OutOfPlane,
    /// `oop_angle`: the mean angle of the three bonds of a centre to that plane.
    OutOfPlaneAngle,
    /// `angle`: the angle at the second of three groups.
    Angle,
    /// `dihedral`: the turn of the dihedral angle of four groups from a reference.
    Dihedral,
}

impl Kind {
    /// Every kind with its word.
    pub const ALL: [(Self, &'static str); 9] = [
        (Self::WeightedMean, "wmean"),
        (Self::Centroid, "centroid"),
        (Self::Pair, "pair"),
        (Self::Coordination, "cn"),
        (Self::Pairs, "pairs"),
        (Self::OutOfPlane, "oop"),
        (Self::OutOfPlaneAngle, "oop_angle"),
        (Self::Angle, "angle"),
        (Self::Dihedral, "dihedral"),
    ];

    /// The kind of `word`.
    pub fn parse(word: &str) -> Option<Self> {
        Self::ALL.iter().find(|k| k.1 == word).map(|k| k.0)
    }

    /// Its word.
    pub fn word(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|k| k.0 == self)
            .map_or("coordinate", |k| k.1)
    }

    /// The internal unit per written unit of the coordinate: Bohr per Angstrom, radians per
    /// degree, or one.
    pub fn unit(self) -> f64 {
        match self {
            Self::Coordination => 1.0,
            Self::OutOfPlaneAngle | Self::Angle | Self::Dihedral => Units::DEG_TO_RAD,
            _ => Units::ANGSTROM_TO_BOHR,
        }
    }

    /// The written unit of the coordinate.
    pub fn unit_name(self) -> &'static str {
        match self {
            Self::Coordination => "a number",
            Self::OutOfPlaneAngle | Self::Angle | Self::Dihedral => "degrees",
            _ => "Angstrom",
        }
    }

    /// Whether it is a coordinate of two fragments.
    pub fn of_two_fragments(self) -> bool {
        matches!(
            self,
            Self::WeightedMean | Self::Centroid | Self::Pair | Self::Coordination | Self::Pairs
        )
    }

    /// Whether it is made of atom pairs (with a cutoff and periodic images).
    pub fn of_pairs(self) -> bool {
        matches!(self, Self::WeightedMean | Self::Coordination | Self::Pairs)
    }

    /// The default of `width=` and `soft=` (internal units): 0.05 Angstrom, 0.05, 2 degrees.
    pub fn default_width(self) -> f64 {
        match self {
            Self::Coordination => 0.05,
            Self::OutOfPlaneAngle | Self::Angle | Self::Dihedral => 2.0 * Units::DEG_TO_RAD,
            _ => 0.05 * Units::ANGSTROM_TO_BOHR,
        }
    }
}

/// What `gamma` means for a coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Calibration {
    /// The collision of two argon atoms, as AFIR (lengths).
    Argon,
    /// The same with the parameters of each atom pair (inside the weighted mean).
    Uff,
    /// A barrier whose top is this far from the minimum (internal units of the coordinate):
    /// `alpha = (pi / 2) gamma / span`.
    Span(f64),
    /// A torsion `B/2 (1 - cos n phi)` of this multiplicity: `alpha = n gamma / 2`.
    Multiplicity(f64),
}

/// The strength of a force.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Strength {
    /// `gamma` (kJ/mol) with what it means.
    Gamma {
        /// `gamma`.
        kj_mol: f64,
        /// Its meaning.
        calibration: Calibration,
    },
    /// `alpha` (Hartree per internal unit of the coordinate).
    Alpha(f64),
}

impl Strength {
    /// The number of the option.
    fn value(self) -> f64 {
        match self {
            Self::Gamma { kj_mol, .. } => kj_mol,
            Self::Alpha(a) => a,
        }
    }

    /// `alpha` for the number `effective` in place of the own one (a `gamma` or an `alpha`
    /// times the factor of a schedule) and the span or multiplicity `calibration`. Zero for
    /// [`Calibration::Uff`], whose force is inside the weighted mean.
    fn alpha<T: Scalar>(self, effective: T, calibration: T) -> T {
        let hartree = T::from_f64(Units::KJ_MOL_TO_HARTREE);
        match self {
            Self::Alpha(_) => effective,
            Self::Gamma { calibration: c, .. } => match c {
                Calibration::Argon => lj_alpha_of(effective, argon_eps(), argon_r0()),
                Calibration::Uff => T::zero(),
                Calibration::Span(_) => T::from_f64(0.5 * PI) * effective * hartree / calibration,
                Calibration::Multiplicity(_) => {
                    T::from_f64(0.5) * calibration * effective * hartree
                }
            },
        }
    }

    fn per_pair(self) -> bool {
        matches!(
            self,
            Self::Gamma {
                calibration: Calibration::Uff,
                ..
            }
        )
    }
}

/// The target of a force `alpha (sqrt((s - s0)^2 + delta^2) - delta)`.
#[derive(Debug, Clone, PartialEq)]
pub enum Target {
    /// A value of the coordinate (internal units).
    Fixed(f64),
    /// A value that follows knots over the iterations (linear between them).
    Moving(Schedule),
}

/// The walls of a component.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wall {
    /// The coordinate is kept above this (internal units).
    pub lower: Option<f64>,
    /// The coordinate is kept below this.
    pub upper: Option<f64>,
    /// Force constant (Hartree per squared internal unit).
    pub k: f64,
    /// Softness of the edge (internal units).
    pub soft: f64,
}

/// How the components of a bias are added.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    /// The plain sum.
    None,
    /// `1 / (N - 1)` for `N` different fragments.
    Fragments,
    /// Weights normalized to a sum of one.
    Weights,
}

impl Norm {
    /// The words of `norm=`.
    pub const WORDS: &'static str = "none, fragments, weights";

    /// `none`, `fragments`, or `weights`.
    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "none" => Some(Self::None),
            "fragments" => Some(Self::Fragments),
            "weights" => Some(Self::Weights),
            _ => None,
        }
    }
}

/// What a schedule runs over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Over {
    /// The iterations of the optimization.
    Iteration,
    /// The coordinate of the bias itself.
    Coordinate,
}

/// A component of a bias as an option gives it, for any structure. Lengths in Bohr, angles
/// in radians.
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentSpec {
    /// The coordinate.
    pub kind: Kind,
    /// Its groups of atoms: two or more fragments (all pairs of them), three groups of an
    /// angle, four of a dihedral, the centre and its three neighbours (as one group of three
    /// atoms or as three groups).
    pub groups: Vec<Vec<AtomId>>,
    /// `gamma` (kJ/mol) or `alpha`.
    pub strength: Option<SpecStrength>,
    /// `target=`.
    pub target: Option<Target>,
    /// `width=` of the target (`None`: the default of the kind).
    pub width: Option<f64>,
    /// `min=`, `max=`, `k=`, `soft=`.
    pub wall: Option<Wall>,
    /// `weight=`.
    pub weight: f64,
    /// `p=` of the weighted mean.
    pub p: f64,
    /// `cut=`.
    pub cut: Option<[f64; 2]>,
    /// `images=`.
    pub images: Images,
    /// `r0=` or `r0scale=` of the coordination number.
    pub radius: CountRadius,
    /// `beta=` of the coordination number (1/Bohr).
    pub beta: f64,
    /// `ref=` of the dihedral (`None`: its value in the structure the bias is built for).
    pub reference: Option<f64>,
    /// `edge=` of the dihedral.
    pub edge: f64,
}

/// The strength of a component as an option gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpecStrength {
    /// `gamma=` (kJ/mol) with `span=`, `n=`, or `calib=uff` (`None`: the default of the
    /// kind, resolved with the structure).
    Gamma(f64, Option<Calibration>),
    /// `alpha=`.
    Alpha(f64),
}

impl SpecStrength {
    fn value(self) -> f64 {
        match self {
            Self::Gamma(g, _) => g,
            Self::Alpha(a) => a,
        }
    }
}

/// Default multiplicity of a torsion.
pub const DEFAULT_MULTIPLICITY: f64 = 3.0;
/// Default `r0scale` of the coordination number: the midpoint of the counting function of
/// D3 (Grimme et al., J. Chem. Phys. 2010, 132, 154104) in units of the covalent radii.
pub const DEFAULT_R0_SCALE: f64 = 4.0 / 3.0;
/// Default `beta` of the coordination number (1/Angstrom).
pub const DEFAULT_BETA_PER_ANGSTROM: f64 = 8.0;
/// Default `edge` of the dihedral (degrees).
pub const DEFAULT_EDGE_DEGREES: f64 = 15.0;

impl ComponentSpec {
    /// The coordinate `kind` of `groups` with every default and no force.
    pub fn new(kind: Kind, groups: Vec<Vec<AtomId>>) -> Self {
        Self {
            kind,
            groups,
            strength: None,
            target: None,
            width: None,
            wall: None,
            weight: 1.0,
            p: 6.0,
            cut: None,
            images: Images::Minimum,
            radius: CountRadius::Scale(DEFAULT_R0_SCALE),
            beta: DEFAULT_BETA_PER_ANGSTROM / Units::ANGSTROM_TO_BOHR,
            reference: None,
            edge: DEFAULT_EDGE_DEGREES * Units::DEG_TO_RAD,
        }
    }

    /// Whether the component does nothing (no force, or a zero one, and no wall).
    pub fn is_empty(&self) -> bool {
        self.strength.is_none_or(|s| s.value() == 0.0) && self.wall.is_none()
    }

    /// The fragments of a coordinate of two fragments (sorted atom lists).
    fn fragments(&self) -> Vec<Vec<AtomId>> {
        if !self.kind.of_two_fragments() {
            return Vec::new();
        }
        self.groups
            .iter()
            .map(|g| {
                let mut g = g.clone();
                g.sort_unstable();
                g
            })
            .collect()
    }

    /// Check what does not need the structure.
    fn validate(&self) -> MoptResult<()> {
        let kind = self.kind;
        let word = kind.word();
        let bad = |why: String| Err(MoptError::config(format!("{word}: {why}")));
        let groups = self.groups.len();
        let sizes_ok = match kind {
            Kind::Pair => groups == 2 && self.groups.iter().all(|g| g.len() == 1),
            Kind::Angle => groups == 3,
            Kind::Dihedral => groups == 4,
            Kind::OutOfPlane | Kind::OutOfPlaneAngle => {
                groups == 4 || (groups == 2 && self.groups[1].len() == 3)
            }
            _ => groups >= 2,
        };
        if !sizes_ok || self.groups.iter().any(Vec::is_empty) {
            return bad(match kind {
                Kind::Pair => "needs two atoms".to_string(),
                Kind::Angle => "needs three groups of atoms (the vertex second)".to_string(),
                Kind::Dihedral => "needs four groups of atoms".to_string(),
                Kind::OutOfPlane | Kind::OutOfPlaneAngle => {
                    "needs the centre and its three neighbours (as 1 2,3,4 or as four groups)"
                        .to_string()
                }
                _ => "needs two or more fragments".to_string(),
            });
        }
        if kind.of_two_fragments() {
            for (k, a) in self.groups.iter().enumerate() {
                for b in &self.groups[k + 1..] {
                    if a.iter().any(|x| b.contains(x)) {
                        return bad("two fragments share an atom".to_string());
                    }
                }
            }
        }
        match self.strength {
            Some(SpecStrength::Gamma(g, c)) => {
                if !g.is_finite() {
                    return bad("gamma must be finite".to_string());
                }
                match c {
                    Some(Calibration::Uff) if !matches!(kind, Kind::WeightedMean | Kind::Pair) => {
                        return bad("calib=uff is for wmean and pair".to_string());
                    }
                    Some(Calibration::Span(d)) if !(d.is_finite() && d > 0.0) => {
                        return bad("span must be positive".to_string());
                    }
                    Some(Calibration::Multiplicity(n)) if !(n.is_finite() && n > 0.0) => {
                        return bad("n must be positive".to_string());
                    }
                    Some(Calibration::Multiplicity(_)) if kind != Kind::Dihedral => {
                        return bad("n is the multiplicity of a dihedral".to_string());
                    }
                    None if kind == Kind::Coordination => {
                        return bad(
                            "gamma needs span= (the change of the coordination number from \
                             the minimum to the top of the barrier), or give alpha= (Hartree)"
                                .to_string(),
                        );
                    }
                    _ => {}
                }
            }
            Some(SpecStrength::Alpha(a)) if !a.is_finite() => {
                return bad("alpha must be finite".to_string());
            }
            _ => {}
        }
        if kind == Kind::Pairs && (self.strength.is_some() || self.wall.is_none()) {
            return bad("takes walls only (min=, max=, k=)".to_string());
        }
        if let Some(target) = &self.target {
            if kind == Kind::Pairs || self.strength.is_none_or(|s| s.value() <= 0.0) {
                return bad(
                    "target= needs a positive gamma or alpha (the force points to the target)"
                        .to_string(),
                );
            }
            if matches!(
                self.strength,
                Some(SpecStrength::Gamma(_, Some(Calibration::Uff)))
            ) {
                return bad("target= cannot go with calib=uff".to_string());
            }
            if let Target::Fixed(v) = target {
                if !v.is_finite() {
                    return bad("target must be finite".to_string());
                }
            }
        }
        if self.width.is_some_and(|w| !(w.is_finite() && w > 0.0)) {
            return bad("width must be positive".to_string());
        }
        if let Some(w) = self.wall {
            let finite = |v: Option<f64>| v.is_none_or(f64::is_finite);
            if (w.lower.is_none() && w.upper.is_none())
                || !finite(w.lower)
                || !finite(w.upper)
                || !(w.k.is_finite() && w.k > 0.0)
                || !(w.soft.is_finite() && w.soft > 0.0)
            {
                return bad(
                    "a wall needs min= or max=, a positive k= (Hartree per squared unit of \
                     the coordinate), and a positive soft="
                        .to_string(),
                );
            }
        }
        if !(self.weight.is_finite() && self.weight > 0.0) {
            return bad("weight must be positive".to_string());
        }
        if !(self.p.is_finite() && self.p > 0.0) {
            return bad("p must be positive".to_string());
        }
        if let Some([on, off]) = self.cut {
            if !kind.of_pairs() {
                return bad("cut= is for wmean, cn, and pairs".to_string());
            }
            if !(on.is_finite() && off.is_finite() && 0.0 < on && on < off) {
                return bad("cut=r_on,r_off needs 0 < r_on < r_off".to_string());
            }
        }
        if self.images == Images::All && (!kind.of_pairs() || self.cut.is_none()) {
            return bad("images=all is for wmean, cn, and pairs, and needs cut=".to_string());
        }
        if !(self.radius.value().is_finite() && self.radius.value() > 0.0)
            || !(self.beta.is_finite() && self.beta > 0.0)
        {
            return bad("r0, r0scale, and beta must be positive".to_string());
        }
        if !(self.edge.is_finite() && self.edge > 0.0 && self.edge < 0.5 * PI)
            || self.reference.is_some_and(|r| !r.is_finite())
        {
            return bad("edge must lie between 0 and 90 degrees, ref must be finite".to_string());
        }
        Ok(())
    }

    /// The components for the structure `sys`: one per pair of fragments.
    fn resolve(&self, sys: &MolecularSystem) -> MoptResult<Vec<Component>> {
        for a in self.groups.iter().flatten() {
            a.check(sys.n_atoms())?;
        }
        let elements = &sys.elements;
        let g = &self.groups;
        let centre_and_neighbours = || -> (Vec<AtomId>, [Vec<AtomId>; 3]) {
            if g.len() == 2 {
                (g[0].clone(), std::array::from_fn(|k| vec![g[1][k]]))
            } else {
                (g[0].clone(), std::array::from_fn(|k| g[k + 1].clone()))
            }
        };
        let mut coordinates = Vec::new();
        if self.kind.of_two_fragments() {
            for (k, a) in g.iter().enumerate() {
                for b in &g[k + 1..] {
                    let set = |cut, images| PairSet::new(elements, a, b, cut, images);
                    let per_pair = matches!(
                        self.strength,
                        Some(SpecStrength::Gamma(_, Some(Calibration::Uff)))
                    );
                    coordinates.push(match self.kind {
                        Kind::WeightedMean => Coordinate::WeightedMean {
                            set: set(self.cut, self.images)?,
                            p: self.p,
                        },
                        Kind::Pair if per_pair => Coordinate::WeightedMean {
                            set: set(None, Images::Minimum)?,
                            p: self.p,
                        },
                        Kind::Coordination => Coordinate::Coordination {
                            set: set(self.cut, self.images)?,
                            radius: self.radius,
                        },
                        Kind::Pairs => Coordinate::Pairs {
                            set: set(self.cut, self.images)?,
                        },
                        _ => Coordinate::Centroid {
                            a: a.clone(),
                            b: b.clone(),
                        },
                    });
                }
            }
        } else {
            coordinates.push(match self.kind {
                Kind::Angle => Coordinate::Angle {
                    groups: std::array::from_fn(|k| g[k].clone()),
                },
                Kind::Dihedral => Coordinate::Dihedral {
                    groups: std::array::from_fn(|k| g[k].clone()),
                },
                Kind::OutOfPlaneAngle => {
                    let (centre, neighbours) = centre_and_neighbours();
                    Coordinate::OutOfPlaneAngle { centre, neighbours }
                }
                _ => {
                    let (centre, neighbours) = centre_and_neighbours();
                    Coordinate::OutOfPlane { centre, neighbours }
                }
            });
        }
        coordinates
            .into_iter()
            .map(|coordinate| {
                let mut component = Component {
                    coordinate,
                    strength: None,
                    target: self.target.clone(),
                    width: self.width.unwrap_or(self.kind.default_width()),
                    wall: self.wall,
                    weight: self.weight,
                    beta: self.beta,
                    reference: 0.0,
                    edge: self.edge,
                };
                // The dihedral of the structure is the reference of its turn.
                if self.kind == Kind::Dihedral {
                    component.reference = match self.reference {
                        Some(r) => r,
                        None => component.dihedral_in(sys)?,
                    };
                }
                component.strength = match self.strength {
                    None => None,
                    Some(SpecStrength::Alpha(a)) => Some(Strength::Alpha(a)),
                    Some(SpecStrength::Gamma(kj_mol, given)) => {
                        let calibration = match given {
                            Some(c) => c,
                            None => self.default_calibration(&component, sys)?,
                        };
                        Some(Strength::Gamma {
                            kj_mol,
                            calibration,
                        })
                    }
                };
                Ok(component)
            })
            .collect()
    }

    /// What `gamma` means for the kind when the option does not say: the argon pair for
    /// lengths, a threefold torsion for the dihedral, and for the angle and the two
    /// out-of-plane coordinates a barrier whose top is the linear or the planar arrangement,
    /// as far from the minimum as the structure `sys` is from it.
    fn default_calibration(
        &self,
        component: &Component,
        sys: &MolecularSystem,
    ) -> MoptResult<Calibration> {
        let from_start = |top: f64, what: &str| -> MoptResult<Calibration> {
            let span = (top - component.at(sys)?).abs();
            if span < 1e-3 {
                return Err(MoptError::config(format!(
                    "{}: the structure is {what}, so the distance of the minimum from the \
                     top of the barrier is not known; give span= ({})",
                    self.kind.word(),
                    self.kind.unit_name()
                )));
            }
            Ok(Calibration::Span(span))
        };
        match self.kind {
            Kind::WeightedMean | Kind::Centroid | Kind::Pair => Ok(Calibration::Argon),
            Kind::Dihedral => Ok(Calibration::Multiplicity(DEFAULT_MULTIPLICITY)),
            Kind::Angle => from_start(PI, "linear"),
            Kind::OutOfPlane | Kind::OutOfPlaneAngle => from_start(0.0, "planar"),
            Kind::Coordination | Kind::Pairs => Err(MoptError::config(format!(
                "{}: gamma needs span=",
                self.kind.word()
            ))),
        }
    }
}

/// A bias as an option gives it, for any structure.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceSpec {
    /// The name of its term (`artificial_force` or `pulling_force`).
    pub name: &'static str,
    /// Its components.
    pub components: Vec<ComponentSpec>,
    /// How they are added (`None`: not said, which only two fragments allow).
    pub norm: Option<Norm>,
    /// The schedule of the strengths.
    pub schedule: Option<(Schedule, Over)>,
}

impl ForceSpec {
    /// The number of different fragments of the components of two fragments.
    pub fn fragments(&self) -> usize {
        let mut all: Vec<Vec<AtomId>> = self
            .components
            .iter()
            .flat_map(ComponentSpec::fragments)
            .collect();
        all.sort();
        all.dedup();
        all.len()
    }

    /// Check what does not need the structure.
    pub fn validate(&self) -> MoptResult<()> {
        if self.components.is_empty() {
            return Err(MoptError::config("an artificial force needs a component"));
        }
        for c in &self.components {
            c.validate()?;
        }
        let fragments = self.fragments();
        if fragments > 2 && self.norm.is_none() {
            return Err(MoptError::config(format!(
                "{fragments} fragments: say how their pairs are added with norm= ({}): none is \
                 the plain sum, fragments divides by the number of fragments less one, weights \
                 takes weight= of every component, normalized to a sum of one",
                Norm::WORDS
            )));
        }
        let weighted = self.components.iter().any(|c| c.weight != 1.0);
        if weighted && self.norm != Some(Norm::Weights) {
            return Err(MoptError::config("weight= needs norm=weights"));
        }
        if let Some((schedule, over)) = &self.schedule {
            match over {
                Over::Iteration => {
                    if schedule.knots()[0].0 < 0.0 {
                        return Err(MoptError::config("sched: an iteration is not negative"));
                    }
                }
                Over::Coordinate => {
                    let [c] = self.components.as_slice() else {
                        return Err(MoptError::config("over=s is for a bias of one component"));
                    };
                    let per_pair = matches!(
                        c.strength,
                        Some(SpecStrength::Gamma(_, Some(Calibration::Uff)))
                    );
                    if c.groups.len() > 2 && c.kind.of_two_fragments()
                        || c.target.is_some()
                        || per_pair
                        || c.strength.is_none()
                    {
                        return Err(MoptError::config(
                            "over=s is for one coordinate with a gamma or an alpha, without \
                             target= and calib=uff",
                        ));
                    }
                    let argon = matches!(c.strength, Some(SpecStrength::Gamma(_, None)))
                        && matches!(c.kind, Kind::WeightedMean | Kind::Centroid | Kind::Pair);
                    if argon && schedule.knots().iter().any(|k| k.1 <= 0.0) {
                        return Err(MoptError::config(
                            "over=s: alpha(gamma) of the argon pair does not go to zero with \
                             gamma (it jumps there), so the factors of a schedule over the \
                             coordinate must be positive; give alpha= for a force that fades \
                             out",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// The term for the structure `sys`.
    pub fn build(&self, sys: &MolecularSystem) -> MoptResult<ArtificialForce> {
        self.validate()?;
        let mut components = Vec::new();
        for c in &self.components {
            components.extend(c.resolve(sys)?);
        }
        Ok(ArtificialForce::new(ForceBias {
            name: self.name,
            components,
            norm: self.norm.unwrap_or(Norm::None),
            fragments: self.fragments(),
            schedule: self.schedule.clone(),
            analytic_elsewhere: false,
        }))
    }
}

/// A coordinate of a structure.
#[derive(Debug, Clone, PartialEq)]
pub enum Coordinate {
    /// `sum w r / sum w`, `w = S(r) (rho / r)^p`.
    WeightedMean {
        /// The pairs.
        set: PairSet,
        /// The exponent.
        p: f64,
    },
    /// `sum S(r) / (1 + exp(beta (r - r0)))`.
    Coordination {
        /// The pairs.
        set: PairSet,
        /// `r0`.
        radius: CountRadius,
    },
    /// Every pair distance on its own.
    Pairs {
        /// The pairs.
        set: PairSet,
    },
    /// The distance of two centroids.
    Centroid {
        /// First group.
        a: Vec<AtomId>,
        /// Second group.
        b: Vec<AtomId>,
    },
    /// The signed height of `centre` over the plane of `neighbours`.
    OutOfPlane {
        /// The centre.
        centre: Vec<AtomId>,
        /// Its neighbours, in the order that fixes the sign.
        neighbours: [Vec<AtomId>; 3],
    },
    /// The mean angle of the bonds of `centre` to the plane of `neighbours`.
    OutOfPlaneAngle {
        /// The centre.
        centre: Vec<AtomId>,
        /// Its neighbours.
        neighbours: [Vec<AtomId>; 3],
    },
    /// The angle at the second group, rounded at 0 and 180 degrees.
    Angle {
        /// The groups.
        groups: [Vec<AtomId>; 3],
    },
    /// The turn of the dihedral angle from the reference of the component.
    Dihedral {
        /// The groups.
        groups: [Vec<AtomId>; 4],
    },
}

impl Coordinate {
    fn atoms(&self) -> Vec<AtomId> {
        match self {
            Self::WeightedMean { set, .. }
            | Self::Coordination { set, .. }
            | Self::Pairs { set } => set.atoms(),
            Self::Centroid { a, b } => a.iter().chain(b).copied().collect(),
            Self::OutOfPlane { centre, neighbours }
            | Self::OutOfPlaneAngle { centre, neighbours } => centre
                .iter()
                .chain(neighbours.iter().flatten())
                .copied()
                .collect(),
            Self::Angle { groups } => groups.iter().flatten().copied().collect(),
            Self::Dihedral { groups } => groups.iter().flatten().copied().collect(),
        }
    }

    fn set(&self) -> Option<&PairSet> {
        match self {
            Self::WeightedMean { set, .. }
            | Self::Coordination { set, .. }
            | Self::Pairs { set } => Some(set),
            _ => None,
        }
    }

    /// The word of its kind and its atoms (from 1), for messages.
    fn describe(&self) -> String {
        let list = |atoms: &[AtomId]| {
            atoms
                .iter()
                .map(|a| (a.index() + 1).to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        let of_set = |set: &PairSet| {
            let (mut a, mut b): (Vec<AtomId>, Vec<AtomId>) =
                set.pairs.iter().map(|p| (p.i, p.j)).unzip();
            a.dedup();
            b.sort_unstable();
            b.dedup();
            format!("{} {}", list(&a), list(&b))
        };
        match self {
            Self::WeightedMean { set, .. } => format!("wmean {}", of_set(set)),
            Self::Coordination { set, .. } => format!("cn {}", of_set(set)),
            Self::Pairs { set } => format!("pairs {}", of_set(set)),
            Self::Centroid { a, b } => format!("centroid {} {}", list(a), list(b)),
            Self::OutOfPlane { centre, neighbours } => format!(
                "oop {} {} {} {}",
                list(centre),
                list(&neighbours[0]),
                list(&neighbours[1]),
                list(&neighbours[2])
            ),
            Self::OutOfPlaneAngle { centre, neighbours } => format!(
                "oop_angle {} {} {} {}",
                list(centre),
                list(&neighbours[0]),
                list(&neighbours[1]),
                list(&neighbours[2])
            ),
            Self::Angle { groups } => format!(
                "angle {} {} {}",
                list(&groups[0]),
                list(&groups[1]),
                list(&groups[2])
            ),
            Self::Dihedral { groups } => format!(
                "dihedral {} {} {} {}",
                list(&groups[0]),
                list(&groups[1]),
                list(&groups[2]),
                list(&groups[3])
            ),
        }
    }

    /// The written unit per internal unit, with its name.
    fn written(&self) -> (f64, &'static str) {
        match self {
            Self::Coordination { .. } => (1.0, ""),
            Self::OutOfPlaneAngle { .. } | Self::Angle { .. } | Self::Dihedral { .. } => {
                (Units::RAD_TO_DEG, " degrees")
            }
            _ => (Units::BOHR_TO_ANGSTROM, " Angstrom"),
        }
    }
}

/// A component of a bias for a structure.
#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    /// The coordinate.
    pub coordinate: Coordinate,
    /// The force on it.
    pub strength: Option<Strength>,
    /// Its target.
    pub target: Option<Target>,
    /// The rounding of the target (internal units).
    pub width: f64,
    /// Its walls.
    pub wall: Option<Wall>,
    /// Its weight.
    pub weight: f64,
    /// `beta` of a coordination number (1/Bohr).
    pub beta: f64,
    /// The reference of a dihedral (radians).
    pub reference: f64,
    /// The edge of a dihedral (radians).
    pub edge: f64,
}

/// The places of the constants of a component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    Strength,
    Calibration,
    Target,
    Width,
    Lower,
    Upper,
    K,
    Soft,
    CutOn,
    CutOff,
    Radius,
    Beta,
    Reference,
    Edge,
    Weight,
}

/// The constants of a component as numbers of the type the energy is written over.
#[derive(Debug, Clone, Copy)]
struct Values<T> {
    strength: T,
    calibration: T,
    target: T,
    width: T,
    lower: Option<T>,
    upper: Option<T>,
    k: T,
    soft: T,
    cut_on: Option<T>,
    cut_off: Option<T>,
    radius: T,
    beta: T,
    reference: T,
    edge: T,
    weight: T,
}

impl<T: Scalar> Values<T> {
    fn cut(&self) -> Option<[T; 2]> {
        Some([self.cut_on?, self.cut_off?])
    }
}

/// The factor of a schedule over the iterations, or the schedule over the coordinate, at an
/// evaluation.
#[derive(Debug, Clone, Copy)]
struct Time<'a> {
    factor: f64,
    over: Option<&'a Schedule>,
    iteration: usize,
}

impl Component {
    /// Whether the component is evaluated analytically, as a function of pair distances.
    fn analytic(&self) -> bool {
        self.coordinate.set().is_some()
    }

    /// The constants that the energy can be differentiated in, in the order they are read.
    fn layout(&self, weights: bool) -> Vec<(Slot, f64)> {
        let mut out = Vec::new();
        if let Some(s) = self.strength {
            out.push((Slot::Strength, s.value()));
            if let Strength::Gamma {
                calibration: Calibration::Span(v) | Calibration::Multiplicity(v),
                ..
            } = s
            {
                out.push((Slot::Calibration, v));
            }
        }
        if let Some(target) = &self.target {
            if let Target::Fixed(v) = target {
                out.push((Slot::Target, *v));
            }
            out.push((Slot::Width, self.width));
        }
        if let Some(w) = self.wall {
            if let Some(v) = w.lower {
                out.push((Slot::Lower, v));
            }
            if let Some(v) = w.upper {
                out.push((Slot::Upper, v));
            }
            out.push((Slot::K, w.k));
            out.push((Slot::Soft, w.soft));
        }
        if let Some([on, off]) = self.coordinate.set().and_then(|s| s.cut) {
            out.push((Slot::CutOn, on));
            out.push((Slot::CutOff, off));
        }
        if let Coordinate::Coordination { radius, .. } = &self.coordinate {
            out.push((Slot::Radius, radius.value()));
            out.push((Slot::Beta, self.beta));
        }
        if matches!(self.coordinate, Coordinate::Dihedral { .. }) {
            out.push((Slot::Reference, self.reference));
            out.push((Slot::Edge, self.edge));
        }
        if weights {
            out.push((Slot::Weight, self.weight));
        }
        out
    }

    /// The next constants of `c` as the values of this component.
    fn read<T: Scalar>(&self, c: &mut std::slice::Iter<'_, T>, weights: bool) -> Values<T> {
        let mut v = Values {
            strength: T::zero(),
            calibration: T::one(),
            target: T::zero(),
            width: T::from_f64(self.width),
            lower: None,
            upper: None,
            k: T::zero(),
            soft: T::one(),
            cut_on: None,
            cut_off: None,
            radius: T::one(),
            beta: T::from_f64(self.beta),
            reference: T::from_f64(self.reference),
            edge: T::from_f64(self.edge),
            weight: T::one(),
        };
        for (slot, own) in self.layout(weights) {
            let x = c.next().copied().unwrap_or_else(|| T::from_f64(own));
            match slot {
                Slot::Strength => v.strength = x,
                Slot::Calibration => v.calibration = x,
                Slot::Target => v.target = x,
                Slot::Width => v.width = x,
                Slot::Lower => v.lower = Some(x),
                Slot::Upper => v.upper = Some(x),
                Slot::K => v.k = x,
                Slot::Soft => v.soft = x,
                Slot::CutOn => v.cut_on = Some(x),
                Slot::CutOff => v.cut_off = Some(x),
                Slot::Radius => v.radius = x,
                Slot::Beta => v.beta = x,
                Slot::Reference => v.reference = x,
                Slot::Edge => v.edge = x,
                Slot::Weight => v.weight = x,
            }
        }
        v
    }

    /// The coordinate at `g`.
    fn value<T: Scalar>(&self, g: &Geom<'_, T>, v: &Values<T>) -> T {
        match &self.coordinate {
            Coordinate::WeightedMean { set, p } => {
                weighted_mean(g, set, *p, v.cut(), &|_| T::one())
            }
            Coordinate::Coordination { set, radius } => {
                coordination(g, set, *radius, v.radius, v.beta, v.cut())
            }
            Coordinate::Pairs { .. } => T::zero(),
            Coordinate::Centroid { a, b } => norm(g.d_centroids(a, b)),
            Coordinate::OutOfPlane { centre, neighbours } => {
                out_of_plane_height(g, centre, neighbours)
            }
            Coordinate::OutOfPlaneAngle { centre, neighbours } => {
                out_of_plane_angle(g, centre, neighbours)
            }
            Coordinate::Angle { groups: [a, b, c] } => {
                rounded_angle(g.d_centroids(a, b), g.d_centroids(c, b))
            }
            Coordinate::Dihedral {
                groups: [a, b, c, d],
            } => {
                let (phi, on) = dihedral(
                    g.d_centroids(b, a),
                    g.d_centroids(c, b),
                    g.d_centroids(d, c),
                );
                turn(phi, v.reference, v.edge) * on
            }
        }
    }

    /// The dihedral angle of a dihedral coordinate in `sys` (radians, IUPAC sign): what its
    /// turn is measured from.
    fn dihedral_in(&self, sys: &MolecularSystem) -> MoptResult<f64> {
        let Coordinate::Dihedral {
            groups: [a, b, c, d],
        } = &self.coordinate
        else {
            return Err(MoptError::config("not a dihedral"));
        };
        let (atoms, x) = local_coordinates(self.coordinate.atoms(), sys)?;
        let g = Geom::new(&atoms, &x, &x, sys.active_cell());
        let (phi, on) = dihedral(
            g.d_centroids(b, a),
            g.d_centroids(c, b),
            g.d_centroids(d, c),
        );
        if on == 0.0 || !phi.is_finite() {
            return Err(MoptError::config(format!(
                "{}: three of its consecutive groups are collinear in the structure, so the \
                 dihedral has no value there; give ref= (degrees)",
                self.coordinate.describe()
            )));
        }
        Ok(phi)
    }

    /// The coordinate in the structure `sys` (internal units).
    fn at(&self, sys: &MolecularSystem) -> MoptResult<f64> {
        let (atoms, x) = local_coordinates(self.coordinate.atoms(), sys)?;
        let g = Geom::new(&atoms, &x, &x, sys.active_cell());
        let constants: Vec<f64> = self.layout(false).iter().map(|c| c.1).collect();
        let s = self.value(&g, &self.read(&mut constants.iter(), false));
        if s.is_finite() {
            Ok(s)
        } else {
            Err(MoptError::calc(self.undefined()))
        }
    }

    /// Why the coordinate has no value.
    fn undefined(&self) -> String {
        let what = match &self.coordinate {
            Coordinate::OutOfPlane { .. } | Coordinate::OutOfPlaneAngle { .. } => {
                "the three neighbours are collinear (there is no plane), or the centre stands \
                 straight above one of them"
            }
            Coordinate::Angle { .. } => "an atom is on the vertex of the angle",
            _ => "two of its atoms coincide",
        };
        format!("{}: {what}", self.coordinate.describe())
    }

    /// The target at `time`.
    fn target_at<T: Scalar>(&self, v: &Values<T>, time: &Time<'_>) -> Option<T> {
        match self.target.as_ref()? {
            Target::Fixed(_) => Some(v.target),
            Target::Moving(schedule) => Some(T::from_f64(schedule.linear(time.iteration as f64))),
        }
    }

    /// The force part `F(s)` of the energy.
    fn force<T: Scalar>(&self, s: T, v: &Values<T>, time: &Time<'_>) -> T {
        let Some(strength) = self.strength else {
            return T::zero();
        };
        if let Some(schedule) = time.over {
            let breaks: Vec<f64> = schedule.knots().iter().map(|k| k.0).collect();
            return integral(s, &breaks, &|u| {
                strength.alpha(v.strength * schedule.smooth(u), v.calibration)
            });
        }
        let alpha = strength.alpha(v.strength * T::from_f64(time.factor), v.calibration);
        match self.target_at(v, time) {
            Some(target) => alpha * soft_abs(s, target, v.width),
            None => alpha * s,
        }
    }

    /// The walls at `s`.
    fn walls<T: Scalar>(&self, s: T, v: &Values<T>) -> T {
        if self.wall.is_none() {
            return T::zero();
        }
        wall(s, v.lower, v.upper, v.k, v.soft)
    }

    /// `n F(s) + wall(s)`.
    fn outer<T: Scalar>(&self, s: T, v: &Values<T>, n: T, time: &Time<'_>) -> T {
        n * self.force(s, v, time) + self.walls(s, v)
    }

    /// The `alpha` of each atom pair for a force per pair.
    fn pair_alpha<T: Scalar>(&self, pair: &AtomPair, v: &Values<T>, time: &Time<'_>) -> T {
        lj_alpha_of(v.strength * T::from_f64(time.factor), pair.eps, pair.r0)
    }

    /// The energy of the component at `g`.
    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, v: &Values<T>, n: T, time: &Time<'_>) -> T {
        match &self.coordinate {
            Coordinate::Pairs { set } => {
                let mut e = T::zero();
                for pair in &set.pairs {
                    for d in set.vectors(g, pair) {
                        let r = norm(d);
                        e += switch(r, v.cut()) * self.walls(r, v);
                    }
                }
                e
            }
            Coordinate::WeightedMean { set, p }
                if self.strength.is_some_and(Strength::per_pair) =>
            {
                let pushed =
                    weighted_mean(g, set, *p, v.cut(), &|pair| self.pair_alpha(pair, v, time));
                let mut e = n * pushed;
                if self.wall.is_some() {
                    e += self.walls(self.value(g, v), v);
                }
                e
            }
            _ => self.outer(self.value(g, v), v, n, time),
        }
    }

    /// One line on the component in `sys`: the coordinate, its value, and the force.
    fn describe(&self, sys: &MolecularSystem) -> String {
        let (per_unit, unit) = self.coordinate.written();
        let mut text = self.coordinate.describe();
        match &self.coordinate {
            Coordinate::Pairs { .. } => {}
            Coordinate::Dihedral { .. } => text.push_str(&format!(
                ": the turn from {:.2} degrees, held within {:.1} degrees of it",
                self.reference * per_unit,
                (PI - 0.877 * self.edge) * per_unit
            )),
            _ => {
                if let Ok(s) = self.at(sys) {
                    text.push_str(&format!(": {:.4}{unit} here", s * per_unit));
                }
            }
        }
        match self.strength {
            Some(Strength::Gamma {
                kj_mol,
                calibration,
            }) => {
                text.push_str(&format!(", gamma {kj_mol} kJ/mol"));
                match calibration {
                    Calibration::Argon => text.push_str(" (argon pair)"),
                    Calibration::Uff => text.push_str(" (per atom pair)"),
                    Calibration::Span(d) => {
                        text.push_str(&format!(" over a span of {:.4}{unit}", d * per_unit));
                    }
                    Calibration::Multiplicity(n) => {
                        text.push_str(&format!(" for a {n}-fold torsion"));
                    }
                }
                if !matches!(calibration, Calibration::Uff) {
                    let alpha: f64 = Strength::Gamma {
                        kj_mol,
                        calibration,
                    }
                    .alpha(
                        kj_mol,
                        match calibration {
                            Calibration::Span(v) | Calibration::Multiplicity(v) => v,
                            _ => 1.0,
                        },
                    );
                    text.push_str(&format!(
                        ", alpha {:.6e} Hartree per {}",
                        alpha,
                        internal_unit(unit)
                    ));
                }
            }
            Some(Strength::Alpha(a)) => {
                text.push_str(&format!(
                    ", alpha {a:.6e} Hartree per {}",
                    internal_unit(unit)
                ));
            }
            None => {}
        }
        if self.wall.is_some() {
            text.push_str(", with walls");
        }
        text
    }
}

/// The internal unit of a coordinate whose written unit is `written`.
fn internal_unit(written: &str) -> &'static str {
    match written {
        " degrees" => "radian",
        "" => "unit",
        _ => "Bohr",
    }
}

/// A bias of artificial forces written over [`Scalar`].
#[derive(Debug, Clone, PartialEq)]
pub struct ForceBias {
    name: &'static str,
    components: Vec<Component>,
    norm: Norm,
    /// The number of different fragments (for [`Norm::Fragments`]).
    fragments: usize,
    schedule: Option<(Schedule, Over)>,
    /// Leave out the components that are evaluated analytically (the rest of a bias whose
    /// other components the term evaluates itself).
    analytic_elsewhere: bool,
}

impl ForceBias {
    /// Its components.
    pub fn components(&self) -> &[Component] {
        &self.components
    }

    fn weights(&self) -> bool {
        self.norm == Norm::Weights
    }

    fn time(&self, clock: Clock) -> Time<'_> {
        let (factor, over) = match &self.schedule {
            Some((s, Over::Iteration)) => (s.linear(clock.iteration as f64), None),
            Some((s, Over::Coordinate)) => (1.0, Some(s)),
            None => (1.0, None),
        };
        Time {
            factor,
            over,
            iteration: clock.iteration,
        }
    }

    /// The values of every component from the constants `c`, with its factor `n`.
    fn read<T: Scalar>(&self, c: &[T]) -> Vec<(Values<T>, T)> {
        let mut it = c.iter();
        let values: Vec<Values<T>> = self
            .components
            .iter()
            .map(|comp| comp.read(&mut it, self.weights()))
            .collect();
        let total = values.iter().fold(T::zero(), |sum, v| sum + v.weight);
        values
            .into_iter()
            .map(|v| {
                let n = match self.norm {
                    Norm::None => T::one(),
                    Norm::Fragments => T::from_f64(1.0 / (self.fragments.max(2) - 1) as f64),
                    Norm::Weights => v.weight / total,
                };
                (v, n)
            })
            .collect()
    }
}

impl GeometricBias for ForceBias {
    fn name(&self) -> &str {
        self.name
    }

    fn atoms(&self) -> Vec<AtomId> {
        self.components
            .iter()
            .filter(|c| !(self.analytic_elsewhere && c.analytic()))
            .flat_map(|c| c.coordinate.atoms())
            .collect()
    }

    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, clock: Clock) -> T {
        self.energy_with(g, clock, &lift(&self.constants(clock)))
    }

    /// Per component, where it has them: `gamma` (kJ/mol) or `alpha`, the span or the
    /// multiplicity, the target and its width, the walls (lower, upper, `k`, softness), the
    /// two ends of the cutoff, `r0` and `beta` of a coordination number, the reference and
    /// the edge of a dihedral, and the weight. Lengths in Bohr, angles in radians.
    fn constants(&self, _clock: Clock) -> Vec<f64> {
        self.components
            .iter()
            .flat_map(|c| c.layout(self.weights()))
            .map(|c| c.1)
            .collect()
    }

    fn energy_with<T: Scalar>(&self, g: &Geom<'_, T>, clock: Clock, c: &[T]) -> T {
        let time = self.time(clock);
        let mut e = T::zero();
        for (comp, (v, n)) in self.components.iter().zip(self.read(c)) {
            if self.analytic_elsewhere && comp.analytic() {
                continue;
            }
            e += comp.energy(g, &v, n, &time);
        }
        e
    }

    fn frame(&self) -> Frame {
        Frame::Invariant
    }

    fn history(&self) -> History {
        let ramped = matches!(&self.schedule, Some((s, Over::Iteration)) if !s.is_constant());
        let moving = self
            .components
            .iter()
            .any(|c| matches!(&c.target, Some(Target::Moving(s)) if !s.is_constant()));
        if ramped || moving {
            History::IterationRamp
        } else {
            History::Static
        }
    }

    fn diagnose(&self, g: &Geom<'_, f64>, clock: Clock) -> Option<String> {
        let constants = self.constants(clock);
        self.components
            .iter()
            .zip(self.read(&constants))
            .find(|(comp, (v, _))| !comp.value(g, v).is_finite())
            .map(|(comp, _)| comp.undefined())
    }
}

/// The term of artificial forces: [`ForceBias`] with the analytic path for its components of
/// atom pairs.
#[derive(Debug, Clone)]
pub struct ArtificialForce {
    /// Every component, over automatic differentiation (the definition; the derivatives in
    /// the constants and the third derivatives come from here).
    full: AdBias<ForceBias>,
    /// The components without an analytic path, when there are both kinds.
    rest: Option<AdBias<ForceBias>>,
    /// Whether any component has an analytic path.
    analytic: bool,
    /// Whether the term leaves messages for the log of the run: that a weighted mean is
    /// beyond its cutoff, that a dihedral has reached the fold of its coordinate (each once).
    notices: bool,
    warned: Arc<AtomicBool>,
    folded: Arc<AtomicBool>,
}

impl ArtificialForce {
    /// The term of `bias`.
    pub fn new(bias: ForceBias) -> Self {
        let analytic = bias.components.iter().any(Component::analytic);
        let mixed = analytic && !bias.components.iter().all(Component::analytic);
        let rest = mixed.then(|| {
            AdBias::new(ForceBias {
                analytic_elsewhere: true,
                ..bias.clone()
            })
        });
        Self {
            full: AdBias::new(bias),
            rest,
            analytic,
            notices: false,
            warned: Arc::new(AtomicBool::new(false)),
            folded: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Leave a message for the log of the run ([`crate::core_infra::log::notice`]) the first
    /// time a weighted mean is evaluated with every pair beyond its cutoff, and the first
    /// time a dihedral is within its edge of the point opposite its reference, where its
    /// coordinate bends back.
    #[must_use]
    pub fn with_notices(mut self) -> Self {
        self.notices = true;
        self
    }

    /// The bias of the term.
    pub fn bias(&self) -> &ForceBias {
        &self.full.bias
    }

    /// The same term evaluated by automatic differentiation alone (the definition that the
    /// analytic path is checked against, and the cost it is measured against).
    #[must_use]
    pub fn by_automatic_differentiation(mut self) -> Self {
        self.analytic = false;
        self.rest = None;
        self
    }

    /// The coordinates of the components with their atoms (from 1), without numbers: what
    /// the term acts on.
    pub fn signature(&self) -> String {
        self.bias()
            .components
            .iter()
            .map(|c| c.coordinate.describe())
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Leave the messages of [`Self::with_notices`] that the evaluation at `sys` calls for.
    fn leave_notices(&self, sys: &MolecularSystem, beyond: bool) {
        use crate::core_infra::log::{notice, Level};
        if beyond && !self.warned.swap(true, Ordering::Relaxed) {
            notice(
                Level::Warn,
                &format!(
                    "{}: every atom pair of a weighted mean distance ({}) is beyond its \
                     cutoff r_off; the distance of the nearest pair is used there (this \
                     message is written once)",
                    self.name(),
                    self.signature()
                ),
            );
        }
        if self.folded.load(Ordering::Relaxed) {
            return;
        }
        for c in &self.bias().components {
            if !matches!(c.coordinate, Coordinate::Dihedral { .. }) {
                continue;
            }
            let reached = c.at(sys).is_ok_and(|s| s.abs() > PI - c.edge);
            if reached && !self.folded.swap(true, Ordering::Relaxed) {
                notice(
                    Level::Warn,
                    &format!(
                        "{}: {} has been turned to within {:.1} degrees of the point opposite \
                         its reference ({:.2} degrees). The coordinate bends back there (its \
                         largest value is {:.1} degrees), so the bias holds the dihedral and \
                         turns it no further; a further turn is a new run from the new \
                         structure (this message is written once)",
                        self.name(),
                        c.coordinate.describe(),
                        c.edge * Units::RAD_TO_DEG,
                        c.reference * Units::RAD_TO_DEG,
                        (PI - 0.877 * c.edge) * Units::RAD_TO_DEG
                    ),
                );
            }
        }
    }

    /// One line per component for the structure `sys`: the coordinate with its atoms (from
    /// 1), its value there, and the force with the `alpha` it comes to.
    pub fn describe(&self, sys: &MolecularSystem) -> String {
        self.bias()
            .components
            .iter()
            .map(|c| c.describe(sys))
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// The values of the coordinates of the components in `sys` (internal units: Bohr,
    /// radians, a number; zero for `pairs`).
    pub fn coordinates(&self, sys: &MolecularSystem) -> MoptResult<Vec<f64>> {
        self.bias().components.iter().map(|c| c.at(sys)).collect()
    }

    /// The analytic components at `sys`, added to `out`; whether a weighted mean was beyond
    /// its cutoff.
    fn add_analytic(
        &self,
        sys: &MolecularSystem,
        clock: Clock,
        out: &mut EvalOutput,
    ) -> MoptResult<bool> {
        let bias = self.bias();
        let time = bias.time(clock);
        let constants: Vec<HyperDual> = lift(&bias.constants(clock));
        let mut beyond = false;
        for (comp, (v, n)) in bias.components.iter().zip(bias.read(&constants)) {
            let Some(set) = comp.coordinate.set() else {
                continue;
            };
            let (atoms, x) = local_coordinates(comp.coordinate.atoms(), sys)?;
            let g = Geom::new(&atoms, &x, &x, sys.active_cell());
            let image = |pair: &AtomPair, d: [f64; 3]| PairImage {
                i: pair.i,
                j: pair.j,
                d,
                r: norm(d),
            };
            let mut pairs = Vec::new();
            let mut owners = Vec::new();
            for pair in &set.pairs {
                for d in set.vectors(&g, pair) {
                    pairs.push(image(pair, d));
                    owners.push(pair);
                }
            }
            if pairs.iter().any(|q| q.r < 1e-8) {
                return Err(MoptError::calc(comp.undefined()));
            }
            let identity = |s: HyperDual| s;
            match &comp.coordinate {
                Coordinate::WeightedMean { p, .. } => {
                    let mut weights: Vec<[f64; 3]> = pairs
                        .iter()
                        .zip(&owners)
                        .map(|(q, pair)| jet(weight(seeded(q.r), pair.rho, *p, v.cut())))
                        .collect();
                    if weights.iter().map(|w| w[0]).sum::<f64>() == 0.0 {
                        // Every pair is beyond the cutoff: the distance of the nearest one.
                        beyond = true;
                        let near = set
                            .pairs
                            .iter()
                            .map(|pair| (pair, g.d(pair.i, pair.j)))
                            .min_by(|a, b| norm(a.1).total_cmp(&norm(b.1)));
                        let Some((pair, d)) = near else {
                            continue;
                        };
                        pairs = vec![image(pair, d)];
                        owners = vec![pair];
                        weights = vec![[1.0, 0.0, 0.0]];
                    }
                    // n = a w r with its two derivatives in r.
                    let times_r = |a: f64, w: &[f64; 3], r: f64| {
                        [
                            a * w[0] * r,
                            a * (w[1] * r + w[0]),
                            a * (w[2] * r + 2.0 * w[1]),
                        ]
                    };
                    let plain: Vec<[f64; 3]> = pairs
                        .iter()
                        .zip(&weights)
                        .map(|(q, w)| times_r(1.0, w, q.r))
                        .collect();
                    if comp.strength.is_some_and(Strength::per_pair) {
                        let pushed: Vec<[f64; 3]> = pairs
                            .iter()
                            .zip(&weights)
                            .zip(&owners)
                            .map(|((q, w), pair)| {
                                times_r(comp.pair_alpha(pair, &v, &time).f0, w, q.r)
                            })
                            .collect();
                        let scale = |s: HyperDual| n * s;
                        let piece = Piece {
                            numerator: pushed,
                            denominator: Some(weights.clone()),
                            outer: &scale,
                        };
                        add_piece(sys, &pairs, &piece, out)?;
                        if comp.wall.is_some() {
                            let walls = |s: HyperDual| comp.walls(s, &v);
                            let piece = Piece {
                                numerator: plain,
                                denominator: Some(weights),
                                outer: &walls,
                            };
                            add_piece(sys, &pairs, &piece, out)?;
                        }
                    } else {
                        let outer = |s: HyperDual| comp.outer(s, &v, n, &time);
                        let piece = Piece {
                            numerator: plain,
                            denominator: Some(weights),
                            outer: &outer,
                        };
                        add_piece(sys, &pairs, &piece, out)?;
                    }
                }
                Coordinate::Coordination { radius, .. } => {
                    let counts = pairs
                        .iter()
                        .zip(&owners)
                        .map(|(q, pair)| {
                            jet(count(
                                seeded(q.r),
                                radius.of(v.radius, pair),
                                v.beta,
                                v.cut(),
                            ))
                        })
                        .collect();
                    let outer = |s: HyperDual| comp.outer(s, &v, n, &time);
                    let piece = Piece {
                        numerator: counts,
                        denominator: None,
                        outer: &outer,
                    };
                    add_piece(sys, &pairs, &piece, out)?;
                }
                _ => {
                    let each = pairs
                        .iter()
                        .map(|q| {
                            let r = seeded(q.r);
                            jet(switch(r, v.cut()) * comp.walls(r, &v))
                        })
                        .collect();
                    let piece = Piece {
                        numerator: each,
                        denominator: None,
                        outer: &identity,
                    };
                    add_piece(sys, &pairs, &piece, out)?;
                }
            }
        }
        Ok(beyond)
    }
}

impl PesTerm for ArtificialForce {
    fn name(&self) -> &str {
        self.bias().name
    }

    fn atoms(&self) -> Option<Vec<AtomId>> {
        PesTerm::atoms(&self.full)
    }

    fn evaluate(
        &self,
        sys: &MolecularSystem,
        ctx: &TermContext<'_>,
        need_hessian: bool,
    ) -> MoptResult<EvalOutput> {
        let mut beyond = false;
        let out = if self.analytic {
            let mut out = empty_output(sys, need_hessian);
            beyond = self.add_analytic(sys, Clock::of(ctx), &mut out)?;
            if let Some(rest) = &self.rest {
                add_output(&mut out, &rest.evaluate(sys, ctx, need_hessian)?);
            }
            check_term_output(self.name(), &out)?;
            out
        } else {
            self.full.evaluate(sys, ctx, need_hessian)?
        };
        if self.notices {
            self.leave_notices(sys, beyond);
        }
        Ok(out)
    }

    fn frame(&self) -> Frame {
        self.bias().frame()
    }

    fn history(&self) -> History {
        self.bias().history()
    }

    fn analytic_hessian(&self) -> bool {
        true
    }

    fn analytic_stress(&self) -> bool {
        true
    }

    fn constants(&self, ctx: &TermContext<'_>) -> Vec<f64> {
        PesTerm::constants(&self.full, ctx)
    }

    fn constant_derivatives(
        &self,
        sys: &MolecularSystem,
        ctx: &TermContext<'_>,
        need_hessian: bool,
    ) -> MoptResult<Option<ConstantDerivatives>> {
        self.full.constant_derivatives(sys, ctx, need_hessian)
    }

    fn cubic_contractions(
        &self,
        sys: &MolecularSystem,
        ctx: &TermContext<'_>,
        patterns: &[Col<f64>],
        triples: &[[usize; 3]],
    ) -> MoptResult<Option<Vec<f64>>> {
        self.full.cubic_contractions(sys, ctx, patterns, triples)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
#[path = "artificial_force_tests.rs"]
mod tests;
