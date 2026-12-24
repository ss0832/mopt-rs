//! The bulk of the substituents of a model ligand as ovoid Lennard-Jones potentials
//! ([`crate::pes::bias::AsymmetricEllipsoids`], the options `-aerp` and `-aerpv2`): one on every
//! model atom, all with the same constants.
//!
//! What it has to give is what the model atoms do not: the interaction of an inert atom around the
//! real ligand less that around the model ligand, both of g-xTB, at points around the substituents
//! ([`points`]). So nothing that g-xTB does between the model ligand and its surroundings is
//! counted twice. The well depth, the semi-axes and the distance of the ovoids are fitted to that
//! map by least squares with derivatives from automatic differentiation ([`fit`]); the rotation of
//! each ovoid about its bond is a variable of the fit, because the map is one of a rigid ligand
//! (in a calculation it is relaxed).
//!
//! The other form is a soft body on every bond ([`crate::pes::bias::SoftBody`], `-softbody`). What the
//! model atoms lack is measured with inert probes that move from far to near along rays on the side
//! of the metal ([`seen_from_metal`]), which tells the repulsion from the attraction, and in
//! complexes of the ligand. The three strengths are linear in it ([`strengths`]); the shape is
//! searched ([`with_shape`]).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use super::Cut;
use crate::analysis::geometric_descriptors::vdw_radius_bohr;
use crate::domain::{AtomId, Element, MolecularSystem, Units};
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{eval_value_and_gradient, Scalar};
use crate::math::linalg::safe_inverse;
use crate::pes::bias::ellipsoid::Ellipsoid;
use crate::pes::bias::{AsymmetricEllipsoids, EllipsoidVariant};

/// How many different semi-axes an ovoid has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// One: a sphere.
    Sphere,
    /// Three: one across the bond, two along it (outward and inward).
    Spheroid,
    /// Six: every direction its own.
    Ovoid,
}

impl Shape {
    /// `sphere`, `spheroid` or `ovoid`.
    pub fn parse(name: &str) -> MoptResult<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "sphere" => Ok(Self::Sphere),
            "spheroid" => Ok(Self::Spheroid),
            "ovoid" => Ok(Self::Ovoid),
            other => Err(MoptError::config(format!(
                "sterics: '{other}' is none of sphere, spheroid, ovoid, none"
            ))),
        }
    }

    /// Its name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Sphere => "sphere",
            Self::Spheroid => "spheroid",
            Self::Ovoid => "ovoid",
        }
    }

    /// Which of the free semi-axes each of `x+ x- y+ y- z+ z-` is.
    fn axes(self) -> [usize; 6] {
        match self {
            Self::Sphere => [0; 6],
            Self::Spheroid => [0, 0, 0, 0, 1, 2],
            Self::Ovoid => [0, 1, 2, 3, 4, 5],
        }
    }

    fn count(self) -> usize {
        self.axes().into_iter().max().map_or(1, |m| m + 1)
    }
}

/// The constants of the ovoid of every model atom.
#[derive(Debug, Clone, PartialEq)]
pub struct Ovoid {
    /// Well depth (Hartree).
    pub eps: f64,
    /// Semi-axes `x+ x- y+ y- z+ z-` (Bohr), `z` along the bond to the model atom.
    pub sigma: [f64; 6],
    /// Distance of the centre from the atom that stays, along the bond (Bohr).
    pub distance: f64,
}

/// The result of [`fit`].
#[derive(Debug, Clone)]
pub struct OvoidFit {
    /// The constants.
    pub ovoid: Ovoid,
    /// The rotation of every ovoid about its bond in the map.
    pub angles: Vec<f64>,
    /// The energy of the ovoids at every point (Hartree).
    pub energies: Vec<f64>,
    /// The weighted root mean square error (Hartree).
    pub error: f64,
    /// The iterations.
    pub iterations: usize,
}

/// The places of the inert atom `inert` around the substituents of `sys` (Bohr): on `directions`
/// rays around every substituent, where its nearest atom of the ligand is at the `closeness` times
/// the sum of the van der Waals radii; places within 4.5 Bohr of the atom of the metal (`metal`)
/// are left out, and so are those where the nearest atom is none of the substituents.
pub fn points(
    sys: &MolecularSystem,
    cuts: &[Cut],
    metal: Option<[f64; 3]>,
    inert: Element,
    directions: usize,
    closeness: &[f64],
) -> Vec<[f64; 3]> {
    let x = sys.coords_flat_bohr();
    let at = |a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
    let own = vdw_radius_bohr(inert);
    let radii: Vec<f64> = sys
        .elements
        .iter()
        .map(|e| vdw_radius_bohr(*e) + own)
        .collect();
    let ratio = |p: [f64; 3]| -> (f64, usize) {
        (0..sys.n_atoms())
            .map(|a| {
                let q = at(a);
                let r = (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>().sqrt();
                (r / radii[a], a)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((f64::INFINITY, 0))
    };
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let mut out: Vec<[f64; 3]> = Vec::new();
    for c in cuts {
        let n = c.group.len() as f64;
        let centre = [0, 1, 2].map(|k| c.group.iter().map(|&a| at(a)[k]).sum::<f64>() / n);
        for i in 0..directions {
            let z = 1.0 - (2 * i + 1) as f64 / directions as f64;
            let (s, a) = ((1.0 - z * z).sqrt(), golden * i as f64);
            let u = [s * a.cos(), s * a.sin(), z];
            for &close in closeness {
                // From outside to where the ligand comes this near.
                let place = |r: f64| [0, 1, 2].map(|k| centre[k] + r * u[k]);
                let (mut near, mut far) = (0.0, 60.0);
                let mut r = far;
                while r > 0.0 && ratio(place(r)).0 > close {
                    far = r;
                    r -= 0.25;
                }
                if r <= 0.0 {
                    continue;
                }
                near = r.max(near);
                for _ in 0..30 {
                    let mid = 0.5 * (near + far);
                    if ratio(place(mid)).0 > close {
                        far = mid;
                    } else {
                        near = mid;
                    }
                }
                let p = place(far);
                let nearest = ratio(p).1;
                let of_metal = metal.is_some_and(|m| {
                    (0..3).map(|k| (p[k] - m[k]).powi(2)).sum::<f64>().sqrt() < 4.5
                });
                if !of_metal && cuts.iter().any(|c| c.group.contains(&nearest)) {
                    out.push(p);
                }
            }
        }
    }
    out
}

/// A closed-shell probe that binds nothing.
#[derive(Debug, Clone)]
pub struct Inert {
    /// Its name.
    pub name: String,
    /// Its atoms.
    pub elements: Vec<Element>,
    /// Their places around its centre (Bohr).
    shape: Vec<[f64; 3]>,
}

impl Inert {
    /// An atom by its symbol, or `CH4`.
    pub fn named(name: &str) -> MoptResult<Self> {
        let name = name.trim();
        if !name.eq_ignore_ascii_case("CH4") {
            return Ok(Self {
                name: name.to_string(),
                elements: vec![Element::parse_token(name)?],
                shape: vec![[0.0; 3]],
            });
        }
        let r = 1.09 * Units::ANGSTROM_TO_BOHR / 3f64.sqrt();
        let mut shape = vec![[0.0; 3]];
        shape.extend(
            [
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ]
            .map(|v: [f64; 3]| v.map(|x| r * x)),
        );
        let mut elements = vec![Element::C];
        elements.extend([Element::H; 4]);
        Ok(Self {
            name: "CH4".to_string(),
            elements,
            shape,
        })
    }

    /// Its atoms around the origin, turned in the way number `i` of an even sequence of rotations.
    fn turned(&self, i: usize) -> Vec<[f64; 3]> {
        // The fractional parts of the multiples of three irrational numbers, and the uniform
        // rotation they stand for (as a quaternion).
        let part = |a: f64| (0.5 + a * (i + 1) as f64).fract();
        let (u, v, w) = (
            part(0.819_172_513_396_164),
            part(0.671_043_606_703_789),
            part(0.549_700_477_901_97),
        );
        let (s, c) = ((1.0 - u).sqrt(), u.sqrt());
        let (v, w) = (std::f64::consts::TAU * v, std::f64::consts::TAU * w);
        let q = [c * w.cos(), s * v.sin(), s * v.cos(), c * w.sin()];
        self.shape
            .iter()
            .map(|p| {
                let cross = |a: [f64; 3], b: [f64; 3]| {
                    [
                        a[1] * b[2] - a[2] * b[1],
                        a[2] * b[0] - a[0] * b[2],
                        a[0] * b[1] - a[1] * b[0],
                    ]
                };
                let axis = [q[1], q[2], q[3]];
                let t = cross(axis, *p).map(|x| 2.0 * x);
                let tt = cross(axis, t);
                [0, 1, 2].map(|k| p[k] + q[0] * t[k] + tt[k])
            })
            .collect()
    }
}

/// A place of an inert probe.
#[derive(Debug, Clone)]
pub struct Place {
    /// Its atoms (Bohr).
    pub atoms: Vec<[f64; 3]>,
    /// The ray it lies on.
    pub ray: usize,
    /// The smallest distance to an atom of a substituent over the sum of the van der Waals radii.
    pub closeness: f64,
}

/// How near a probe comes along a ray.
pub const FAR_TO_NEAR: [f64; 7] = [1.7, 1.4, 1.2, 1.05, 0.95, 0.85, 0.75];
/// Where a metal sits in front of the donor (Bohr; 2.3 Angstrom), and how far from it something that
/// is bound to it, or comes to it, meets the substituents (Bohr; 5 Angstrom).
const METAL_PLACE: f64 = 2.3 * Units::ANGSTROM_TO_BOHR;
const REACH: f64 = 5.0 * Units::ANGSTROM_TO_BOHR;

/// The places of `probe` around the substituents on the side of the metal: what the other
/// ligands and the substrate see of them. From the point `centre` on every bond (Bohr from the atom
/// that stays) `directions` rays run evenly over the sphere; those are kept that leave the
/// ligand within 5 Angstrom of the metal, which sits 2.3 Angstrom from the donor in the direction
/// `front`. On each the probe stands where its [`FAR_TO_NEAR`] distance from the substituents is
/// reached from outside. Places nearer than 0.85 radii to the donor or than 1.8 Angstrom to the
/// metal are left out.
pub fn seen_from_metal(
    sys: &MolecularSystem,
    cuts: &[Cut],
    donor: usize,
    front: [f64; 3],
    probe: &Inert,
    centre: f64,
    directions: usize,
) -> Vec<Place> {
    let x = sys.coords_flat_bohr();
    let at = |a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
    let far = |p: [f64; 3], q: [f64; 3]| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>().sqrt();
    let step = 0.02 * Units::ANGSTROM_TO_BOHR;
    let p = at(donor);
    let metal = [0, 1, 2].map(|k| p[k] + METAL_PLACE * front[k]);
    let own: Vec<f64> = probe.elements.iter().map(|e| vdw_radius_bohr(*e)).collect();
    let bulk: Vec<(usize, f64)> = cuts
        .iter()
        .flat_map(|c| c.group.iter())
        .map(|&a| (a, vdw_radius_bohr(sys.elements[a])))
        .collect();
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let mut out = Vec::new();
    let mut ray = 0;
    for (which, c) in cuts.iter().enumerate() {
        let (root, first) = (at(c.kept), at(c.first));
        let bond = far(root, first);
        let start = [0, 1, 2].map(|k| root[k] + centre * (first[k] - root[k]) / bond);
        for i in 0..directions {
            // Every substituent has the directions turned by a part of a turn.
            let z = 1.0 - (2 * i + 1) as f64 / directions as f64;
            let s = (1.0 - z * z).sqrt();
            let a = golden * (i as f64 + which as f64 / cuts.len() as f64);
            let u = [s * a.cos(), s * a.sin(), z];
            let body = probe.turned(which * directions + i);
            let place = |r: f64| -> Vec<[f64; 3]> {
                body.iter()
                    .map(|b| [0, 1, 2].map(|k| start[k] + r * u[k] + b[k]))
                    .collect()
            };
            let closeness = |atoms: &[[f64; 3]]| -> f64 {
                atoms
                    .iter()
                    .zip(&own)
                    .flat_map(|(q, own)| {
                        bulk.iter()
                            .map(move |(a, r)| (*a, own + r))
                            .map(|(a, sum)| far(*q, at(a)) / sum)
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            let mut found = Vec::new();
            let mut meets = false;
            let mut r = 25.0;
            'ray: for near in FAR_TO_NEAR {
                while closeness(&place(r)) > near {
                    r -= step;
                    if r <= 0.0 {
                        break 'ray;
                    }
                }
                let middle = [0, 1, 2].map(|k| start[k] + r * u[k]);
                if near == 1.05 {
                    meets = far(middle, metal) < REACH;
                }
                let touches = far(middle, p) / (vdw_radius_bohr(sys.elements[donor]) + own[0]);
                if touches >= 0.85 && far(middle, metal) >= 1.8 * Units::ANGSTROM_TO_BOHR {
                    found.push(Place {
                        atoms: place(r),
                        ray,
                        closeness: near,
                    });
                }
            }
            if meets && found.len() >= 4 {
                out.append(&mut found);
                ray += 1;
            }
        }
    }
    out
}

/// The range of the ratio of the axes of a body (along the bond and across it).
pub const RATIOS: (f64, f64) = (0.45, 3.0);
/// The range of its flatness (the wide axis across the bond over the thin one).
pub const FLATS: (f64, f64) = (1.0, 3.0);

/// The bodies that fit a set of data best.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Found {
    /// The ratio of the axes and the flatness.
    pub shape: [f64; 2],
    /// The attraction, the repulsion and the attraction to a vacant site.
    pub strengths: [f64; 3],
    /// The weighted sum of squares of what is left.
    pub error: f64,
}

/// What the bodies are fitted to, one entry each for every place of a probe and every complex.
#[derive(Debug, Clone, Copy)]
pub struct Wanted<'a> {
    /// What the model atoms lack.
    pub missing: &'a [f64],
    /// The weight of an entry.
    pub weights: &'a [f64],
    /// The part of dispersion in it, where the probe is far away: it alone tells the attraction.
    pub dispersion: &'a [Option<f64>],
    /// Whether it tells the repulsion: a probe that is close, or a complex.
    pub near: &'a [bool],
}

/// The attraction of a shape: the least squares of the dispersion at the far places alone. It is fixed before
/// the repulsion is looked at, because the two pull against each other nearby, and data taken
/// together there tell only their difference.
fn attraction(scaled: &[[f64; 3]], wanted: &Wanted<'_>) -> MoptResult<f64> {
    let (mut own, mut both) = (0.0, 0.0);
    for ((r, w), v) in scaled.iter().zip(wanted.weights).zip(wanted.dispersion) {
        if let Some(v) = v {
            own += r[0] * r[0];
            both += r[0] * w * v;
        }
    }
    if own <= 0.0 {
        return Err(MoptError::calc(
            "sterics: no place of a probe is far enough to tell the attraction",
        ));
    }
    Ok((both / own).max(0.0))
}

/// The shape and the strengths (attraction, repulsion, attraction to a vacant site) for `wanted`; `rows`
/// gives the energies of a shape (the ratio of the axes and the flatness) with strengths of one. For every
/// shape the attraction comes from the far places first; the other two are then the [`strengths`] for what is
/// left at the near ones; and the shape is the one with the least sum of squares over all entries.
/// A number of the shape that is given in `fixed` stays.
pub fn with_shape(
    rows: &dyn Fn([f64; 2]) -> Vec<[f64; 3]>,
    wanted: &Wanted<'_>,
    fixed: [Option<f64>; 2],
) -> MoptResult<Found> {
    let y: Vec<f64> = wanted
        .missing
        .iter()
        .zip(wanted.weights)
        .map(|(v, w)| v * w)
        .collect();
    let of = |shape: [f64; 2]| -> MoptResult<Found> {
        let scaled: Vec<[f64; 3]> = rows(shape)
            .iter()
            .zip(wanted.weights)
            .map(|(r, w)| r.map(|v| v * w))
            .collect();
        let far = attraction(&scaled, wanted)?;
        let (near, left): (Vec<[f64; 2]>, Vec<f64>) = scaled
            .iter()
            .zip(&y)
            .zip(wanted.near)
            .filter(|(_, near)| **near)
            .map(|((r, v), _)| ([r[1], r[2]], v - far * r[0]))
            .unzip();
        let [push, vacant] = strengths(&near, &left)?;
        let x = [far, push, vacant];
        let error = scaled
            .iter()
            .zip(&y)
            .map(|(r, v)| (r[0] * x[0] + r[1] * x[1] + r[2] * x[2] - v).powi(2))
            .sum();
        Ok(Found {
            shape,
            strengths: x,
            error,
        })
    };
    // The best of an even grid of the logarithms, and golden sections around it in turn.
    let ranges = [RATIOS, FLATS].map(|(a, b)| (a.ln(), b.ln()));
    let steps = [8_usize, 4];
    let width = |c: usize| (ranges[c].1 - ranges[c].0) / steps[c] as f64;
    let grid = |c: usize| -> Vec<f64> {
        fixed[c].map_or_else(
            || {
                (0..=steps[c])
                    .map(|i| (ranges[c].0 + width(c) * i as f64).exp())
                    .collect()
            },
            |v| vec![v],
        )
    };
    let mut best: Option<Found> = None;
    for &ratio in &grid(0) {
        for &flat in &grid(1) {
            let found = of([ratio, flat])?;
            if best.is_none_or(|b| found.error < b.error) {
                best = Some(found);
            }
        }
    }
    let mut best = best.ok_or_else(|| MoptError::calc("sterics: no shape to try"))?;
    let g = 0.5 * (5f64.sqrt() - 1.0);
    let free = fixed.iter().filter(|v| v.is_none()).count();
    for _ in 0..free {
        for c in (0..2).filter(|&c| fixed[c].is_none()) {
            let at = |v: f64| {
                let mut shape = best.shape;
                shape[c] = v.exp();
                of(shape)
            };
            let middle = best.shape[c].ln();
            let mut a = (middle - width(c)).max(ranges[c].0);
            let mut b = (middle + width(c)).min(ranges[c].1);
            let (mut low, mut high) = (at(b - g * (b - a))?, at(a + g * (b - a))?);
            while b - a > 1e-2 {
                if low.error < high.error {
                    b = high.shape[c].ln();
                    high = low;
                    low = at(b - g * (b - a))?;
                } else {
                    a = low.shape[c].ln();
                    low = high;
                    high = at(a + g * (b - a))?;
                }
            }
            for found in [low, high] {
                if found.error < best.error {
                    best = found;
                }
            }
        }
    }
    Ok(best)
}

/// Where the atoms `group` of a substituent have their centre: how far along the bond from `root` to
/// `first`, and how far off its line. A soft body sits on the line, so that a substituent that bends
/// away from it is described less well.
pub fn centre_of_group(
    x: &dyn Fn(usize) -> [f64; 3],
    root: usize,
    first: usize,
    group: &[usize],
) -> [f64; 2] {
    let from = x(root);
    let to = |p: [f64; 3]| [0, 1, 2].map(|k| p[k] - from[k]);
    let u = to(x(first));
    let length = u.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut c = [0.0; 3];
    for &a in group {
        let d = to(x(a));
        for k in 0..3 {
            c[k] += d[k] / group.len() as f64;
        }
    }
    let along = (0..3).map(|k| c[k] * u[k]).sum::<f64>() / length;
    let off = (0..3)
        .map(|k| (c[k] - along * u[k] / length).powi(2))
        .sum::<f64>()
        .sqrt();
    [along, off]
}

/// The direction across the bond from `root` to `first` in which the atoms `group` reach furthest:
/// the wide side of a substituent (`None` where no side is wider than another).
pub fn wide_side(
    x: &dyn Fn(usize) -> [f64; 3],
    root: usize,
    first: usize,
    group: &[usize],
) -> Option<[f64; 3]> {
    let less = |p: [f64; 3], q: [f64; 3]| [0, 1, 2].map(|k| p[k] - q[k]);
    let dot = |p: [f64; 3], q: [f64; 3]| (0..3).map(|k| p[k] * q[k]).sum::<f64>();
    let scaled = |p: [f64; 3]| {
        let r = dot(p, p).sqrt();
        p.map(|v| v / r)
    };
    let u = scaled(less(x(first), x(root)));
    let k = (0..3).fold(0, |k, q| if u[q].abs() < u[k].abs() { q } else { k });
    let e1 = scaled([0, 1, 2].map(|q| {
        if q == k {
            1.0 - u[k] * u[q]
        } else {
            -u[k] * u[q]
        }
    }));
    let e2 = [
        u[1] * e1[2] - u[2] * e1[1],
        u[2] * e1[0] - u[0] * e1[2],
        u[0] * e1[1] - u[1] * e1[0],
    ];
    let (mut even, mut odd, mut all) = (0.0, 0.0, 0.0);
    for &a in group {
        let d = less(x(a), x(root));
        let (p, q) = (dot(d, e1), dot(d, e2));
        even += p * p - q * q;
        odd += 2.0 * p * q;
        all += p * p + q * q;
    }
    if even.hypot(odd) <= 1e-3 * all || all <= 1e-6 {
        return None;
    }
    let t = 0.5 * odd.atan2(even);
    Some([0, 1, 2].map(|q| t.cos() * e1[q] + t.sin() * e2[q]))
}

/// The weight of a point of the map: 1 where the interaction is weak, and falling where it is
/// large (2 kcal/mol: a half), so that the walls that no structure reaches do not rule the fit.
pub fn weight(energy: f64) -> f64 {
    1.0 / (1.0 + energy.abs() * Units::HARTREE_TO_KCAL_MOL / 2.0)
}

/// The ovoids of a map: what stays the same at every point.
struct Map<'a> {
    bias: AsymmetricEllipsoids,
    atoms: Vec<AtomId>,
    /// The coordinates of the model, with the inert atom behind it, for every point.
    places: Vec<Vec<f64>>,
    energies: &'a [f64],
    shape: Shape,
    caps: usize,
}

impl Map<'_> {
    /// The energy at place `k` of the free variables `v`: `ln eps`, the `ln` of the semi-axes, the
    /// distance, the angles.
    fn energy<T: Scalar>(&self, k: usize, v: &[T]) -> T {
        let n = self.shape.count();
        let eps = v[0].exp();
        let axes: Vec<T> = v[1..=n].iter().map(|x| x.exp()).collect();
        let mut constants = Vec::with_capacity(8 * self.caps);
        for _ in 0..self.caps {
            constants.push(eps);
            constants.extend(self.shape.axes().map(|a| axes[a]));
            constants.push(v[n + 1]);
        }
        let x: Vec<T> = self.places[k].iter().map(|&a| T::from_f64(a)).collect();
        self.bias
            .energy_at(&self.atoms, &x, &v[n + 2..], &constants)
    }

    fn cost(&self, v: &[f64]) -> f64 {
        (0..self.energies.len())
            .map(|k| {
                let e = self.energies[k];
                (weight(e) * (self.energy(k, v) - e)).powi(2)
            })
            .sum()
    }

    /// The weighted residuals' normal equations: `J^T J`, `-J^T r`, and the cost.
    fn normal(&self, v: &[f64]) -> (Mat<f64>, Col<f64>, f64) {
        let n = v.len();
        let mut a = Mat::<f64>::zeros(n, n);
        let mut b = Col::<f64>::zeros(n);
        let mut cost = 0.0;
        for (k, &e) in self.energies.iter().enumerate() {
            let (value, g) = eval_value_and_gradient(v, |x| self.energy(k, x));
            let w = weight(e);
            let r = w * (value - e);
            cost += r * r;
            for i in 0..n {
                b[i] -= r * w * g[i];
                for j in 0..n {
                    a[(i, j)] += w * w * g[i] * g[j];
                }
            }
        }
        (a, b, cost)
    }

    /// Levenberg-Marquardt from `v`.
    fn fit(&self, mut v: Vec<f64>) -> MoptResult<(Vec<f64>, f64, usize)> {
        let (mut a, mut b, mut cost) = self.normal(&v);
        let mut damping = 1e-2;
        let mut iterations = 0;
        while iterations < 200 {
            iterations += 1;
            let mut damped = a.clone();
            for i in 0..v.len() {
                damped[(i, i)] += damping * a[(i, i)].max(1e-14);
            }
            let step = &safe_inverse(&damped, 0.0)? * &b;
            let trial: Vec<f64> = v
                .iter()
                .enumerate()
                .map(|(i, x)| x + step[i].clamp(-0.4, 0.4))
                .collect();
            let n = self.shape.count();
            // A size of an ovoid stays between 0.5 and 15 Bohr.
            let sound = trial[1..=n].iter().all(|s| (-0.7..2.7).contains(s))
                && (-12.0..0.0).contains(&trial[0])
                && (0.0..15.0).contains(&trial[n + 1]);
            let new = if sound { self.cost(&trial) } else { f64::NAN };
            if new < cost {
                let done = cost - new < 1e-9 * cost;
                v = trial;
                (a, b, cost) = self.normal(&v);
                damping = (damping * 0.2_f64).max(1e-12);
                if done {
                    break;
                }
            } else {
                damping *= 6.0;
                if damping > 1e10 {
                    break;
                }
            }
        }
        Ok((v, cost, iterations))
    }
}

/// The ovoids on the bonds from `kept` to the model atoms of `model` (pairs of its atoms).
pub fn ellipsoids(bonds: &[[usize; 2]], ovoid: &Ovoid, off: &[usize]) -> Vec<Ellipsoid> {
    bonds
        .iter()
        .map(|&[kept, cap]| Ellipsoid {
            root: AtomId::new(kept),
            axis_atom: AtomId::new(cap),
            eps: ovoid.eps,
            sigma: ovoid.sigma,
            distance: ovoid.distance,
            off_targets: off.iter().map(|&a| AtomId::new(a)).collect(),
        })
        .collect()
}

/// Fit the ovoids of `shape` on the bonds `bonds` (the atom that stays, the model atom) of `model`
/// to the energies `energies` (Hartree) of the atom `inert` at `places` (Bohr). `extent` is the
/// distance of the middle of the substituents from the atom that stays, and their half width
/// (Bohr), where the fit starts.
#[allow(clippy::too_many_arguments)]
pub fn fit(
    model: &MolecularSystem,
    bonds: &[[usize; 2]],
    inert: Element,
    places: &[[f64; 3]],
    energies: &[f64],
    extent: (f64, f64),
    shape: Shape,
    variant: EllipsoidVariant,
) -> MoptResult<OvoidFit> {
    if places.len() != energies.len() || places.len() < 12 + bonds.len() {
        return Err(MoptError::config(format!(
            "sterics: {} points and {} energies are no map to fit {} ovoids to",
            places.len(),
            energies.len(),
            bonds.len()
        )));
    }
    let n = model.n_atoms();
    let mut elements = model.elements.clone();
    elements.push(inert);
    let x = model.coords_flat_bohr();
    let base = Ovoid {
        eps: 1e-3,
        sigma: [extent.1; 6],
        distance: extent.0,
    };
    // Only the inert atom feels them.
    let off: Vec<usize> = (0..n).collect();
    let map = Map {
        bias: AsymmetricEllipsoids::new(&elements, ellipsoids(bonds, &base, &off), variant),
        atoms: (0..=n).map(AtomId::new).collect(),
        places: places
            .iter()
            .map(|p| x.iter().copied().chain(*p).collect())
            .collect(),
        energies,
        shape,
        caps: bonds.len(),
    };
    let start = |depth: f64, size: f64, turn: f64| -> Vec<f64> {
        let mut v = vec![depth.ln()];
        v.extend(std::iter::repeat_n(size.ln(), shape.count()));
        v.push(extent.0);
        v.extend((0..bonds.len()).map(|_| turn));
        v
    };
    // The angles have several minima; so has the size against the depth.
    let turns: &[f64] = if shape == Shape::Ovoid {
        &[0.0, 0.8, 1.6, 2.4, 3.2, 4.0, 4.8, 5.6]
    } else {
        &[0.0]
    };
    let mut best: Option<(Vec<f64>, f64, usize)> = None;
    for &turn in turns {
        for size in [extent.1, 0.7 * extent.1] {
            // The semi-axes are a little unlike, so that the fit can leave the sphere.
            let mut v = start(1e-3, size, turn);
            for (i, x) in v.iter_mut().enumerate().take(shape.count() + 1).skip(1) {
                *x += 0.03 * (i as f64 * 1.7).sin();
            }
            let found = map.fit(v)?;
            if best.as_ref().is_none_or(|b| found.1 < b.1) {
                best = Some(found);
            }
        }
    }
    let (v, cost, iterations) = best.ok_or_else(|| MoptError::calc("sterics: no fit was found"))?;
    let k = shape.count();
    let weights: f64 = energies.iter().map(|e| weight(*e).powi(2)).sum();
    Ok(OvoidFit {
        ovoid: Ovoid {
            eps: v[0].exp(),
            sigma: shape.axes().map(|a| v[1 + a].exp()),
            distance: v[k + 1],
        },
        angles: v[k + 2..].to_vec(),
        energies: (0..energies.len()).map(|i| map.energy(i, &v)).collect(),
        error: (cost / weights).sqrt(),
        iterations,
    })
}

/// The middle and the half width of the substituents of `cuts` (Bohr), averages over them: the
/// distance of their centres along the bonds, and the root mean square distance of their atoms from
/// there with the size of a hydrogen atom.
pub fn extent(sys: &MolecularSystem, cuts: &[Cut]) -> (f64, f64) {
    let x = sys.coords_flat_bohr();
    let at = |a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
    let (mut d, mut w) = (0.0, 0.0);
    for c in cuts {
        let n = c.group.len() as f64;
        let m = [0, 1, 2].map(|k| c.group.iter().map(|&a| at(a)[k]).sum::<f64>() / n);
        let o = at(c.kept);
        d += (0..3).map(|k| (m[k] - o[k]).powi(2)).sum::<f64>().sqrt();
        w += (c
            .group
            .iter()
            .map(|&a| (0..3).map(|k| (at(a)[k] - m[k]).powi(2)).sum::<f64>())
            .sum::<f64>()
            / n)
            .sqrt()
            + 1.5;
    }
    let n = cuts.len().max(1) as f64;
    (d / n, w / n)
}

/// The `x >= 0` that are nearest to `rows x = y` in the sense of least squares: the best of the
/// solutions with some of the `N` left at zero.
pub fn strengths<const N: usize>(rows: &[[f64; N]], y: &[f64]) -> MoptResult<[f64; N]> {
    let scale: [f64; N] =
        std::array::from_fn(|k| rows.iter().map(|r| r[k] * r[k]).sum::<f64>().sqrt());
    let error = |x: &[f64; N]| -> f64 {
        rows.iter()
            .zip(y)
            .map(|(r, v)| (r.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() - v).powi(2))
            .sum()
    };
    let mut best = [0.0; N];
    for set in 1..1_usize << N {
        let used: Vec<usize> = (0..N).filter(|k| (set >> k) & 1 == 1).collect();
        if used.iter().any(|&k| scale[k] <= 0.0) || used.len() > rows.len() {
            continue;
        }
        let of = |r: &[f64; N], i: usize| r[used[i]] / scale[used[i]];
        let a = Mat::from_fn(used.len(), used.len(), |i, j| {
            rows.iter().map(|r| of(r, i) * of(r, j)).sum::<f64>()
        });
        let b = Col::from_fn(used.len(), |i| {
            rows.iter().zip(y).map(|(r, v)| of(r, i) * v).sum::<f64>()
        });
        let found = &safe_inverse(&a, 0.0)? * &b;
        if (0..used.len()).any(|i| found[i] < 0.0) {
            continue;
        }
        let mut x = [0.0; N];
        for (i, &k) in used.iter().enumerate() {
            x[k] = found[i] / scale[k];
        }
        if error(&x) < error(&best) {
            best = x;
        }
    }
    Ok(best)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::SpinCharge;

    /// The probes come from outside, nearer and nearer, and stay on the side of the metal.
    #[test]
    fn the_places_of_a_probe_run_from_far_to_near() {
        let a = Units::ANGSTROM_TO_BOHR;
        let e = |z: u8| Element::from_atomic_number(z).unwrap();
        // P(CH3)3 without its hydrogen atoms is enough.
        let flat = [
            [0.0, 0.0, 0.0],
            [1.63, 0.0, -0.82],
            [-0.815, 1.41, -0.82],
            [-0.815, -1.41, -0.82],
        ];
        let sys = MolecularSystem::from_flat_bohr(
            vec![e(15), e(6), e(6), e(6)],
            &Col::from_fn(12, |i| flat[i / 3][i % 3] * a),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        let cuts: Vec<Cut> = (1..4)
            .map(|k| Cut {
                kept: 0,
                first: k,
                group: vec![k],
            })
            .collect();
        let probe = Inert::named("CH4").unwrap();
        // The turned probe keeps its bonds.
        for i in 0..5 {
            let t = probe.turned(i);
            let r = (0..3).map(|k| (t[1][k] - t[0][k]).powi(2)).sum::<f64>();
            assert!((r.sqrt() - 1.09 * a).abs() < 1e-12);
        }
        let places = seen_from_metal(&sys, &cuts, 0, [0.0, 0.0, 1.0], &probe, 2.5 * a, 40);
        let rays = places.last().unwrap().ray + 1;
        assert!(
            rays > 15 && places.len() >= 4 * rays,
            "{rays} {}",
            places.len()
        );
        for pair in places.windows(2).filter(|p| p[0].ray == p[1].ray) {
            assert!(pair[1].closeness < pair[0].closeness);
        }
        let mean = places.iter().map(|p| p.atoms[0][2]).sum::<f64>() / places.len() as f64;
        assert!(mean > 0.0, "{mean}");
    }

    #[test]
    fn a_shape_is_found_with_its_strengths() {
        let rows = |shape: [f64; 2]| -> Vec<[f64; 3]> {
            let [k, f] = shape;
            (0..24)
                .map(|i| {
                    let t = f64::from(i) / 23.0;
                    let s = f64::from(i % 3) - 1.0;
                    [
                        -1.0 - k * t - 0.3 * f * s,
                        (-3.0 * t + f * s).exp() / k,
                        0.0,
                    ]
                })
                .collect()
        };
        let y: Vec<f64> = rows([1.4, 1.7])
            .iter()
            .map(|r| 2.0 * r[0] + 0.7 * r[1])
            .collect();
        // The far half tells the attraction, the near half the repulsion: a wrong total at the far places
        // does not touch the attraction.
        let part: Vec<Option<f64>> = rows([1.4, 1.7])
            .iter()
            .enumerate()
            .map(|(i, r)| (i >= 12).then_some(2.0 * r[0]))
            .collect();
        let near: Vec<bool> = (0..24).map(|i| i < 12).collect();
        let wanted = Wanted {
            missing: &y,
            weights: &[1.0; 24],
            dispersion: &part,
            near: &near,
        };
        let free = with_shape(&rows, &wanted, [None, None]).unwrap();
        assert!((free.shape[0] - 1.4).abs() < 0.05, "{free:?}");
        assert!((free.shape[1] - 1.7).abs() < 0.05, "{free:?}");
        assert!((free.strengths[0] - 2.0).abs() < 0.1, "{free:?}");
        let fixed = with_shape(&rows, &wanted, [Some(1.0), Some(1.0)]).unwrap();
        assert_eq!(fixed.shape, [1.0, 1.0]);
        assert!(fixed.error > 100.0 * free.error);
        let more: Vec<f64> = y.iter().map(|v| v + 0.5).collect();
        let pushed = with_shape(
            &rows,
            &Wanted {
                missing: &more,
                ..wanted
            },
            [Some(1.4), Some(1.7)],
        )
        .unwrap();
        assert!((pushed.strengths[0] - 2.0).abs() < 1e-9, "{pushed:?}");
        assert!(pushed.strengths[1] > 0.7, "{pushed:?}");
        let none = [None; 24];
        let blind = Wanted {
            dispersion: &none,
            ..wanted
        };
        assert!(with_shape(&rows, &blind, [None, None]).is_err());
    }

    #[test]
    fn the_centre_of_a_bent_substituent_lies_off_its_bond() {
        let x = [
            [1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 1.5, 0.0],
            [5.0, 0.0, 3.0],
        ];
        let [along, off] = centre_of_group(&|a| x[a], 0, 1, &[1, 2, 3]);
        assert!((along - 3.0).abs() < 1e-12, "{along}");
        assert!((off - 1.25_f64.sqrt()).abs() < 1e-12, "{off}");
        assert!(centre_of_group(&|a| x[a], 0, 1, &[1])[1] < 1e-12);
    }

    #[test]
    fn the_wide_side_of_a_ring_lies_in_its_plane() {
        // A bond along z and a ring in the plane of z and (1, 1, 0).
        let s = 0.5_f64.sqrt();
        let x = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.8],
            [1.2 * s, 1.2 * s, 2.5],
            [-1.2 * s, -1.2 * s, 2.5],
            [0.0, 0.0, 4.6],
        ];
        let side = wide_side(&|a| x[a], 0, 1, &[1, 2, 3, 4]).unwrap();
        assert!((side[0] - side[1]).abs() < 1e-12 && side[2].abs() < 1e-12);
        assert!((side[0].abs() - s).abs() < 1e-12, "{side:?}");
        assert!(wide_side(&|a| x[a], 0, 1, &[1, 4]).is_none());
    }

    /// The constants of ovoids come back from the map they make.
    #[test]
    fn strengths_are_found_and_never_negative() {
        let rows = [
            [-1.0, 2.0, 0.0],
            [-2.0, 0.5, 0.0],
            [-1.5, 1.0, -3.0],
            [-0.3, 0.2, 0.0],
        ];
        let of = |x: [f64; 3]| -> Vec<f64> {
            rows.iter()
                .map(|r| r[0] * x[0] + r[1] * x[1] + r[2] * x[2])
                .collect()
        };
        let x = strengths(&rows, &of([1.2, 0.4, 2.0])).unwrap();
        for (a, b) in x.iter().zip([1.2, 0.4, 2.0]) {
            assert!((a - b).abs() < 1e-9, "{x:?}");
        }
        let x = strengths(&rows, &of([1.2, -0.4, 2.0])).unwrap();
        assert!(x[1] == 0.0 && x[0] > 0.0 && x[2] > 0.0, "{x:?}");
    }

    #[test]
    fn the_constants_of_a_map_are_found_again() {
        let a = Units::ANGSTROM_TO_BOHR;
        let e = |z: u8| Element::from_atomic_number(z).unwrap();
        let flat = [
            [0.0, 0.0, 0.0],
            [1.2, 0.0, -0.76],
            [-0.6, 1.04, -0.76],
            [-0.6, -1.04, -0.76],
        ];
        let model = MolecularSystem::from_flat_bohr(
            vec![e(15), e(1), e(1), e(1)],
            &Col::from_fn(12, |i| flat[i / 3][i % 3] * a),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        let bonds = [[0, 1], [0, 2], [0, 3]];
        let truth = Ovoid {
            eps: 2e-3,
            sigma: [3.0, 2.6, 2.2, 2.4, 3.4, 2.5],
            distance: 3.6,
        };
        let angles = [0.4, 0.5, 0.45];
        let inert = e(18);
        let mut places = Vec::new();
        for i in 0..160 {
            let z = 0.6 - 1.6 * (i as f64 + 0.5) / 160.0;
            let s = (1.0 - z * z).sqrt();
            let p = 2.399963 * i as f64;
            for r in [10.0, 11.0, 12.5] {
                places.push([r * s * p.cos(), r * s * p.sin(), r * z]);
            }
        }
        let mut elements = model.elements.clone();
        elements.push(inert);
        let bias = AsymmetricEllipsoids::new(
            &elements,
            ellipsoids(&bonds, &truth, &[0, 1, 2, 3]),
            EllipsoidVariant::Uff,
        );
        let atoms: Vec<AtomId> = (0..5).map(AtomId::new).collect();
        let constants: Vec<f64> = bonds
            .iter()
            .flat_map(|_| {
                std::iter::once(truth.eps)
                    .chain(truth.sigma)
                    .chain(std::iter::once(truth.distance))
            })
            .collect();
        let x = model.coords_flat_bohr();
        let energies: Vec<f64> = places
            .iter()
            .map(|p| {
                let all: Vec<f64> = x.iter().copied().chain(*p).collect();
                bias.energy_at(&atoms, &all, &angles, &constants)
            })
            .collect();
        let of = |shape| {
            fit(
                &model,
                &bonds,
                inert,
                &places,
                &energies,
                (3.2, 2.8),
                shape,
                EllipsoidVariant::Uff,
            )
            .unwrap()
        };
        let ovoid = of(Shape::Ovoid);
        let kcal = Units::HARTREE_TO_KCAL_MOL;
        // The same surface (the axes may come back turned by a quarter); fewer axes do worse.
        assert!(ovoid.error * kcal < 1e-3, "{}", ovoid.error * kcal);
        assert!((ovoid.ovoid.distance - truth.distance).abs() < 0.05);
        let (sphere, spheroid) = (of(Shape::Sphere), of(Shape::Spheroid));
        assert!(ovoid.error < spheroid.error && spheroid.error <= sphere.error * 1.0001);
    }
}
