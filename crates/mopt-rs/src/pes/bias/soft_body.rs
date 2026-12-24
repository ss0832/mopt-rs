//! The bulk of a substituent as a soft body on the axis of a bond (`-softbody`).
//!
//! A model ligand has one atom in the place of a whole substituent ([`crate::pes::native::gxtb::caps`]).
//! What that atom lacks is the volume of the substituent, and a body gives it back with four
//! strengths, none of them negative:
//!
//! - `attraction` `q`: the dispersion, in carbon atoms: `-q sqrt(C6_C C6_a) / r^6` with every atom `a`
//!   outside its ligand (`C6` of the free atoms, [`free_atom_c6`]), and with `q q'` between the bodies
//!   of two ligands. It is damped to zero at short distance as in D3 (zero damping, Grimme et al.,
//!   J. Chem. Phys. 2010, 132, 154104): `1 / (1 + 6 (r / (c R))^-14)`, `R` the van der Waals distance of
//!   UFF of the two atoms;
//! - `repulsion` `A`: `A exp(-(r - R_a) / rho)`, `R_a` half the van der Waals distance of UFF;
//! - `agostic` `G`: the C-H bonds of the substituent that a metal with a vacant site binds,
//!   `-G v (1 - prod_i (1 - g_i))`, `g_i = 1 / (1 + exp((r_i - r0) / s))` over the bodies near a metal atom
//!   that is named for it: one site takes one bond, however many are near. `v` falls smoothly from one to
//!   zero as the coordination number of the metal goes from three to four (the square of a d8 metal
//!   is full). With different `G` it is their mean, weighted by `g_i`;
//! - `crowding` `b`: two ligands side by side press on each other and are strained,
//!   `b b' exp(-(r - r1) / t)` between the bodies of two ligands.
//!
//! `r` is counted from the centre of the body, `distance` from the root of the bond along it.
//!
//! The body is an ellipsoid with the volume of a sphere of radius [`RADIUS`] `R0`. `ratio` `k` is its
//! semi-axis along the bond over the mean one across it, `flat` `f` the ratio of the two across it:
//! `a = R0 k^(2/3)`, `b1 = R0 k^(-1/3) f^(1/2)` on the wide side, `b2 = R0 k^(-1/3) f^(-1/2)` on the thin one
//! (a phenyl group is long and thin). One shape serves both terms, `n` the direction from its centre:
//!
//! - the repulsion (and the crowding) counts `r` from its surface, `r - (s(n) - R0)` with
//!   `s = (sum_i n_i^2 / a_i^2)^(-1/2)`;
//! - the attraction is that of dispersion centres spread evenly in it. The mean of `|r - s|^-6` over an
//!   ellipsoid is to second order `r^-6 (1 + z + sum_i a_i^2 / r^2)`,
//!   `z = 24 / (5 r^2) sum_i a_i^2 (n_i^2 - 1/3)`. The part without a direction belongs to the strength `q`;
//!   `z` multiplies the attraction as `z + (1 + z^2)^(1/2)`, which is `1 + z` to this order and never
//!   negative.
//!
//! With `k = f = 1` both are those of a sphere. A model atom does not say how its substituent is turned
//! about the bond. The energy of a flat body is therefore the free energy of that turn,
//! `-k_B T ln <exp(-E / k_B T)>` over [`TURNS`] even angles at [`TEMPERATURE`]: the body turns its
//! face to where there is room, without a choice between directions and with nothing to relax inside.
//! The energy is smooth in the positions and in the seven constants, and all its derivatives are
//! exact. Between two bodies, both count as turned evenly (`f = 1`). Both attractions are
//! bounded: no ligand turns over to put a body onto a metal atom.
//!
//! The common constants come from g-xTB energies of small complexes of nine phosphines, not from
//! reactions: [`AGOSTIC_DECAY`] and [`AGOSTIC_RADIUS`] from RhCl(CO)L with the ligand tilted towards
//! the vacant site and away from it, [`DAMPING`] from the probes, [`CROWDING_DECAY`] from cis-PdCl2L2
//! with the ligands moved together, and `FULL` from which complexes show the attraction. Of the
//! values within 5 % of the least error (each complex predicted without itself) the one that gives
//! the smoothest energy is taken. The results depend little on [`DECAY`] and the distance of the
//! centre; [`CROWDING_RADIUS`] only sets the unit of the strength.
//! Krypton and methane moved from far to near towards 14 phosphines give the same [`DAMPING`], [`DECAY`],
//! [`RADIUS`] and distance as the best. How the strengths of a ligand are
//! found is described in `docs/source/model_ligands.md`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use super::engine::{lift, norm, Clock, Geom, GeometricBias};
use crate::domain::{AtomId, Element, MolecularSystem, Units};
use crate::math::ad::Scalar;
use crate::parameters::forcefield::uff_vdw_distance_bohr;
use crate::parameters::model_hessian::covalent_radius_2009_bohr;
use crate::pes::dispersion::d3::free_atom_c6;
use crate::pes::term::{Frame, History};

/// The scale `c` of the van der Waals distances in the damping of the attraction.
pub const DAMPING: f64 = 0.8;
/// The decay length `rho` of the repulsion (Bohr; 0.65 Angstrom).
pub const DECAY: f64 = 0.65 * Units::ANGSTROM_TO_BOHR;
/// The decay length `s` of the attraction to a vacant site (Bohr; 0.15 Angstrom).
pub const AGOSTIC_DECAY: f64 = 0.15 * Units::ANGSTROM_TO_BOHR;
/// The distance `r0` at which that attraction is half its strength (Bohr; 3.7 Angstrom).
pub const AGOSTIC_RADIUS: f64 = 3.7 * Units::ANGSTROM_TO_BOHR;
/// The decay length `t` of the repulsion between two ligands (Bohr; 1.2 Angstrom).
pub const CROWDING_DECAY: f64 = 1.2 * Units::ANGSTROM_TO_BOHR;
/// The distance `r1` at which that repulsion is `b b'` (Bohr; 4 Angstrom).
pub const CROWDING_RADIUS: f64 = 4.0 * Units::ANGSTROM_TO_BOHR;
/// The radius `R0` of the sphere that has the volume of a body (Bohr; 2 Angstrom).
pub const RADIUS: f64 = 2.0 * Units::ANGSTROM_TO_BOHR;
/// The temperature of the free energy of the turn of a flat body about its bond (K).
pub const TEMPERATURE: f64 = 298.15;
/// The angles over half a turn (the other half is the same) that it is the mean of.
pub const TURNS: usize = 16;
/// The coordination number from which on a metal has no vacant site (3.5 to 4 describe the complexes
/// alike, 3 and 5 clearly worse). It holds for
/// the square planar complexes of d8 metals, not for an octahedral d6 or a d10 metal (such a metal
/// is not to be named).
const FULL: f64 = 4.0;
/// Steepness of the count of neighbours and the scale of the covalent radii in it (those of D3).
const COUNT: (f64, f64) = (16.0, 4.0 / 3.0);

/// The constants of a body.
const N: usize = 7;

/// One body.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftBody {
    /// The atom that stays in the model (P of a phosphine).
    pub root: AtomId,
    /// The model atom: the axis runs from the root through it.
    pub axis_atom: AtomId,
    /// Attraction, in carbon atoms.
    pub attraction: f64,
    /// Repulsion at the van der Waals radius of an atom (Hartree).
    pub repulsion: f64,
    /// Attraction to a metal with a vacant site, where it is full (Hartree).
    pub agostic: f64,
    /// The square root of the repulsion between two such bodies of two ligands at
    /// [`CROWDING_RADIUS`] (Hartree^(1/2)).
    pub crowding: f64,
    /// Distance of the centre from the root (Bohr).
    pub distance: f64,
    /// The semi-axis along the bond over the (geometric) mean of those across it.
    pub ratio: f64,
    /// The wide semi-axis across the bond over the thin one (1: round about the bond).
    pub flat: f64,
    /// The direction of the wide side where it is known: the body then does not turn. It is a
    /// direction in space, for a structure that does not move.
    pub face: Option<[f64; 3]>,
    /// Further atoms that do not feel it (the rest of the ligand).
    pub off_targets: Vec<AtomId>,
    /// The metal atoms that may have a vacant site.
    pub metals: Vec<AtomId>,
}

/// An atom that feels a body.
#[derive(Debug, Clone, Copy)]
struct Target {
    atom: AtomId,
    /// `sqrt(C6_C C6_a)`.
    c6: f64,
    radius: f64,
}

/// A metal atom that may have a vacant site, with what counts its neighbours.
#[derive(Debug, Clone)]
struct Site {
    metal: AtomId,
    /// The bodies that name it.
    bodies: Vec<usize>,
    /// Every other atom and the distance of a bond to it.
    others: Vec<(AtomId, f64)>,
}

/// The bodies of one option.
#[derive(Debug, Clone)]
pub struct SoftBodies {
    /// The bodies.
    pub bodies: Vec<SoftBody>,
    targets: Vec<Vec<Target>>,
    sites: Vec<Site>,
    n_atoms: usize,
}

impl SoftBodies {
    /// The bodies `bodies` in a system of `elements`.
    pub fn new(elements: &[Element], bodies: Vec<SoftBody>) -> Self {
        let carbon = free_atom_c6(Element::C);
        let atoms = || (0..elements.len()).map(AtomId::new);
        let targets = bodies
            .iter()
            .map(|b| {
                atoms()
                    .filter(|a| *a != b.root && *a != b.axis_atom && !b.off_targets.contains(a))
                    .map(|a| {
                        let el = elements[a.index()];
                        Target {
                            atom: a,
                            c6: (carbon * free_atom_c6(el)).sqrt(),
                            radius: uff_vdw_distance_bohr(el) / 2.0,
                        }
                    })
                    .collect()
            })
            .collect();
        let mut sites: Vec<Site> = Vec::new();
        for (i, b) in bodies.iter().enumerate() {
            for &m in b.metals.iter().filter(|m| m.index() < elements.len()) {
                if let Some(known) = sites.iter_mut().find(|s| s.metal == m) {
                    known.bodies.push(i);
                    continue;
                }
                let others = atoms()
                    .filter(|a| *a != m)
                    .map(|a| {
                        let bond = covalent_radius_2009_bohr(elements[m.index()])
                            + covalent_radius_2009_bohr(elements[a.index()]);
                        (a, COUNT.1 * bond)
                    })
                    .collect();
                sites.push(Site {
                    metal: m,
                    bodies: vec![i],
                    others,
                });
            }
        }
        Self {
            bodies,
            targets,
            sites,
            n_atoms: elements.len(),
        }
    }

    /// The energy of `sys` without a cell (Hartree).
    pub fn value(&self, sys: &MolecularSystem) -> f64 {
        let x: Vec<f64> = sys.coords_flat_bohr().iter().copied().collect();
        let atoms = GeometricBias::atoms(self);
        self.energy(&Geom::new(&atoms, &x, &x, None), Clock::at_iteration(0))
    }

    /// The part of a vacant site that `site` has.
    fn vacancy<T: Scalar>(g: &Geom<'_, T>, site: &Site) -> T {
        let one = T::one();
        let mut count = T::zero();
        for &(a, bond) in &site.others {
            let r = norm(g.d(a, site.metal));
            count += one / (one + (T::from_f64(-COUNT.0) * (T::from_f64(bond) / r - one)).exp());
        }
        let t = count - T::from_f64(FULL - 1.0);
        if t.val() <= 0.0 {
            return one;
        }
        if t.val() >= 1.0 {
            return T::zero();
        }
        // The step of fifth order: its first and second derivatives vanish at both ends.
        one - t * t * t * (T::from_f64(10.0) + t * (T::from_f64(6.0) * t - T::from_f64(15.0)))
    }

    /// What the shape of a body of the ratio `k` and the flatness `f` does at the distance whose
    /// square is `r2`, in the direction with the squared cosines `c2` to the bond and `w2` to
    /// the wide side: how far its surface is outside the sphere, and `z` of the attraction (see the
    /// module documentation).
    fn shape<T: Scalar>(k: T, f: T, r2: T, c2: T, w2: T) -> (T, T) {
        let k2 = k * k;
        let a = T::from_f64(RADIUS) * k2.cbrt();
        let a2 = a * a;
        let (wide, thin) = (a2 / k2 * f, a2 / k2 / f);
        let t2 = T::one() - c2 - w2;
        let surface = T::one() / (c2 / a2 + w2 / wide + t2 / thin).sqrt() - T::from_f64(RADIUS);
        let third = T::from_f64(1.0 / 3.0);
        let z = T::from_f64(24.0 / 5.0)
            * (a2 * (c2 - third) + wide * (w2 - third) + thin * (t2 - third))
            / r2;
        (surface, z)
    }

    /// The same for a body that is round about its bond `u`, in the direction `d`.
    fn round<T: Scalar>(k: T, d: [T; 3], r2: T, u: [T; 3]) -> (T, T) {
        let along = T::dot3(d, u);
        Self::shape(k, T::one(), r2, along * along / r2, T::zero())
    }

    /// Two directions across the bond `u` of the body `b`, from which its turn is counted. Where the
    /// turn is averaged the choice does not matter; that of another atom of its ligand moves with
    /// the molecule.
    fn across<T: Scalar>(&self, g: &Geom<'_, T>, i: usize, u: [T; 3]) -> [[T; 3]; 2] {
        let b = &self.bodies[i];
        let without = |w: [T; 3]| -> [T; 3] {
            let part = T::dot3(w, u);
            std::array::from_fn(|q| w[q] - part * u[q])
        };
        let first = b.face.map(|w| without(w.map(T::from_f64))).or_else(|| {
            // The turns are counted from an atom, so that the sum over them does not see how the
            // whole system is turned.
            b.off_targets
                .iter()
                .copied()
                .chain(self.targets[i].iter().map(|t| t.atom))
                .filter(|a| *a != b.root && *a != b.axis_atom)
                .map(|a| {
                    let w = g.d(a, b.root);
                    let r = norm(w);
                    without(w.map(|x| x / r))
                })
                .find(|w| T::dot3(*w, *w).val() > 0.1)
        });
        let first = first.unwrap_or_else(|| {
            let mut least = 0;
            for q in 1..3 {
                if u[q].val().abs() < u[least].val().abs() {
                    least = q;
                }
            }
            without(std::array::from_fn(|q| {
                T::from_f64(if q == least { 1.0 } else { 0.0 })
            }))
        });
        let r = norm(first);
        let first = first.map(|x| x / r);
        [first, T::cross3(u, first)]
    }

    /// The energy of the atoms around body `i`, with its constants `own`, its bond `u` and its
    /// centre `c` relative to its root.
    fn around<T: Scalar>(&self, g: &Geom<'_, T>, i: usize, own: &[T], u: [T; 3], c: [T; 3]) -> T {
        let b = &self.bodies[i];
        let carbon = uff_vdw_distance_bohr(Element::C) / 2.0;
        let one = T::one();
        let (k, f) = (own[5], own[6]);
        // Of every atom: the squared distance and the strengths of both terms.
        let near = self.targets[i].iter().map(|t| {
            let d = g.d(t.atom, b.root);
            let d: [T; 3] = std::array::from_fn(|q| d[q] - c[q]);
            let r2 = T::dot3(d, d);
            let pull =
                own[0] * T::from_f64(t.c6) * Self::attraction(r2, DAMPING * (carbon + t.radius));
            (d, r2, pull, T::from_f64(t.radius))
        });
        let meets = |r2: T, pull: T, radius: T, (surface, z): (T, T)| -> T {
            let gap = r2.sqrt() - surface - radius;
            pull * Self::directed(z) + own[1] * (-gap / T::from_f64(DECAY)).exp()
        };
        // Round about the bond: every turn is the same (and the derivatives with respect to the
        // flatness are zero).
        if f.val() == 1.0 {
            return near.fold(T::zero(), |sum, (d, r2, pull, radius)| {
                sum + meets(r2, pull, radius, Self::round(k, d, r2, u))
            });
        }
        let [e1, e2] = self.across(g, i, u);
        let turns = if b.face.is_some() { 1 } else { TURNS };
        let mut energies = vec![T::zero(); turns];
        let half = T::from_f64(0.5);
        for (d, r2, pull, radius) in near {
            let along = T::dot3(d, u);
            let c2 = along * along / r2;
            let (p, q) = (T::dot3(d, e1), T::dot3(d, e2));
            let (even, odd) = (half * (p * p - q * q) / r2, p * q / r2);
            for (m, e) in energies.iter_mut().enumerate() {
                let t = std::f64::consts::TAU * m as f64 / turns as f64;
                let w2 =
                    half * (one - c2) + even * T::from_f64(t.cos()) + odd * T::from_f64(t.sin());
                *e += meets(r2, pull, radius, Self::shape(k, f, r2, c2, w2));
            }
        }
        if let [only] = energies[..] {
            return only;
        }
        let heat = TEMPERATURE * Units::BOLTZMANN_HARTREE_PER_K;
        let least = energies
            .iter()
            .map(|e| e.val())
            .fold(f64::INFINITY, f64::min);
        let mut sum = T::zero();
        for e in &energies {
            sum += ((T::from_f64(least) - *e) / T::from_f64(heat)).exp();
        }
        T::from_f64(least) - T::from_f64(heat) * (sum / T::from_f64(turns as f64)).ln()
    }

    /// `1 + z` to first order, and positive.
    fn directed<T: Scalar>(z: T) -> T {
        z + (T::one() + z * z).sqrt()
    }

    /// `-1 / r^6 / (1 + 6 (r / d)^-14)` for the squared distance `r2`, written without a pole.
    fn attraction<T: Scalar>(r2: T, d: f64) -> T {
        let r4 = r2 * r2;
        let r8 = r4 * r4;
        T::from_f64(-1.0) * r8 / (r8 * r4 * r2 + T::from_f64(6.0 * d.powi(14)))
    }
}

impl GeometricBias for SoftBodies {
    fn name(&self) -> &str {
        "soft_body"
    }

    fn atoms(&self) -> Vec<AtomId> {
        // Every atom of the structure feels the bodies. Atoms that are named but not there are
        // listed too, so that they are refused.
        let mut all: Vec<AtomId> = (0..self.n_atoms).map(AtomId::new).collect();
        for b in &self.bodies {
            let named = b.off_targets.iter().chain(&b.metals).copied();
            for a in [b.root, b.axis_atom].into_iter().chain(named) {
                if a.index() >= self.n_atoms && !all.contains(&a) {
                    all.push(a);
                }
            }
        }
        all
    }

    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, clock: Clock) -> T {
        self.energy_with(g, clock, &lift(&self.constants(clock)))
    }

    /// Of every body the attraction, the repulsion, the agostic attraction, the crowding, the
    /// distance, the ratio of the axes and the flatness.
    fn constants(&self, _clock: Clock) -> Vec<f64> {
        self.bodies
            .iter()
            .flat_map(|b| {
                [
                    b.attraction,
                    b.repulsion,
                    b.agostic,
                    b.crowding,
                    b.distance,
                    b.ratio,
                    b.flat,
                ]
            })
            .collect()
    }

    fn energy_with<T: Scalar>(&self, g: &Geom<'_, T>, _clock: Clock, k: &[T]) -> T {
        // The direction of every bond, and the centre of the body relative to its root.
        let axes: Vec<[T; 3]> = self
            .bodies
            .iter()
            .map(|b| {
                let u = g.d(b.axis_atom, b.root);
                let r = norm(u);
                u.map(|x| x / r)
            })
            .collect();
        let centres: Vec<[T; 3]> = axes
            .iter()
            .zip(k.chunks_exact(N))
            .map(|(u, own)| u.map(|x| x * own[4]))
            .collect();
        let mut energy = T::zero();
        let carbon = uff_vdw_distance_bohr(Element::C) / 2.0;
        for (i, own) in k.chunks_exact(N).enumerate() {
            energy += self.around(g, i, own, axes[i], centres[i]);
        }
        for site in &self.sites {
            // The part of the site that is taken, and the sums of g and of G g.
            let (mut taken, mut sum, mut strength) = (T::zero(), T::zero(), T::zero());
            for &i in &site.bodies {
                let d = g.d(site.metal, self.bodies[i].root);
                let d: [T; 3] = std::array::from_fn(|q| d[q] - centres[i][q]);
                let far = (norm(d) - T::from_f64(AGOSTIC_RADIUS)) / T::from_f64(AGOSTIC_DECAY);
                // Below exp(-60) nothing is left of it.
                if far.val() > 60.0 {
                    continue;
                }
                let near = T::one() / (T::one() + far.exp());
                taken += near - taken * near;
                sum += near;
                strength += k[N * i + 2] * near;
            }
            if sum.val() > 0.0 {
                energy -= Self::vacancy(g, site) * strength * taken / sum;
            }
        }
        let c6 = T::from_f64(free_atom_c6(Element::C));
        for i in 0..self.bodies.len() {
            for j in i + 1..self.bodies.len() {
                let (a, b) = (&self.bodies[i], &self.bodies[j]);
                if a.root == b.root || a.off_targets.contains(&b.root) {
                    continue;
                }
                let d = g.d(b.root, a.root);
                let d: [T; 3] = std::array::from_fn(|q| d[q] + centres[j][q] - centres[i][q]);
                let r2 = T::dot3(d, d);
                // The spreads of both bodies add up, and so do their surfaces.
                let (own, other) = (
                    Self::round(k[N * i + 5], d, r2, axes[i]),
                    Self::round(k[N * j + 5], d, r2, axes[j]),
                );
                energy += k[N * i]
                    * k[N * j]
                    * c6
                    * Self::attraction(r2, DAMPING * 2.0 * carbon)
                    * Self::directed(own.1 + other.1);
                let gap = r2.sqrt() - own.0 - other.0 - T::from_f64(CROWDING_RADIUS);
                energy += k[N * i + 3] * k[N * j + 3] * (-gap / T::from_f64(CROWDING_DECAY)).exp();
            }
        }
        energy
    }

    /// Distances from points on bonds.
    fn frame(&self) -> Frame {
        Frame::Invariant
    }

    fn history(&self) -> History {
        History::Static
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{Angstrom, SpinCharge};

    fn el(symbol: &str) -> Element {
        Element::parse_token(symbol).unwrap()
    }

    /// HP=, a metal with `others` around it, and the body of the bond P-H.
    fn energy(body: &SoftBody, others: &[(Element, [f64; 3])]) -> f64 {
        let mut elements = vec![el("P"), Element::H, el("Rh")];
        let mut x = vec![[0.0, 0.0, 0.0], [0.5, 1.3, 0.0], [2.3, 0.0, 0.0]];
        for (e, p) in others {
            elements.push(*e);
            x.push(*p);
        }
        let sys = MolecularSystem::new(
            elements.clone(),
            &crate::domain::positions::<Angstrom>(&x),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        SoftBodies::new(&elements, vec![body.clone()]).value(&sys)
    }

    fn body() -> SoftBody {
        SoftBody {
            root: AtomId::new(0),
            axis_atom: AtomId::new(1),
            attraction: 0.0,
            repulsion: 0.0,
            agostic: 0.0,
            crowding: 0.0,
            distance: 2.5 * Units::ANGSTROM_TO_BOHR,
            ratio: 1.0,
            flat: 1.0,
            face: None,
            off_targets: Vec::new(),
            metals: vec![AtomId::new(2)],
        }
    }

    #[test]
    fn the_strengths_are_linear_and_have_their_signs() {
        let e = |q: f64, a: f64, g: f64| {
            energy(
                &SoftBody {
                    attraction: q,
                    repulsion: a,
                    agostic: g,
                    ..body()
                },
                &[],
            )
        };
        assert!(e(1.0, 0.0, 0.0) < 0.0 && e(0.0, 0.01, 0.0) > 0.0 && e(0.0, 0.0, 0.01) < 0.0);
        let sum = 2.0 * e(1.0, 0.0, 0.0) + 3.0 * e(0.0, 0.01, 0.0) + e(0.0, 0.0, 0.01);
        assert!((e(2.0, 0.03, 0.01) - sum).abs() < 1e-14);
    }

    /// The mean of `|R - s|^-6` over an ellipsoid far away, and the distance from its surface.
    #[test]
    fn an_ellipsoid_is_longer_along_its_bond() {
        let (k, r) = (1.5_f64, 40.0_f64);
        let (a, b) = (RADIUS * k.powf(2.0 / 3.0), RADIUS * k.powf(-1.0 / 3.0));
        let u = [0.0, 0.0, 1.0];
        let along = SoftBodies::round(k, [0.0, 0.0, r], r * r, u);
        let across = SoftBodies::round(k, [r, 0.0, 0.0], r * r, u);
        assert!((along.0 - (a - RADIUS)).abs() < 1e-12);
        assert!((across.0 - (b - RADIUS)).abs() < 1e-12);
        // The mean over the volume on a grid.
        let (mut sums, mut n) = ([0.0; 2], 0.0);
        let m = 60;
        for i in 0..m {
            for j in 0..m {
                for l in 0..m {
                    let p = [i, j, l].map(|q| (2.0 * f64::from(q) + 1.0) / f64::from(m) - 1.0);
                    if p.iter().map(|v| v * v).sum::<f64>() > 1.0 {
                        continue;
                    }
                    let s = [b * p[0], b * p[1], a * p[2]];
                    let inverse = |e: [f64; 3]| {
                        (0..3).map(|q| (e[q] - s[q]).powi(2)).sum::<f64>().powi(-3) * r.powi(6)
                    };
                    sums[0] += inverse([0.0, 0.0, r]);
                    sums[1] += inverse([r, 0.0, 0.0]);
                    n += 1.0;
                }
            }
        }
        let want = (sums[0] - sums[1]) / n;
        assert!(((along.1 - across.1) / want - 1.0).abs() < 0.05, "{want}");
        let sphere = SoftBodies::round(1.0, [1.0, 2.0, 3.0], 14.0, u);
        assert!(sphere.0.abs() < 1e-14 && sphere.1.abs() < 1e-14);
    }

    /// A flat body with a known face, and one that turns: its free energy lies between the least
    /// energy of a turn and the mean, does not depend on where the turn is counted from, and goes over
    /// into that of a round body.
    #[test]
    fn a_flat_body_turns_its_face_to_where_there_is_room() {
        let atoms = [(el("Cl"), [1.6, 3.4, 1.9]), (Element::C, [-2.2, 3.6, 1.0])];
        let flat = SoftBody {
            attraction: 4.0,
            repulsion: 0.02,
            ratio: 2.2,
            flat: 1.6,
            ..body()
        };
        let of = |face: Option<[f64; 3]>, f: f64| {
            energy(
                &SoftBody {
                    face,
                    flat: f,
                    metals: Vec::new(),
                    ..flat.clone()
                },
                &atoms,
            )
        };
        let u = [0.5, 1.3, 0.0].map(|x: f64| x / 0.5_f64.hypot(1.3));
        let (e1, e2) = ([-u[1], u[0], 0.0], [0.0, 0.0, 1.0]);
        let all: Vec<f64> = (0..180)
            .map(|i| {
                let t = f64::from(i).to_radians();
                let face = std::array::from_fn(|q| t.cos() * e1[q] + t.sin() * e2[q]);
                of(Some(face), 1.6)
            })
            .collect();
        let least = all.iter().copied().fold(f64::INFINITY, f64::min);
        let mean = all.iter().sum::<f64>() / 180.0;
        assert!(mean - least > 1e-3, "{mean} {least}");
        let turned = of(None, 1.6);
        assert!(turned > least && turned < mean, "{least} {turned} {mean}");
        let heat = TEMPERATURE * Units::BOLTZMANN_HARTREE_PER_K;
        let want = least
            - heat * (all.iter().map(|e| ((least - e) / heat).exp()).sum::<f64>() / 180.0).ln();
        assert!((turned - want).abs() < 1e-6, "{turned} {want}");
        let round = of(None, 1.0);
        assert!((of(None, 1.0 + 1e-7) - round).abs() < 1e-9);
    }

    /// Three bodies near one vacant site get what one gets.
    #[test]
    fn a_vacant_site_takes_one_bond() {
        let elements = [el("P"), Element::H, Element::H, Element::H, el("Rh")];
        let x = [
            [0.0, 0.0, 0.0],
            [0.0, 1.4, 0.0],
            [0.0, -0.7, 1.2],
            [0.0, -0.7, -1.2],
            [1.5, 0.0, 0.0],
        ];
        let sys = MolecularSystem::new(
            elements.to_vec(),
            &crate::domain::positions::<Angstrom>(&x),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        let bodies = |n: usize| {
            (1..=n)
                .map(|i| SoftBody {
                    axis_atom: AtomId::new(i),
                    agostic: 0.02,
                    metals: vec![AtomId::new(4)],
                    ..body()
                })
                .collect::<Vec<_>>()
        };
        for n in [1, 3] {
            let e = SoftBodies::new(&elements, bodies(n)).value(&sys);
            assert!((-0.02..-0.0197).contains(&e), "{n}: {e}");
        }
    }

    /// A body on a metal atom, where a pole or an exponential would be a hole of hundreds of kcal/mol.
    #[test]
    fn the_attractions_have_no_hole_at_short_distance() {
        let only = SoftBody {
            attraction: 8.0,
            agostic: 0.02,
            ..body()
        };
        let at = |r: f64| {
            let elements = [el("P"), Element::H, el("Rh")];
            let x = [[0.0; 3], [1.4, 0.0, 0.0], [2.5 + r, 0.0, 0.0]];
            let sys = MolecularSystem::new(
                elements.to_vec(),
                &crate::domain::positions::<Angstrom>(&x),
                SpinCharge::default(),
                None,
            )
            .unwrap();
            SoftBodies::new(&elements, vec![only.clone()]).value(&sys)
        };
        for i in 1..60 {
            assert!(at(0.1 * f64::from(i)) > -0.045, "{i}");
        }
        assert!((at(1e-3) + 0.02).abs() < 1e-6 && at(4.5) < -1e-4);
    }

    #[test]
    fn atoms_that_are_not_there_are_listed_to_be_refused() {
        let elements = [el("P"), Element::H, el("Rh")];
        let atoms = |b: SoftBody| SoftBodies::new(&elements, vec![b]).atoms();
        assert_eq!(atoms(body()).len(), 3);
        for wrong in [
            SoftBody {
                axis_atom: AtomId::new(9),
                ..body()
            },
            SoftBody {
                off_targets: vec![AtomId::new(9)],
                ..body()
            },
            SoftBody {
                metals: vec![AtomId::new(9)],
                ..body()
            },
        ] {
            assert!(atoms(wrong).contains(&AtomId::new(9)));
        }
    }

    #[test]
    fn a_metal_without_a_vacant_site_binds_no_ch_bond() {
        let only = SoftBody {
            agostic: 0.01,
            ..body()
        };
        let (cl, c) = (el("Cl"), Element::C);
        let open = energy(&only, &[(cl, [2.3, -2.3, 0.0]), (c, [4.2, 0.0, 0.0])]);
        let full = energy(
            &only,
            &[
                (cl, [2.3, -2.3, 0.0]),
                (c, [4.2, 0.0, 0.0]),
                (c, [2.3, 1.9, 0.0]),
            ],
        );
        assert!(open < -1e-3, "{open}");
        assert!(full.abs() < 0.02 * open.abs(), "{full} {open}");
    }
}
