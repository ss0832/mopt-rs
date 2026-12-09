//! 3D structures from a molecular graph: the atoms placed along a spanning tree with ideal bond
//! lengths, bond angles and staggered torsions, the rings from templates of their sizes, the
//! configurations of the graph (R/S and E/Z) kept, then relaxed with UFF ([`crate::uff`]).
//!
//! 1. **Hydrogens** become atoms ([`Molecule::with_explicit_hydrogens`]).
//! 2. **Ring systems** (atoms joined by ring bonds) are laid out ring by ring: the first ring of
//!    the SSSR as a regular polygon of its size, a fused ring as a regular polygon on the shared
//!    bond away from the rings already placed, a spiro ring in the plane across, the path of a
//!    bridge out of the plane; then a short minimization of distance restraints sets the bond
//!    lengths, the angles of the ring sizes (60, 90, 108 degrees, 120 or 111 in six-membered
//!    rings), flat sp2 atoms and aromatic rings, the configuration of ring atoms with three ring
//!    neighbours (as a signed volume) and E/Z of ring double bonds; several starts (the layout
//!    and random ones) are tried and the best kept.
//! 3. **The tree.** From the largest ring system (else the first atom), breadth first, every
//!    atom places its unplaced neighbours in the directions of its ideal polyhedron (linear,
//!    trigonal, tetrahedral, square planar for Pd, Pt, Au with four neighbours, trigonal
//!    bipyramidal, octahedral) fitted to the neighbours already placed; with one placed neighbour
//!    the torsion is chosen (anti first, then gauche and eclipsed), or set to 0 or 180 degrees
//!    for a double bond with a configuration; which neighbour takes which direction is chosen
//!    so that a tetrahedral centre gets its parity; a ring system is attached as a rigid body,
//!    turned about the new bond to the least overlap. Molecules of a SMILES with `.` are placed
//!    side by side.
//! 4. **UFF** relaxes the structure; the configurations are checked ([`stereo_violations`]) and
//!    a new start is made from the next seed when one was lost or two atoms overlap.
//!
//! The same seed gives the same structure on every platform (the transcendental functions are
//! those of `libm`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::VecDeque;

use crate::element;
use crate::error::ChemError;
use crate::geom::{
    self, add, axis_angle, centroid, cross, dihedral, dist, dot, mat_vec, norm, rotate,
    rotation_between, scale, signed_volume, sub, unit, V3,
};
use crate::mol::{BondOrder, Molecule, Tetrahedral, IMPLICIT};
use crate::rings::RingInfo;
use crate::rng::Rng;
use crate::uff::{self, RelaxOptions};

/// Options of [`embed_with`].
#[derive(Clone, Debug, PartialEq)]
pub struct EmbedOptions {
    /// The seed of the random choices.
    pub seed: u64,
    /// The most starts (each from the next seed) before giving up.
    pub attempts: usize,
    /// Whether to relax with UFF.
    pub relax: bool,
    /// The options of the relaxation.
    pub relax_options: RelaxOptions,
}

impl Default for EmbedOptions {
    fn default() -> Self {
        Self {
            seed: 0,
            attempts: 8,
            relax: true,
            relax_options: RelaxOptions {
                max_iterations: 3000,
                gradient_tolerance: 0.02,
                ..RelaxOptions::default()
            },
        }
    }
}

/// A built structure.
#[derive(Clone, Debug, PartialEq)]
pub struct Embedded {
    /// The molecule with every hydrogen as an atom (the atoms of the input first, in order).
    pub molecule: Molecule,
    /// The coordinates (Angstrom).
    pub coords: Vec<V3>,
    /// The UFF energy (kcal/mol), `NaN` without relaxation.
    pub energy: f64,
    /// The start that was kept (0 for the first).
    pub attempt: usize,
}

/// A 3D structure of `mol` from `seed`: the molecule with explicit hydrogens and its
/// coordinates in Angstrom (see the module text).
pub fn embed(mol: &Molecule, seed: u64) -> Result<(Molecule, Vec<V3>), ChemError> {
    let e = embed_with(
        mol,
        &EmbedOptions {
            seed,
            ..EmbedOptions::default()
        },
    )?;
    Ok((e.molecule, e.coords))
}

/// [`embed`] with options.
pub fn embed_with(mol: &Molecule, options: &EmbedOptions) -> Result<Embedded, ChemError> {
    if mol.atoms.is_empty() {
        return Err(ChemError::Input("no atoms".into()));
    }
    let m = mol.with_explicit_hydrogens();
    // The wildcard is built as a carbon without hydrogens.
    let mut work = m.clone();
    for a in &mut work.atoms {
        if a.z == 0 {
            a.z = 6;
        }
    }
    let ff = if options.relax {
        Some(uff::Uff::new(&work)?)
    } else {
        None
    };
    let mut best: Option<(usize, Vec<V3>, f64, usize)> = None;
    for attempt in 0..options.attempts.max(1) {
        let seed = options
            .seed
            .wrapping_add((attempt as u64).wrapping_mul(0x9E37_79B9));
        let mut b = Builder::new(&work, seed);
        let mut coords = b.build()?;
        let mut energy = f64::NAN;
        if let Some(ff) = &ff {
            let r = uff::relax_with(ff, &coords, &options.relax_options);
            coords = r.coords;
            energy = r.energy;
        }
        let bad = stereo_violations(&work, &coords).len() + overlaps(&work, &coords);
        if bad == 0 {
            return Ok(Embedded {
                molecule: m,
                coords,
                energy,
                attempt,
            });
        }
        if best.as_ref().is_none_or(|(n, _, _, _)| bad < *n) {
            best = Some((bad, coords, energy, attempt));
        }
    }
    match best {
        Some((bad, _, _, _)) => Err(ChemError::Embed(format!(
            "no structure kept every configuration and avoided overlaps in {} starts \
             ({bad} problems in the best)",
            options.attempts.max(1)
        ))),
        None => Err(ChemError::Embed("no start".into())),
    }
}

/// The configurations of `mol` (tetrahedral centres, double bonds) that `coords` do not have,
/// as readable descriptions; empty when all are kept.
pub fn stereo_violations(mol: &Molecule, coords: &[V3]) -> Vec<String> {
    let adj = mol.neighbors();
    let mut out = Vec::new();
    for t in &mol.tetrahedral {
        let p = |n: usize| -> V3 {
            if n == IMPLICIT {
                lone_pair_point(t.center, &adj[t.center], coords)
            } else {
                coords[n]
            }
        };
        let v = signed_volume(
            p(t.neighbors[0]),
            p(t.neighbors[1]),
            p(t.neighbors[2]),
            p(t.neighbors[3]),
        );
        if (v > 0.0) != t.clockwise || v.abs() < 1e-3 {
            out.push(format!("tetrahedral centre {}", t.center + 1));
        }
    }
    for c in &mol.cis_trans {
        let d = dihedral(coords[c.ref_a], coords[c.a], coords[c.b], coords[c.ref_b]);
        let trans = d.abs() > std::f64::consts::FRAC_PI_2;
        if trans != c.trans {
            out.push(format!("double bond {}={}", c.a + 1, c.b + 1));
        }
    }
    out
}

/// The point that stands for the lone pair of a three-coordinate centre.
fn lone_pair_point(center: usize, nbrs: &[usize], coords: &[V3]) -> V3 {
    let pts: Vec<V3> = nbrs.iter().map(|&n| coords[n]).collect();
    let c = centroid(&pts);
    let d = unit(sub(coords[center], c)).unwrap_or([0.0, 0.0, 1.0]);
    add(coords[center], d)
}

/// Pairs of atoms more than two bonds apart that are closer than 0.5 times the sum of their
/// covalent radii (a structure that went through itself).
fn overlaps(mol: &Molecule, coords: &[V3]) -> usize {
    let near = near_sets(mol);
    let mut count = 0;
    for i in 0..coords.len() {
        for j in i + 1..coords.len() {
            if near[i].contains(&j) {
                continue;
            }
            let limit = 0.5
                * (element::single_radius(mol.atoms[i].z) + element::single_radius(mol.atoms[j].z));
            if dist(coords[i], coords[j]) < limit {
                count += 1;
            }
        }
    }
    count
}

/// For every atom, the atoms one or two bonds away.
fn near_sets(mol: &Molecule) -> Vec<Vec<usize>> {
    let adj = mol.neighbors();
    (0..mol.atoms.len())
        .map(|i| {
            let mut s: Vec<usize> = adj[i].clone();
            for &j in &adj[i] {
                s.extend(adj[j].iter().copied().filter(|&k| k != i));
            }
            s.sort_unstable();
            s.dedup();
            s
        })
        .collect()
}

/// The arrangement of the bonds of an atom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Linear,
    Trigonal,
    Tetrahedral,
    SquarePlanar,
    Bipyramidal,
    Octahedral,
    Sphere(usize),
}

fn main_group(z: u8) -> bool {
    matches!(z, 0..=10 | 13..=18 | 31..=36 | 49..=54 | 81..=86)
}

fn shape_of(mol: &Molecule, adj: &[Vec<(usize, usize)>], i: usize) -> Shape {
    let cn = adj[i].len();
    let z = mol.atoms[i].z;
    let triple = adj[i].iter().any(|&(_, k)| {
        matches!(
            mol.bonds[k].kekule,
            BondOrder::Triple | BondOrder::Quadruple
        )
    });
    let doubles = adj[i]
        .iter()
        .filter(|&&(_, k)| mol.bonds[k].kekule == BondOrder::Double)
        .count();
    let aromatic = adj[i]
        .iter()
        .any(|&(_, k)| mol.bonds[k].order == BondOrder::Aromatic);
    if main_group(z) {
        if cn == 2 && (triple || doubles >= 2) {
            return Shape::Linear;
        }
        let electron_poor = matches!(z, 5 | 13) || (z == 6 && mol.atoms[i].charge == 1);
        if cn <= 3 && (aromatic || doubles >= 1 || (electron_poor && cn == 3)) {
            return Shape::Trigonal;
        }
        return match cn {
            0..=4 => Shape::Tetrahedral,
            5 => Shape::Bipyramidal,
            6 => Shape::Octahedral,
            k => Shape::Sphere(k),
        };
    }
    match cn {
        0..=2 => Shape::Linear,
        3 => Shape::Trigonal,
        4 if matches!(z, 46 | 78 | 79) => Shape::SquarePlanar,
        4 => Shape::Tetrahedral,
        5 => Shape::Bipyramidal,
        6 => Shape::Octahedral,
        k => Shape::Sphere(k),
    }
}

/// The unit vectors of an ideal arrangement.
fn vertices(shape: Shape) -> Vec<V3> {
    let s3 = 3f64.sqrt() / 2.0;
    let raw: Vec<V3> = match shape {
        Shape::Linear => vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        Shape::Trigonal => vec![[1.0, 0.0, 0.0], [-0.5, s3, 0.0], [-0.5, -s3, 0.0]],
        Shape::Tetrahedral => vec![
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        Shape::SquarePlanar => vec![
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        Shape::Bipyramidal => vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [-0.5, s3, 0.0],
            [-0.5, -s3, 0.0],
        ],
        Shape::Octahedral => vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        Shape::Sphere(k) => (0..k)
            .map(|i| {
                // Points of a Fibonacci spiral.
                let y = 1.0 - 2.0 * (i as f64 + 0.5) / k as f64;
                let r = (1.0 - y * y).max(0.0).sqrt();
                let t = 2.399_963_229_728_653 * i as f64;
                [r * geom::cos(t), y, r * geom::sin(t)]
            })
            .collect(),
    };
    raw.into_iter()
        .map(|v| unit(v).unwrap_or([1.0, 0.0, 0.0]))
        .collect()
}

/// The ideal bond angle of an arrangement (radians).
fn ideal_angle(shape: Shape) -> f64 {
    match shape {
        Shape::Linear => std::f64::consts::PI,
        Shape::Trigonal => 120f64.to_radians(),
        Shape::Tetrahedral => 109.471_220_634_490_7_f64.to_radians(),
        _ => std::f64::consts::FRAC_PI_2,
    }
}

/// The directions left free at an atom of arrangement `shape` whose placed neighbours lie in
/// the directions `placed` (unit vectors); with one placed neighbour the free directions are
/// turned about it by `spin`.
fn free_directions(shape: Shape, placed: &[V3], spin: f64, rng: &mut Rng) -> Vec<V3> {
    let verts = vertices(shape);
    let k = verts.len();
    let p = placed.len();
    if p >= k {
        return Vec::new();
    }
    match p {
        0 => {
            let axis = rng.direction();
            let r = axis_angle(axis, rng.range(0.0, std::f64::consts::TAU));
            verts.iter().map(|v| mat_vec(&r, *v)).collect()
        }
        1 => {
            let r = rotation_between(verts[0], placed[0]);
            let s = axis_angle(placed[0], spin);
            verts[1..]
                .iter()
                .map(|v| mat_vec(&s, mat_vec(&r, *v)))
                .collect()
        }
        _ => {
            // Direct constructions for the common cases, a fit of the polyhedron otherwise.
            match (shape, p) {
                (Shape::Tetrahedral, 2) => {
                    let b = unit(scale(add(placed[0], placed[1]), -1.0));
                    let nrm = unit(cross(placed[0], placed[1]));
                    if let (Some(b), Some(nrm)) = (b, nrm) {
                        let half = 0.5 * ideal_angle(Shape::Tetrahedral);
                        return vec![
                            add(scale(b, geom::cos(half)), scale(nrm, geom::sin(half))),
                            add(scale(b, geom::cos(half)), scale(nrm, -geom::sin(half))),
                        ];
                    }
                }
                (Shape::Tetrahedral, 3) | (Shape::Trigonal, 2) => {
                    let sum = placed.iter().fold([0.0; 3], |s, v| add(s, *v));
                    if let Some(d) = unit(scale(sum, -1.0)) {
                        return vec![d];
                    }
                    if p == 3 {
                        return vec![unit(cross(placed[0], placed[1])).unwrap_or([0.0, 0.0, 1.0])];
                    }
                    return vec![unit(cross(placed[0], [0.3, 0.5, 0.8])).unwrap_or([0.0, 0.0, 1.0])];
                }
                _ => {}
            }
            fit_free(&verts, placed)
        }
    }
}

/// The vertices of `verts` not taken by `placed` after the best rotation of the polyhedron
/// onto the placed directions (all assignments tried).
fn fit_free(verts: &[V3], placed: &[V3]) -> Vec<V3> {
    let k = verts.len();
    let p = placed.len();
    let mut best: Option<(f64, Vec<usize>, geom::M3)> = None;
    let mut assign = vec![0usize; p];
    let mut used = vec![false; k];
    fn rec(
        depth: usize,
        verts: &[V3],
        placed: &[V3],
        assign: &mut [usize],
        used: &mut [bool],
        best: &mut Option<(f64, Vec<usize>, geom::M3)>,
    ) {
        if depth == placed.len() {
            let mut src = Vec::new();
            let mut tgt = Vec::new();
            for (d, &a) in assign.iter().enumerate() {
                src.push(verts[a]);
                src.push(scale(verts[a], -1.0));
                tgt.push(placed[d]);
                tgt.push(scale(placed[d], -1.0));
            }
            let (r, _) = geom::fit_rotation(&src, &tgt);
            let err: f64 = assign
                .iter()
                .enumerate()
                .map(|(d, &a)| dist(mat_vec(&r, verts[a]), placed[d]).powi(2))
                .sum();
            if best.as_ref().is_none_or(|(e, _, _)| err < *e - 1e-12) {
                *best = Some((err, assign.to_vec(), r));
            }
            return;
        }
        for v in 0..verts.len() {
            if !used[v] {
                used[v] = true;
                assign[depth] = v;
                rec(depth + 1, verts, placed, assign, used, best);
                used[v] = false;
            }
        }
    }
    rec(0, verts, placed, &mut assign, &mut used, &mut best);
    let Some((_, a, r)) = best else {
        return Vec::new();
    };
    (0..k)
        .filter(|v| !a.contains(v))
        .map(|v| mat_vec(&r, verts[v]))
        .collect()
}

/// A restraint of the layout of a ring system.
enum Restraint {
    /// Distance `i`-`j` near `d` with weight `w`.
    Distance { i: usize, j: usize, d: f64, w: f64 },
    /// Distance `i`-`j` at least `d`.
    Lower { i: usize, j: usize, d: f64, w: f64 },
    /// The signed volume of four points (each a combination of atoms) at least `v0` times
    /// `sign`; `sign` 0 asks for a flat centre (volume 0).
    Volume {
        points: [Vec<(usize, f64)>; 4],
        sign: f64,
        w: f64,
    },
}

const V0: f64 = 2.0;

fn point(x: &[V3], p: &[(usize, f64)]) -> V3 {
    p.iter().fold([0.0; 3], |s, &(i, c)| geom::axpy(s, c, x[i]))
}

fn restraint_energy(rs: &[Restraint], x: &[V3], g: &mut [V3]) -> f64 {
    for v in g.iter_mut() {
        *v = [0.0; 3];
    }
    let mut e = 0.0;
    for r in rs {
        match r {
            Restraint::Distance { i, j, d, w } | Restraint::Lower { i, j, d, w } => {
                let dv = sub(x[*i], x[*j]);
                let r_ = norm(dv).max(1e-9);
                let diff = r_ - d;
                if matches!(r, Restraint::Lower { .. }) && diff >= 0.0 {
                    continue;
                }
                e += w * diff * diff;
                let f = 2.0 * w * diff / r_;
                g[*i] = geom::axpy(g[*i], f, dv);
                g[*j] = geom::axpy(g[*j], -f, dv);
            }
            Restraint::Volume { points, sign, w } => {
                let p: Vec<V3> = points.iter().map(|q| point(x, q)).collect();
                let v = signed_volume(p[0], p[1], p[2], p[3]);
                let (viol, dv) = if *sign == 0.0 {
                    (v, 1.0)
                } else {
                    let m = V0 - sign * v;
                    if m <= 0.0 {
                        continue;
                    }
                    (m, -sign)
                };
                e += w * viol * viol;
                let f = 2.0 * w * viol * dv;
                let (a, b, c) = (sub(p[1], p[0]), sub(p[2], p[0]), sub(p[3], p[0]));
                let d1 = cross(b, c);
                let d2 = cross(c, a);
                let d3 = cross(a, b);
                let d0 = scale(add(add(d1, d2), d3), -1.0);
                for (q, dp) in points.iter().zip([d0, d1, d2, d3]) {
                    for &(i, coef) in q {
                        g[i] = geom::axpy(g[i], f * coef, dp);
                    }
                }
            }
        }
    }
    e
}

struct Builder<'a> {
    m: &'a Molecule,
    adj: Vec<Vec<(usize, usize)>>,
    info: RingInfo,
    system_of: Vec<usize>,
    systems: Vec<Vec<usize>>,
    length: Vec<f64>,
    shape: Vec<Shape>,
    tetra: Vec<Option<Tetrahedral>>,
    near: Vec<Vec<usize>>,
    rng: Rng,
    pos: Vec<V3>,
    placed: Vec<bool>,
}

impl<'a> Builder<'a> {
    fn new(m: &'a Molecule, seed: u64) -> Self {
        let adj = m.adjacency();
        let info = RingInfo::new(m);
        let n = m.atoms.len();
        let types = uff::assign_types(m).unwrap_or_default();
        let length = m
            .bonds
            .iter()
            .map(|b| {
                let o = b.order.numeric();
                types
                    .get(b.a)
                    .zip(types.get(b.b))
                    .and_then(|(ta, tb)| uff::rest_length(o, ta, tb))
                    .unwrap_or_else(|| {
                        element::covalent_radius(m.atoms[b.a].z, o)
                            + element::covalent_radius(m.atoms[b.b].z, o)
                    })
            })
            .collect();
        // Ring systems: components of the ring bonds.
        let mut system_of = vec![usize::MAX; n];
        let mut systems = Vec::new();
        for s in 0..n {
            if !info.atom_in_ring[s] || system_of[s] != usize::MAX {
                continue;
            }
            let id = systems.len();
            let mut members = vec![s];
            system_of[s] = id;
            let mut stack = vec![s];
            while let Some(v) = stack.pop() {
                for &(w, k) in &adj[v] {
                    if info.bond_in_ring[k] && system_of[w] == usize::MAX {
                        system_of[w] = id;
                        members.push(w);
                        stack.push(w);
                    }
                }
            }
            members.sort_unstable();
            systems.push(members);
        }
        let shape = (0..n).map(|i| shape_of(m, &adj, i)).collect();
        let mut tetra = vec![None; n];
        for t in &m.tetrahedral {
            tetra[t.center] = Some(*t);
        }
        Self {
            m,
            adj,
            info,
            system_of,
            systems,
            length,
            shape,
            tetra,
            near: near_sets(m),
            rng: Rng::new(seed),
            pos: vec![[0.0; 3]; n],
            placed: vec![false; n],
        }
    }

    fn bond_length(&self, i: usize, j: usize) -> f64 {
        self.adj[i]
            .iter()
            .find(|&&(x, _)| x == j)
            .map_or(1.5, |&(_, k)| self.length[k])
    }

    /// Coordinates of every atom.
    fn build(&mut self) -> Result<Vec<V3>, ChemError> {
        let components = self.m.components();
        let mut offset = 0.0;
        for comp in components {
            // Root: the largest ring system of the component, else its first heavy atom.
            let root_system = comp
                .iter()
                .filter(|&&a| self.system_of[a] != usize::MAX)
                .map(|&a| self.system_of[a])
                .max_by_key(|&s| (self.systems[s].len(), usize::MAX - s));
            let mut queue = VecDeque::new();
            if let Some(s) = root_system {
                let local = self.embed_system(s);
                let members = self.systems[s].clone();
                let c = centroid(&local);
                for (&a, p) in members.iter().zip(&local) {
                    self.pos[a] = sub(*p, c);
                    self.placed[a] = true;
                    queue.push_back(a);
                }
            } else {
                let root = comp
                    .iter()
                    .copied()
                    .max_by_key(|&a| (self.adj[a].len(), usize::MAX - a))
                    .unwrap_or(comp[0]);
                self.pos[root] = [0.0; 3];
                self.placed[root] = true;
                queue.push_back(root);
            }
            while let Some(a) = queue.pop_front() {
                for b in self.expand(a)? {
                    queue.push_back(b);
                }
            }
            // Side by side: shift the component beyond the ones before.
            let pts: Vec<V3> = comp.iter().map(|&a| self.pos[a]).collect();
            let c = centroid(&pts);
            let radius = pts.iter().map(|p| dist(*p, c)).fold(0.0, f64::max);
            let shift = [offset + radius - c[0], -c[1], -c[2]];
            for &a in &comp {
                self.pos[a] = add(self.pos[a], shift);
            }
            offset += 2.0 * radius + 3.5;
        }
        if self.placed.iter().any(|p| !p) {
            return Err(ChemError::Embed("an atom could not be placed".into()));
        }
        Ok(self.pos.clone())
    }

    /// Place the unplaced neighbours of `a`; the atoms placed.
    fn expand(&mut self, a: usize) -> Result<Vec<usize>, ChemError> {
        let todo: Vec<usize> = self.adj[a]
            .iter()
            .map(|&(b, _)| b)
            .filter(|&b| !self.placed[b])
            .collect();
        if todo.is_empty() {
            return Ok(Vec::new());
        }
        let done: Vec<usize> = self.adj[a]
            .iter()
            .map(|&(b, _)| b)
            .filter(|&b| self.placed[b])
            .collect();
        let dirs: Vec<V3> = done
            .iter()
            .map(|&b| unit(sub(self.pos[b], self.pos[a])).unwrap_or([1.0, 0.0, 0.0]))
            .collect();
        // Heavy atoms and ring systems first: they take the best positions.
        let mut todo = todo;
        todo.sort_by_key(|&b| (self.m.atoms[b].z == 1, b));
        let shape = self.shape[a];
        // Candidate direction sets (several spins with one placed neighbour).
        let spins: Vec<f64> = if done.len() == 1 {
            self.spin_candidates(a, done[0])
        } else {
            vec![0.0]
        };
        let mut best: Option<(f64, Vec<(usize, V3)>)> = None;
        for spin in spins {
            let free = free_directions(shape, &dirs, spin, &mut self.rng);
            let free = if free.len() < todo.len() {
                // More neighbours than the shape has room for: spread them on a sphere.
                free_directions(
                    Shape::Sphere(done.len() + todo.len()),
                    &dirs,
                    spin,
                    &mut self.rng,
                )
            } else {
                free
            };
            for perm in permutations(free.len(), todo.len()) {
                let assignment: Vec<(usize, V3)> = todo
                    .iter()
                    .zip(&perm)
                    .map(|(&b, &k)| (b, free[k]))
                    .collect();
                if !self.parity_ok(a, &assignment) || !self.cis_trans_ok(a, &assignment) {
                    continue;
                }
                let score = self.assignment_score(a, &assignment);
                if best.as_ref().is_none_or(|(s, _)| score < *s - 1e-9) {
                    best = Some((score, assignment));
                }
            }
        }
        let Some((_, assignment)) = best else {
            return Err(ChemError::Embed(format!(
                "no arrangement of the neighbours of atom {} has its configuration",
                a + 1
            )));
        };
        let mut new = Vec::new();
        for (b, d) in assignment {
            if self.placed[b] {
                continue;
            }
            let target = geom::axpy(self.pos[a], self.bond_length(a, b), d);
            if self.system_of[b] != usize::MAX && self.system_of[a] != self.system_of[b] {
                new.extend(self.attach_system(a, b, target));
            } else {
                self.pos[b] = target;
                self.placed[b] = true;
                new.push(b);
            }
        }
        Ok(new)
    }

    /// The spins to try about the bond to the single placed neighbour `p` of `a`, as angles
    /// that give the wanted torsions.
    fn spin_candidates(&mut self, a: usize, p: usize) -> Vec<f64> {
        let reference = self.adj[p]
            .iter()
            .map(|&(r, _)| r)
            .find(|&r| r != a && self.placed[r]);
        let mut wanted: Vec<f64> = Vec::new();
        // A double bond with a configuration fixes the torsion.
        let m = self.m;
        for c in &m.cis_trans {
            let ra = if c.a == p && c.b == a {
                c.ref_a
            } else if c.b == p && c.a == a {
                c.ref_b
            } else {
                continue;
            };
            if self.placed[ra] {
                let target = if c.trans { 180f64 } else { 0.0 };
                return self.spins_for(a, p, ra, &[target]);
            }
        }
        let Some(r) = reference else {
            let base = self.rng.range(0.0, std::f64::consts::TAU);
            return (0..6)
                .map(|k| base + f64::from(k) * std::f64::consts::PI / 3.0)
                .collect();
        };
        let jitter = self.rng.range(-8.0, 8.0);
        for t in [180.0, 60.0, -60.0, 0.0, 120.0, -120.0, 90.0, -90.0] {
            wanted.push(t + jitter);
        }
        // The first heavy neighbour still to place is the one the torsion refers to.
        let first = self.adj[a]
            .iter()
            .map(|&(b, _)| b)
            .filter(|&b| !self.placed[b])
            .min_by_key(|&b| (self.m.atoms[b].z == 1, b));
        match first {
            Some(_) => self.spins_for(a, p, r, &wanted),
            None => vec![0.0],
        }
    }

    /// Spins about `p`->`a` for which the first free direction of `a` gives the torsions
    /// `targets` (degrees) of `r`-`p`-`a`-x. Every free direction is tried as the first, so
    /// that the torsion can be met by whichever neighbour takes it.
    fn spins_for(&mut self, a: usize, p: usize, r: usize, targets: &[f64]) -> Vec<f64> {
        let u = unit(sub(self.pos[p], self.pos[a])).unwrap_or([1.0, 0.0, 0.0]);
        let free = free_directions(self.shape[a], &[u], 0.0, &mut self.rng);
        let Some(&d0) = free.first() else {
            return vec![0.0];
        };
        let current = dihedral(self.pos[r], self.pos[p], self.pos[a], add(self.pos[a], d0));
        // The sense of the spin: turning by +delta about u changes the torsion by sigma*delta.
        let probe = rotate(d0, u, 0.1);
        let moved = dihedral(
            self.pos[r],
            self.pos[p],
            self.pos[a],
            add(self.pos[a], probe),
        );
        let sigma = if wrap(moved - current) > 0.0 {
            1.0
        } else {
            -1.0
        };
        let mut out = Vec::new();
        for &t in targets {
            for k in 0..free.len() {
                // Turning so that free direction k (at 2*pi*k/len from the first) meets t.
                let offset = std::f64::consts::TAU * k as f64 / free.len() as f64;
                let delta = sigma * wrap(t.to_radians() - current) - offset;
                out.push(delta);
            }
        }
        out
    }

    /// Whether giving `assignment` (neighbour, direction) keeps the parity of `a`, and of the
    /// neighbours that are tetrahedral centres placed with all their other neighbours.
    fn parity_ok(&self, a: usize, assignment: &[(usize, V3)]) -> bool {
        let Some(t) = self.tetra[a] else {
            return true;
        };
        let at = |n: usize| -> Option<V3> {
            if n == IMPLICIT {
                return None;
            }
            if let Some(&(_, d)) = assignment.iter().find(|&&(b, _)| b == n) {
                return Some(add(self.pos[a], d));
            }
            self.placed[n].then(|| self.pos[n])
        };
        let mut pts = Vec::new();
        let mut missing = 0;
        for &n in &t.neighbors {
            match at(n) {
                Some(p) => pts.push(Some(p)),
                None => {
                    missing += 1;
                    pts.push(None);
                }
            }
        }
        if missing > 1 {
            return true;
        }
        let known: Vec<V3> = pts.iter().flatten().copied().collect();
        let fill = if missing == 1 {
            let c = centroid(&known);
            add(
                self.pos[a],
                unit(sub(self.pos[a], c)).unwrap_or([0.0, 0.0, 1.0]),
            )
        } else {
            [0.0; 3]
        };
        let q: Vec<V3> = pts.iter().map(|p| p.unwrap_or(fill)).collect();
        let v = signed_volume(q[0], q[1], q[2], q[3]);
        (v > 0.0) == t.clockwise
    }

    /// Whether `assignment` keeps every double bond configuration whose four atoms are placed
    /// or assigned.
    fn cis_trans_ok(&self, a: usize, assignment: &[(usize, V3)]) -> bool {
        let at = |n: usize| -> Option<V3> {
            if let Some(&(_, d)) = assignment.iter().find(|&&(b, _)| b == n) {
                return Some(geom::axpy(self.pos[a], self.bond_length(a, n), d));
            }
            self.placed[n].then(|| self.pos[n])
        };
        self.m.cis_trans.iter().all(|c| {
            let involved = [c.ref_a, c.a, c.b, c.ref_b];
            if !involved.contains(&a) && !assignment.iter().any(|&(b, _)| involved.contains(&b)) {
                return true;
            }
            match (at(c.ref_a), at(c.a), at(c.b), at(c.ref_b)) {
                (Some(p0), Some(p1), Some(p2), Some(p3)) => {
                    let d = dihedral(p0, p1, p2, p3);
                    (d.abs() > std::f64::consts::FRAC_PI_2) == c.trans
                }
                _ => true,
            }
        })
    }

    /// The overlap of the atoms of `assignment` with the atoms placed (lower is better), and
    /// for a neighbour in a ring system the overlap its ring would have.
    fn assignment_score(&self, a: usize, assignment: &[(usize, V3)]) -> f64 {
        let mut s = 0.0;
        for (k, &(b, d)) in assignment.iter().enumerate() {
            let p = geom::axpy(self.pos[a], self.bond_length(a, b), d);
            s += self.clash(b, p, &[]);
            // The others of this assignment.
            for &(c, e) in &assignment[..k] {
                let q = geom::axpy(self.pos[a], self.bond_length(a, c), e);
                let lim = 0.6
                    * (element::vdw_radius(self.m.atoms[b].z)
                        + element::vdw_radius(self.m.atoms[c].z));
                let d_ = dist(p, q);
                if d_ < lim && !self.near[b].contains(&c) {
                    s += (lim - d_).powi(2);
                }
            }
            // A look one bond further along: the direction away from a.
            if self.m.atoms[b].z != 1 {
                let ahead = geom::axpy(p, 1.5, d);
                s += 0.3 * self.clash(b, ahead, &[a]);
                s += self.cis_preference(a, p);
            }
        }
        s
    }

    /// A small cost for a heavy neighbour of `a` (at `p`) cis to a heavy neighbour across a
    /// double bond of `a` outside rings: double bonds without a configuration come out E.
    fn cis_preference(&self, a: usize, p: V3) -> f64 {
        let mut s = 0.0;
        for &(q, k) in &self.adj[a] {
            let b = &self.m.bonds[k];
            if !self.placed[q]
                || b.kekule != BondOrder::Double
                || b.order == BondOrder::Aromatic
                || self.info.bond_in_ring[k]
            {
                continue;
            }
            for &(r, _) in &self.adj[q] {
                if r == a || !self.placed[r] || self.m.atoms[r].z == 1 {
                    continue;
                }
                if dihedral(self.pos[r], self.pos[q], self.pos[a], p).abs()
                    < std::f64::consts::FRAC_PI_2
                {
                    s += 0.2;
                }
            }
        }
        s
    }

    /// The overlap of atom `b` at `p` with the placed atoms (except those near `b` and
    /// `skip`).
    fn clash(&self, b: usize, p: V3, skip: &[usize]) -> f64 {
        let mut s = 0.0;
        for (j, q) in self.pos.iter().enumerate() {
            if !self.placed[j] || j == b || skip.contains(&j) || self.near[b].contains(&j) {
                continue;
            }
            let lim = 0.75
                * (element::vdw_radius(self.m.atoms[b].z) + element::vdw_radius(self.m.atoms[j].z));
            let d = dist(p, *q);
            if d < lim {
                s += (lim - d).powi(2);
            }
        }
        s
    }

    /// Attach the ring system of `b` (bonded to the placed atom `a`) with `b` at `target`;
    /// the atoms placed.
    fn attach_system(&mut self, a: usize, b: usize, target: V3) -> Vec<usize> {
        let sys = self.system_of[b];
        let members = self.systems[sys].clone();
        let local = self.embed_system(sys);
        let lp = |x: usize| -> V3 {
            members
                .iter()
                .position(|&y| y == x)
                .map_or([0.0; 3], |k| local[k])
        };
        let pb = lp(b);
        // The free directions of b in the ring frame, one of them towards a.
        let ring_dirs: Vec<V3> = self.adj[b]
            .iter()
            .filter(|&&(x, _)| self.system_of[x] == sys)
            .map(|&(x, _)| unit(sub(lp(x), pb)).unwrap_or([1.0, 0.0, 0.0]))
            .collect();
        let free = free_directions(self.shape[b], &ring_dirs, 0.0, &mut self.rng);
        let free = if free.is_empty() {
            let sum = ring_dirs.iter().fold([0.0; 3], |s, v| add(s, *v));
            vec![unit(scale(sum, -1.0)).unwrap_or([0.0, 0.0, 1.0])]
        } else {
            free
        };
        let axis = unit(sub(target, self.pos[a])).unwrap_or([1.0, 0.0, 0.0]);
        let mut best: Option<(f64, Vec<V3>)> = None;
        for (fi, &db) in free.iter().enumerate() {
            // Parity of b with a in direction fi and its other exocyclic neighbours in the rest.
            if let Some(t) = self.tetra[b] {
                let others: Vec<usize> = self.adj[b]
                    .iter()
                    .map(|&(x, _)| x)
                    .filter(|&x| self.system_of[x] != sys && x != a)
                    .collect();
                let rest: Vec<V3> = free
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| k != fi)
                    .map(|(_, v)| *v)
                    .collect();
                let place = |n: usize| -> V3 {
                    if n == a {
                        return add(pb, db);
                    }
                    if self.system_of[n] == sys {
                        return lp(n);
                    }
                    let k = others.iter().position(|&o| o == n).unwrap_or(0);
                    add(pb, rest.get(k).copied().unwrap_or(scale(db, -1.0)))
                };
                let q: Vec<V3> = t
                    .neighbors
                    .iter()
                    .map(|&n| {
                        if n == IMPLICIT {
                            add(pb, rest.first().copied().unwrap_or(scale(db, -1.0)))
                        } else {
                            place(n)
                        }
                    })
                    .collect();
                let v = signed_volume(q[0], q[1], q[2], q[3]);
                if (v > 0.0) != t.clockwise && free.len() > 1 {
                    continue;
                }
            }
            // Rotate db onto -axis, then turn about the axis.
            let r0 = rotation_between(db, scale(axis, -1.0));
            for step in 0..24 {
                let ang = std::f64::consts::TAU * f64::from(step) / 24.0;
                let r1 = axis_angle(axis, ang);
                let coords: Vec<V3> = local
                    .iter()
                    .map(|p| add(target, mat_vec(&r1, mat_vec(&r0, sub(*p, pb)))))
                    .collect();
                let mut score = 0.0;
                for (&x, p) in members.iter().zip(&coords) {
                    score += self.clash(x, *p, &members);
                }
                score += self.exocyclic_cis_trans_penalty(a, b, &members, &coords);
                if best.as_ref().is_none_or(|(s, _)| score < *s - 1e-9) {
                    best = Some((score, coords));
                }
            }
        }
        let Some((_, coords)) = best else {
            return Vec::new();
        };
        for (&x, p) in members.iter().zip(&coords) {
            self.pos[x] = *p;
            self.placed[x] = true;
        }
        members
    }

    /// A penalty when the bond a=b is a double bond with a configuration that the ring
    /// orientation `coords` does not have.
    fn exocyclic_cis_trans_penalty(
        &self,
        a: usize,
        b: usize,
        members: &[usize],
        coords: &[V3],
    ) -> f64 {
        let mut s = 0.0;
        for c in &self.m.cis_trans {
            let (ra, rb) = if c.a == a && c.b == b {
                (c.ref_a, c.ref_b)
            } else if c.b == a && c.a == b {
                (c.ref_b, c.ref_a)
            } else {
                continue;
            };
            let Some(k) = members.iter().position(|&x| x == rb) else {
                continue;
            };
            let Some(kb) = members.iter().position(|&x| x == b) else {
                continue;
            };
            if !self.placed[ra] {
                continue;
            }
            let d = dihedral(self.pos[ra], self.pos[a], coords[kb], coords[k]);
            if (d.abs() > std::f64::consts::FRAC_PI_2) != c.trans {
                s += 100.0;
            }
        }
        s
    }

    /// The angle at `j` between its ring neighbours `i` and `k` (radians).
    fn ring_angle(&self, i: usize, j: usize, k: usize) -> f64 {
        let size = self
            .info
            .rings
            .iter()
            .filter(|r| {
                let n = r.len();
                (0..n).any(|q| {
                    r[q] == j
                        && ((r[(q + 1) % n] == i && r[(q + n - 1) % n] == k)
                            || (r[(q + 1) % n] == k && r[(q + n - 1) % n] == i))
                })
            })
            .map(Vec::len)
            .min();
        let shape = self.shape[j];
        let trig = matches!(shape, Shape::Trigonal);
        let deg = match size {
            Some(3) => 60.0,
            Some(4) => 90.0,
            Some(5) => {
                if trig {
                    108.0
                } else {
                    104.5
                }
            }
            Some(6) => {
                if trig {
                    120.0
                } else {
                    111.0
                }
            }
            Some(s) => {
                let polygon = 180.0 * (s as f64 - 2.0) / s as f64;
                match shape {
                    Shape::Linear => 180.0,
                    Shape::Trigonal => polygon.min(125.0),
                    _ => polygon.min(115.0),
                }
            }
            None => ideal_angle(shape).to_degrees(),
        };
        deg.to_radians()
    }

    /// Coordinates of the atoms of ring system `sys` in a frame of their own (in the order of
    /// `self.systems[sys]`).
    fn embed_system(&mut self, sys: usize) -> Vec<V3> {
        let members = self.systems[sys].clone();
        let n = members.len();
        let local = |x: usize| members.iter().position(|&y| y == x);
        let mut rs = Vec::new();
        // Bonds and angles.
        for (li, &i) in members.iter().enumerate() {
            let ring_nb: Vec<usize> = self.adj[i]
                .iter()
                .map(|&(x, _)| x)
                .filter(|&x| self.system_of[x] == sys)
                .collect();
            for &x in &ring_nb {
                if let Some(lx) = local(x) {
                    if lx > li {
                        rs.push(Restraint::Distance {
                            i: li,
                            j: lx,
                            d: self.bond_length(i, x),
                            w: 10.0,
                        });
                    }
                }
            }
            for p in 0..ring_nb.len() {
                for q in p + 1..ring_nb.len() {
                    let (x, y) = (ring_nb[p], ring_nb[q]);
                    let theta = self.ring_angle(x, i, y);
                    let (a, b) = (self.bond_length(i, x), self.bond_length(i, y));
                    let d = (a * a + b * b - 2.0 * a * b * geom::cos(theta))
                        .max(0.0)
                        .sqrt();
                    if let (Some(lx), Some(ly)) = (local(x), local(y)) {
                        let in_ring = self.ring_contains_path(x, i, y);
                        rs.push(Restraint::Distance {
                            i: lx,
                            j: ly,
                            d,
                            w: if in_ring { 3.0 } else { 0.5 },
                        });
                    }
                }
            }
            // Flat sp2 centres with three ring neighbours; tetrahedral centres.
            if ring_nb.len() == 3 && matches!(self.shape[i], Shape::Trigonal) {
                let pts = [
                    vec![(li, 1.0)],
                    vec![(local(ring_nb[0]).unwrap_or(li), 1.0)],
                    vec![(local(ring_nb[1]).unwrap_or(li), 1.0)],
                    vec![(local(ring_nb[2]).unwrap_or(li), 1.0)],
                ];
                rs.push(Restraint::Volume {
                    points: pts,
                    sign: 0.0,
                    w: 1.0,
                });
            }
            if let Some(t) = self.tetra[i] {
                let inside: Vec<usize> = t
                    .neighbors
                    .iter()
                    .filter(|&&x| x != IMPLICIT && self.system_of[x] == sys)
                    .copied()
                    .collect();
                if inside.len() >= 3 {
                    let virt: Vec<(usize, f64)> = {
                        let mut v = vec![(li, 1.0 + inside.len() as f64)];
                        for &x in &inside {
                            v.push((local(x).unwrap_or(li), -1.0));
                        }
                        v
                    };
                    let pts: Vec<Vec<(usize, f64)>> = t
                        .neighbors
                        .iter()
                        .map(|&x| match (x != IMPLICIT).then(|| local(x)).flatten() {
                            Some(lx) if self.system_of[x] == sys => vec![(lx, 1.0)],
                            _ => virt.clone(),
                        })
                        .collect();
                    if let [p0, p1, p2, p3] = &pts[..] {
                        rs.push(Restraint::Volume {
                            points: [p0.clone(), p1.clone(), p2.clone(), p3.clone()],
                            sign: if t.clockwise { 1.0 } else { -1.0 },
                            w: 5.0,
                        });
                    }
                }
            }
        }
        // Flat runs of sp2 atoms in rings: the cis 1-4 distances.
        for ring in &self.info.rings {
            if !ring.iter().all(|&x| self.system_of[x] == sys) {
                continue;
            }
            let s = ring.len();
            if s < 4 {
                continue;
            }
            for q in 0..s {
                let (i, j, k, l) = (
                    ring[q],
                    ring[(q + 1) % s],
                    ring[(q + 2) % s],
                    ring[(q + 3) % s],
                );
                if !matches!(self.shape[j], Shape::Trigonal)
                    || !matches!(self.shape[k], Shape::Trigonal)
                {
                    continue;
                }
                let d = self.planar_14(i, j, k, l, true);
                if let (Some(li), Some(ll)) = (local(i), local(l)) {
                    rs.push(Restraint::Distance {
                        i: li,
                        j: ll,
                        d,
                        w: 1.0,
                    });
                }
            }
        }
        // Saturated six-membered rings as chairs ([`Self::chair_rings`]): the three distances
        // across the ring (atoms 1 and 4) of a chair, b sqrt(3 - 2 cos theta) for the bonds b and
        // the ring angles theta (2.95 Angstrom for C-C 1.53 and 111 degrees), and a first start
        // puckered as a chair ([`Self::chair_offsets`]). The bonds and angles alone hold a chair,
        // a boat and a twist-boat alike, and the flat layout ended in any of them: cyclohexane,
        // oxane and 1,4-dioxane came out as twist-boats from some seeds.
        let chairs = self.chair_rings(sys);
        for ring in &chairs {
            let bond = (0..6)
                .map(|q| self.bond_length(ring[q], ring[(q + 1) % 6]))
                .sum::<f64>()
                / 6.0;
            let theta = self.ring_angle(ring[5], ring[0], ring[1]);
            let d = bond * (3.0 - 2.0 * geom::cos(theta)).sqrt();
            for q in 0..3 {
                if let (Some(li), Some(lj)) = (local(ring[q]), local(ring[q + 3])) {
                    rs.push(Restraint::Distance {
                        i: li,
                        j: lj,
                        d,
                        w: 3.0,
                    });
                }
            }
        }
        // E/Z of double bonds in the system (a neighbour outside the system stands for the
        // other ring neighbour of its atom, on the other side).
        let m = self.m;
        for c in &m.cis_trans {
            if local(c.a).is_none() || local(c.b).is_none() {
                continue;
            }
            let inside = |x: usize, r: usize, other: usize| -> Option<(usize, bool)> {
                if self.system_of[r] == sys {
                    return Some((r, false));
                }
                let ring: Vec<usize> = self.adj[x]
                    .iter()
                    .map(|&(y, _)| y)
                    .filter(|&y| y != other && self.system_of[y] == sys)
                    .collect();
                (ring.len() == 1).then(|| (ring[0], true))
            };
            if let (Some((ra, fa)), Some((rb, fb))) =
                (inside(c.a, c.ref_a, c.b), inside(c.b, c.ref_b, c.a))
            {
                let trans = c.trans ^ fa ^ fb;
                let d = self.planar_14(ra, c.a, c.b, rb, !trans);
                if let (Some(la), Some(lb)) = (local(ra), local(rb)) {
                    rs.push(Restraint::Distance {
                        i: la,
                        j: lb,
                        d,
                        w: 3.0,
                    });
                }
            }
        }
        // Lower bounds for pairs three or more bonds apart.
        for p in 0..n {
            for q in p + 1..n {
                let (i, j) = (members[p], members[q]);
                if self.near[i].contains(&j) {
                    continue;
                }
                rs.push(Restraint::Lower {
                    i: p,
                    j: q,
                    d: 2.5,
                    w: 1.0,
                });
            }
        }
        // Starts: the layout of the polygons (the saturated six-membered rings puckered as
        // chairs), then random ones.
        let layout = self.layout(sys);
        let pucker = Self::chair_offsets(&chairs, &members, &layout);
        let mut best: Option<(f64, Vec<V3>)> = None;
        let free = vec![true; n];
        let opts = RelaxOptions {
            max_iterations: 400,
            gradient_tolerance: 1e-3,
            frozen: Vec::new(),
            max_step: 0.5,
        };
        let starts = if n <= 4 { 2 } else { 5 };
        for s in 0..starts {
            let start: Vec<V3> = if s == 0 {
                layout
                    .iter()
                    .zip(&pucker)
                    .map(|(p, o)| {
                        let noise = if norm(*o) > 0.0 { 0.05 } else { 0.15 };
                        add(add(*p, *o), scale(self.rng.direction(), noise))
                    })
                    .collect()
            } else {
                let r = 1.2 * (n as f64).cbrt() + 0.5;
                (0..n)
                    .map(|_| scale(self.rng.direction(), r * self.rng.unit().cbrt()))
                    .collect()
            };
            let res = uff::minimize(&start, &free, &opts, &mut |x: &[V3], g: &mut [V3]| {
                restraint_energy(&rs, x, g)
            });
            let mut g = vec![[0.0; 3]; n];
            let e = restraint_energy(&rs, &res.coords, &mut g);
            if best.as_ref().is_none_or(|(b, _)| e < *b) {
                best = Some((e, res.coords));
            }
            if e < 0.01 * n as f64 {
                break;
            }
        }
        best.map_or(layout, |(_, c)| c)
    }

    /// The saturated six-membered rings of the system `sys` that are built as chairs: every atom
    /// a main-group atom of tetrahedral shape, and the ring not bridged (sharing three or more
    /// atoms with another ring, as in norbornane, bicyclo[2.2.2]octane and adamantane, whose
    /// bridges set its shape); fused rings share two atoms, spiro rings one.
    fn chair_rings(&self, sys: usize) -> Vec<Vec<usize>> {
        self.info
            .rings
            .iter()
            .filter(|ring| {
                ring.len() == 6
                    && ring.iter().all(|&x| {
                        self.system_of[x] == sys
                            && matches!(self.shape[x], Shape::Tetrahedral)
                            && main_group(self.m.atoms[x].z)
                    })
                    && !self.info.rings.iter().any(|other| {
                        other != *ring && other.iter().filter(|x| ring.contains(x)).count() >= 3
                    })
            })
            .cloned()
            .collect()
    }

    /// Offsets that pucker the rings `chairs` of the flat layout `layout` (of the atoms
    /// `members`) into chairs: their atoms in turn 0.25 Angstrom above and below the plane of
    /// the ring, an atom of two rings on the side the first ring gave it (the normals of the
    /// rings turned to one side), so that fused rings start as two chairs.
    fn chair_offsets(chairs: &[Vec<usize>], members: &[usize], layout: &[V3]) -> Vec<V3> {
        let local = |x: usize| members.iter().position(|&y| y == x);
        let mut out = vec![[0.0; 3]; members.len()];
        let mut side: Vec<Option<f64>> = vec![None; members.len()];
        let mut reference: Option<V3> = None;
        for ring in chairs {
            let Some(idx) = ring
                .iter()
                .map(|&x| local(x))
                .collect::<Option<Vec<usize>>>()
            else {
                continue;
            };
            let p: Vec<V3> = idx.iter().map(|&k| layout[k]).collect();
            let c = centroid(&p);
            let Some(mut n) = unit(cross(sub(p[0], c), sub(p[2], c))) else {
                continue;
            };
            match reference {
                Some(r) if dot(n, r) < 0.0 => n = scale(n, -1.0),
                None => reference = Some(n),
                _ => {}
            }
            let first = (0..6)
                .find_map(|q| side[idx[q]].map(|s| if q % 2 == 0 { s } else { -s }))
                .unwrap_or(1.0);
            for (q, &k) in idx.iter().enumerate() {
                if side[k].is_none() {
                    let s = if q % 2 == 0 { first } else { -first };
                    side[k] = Some(s);
                    out[k] = scale(n, 0.25 * s);
                }
            }
        }
        out
    }

    /// Whether `i`-`j`-`k` are consecutive in a ring of the SSSR.
    fn ring_contains_path(&self, i: usize, j: usize, k: usize) -> bool {
        self.info.rings.iter().any(|r| {
            let n = r.len();
            (0..n).any(|q| {
                r[q] == j
                    && ((r[(q + 1) % n] == i && r[(q + n - 1) % n] == k)
                        || (r[(q + 1) % n] == k && r[(q + n - 1) % n] == i))
            })
        })
    }

    /// The 1-4 distance of `i`-`j`-`k`-`l` planar (cis, or trans) with ideal angles.
    fn planar_14(&self, i: usize, j: usize, k: usize, l: usize, cis: bool) -> f64 {
        let ajk = self.bond_length(j, k);
        let aij = self.bond_length(i, j);
        let akl = self.bond_length(k, l);
        let tj = self.ring_angle(i, j, k);
        let tk = self.ring_angle(j, k, l);
        // j at the origin, k on the x axis, i above.
        let pi = [aij * geom::cos(tj), aij * geom::sin(tj), 0.0];
        let side = if cis { 1.0 } else { -1.0 };
        let pl = [ajk - akl * geom::cos(tk), side * akl * geom::sin(tk), 0.0];
        dist(pi, pl)
    }

    /// A start for the ring system: its rings as polygons, fused, spiro, bridged.
    fn layout(&mut self, sys: usize) -> Vec<V3> {
        let members = self.systems[sys].clone();
        let mut pos: Vec<Option<V3>> = vec![None; self.m.atoms.len()];
        let rings: Vec<Vec<usize>> = self
            .info
            .rings
            .iter()
            .filter(|r| r.iter().all(|&x| self.system_of[x] == sys))
            .cloned()
            .collect();
        let mut done = vec![false; rings.len()];
        let edge = 1.45;
        let mut z_side = 1.0;
        if rings.is_empty() {
            return members
                .iter()
                .map(|_| scale(self.rng.direction(), 1.5))
                .collect();
        }
        // First ring: the one sharing most atoms with the others.
        let first = (0..rings.len())
            .max_by_key(|&r| {
                let shared = rings[r]
                    .iter()
                    .filter(|x| rings.iter().filter(|q| q.contains(x)).count() > 1)
                    .count();
                (shared, rings[r].len())
            })
            .unwrap_or(0);
        let place_polygon =
            |ring: &[usize], pos: &mut Vec<Option<V3>>, center: V3, ex: V3, ey: V3| {
                let s = ring.len();
                let r = edge / (2.0 * geom::sin(std::f64::consts::PI / s as f64));
                for (q, &x) in ring.iter().enumerate() {
                    let t = std::f64::consts::TAU * q as f64 / s as f64;
                    pos[x] = Some(add(
                        center,
                        add(scale(ex, r * geom::cos(t)), scale(ey, r * geom::sin(t))),
                    ));
                }
            };
        place_polygon(
            &rings[first],
            &mut pos,
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        );
        done[first] = true;
        loop {
            // The ring with most atoms placed.
            let next = (0..rings.len())
                .filter(|&r| !done[r])
                .map(|r| (rings[r].iter().filter(|&&x| pos[x].is_some()).count(), r))
                .filter(|&(c, _)| c > 0)
                .max();
            let Some((count, r)) = next else {
                break;
            };
            done[r] = true;
            let ring = &rings[r];
            let s = ring.len();
            let placed_pts: Vec<V3> = pos.iter().flatten().copied().collect();
            let old_center = centroid(&placed_pts);
            if count == 1 {
                // Spiro: a polygon through the shared atom, across.
                let Some(q0) = ring.iter().position(|&x| pos[x].is_some()) else {
                    continue;
                };
                let u = pos[ring[q0]].unwrap_or([0.0; 3]);
                let away = unit(sub(u, old_center)).unwrap_or([1.0, 0.0, 0.0]);
                let radius = edge / (2.0 * geom::sin(std::f64::consts::PI / s as f64));
                let center = geom::axpy(u, radius, away);
                let ey = unit(cross(away, [0.0, 0.0, 1.0])).unwrap_or([0.0, 1.0, 0.0]);
                let ez = unit(cross(away, ey)).unwrap_or([0.0, 0.0, 1.0]);
                let rotated: Vec<usize> = (0..s).map(|q| ring[(q0 + q) % s]).collect();
                // ex points from the centre back to the shared atom.
                place_polygon(&rotated, &mut pos, center, scale(away, -1.0), ez);
                continue;
            }
            // Runs of unplaced atoms between placed ones.
            for q in 0..s {
                let x = ring[q];
                if pos[x].is_none() || pos[ring[(q + 1) % s]].is_some() {
                    continue;
                }
                // x placed, run starts at q+1.
                let mut run = Vec::new();
                let mut e = (q + 1) % s;
                while pos[ring[e]].is_none() {
                    run.push(ring[e]);
                    e = (e + 1) % s;
                }
                let (u, v) = (pos[x].unwrap_or([0.0; 3]), pos[ring[e]].unwrap_or([0.0; 3]));
                let bonded = self.adj[x].iter().any(|&(y, _)| y == ring[e]);
                if bonded && count == 2 {
                    // Fused on the bond x-ring[e]: a regular polygon away from the others.
                    let mid = scale(add(u, v), 0.5);
                    let half = dist(u, v) / 2.0;
                    let radius = edge / (2.0 * geom::sin(std::f64::consts::PI / s as f64));
                    let apothem = (radius * radius - half * half).max(0.0).sqrt();
                    let along = unit(sub(v, u)).unwrap_or([1.0, 0.0, 0.0]);
                    let mut w = sub(mid, old_center);
                    w = sub(w, scale(along, dot(w, along)));
                    let w = unit(w).unwrap_or_else(|| geom::perpendicular(along));
                    let center = geom::axpy(mid, apothem, w);
                    let a0 = sub(u, center);
                    let a1 = sub(v, center);
                    let nrm = unit(cross(a0, a1)).unwrap_or([0.0, 0.0, 1.0]);
                    let total = geom::acos(dot(a0, a1) / (norm(a0) * norm(a1)).max(1e-12));
                    let long = std::f64::consts::TAU - total;
                    let steps = run.len() + 1;
                    for (t, &y) in run.iter().enumerate() {
                        // From u the long way round to v (against the short arc).
                        let ang = -long * (t + 1) as f64 / steps as f64;
                        pos[y] = Some(add(center, rotate(a0, nrm, ang)));
                    }
                } else {
                    // A bridge: along the line from u to v, out of the plane.
                    let steps = run.len() + 1;
                    let lift = [0.0, 0.0, z_side * 1.2];
                    for (t, &y) in run.iter().enumerate() {
                        let f = (t + 1) as f64 / steps as f64;
                        let base = add(u, scale(sub(v, u), f));
                        let bump = scale(lift, (std::f64::consts::PI * f).sin().max(0.5));
                        pos[y] = Some(add(add(base, bump), scale(self.rng.direction(), 0.1)));
                    }
                    z_side = -z_side;
                }
            }
        }
        members
            .iter()
            .map(|&x| pos[x].unwrap_or_else(|| scale(self.rng.direction(), 1.5)))
            .collect()
    }
}

/// Wrap an angle into (-pi, pi].
fn wrap(a: f64) -> f64 {
    let t = std::f64::consts::TAU;
    let mut x = a % t;
    if x > std::f64::consts::PI {
        x -= t;
    }
    if x <= -std::f64::consts::PI {
        x += t;
    }
    x
}

/// All ordered choices of `k` of `n` items (as lists of indices), lexicographic.
fn permutations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    let mut used = vec![false; n];
    fn rec(n: usize, k: usize, cur: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        for v in 0..n {
            if !used[v] {
                used[v] = true;
                cur.push(v);
                rec(n, k, cur, used, out);
                cur.pop();
                used[v] = false;
            }
        }
    }
    if k <= n {
        rec(n, k, &mut cur, &mut used, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smiles::parse;

    fn build(s: &str) -> (Molecule, Vec<V3>) {
        let m = parse(s).unwrap();
        embed(&m, 1).unwrap_or_else(|e| panic!("{s}: {e}"))
    }

    #[test]
    fn small_molecules_have_sensible_geometry() {
        for s in [
            "C",
            "CCO",
            "C=C",
            "C#N",
            "c1ccccc1",
            "C1CC1",
            "C1CCCCC1",
            "CC(=O)O",
            "[NH4+]",
            "O",
            "C1CC2CCC1C2",
            "C12C3C4C1C5C2C3C45",
            "c1ccc2ccccc2c1",
            "C1CCC2(CC1)CCCC2",
            "[Na+].[Cl-]",
            "CS(=O)(=O)C",
            "FC(F)(F)C(F)(F)F",
        ] {
            let (m, x) = build(s);
            for b in &m.bonds {
                let d = dist(x[b.a], x[b.b]);
                assert!(
                    (0.8..2.0).contains(&d) || m.atoms[b.a].z > 10,
                    "{s}: bond {d}"
                );
            }
            assert_eq!(overlaps(&m, &x), 0, "{s}");
        }
    }

    #[test]
    fn stereo_is_kept() {
        for s in [
            "C[C@H](N)C(=O)O",
            "C[C@@H](N)C(=O)O",
            "F/C=C/F",
            "F/C=C\\F",
            "C/C=C/C=C\\C",
            "C[C@H]1CC[C@@H](C)CC1",
            "C[C@@]12CCCC[C@H]1CCCC2",
            "C[C@]12CCCC[C@H]1CCCC2",
            "O[C@H]1[C@H](O)[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
            "C[S@](=O)CC",
            "N[C@@H](Cc1ccccc1)C(=O)O",
        ] {
            let (m, x) = build(s);
            assert!(
                stereo_violations(&m, &x).is_empty(),
                "{s}: {:?}",
                stereo_violations(&m, &x)
            );
        }
    }

    /// Saturated six-membered rings are chairs whatever the seed: every torsion of the ring
    /// beyond 40 degrees, the signs alternating (a boat has two torsions near 0, a twist-boat
    /// no alternation). Up to 2.4.0 cyclohexane came out as a twist-boat from seeds 0 and 1.
    #[test]
    fn saturated_six_membered_rings_are_chairs() {
        for s in [
            "C1CCCCC1",
            "C1CCOCC1",
            "O1CCOCC1",
            "C1CCNCC1",
            "C1CCC2CCCCC2C1",
            "C[C@H]1CC[C@@H](C)CC1",
            "OC1CCC(CC1)C(=O)O",
        ] {
            let m = parse(s).unwrap();
            for seed in 0..6 {
                let (h, x) = embed(&m, seed).unwrap_or_else(|e| panic!("{s}: {e}"));
                for r in RingInfo::new(&h).rings.iter().filter(|r| r.len() == 6) {
                    let t: Vec<f64> = (0..6)
                        .map(|q| {
                            dihedral(
                                x[r[q]],
                                x[r[(q + 1) % 6]],
                                x[r[(q + 2) % 6]],
                                x[r[(q + 3) % 6]],
                            )
                            .to_degrees()
                        })
                        .collect();
                    let chair = t.iter().all(|v| v.abs() > 40.0)
                        && (0..6).all(|q| t[q] * t[(q + 1) % 6] < 0.0);
                    assert!(chair, "{s}, seed {seed}: torsions of the ring {t:?}");
                }
            }
        }
    }

    #[test]
    fn same_seed_same_structure() {
        let m = parse("CC(C)Cc1ccc(cc1)C(C)C(=O)O").unwrap();
        let (_, a) = embed(&m, 5).unwrap();
        let (_, b) = embed(&m, 5).unwrap();
        assert_eq!(a, b);
    }
}
