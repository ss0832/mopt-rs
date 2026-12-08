//! Structure edits on a molecule with coordinates: replace a group by a fragment (one to four
//! attachment ports), delete with hydrogen caps, insert a linker into a bond, contract or resize
//! a linker, excise a linker and join the cut ends, and replace ligands of a metal centre
//! (including a multidentate ligand by ligands of fewer donors). After an edit the shape is
//! tidied: a soft repulsion of the new atoms, then UFF ([`crate::uff`]) with optional frozen
//! atoms.
//!
//! Ported from `src/editing.rs` of mmff-rs 0.2.9 (github.com/ss0832/mmff-rs, ss0832,
//! GPL-3.0-or-later), a multi-port graph rewrite:
//!
//! 1. a selected atom grows into the smallest complete substituent whose bonds out of it match
//!    the ports of the fragment (breadth first over heavy atoms with their hydrogens; never
//!    into a ring), and the hydrogens of selected atoms go with them;
//! 2. the selection is removed and every bond out of it is recorded (outside atom, inside
//!    atom, order);
//! 3. ports are assigned to these bonds by a search over all assignments that keep the bond
//!    orders, minimizing the mismatch of distances, directions and projections between port
//!    pairs and bond pairs;
//! 4. a one-port fragment is aligned on the old bond axis (the port atom at the sum of the
//!    covalent radii from the outside atom) and turned about it, the angles of a Sobol sequence
//!    (I. M. Sobol, USSR Comput. Math. Math. Phys. 1967, 7, 86-112; its first dimension, the
//!    van der Corput sequence in Gray-code order), to the least overlap with the retained atoms;
//!    a fragment of several ports is fitted by the least-squares rotation of Horn (J. Opt. Soc.
//!    Am. A 1987, 4, 629-642);
//! 5. a soft repulsion moves the new atoms off the others (with their bonds held), UFF relaxes
//!    the result, and the edit is refused when a configuration of the graph or the side of a
//!    retained double bond was lost, or when hard-sphere overlaps remain.
//!
//! Not ported: periodic cells, SMARTS selectors, stable atom identifiers and coordination-site
//! records of mmff-rs. New here: a configuration (R/S, E/Z) of the graph whose neighbour was
//! replaced names the atom that took its place; the ligands are placed at the free sites of the
//! coordination polyhedron fitted to the donors that stay (mmff-rs takes the next sites of the
//! polyhedron in a fixed frame), the sites of the removed donors first.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeSet, VecDeque};

use crate::build::stereo_violations;
use crate::element;
use crate::error::ChemError;
use crate::fragments::Fragment;
use crate::geom::{
    self, add, dist, dot, fit_rotation, mat_vec, norm, rotation_between, scale, sub, unit, V3,
};
use crate::mol::{Atom, Bond, BondOrder, CisTrans, Molecule, Tetrahedral, IMPLICIT};
use crate::rings;
use crate::uff::{self, RelaxOptions};

/// A molecule with every hydrogen as an atom, and its coordinates (Angstrom).
#[derive(Clone, Debug, PartialEq)]
pub struct Structure {
    /// The molecular graph (hydrogens as atoms).
    pub molecule: Molecule,
    /// The coordinates (Angstrom).
    pub coords: Vec<V3>,
}

impl Structure {
    /// A structure of a molecule and its coordinates (the hydrogens of
    /// [`Atom::hydrogens`] must already be atoms).
    pub fn new(molecule: Molecule, coords: Vec<V3>) -> Result<Self, ChemError> {
        if molecule.atoms.len() != coords.len() {
            return Err(ChemError::Input(format!(
                "{} atoms and {} positions",
                molecule.atoms.len(),
                coords.len()
            )));
        }
        if molecule.atoms.iter().any(|a| a.hydrogens > 0) {
            return Err(ChemError::Input(
                "a structure needs its hydrogens as atoms (Molecule::with_explicit_hydrogens)"
                    .into(),
            ));
        }
        Ok(Self { molecule, coords })
    }
}

/// Options of the edits.
#[derive(Clone, Debug, PartialEq)]
pub struct EditOptions {
    /// Hard-sphere contacts are below this fraction of the sum of the van der Waals radii.
    pub clash_scale: f64,
    /// The turns about the bond tried for a one-port fragment.
    pub clash_trials: usize,
    /// The seed (the start in the Sobol sequence).
    pub seed: u64,
    /// Whether to relax with UFF after the edit.
    pub relax: bool,
    /// The most UFF steps.
    pub relax_iterations: usize,
    /// The UFF relaxation stops below this largest gradient component (kcal/mol/Angstrom).
    pub gradient_tolerance: f64,
    /// Atoms of the input that do not move in the relaxation.
    pub frozen: Vec<usize>,
    /// Refuse an edit that loses a configuration of the graph or the side of a retained double
    /// bond.
    pub preserve_stereo: bool,
    /// Refuse an edit that leaves hard-sphere contacts of the new atoms.
    pub check_clashes: bool,
    /// The most regions examined while growing a selection into a substituent.
    pub region_state_limit: usize,
}

impl Default for EditOptions {
    fn default() -> Self {
        Self {
            clash_scale: 0.75,
            clash_trials: 64,
            seed: 0,
            relax: true,
            relax_iterations: 300,
            gradient_tolerance: 0.5,
            frozen: Vec::new(),
            preserve_stereo: true,
            check_clashes: true,
            region_state_limit: 4096,
        }
    }
}

/// The result of an edit.
#[derive(Clone, Debug, PartialEq)]
pub struct EditResult {
    /// The new structure.
    pub structure: Structure,
    /// For every atom of the input, its index in the new structure (`None`: removed).
    pub old_to_new: Vec<Option<usize>>,
    /// The atoms that the edit added (indices in the new structure).
    pub added: Vec<usize>,
    /// The UFF energy after the relaxation (kcal/mol), if relaxed.
    pub energy: Option<f64>,
    /// Whether the relaxation reached its tolerance.
    pub converged: bool,
    /// The sum of the squared hard-sphere overlaps of the new atoms (Angstrom^2).
    pub clash_score: f64,
}

/// The arrangement of the donors around a metal centre for [`ligand`].
#[derive(Clone, Debug, PartialEq)]
pub enum CoordinationGeometry {
    /// Two sites.
    Linear,
    /// Three sites in a plane.
    TrigonalPlanar,
    /// Four sites.
    Tetrahedral,
    /// Four sites in a plane.
    SquarePlanar,
    /// Five sites.
    TrigonalBipyramidal,
    /// Six sites.
    Octahedral,
    /// Sites in the given directions.
    Custom(Vec<V3>),
}

impl CoordinationGeometry {
    /// The arrangement of a name (`linear`, `trigonal-planar`, `tetrahedral`, `square-planar`,
    /// `trigonal-bipyramidal`, `octahedral`).
    pub fn from_name(s: &str) -> Option<Self> {
        Some(
            match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
                "linear" => Self::Linear,
                "trigonal-planar" | "trigonal" => Self::TrigonalPlanar,
                "tetrahedral" => Self::Tetrahedral,
                "square-planar" => Self::SquarePlanar,
                "trigonal-bipyramidal" | "tbp" => Self::TrigonalBipyramidal,
                "octahedral" => Self::Octahedral,
                _ => return None,
            },
        )
    }

    /// The unit vectors of the sites.
    pub fn directions(&self) -> Result<Vec<V3>, ChemError> {
        let s3 = 3f64.sqrt() / 2.0;
        let raw: Vec<V3> = match self {
            Self::Linear => vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            Self::TrigonalPlanar => vec![[1.0, 0.0, 0.0], [-0.5, s3, 0.0], [-0.5, -s3, 0.0]],
            Self::Tetrahedral => vec![
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ],
            Self::SquarePlanar => vec![
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            Self::TrigonalBipyramidal => vec![
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
                [-0.5, s3, 0.0],
                [-0.5, -s3, 0.0],
            ],
            Self::Octahedral => vec![
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            Self::Custom(v) => v.clone(),
        };
        let out: Option<Vec<V3>> = raw.into_iter().map(unit).collect();
        match out {
            Some(v) if !v.is_empty() => Ok(v),
            _ => Err(ChemError::Edit(
                "the coordination geometry has no valid directions".into(),
            )),
        }
    }
}

/// A bond out of the removed region.
#[derive(Clone, Debug)]
struct Boundary {
    outside: usize,
    inside: usize,
    outside_position: V3,
    target_position: V3,
    order: BondOrder,
}

fn boundary_direction(b: &Boundary) -> Result<V3, ChemError> {
    unit(sub(b.outside_position, b.target_position))
        .ok_or_else(|| ChemError::Edit("a bond out of the selection has coincident ends".into()))
}

/// The structure being built by an edit.
struct Draft {
    molecule: Molecule,
    coords: Vec<V3>,
    old_to_new: Vec<Option<usize>>,
    added: Vec<usize>,
    /// Old atom removed -> new atom that takes its place as neighbour of `of` (old index).
    substitutes: Vec<(usize, usize, usize)>,
}

fn check_indices(s: &Structure, atoms: &[usize]) -> Result<(), ChemError> {
    if let Some(&i) = atoms.iter().find(|&&i| i >= s.molecule.atoms.len()) {
        return Err(ChemError::Edit(format!("no atom {}", i + 1)));
    }
    Ok(())
}

fn with_attached_hydrogens(m: &Molecule, selected: &BTreeSet<usize>) -> BTreeSet<usize> {
    let mut grown = selected.clone();
    for b in &m.bonds {
        for (near, far) in [(b.a, b.b), (b.b, b.a)] {
            if selected.contains(&near) && m.atoms[far].z == 1 {
                grown.insert(far);
            }
        }
    }
    grown
}

fn region_boundary(m: &Molecule, region: &BTreeSet<usize>) -> (usize, BTreeSet<usize>) {
    let mut count = 0;
    let mut outside = BTreeSet::new();
    for b in &m.bonds {
        let (ia, ib) = (region.contains(&b.a), region.contains(&b.b));
        if ia != ib {
            count += 1;
            outside.insert(if ia { b.b } else { b.a });
        }
    }
    (count, outside)
}

fn cyclic_atoms(m: &Molecule) -> BTreeSet<usize> {
    let cyclic = rings::cyclic_bonds(m);
    let mut out = BTreeSet::new();
    for (k, b) in m.bonds.iter().enumerate() {
        if cyclic[k] {
            out.insert(b.a);
            out.insert(b.b);
        }
    }
    out
}

/// The smallest complete substituents that contain `selected` and have `ports` bonds out.
fn replacement_regions(
    m: &Molecule,
    selected: &BTreeSet<usize>,
    ports: usize,
    limit: usize,
) -> Result<Vec<BTreeSet<usize>>, ChemError> {
    let initial = with_attached_hydrogens(m, selected);
    let (count, _) = region_boundary(m, &initial);
    if count <= ports || ports == 0 {
        return Ok(vec![initial]);
    }
    let ring = cyclic_atoms(m);
    if selected.iter().any(|i| ring.contains(i)) {
        return Err(ChemError::Edit(
            "a selection that starts in a ring is not grown into a substituent; select the whole \
             group to replace"
                .into(),
        ));
    }
    let heavy = |r: &BTreeSet<usize>| r.iter().filter(|&&i| m.atoms[i].z != 1).count();
    let initial_heavy = heavy(&initial);
    let mut queue = VecDeque::from([initial.clone()]);
    let mut visited: BTreeSet<Vec<usize>> = BTreeSet::from([initial.iter().copied().collect()]);
    let mut solutions = Vec::new();
    let mut best: Option<usize> = None;
    let mut blocked = false;
    while let Some(region) = queue.pop_front() {
        let added = heavy(&region).saturating_sub(initial_heavy);
        if best.is_some_and(|b| added > b) {
            break;
        }
        let (count, outside) = region_boundary(m, &region);
        if count == ports {
            if region.len() < m.atoms.len() {
                best = Some(added);
                solutions.push(region);
            }
            continue;
        }
        if best.is_some() {
            continue;
        }
        for o in outside {
            if ring.contains(&o) {
                blocked = true;
                continue;
            }
            let mut grown = region.clone();
            grown.insert(o);
            let grown = with_attached_hydrogens(m, &grown);
            if grown.len() == m.atoms.len() {
                continue;
            }
            if visited.insert(grown.iter().copied().collect()) {
                if visited.len() > limit {
                    return Err(ChemError::Edit(format!(
                        "growing the selection into a substituent passed {limit} regions; select \
                         the whole group"
                    )));
                }
                queue.push_back(grown);
            }
        }
    }
    if solutions.is_empty() {
        return Err(ChemError::Edit(if blocked {
            "the selection would have to grow into a ring; select the whole group".into()
        } else {
            format!("the selection has {count} bonds out of it and no substituent around it has {ports}")
        }));
    }
    solutions.sort_by_key(|r| r.iter().copied().collect::<Vec<_>>());
    Ok(solutions)
}

fn boundaries_of(s: &Structure, region: &BTreeSet<usize>) -> Vec<Boundary> {
    let mut out = Vec::new();
    for b in &s.molecule.bonds {
        let (ia, ib) = (region.contains(&b.a), region.contains(&b.b));
        if ia == ib {
            continue;
        }
        let (outside, inside) = if ia { (b.b, b.a) } else { (b.a, b.b) };
        out.push(Boundary {
            outside,
            inside,
            outside_position: s.coords[outside],
            target_position: s.coords[inside],
            order: b.order,
        });
    }
    out.sort_by_key(|x| (x.outside, x.inside));
    out
}

fn pair_cost(
    f: &Fragment,
    pi: usize,
    pj: usize,
    bs: &[Boundary],
    bi: usize,
    bj: usize,
) -> Result<f64, ChemError> {
    let (p1, p2) = (&f.ports[pi], &f.ports[pj]);
    let sd = sub(f.coords[p2.atom], f.coords[p1.atom]);
    let td = sub(bs[bj].target_position, bs[bi].target_position);
    let (sl, tl) = (norm(sd), norm(td));
    let scale_ = sl.max(tl).max(1.0);
    let distance_cost = ((sl - tl) / scale_).powi(2);
    let (d1, d2) = (p1.direction, p2.direction);
    let (b1, b2) = (boundary_direction(&bs[bi])?, boundary_direction(&bs[bj])?);
    let direction_cost = (dot(d1, d2) - dot(b1, b2)).powi(2);
    let projection_cost = match (unit(sd), unit(td)) {
        (Some(sa), Some(ta)) => {
            (dot(d1, sa) - dot(b1, ta)).powi(2) + (dot(d2, sa) - dot(b2, ta)).powi(2)
        }
        _ => 0.0,
    };
    Ok(distance_cost + direction_cost + projection_cost)
}

/// The best assignment of the ports of `f` to `bs` (port k -> boundary), keeping orders.
fn port_assignment(
    f: &Fragment,
    bs: &[Boundary],
    check_order: bool,
) -> Result<Vec<usize>, ChemError> {
    if f.ports.len() > bs.len() {
        return Err(ChemError::Edit(format!(
            "the fragment has {} ports for {} bonds",
            f.ports.len(),
            bs.len()
        )));
    }
    for b in bs {
        boundary_direction(b)?;
    }
    struct Search<'a> {
        f: &'a Fragment,
        bs: &'a [Boundary],
        check_order: bool,
        used: Vec<bool>,
        cur: Vec<usize>,
        best: Option<(f64, Vec<usize>)>,
    }
    impl Search<'_> {
        fn visit(&mut self, port: usize, score: f64) -> Result<(), ChemError> {
            if let Some((b, _)) = &self.best {
                if score > *b + 1e-10 * (1.0 + b.abs()) {
                    return Ok(());
                }
            }
            if port == self.f.ports.len() {
                if self
                    .best
                    .as_ref()
                    .is_none_or(|(b, _)| score < *b - 1e-10 * (1.0 + b.abs()))
                {
                    self.best = Some((score, self.cur.clone()));
                }
                return Ok(());
            }
            for k in 0..self.bs.len() {
                if self.used[k]
                    || (self.check_order && self.f.ports[port].order != self.bs[k].order)
                {
                    continue;
                }
                let mut inc = 0.0;
                for prev in 0..port {
                    inc += pair_cost(self.f, prev, port, self.bs, self.cur[prev], k)?;
                }
                self.used[k] = true;
                self.cur.push(k);
                self.visit(port + 1, score + inc)?;
                self.cur.pop();
                self.used[k] = false;
            }
            Ok(())
        }
    }
    let mut s = Search {
        f,
        bs,
        check_order,
        used: vec![false; bs.len()],
        cur: Vec::new(),
        best: None,
    };
    s.visit(0, 0.0)?;
    s.best.map(|(_, a)| a).ok_or_else(|| {
        ChemError::Edit("no assignment of the ports keeps the orders of the bonds".into())
    })
}

/// The boundary with its target at the covalent distance of the new atom (by bond order).
fn adjusted(b: &Boundary, z_out: u8, z_in: u8) -> Result<Boundary, ChemError> {
    let outward = unit(sub(b.target_position, b.outside_position))
        .ok_or_else(|| ChemError::Edit("a bond out of the selection has length zero".into()))?;
    let factor = match b.order {
        BondOrder::Double => 0.90,
        BondOrder::Triple => 0.84,
        BondOrder::Aromatic => 0.93,
        _ => 1.0,
    };
    let d = (element::single_radius(z_out) + element::single_radius(z_in)) * factor;
    let mut out = b.clone();
    out.target_position = geom::axpy(b.outside_position, d, outward);
    Ok(out)
}

/// The fragment coordinates placed on the assigned boundaries (one per port).
fn place_fragment(f: &Fragment, bs: &[Boundary]) -> Result<Vec<V3>, ChemError> {
    let n = f.molecule.atoms.len();
    let comps = f.molecule.components();
    let mut placed = f.coords.clone();
    for comp in comps {
        let ports: Vec<usize> = (0..f.ports.len())
            .filter(|&k| comp.contains(&f.ports[k].atom))
            .collect();
        if ports.is_empty() {
            return Err(ChemError::Edit("a part of the fragment has no port".into()));
        }
        let (r, t) = if ports.len() == 1 {
            let p = &f.ports[ports[0]];
            let r = rotation_between(p.direction, boundary_direction(&bs[ports[0]])?);
            let t = sub(bs[ports[0]].target_position, mat_vec(&r, f.coords[p.atom]));
            (r, t)
        } else {
            let mut src = Vec::new();
            let mut tgt = Vec::new();
            for &k in &ports {
                let p = &f.ports[k];
                src.push(f.coords[p.atom]);
                src.push(add(f.coords[p.atom], p.direction));
                tgt.push(bs[k].target_position);
                tgt.push(add(bs[k].target_position, boundary_direction(&bs[k])?));
            }
            fit_rotation(&src, &tgt)
        };
        for &i in &comp {
            if i < n {
                placed[i] = add(mat_vec(&r, f.coords[i]), t);
            }
        }
    }
    Ok(placed)
}

/// The `k`-th point of the first dimension of the Sobol sequence (Gray-code order).
fn sobol_1d(k: u64) -> f64 {
    let g = (k ^ (k >> 1)) as u32;
    f64::from(g.reverse_bits()) / 4_294_967_296.0
}

/// Turn a one-port fragment about its bond to the least crowding of `retained`.
fn repair_rotation(
    positions: &mut Vec<V3>,
    f: &Fragment,
    retained: &[V3],
    bs: &[Boundary],
    o: &EditOptions,
) {
    if f.ports.len() != 1 || positions.len() <= 1 || bs.is_empty() {
        return;
    }
    let origin = positions[f.ports[0].atom];
    let axis = unit(sub(origin, bs[0].outside_position)).unwrap_or([1.0, 0.0, 0.0]);
    let score = |pts: &[V3]| -> f64 {
        let mut s = 0.0;
        for p in pts {
            for q in retained {
                let r2 = dot(sub(*p, *q), sub(*p, *q)).max(1e-8);
                s += 1.0 / (r2 * r2 * r2);
            }
        }
        s
    };
    let mut best = positions.clone();
    let mut best_score = score(&best);
    let skip = o.seed % 1024;
    for k in 0..o.clash_trials as u64 {
        let angle = std::f64::consts::TAU * sobol_1d(skip + k);
        let trial: Vec<V3> = positions
            .iter()
            .map(|p| add(origin, geom::rotate(sub(*p, origin), axis, angle)))
            .collect();
        let s = score(&trial);
        if s < best_score {
            best = trial;
            best_score = s;
        }
    }
    *positions = best;
}

/// Remove `region`, add `fragment` on the bonds out of it (assigned by `assignment`) or caps.
fn rewrite(
    s: &Structure,
    region: &BTreeSet<usize>,
    fragment: Option<&Fragment>,
    caps: bool,
    o: &EditOptions,
) -> Result<Draft, ChemError> {
    let m = &s.molecule;
    if region.is_empty() || region.len() >= m.atoms.len() {
        return Err(ChemError::Edit(
            "an edit must keep at least one atom".into(),
        ));
    }
    let bs = boundaries_of(s, region);
    if let Some(f) = fragment {
        if f.ports.len() != bs.len() {
            return Err(ChemError::Edit(format!(
                "the fragment {} has {} ports for {} bonds out of the selection",
                f.name,
                f.ports.len(),
                bs.len()
            )));
        }
    }
    let mut d = keep(s, region);
    if let Some(f) = fragment {
        let assign = port_assignment(f, &bs, true)?;
        let assigned: Vec<Boundary> = assign
            .iter()
            .enumerate()
            .map(|(k, &b)| {
                adjusted(
                    &bs[b],
                    m.atoms[bs[b].outside].z,
                    f.molecule.atoms[f.ports[k].atom].z,
                )
            })
            .collect::<Result<_, _>>()?;
        let mut pos = place_fragment(f, &assigned)?;
        repair_rotation(&mut pos, f, &d.coords, &assigned, o);
        let offset = append_fragment(&mut d, f, &pos);
        for (k, b) in assigned.iter().enumerate() {
            let (Some(out), port_atom) = (d.old_to_new[b.outside], offset + f.ports[k].atom) else {
                continue;
            };
            d.molecule.bonds.push(Bond::new(out, port_atom, b.order));
            d.substitutes.push((b.outside, b.inside, port_atom));
        }
    } else if caps {
        for b in &bs {
            let Some(out) = d.old_to_new[b.outside] else {
                continue;
            };
            let count = match b.order {
                BondOrder::Dative => 0,
                o => o.valence().max(1),
            };
            let along = unit(sub(b.target_position, b.outside_position)).unwrap_or([1.0, 0.0, 0.0]);
            let length = element::single_radius(m.atoms[b.outside].z) + element::single_radius(1);
            let side = geom::perpendicular(along);
            for k in 0..count {
                let dir = if k == 0 {
                    along
                } else {
                    let ang = if k == 1 { 1.2 } else { -1.2 };
                    geom::rotate(along, side, ang)
                };
                let h = d.molecule.add_atom(Atom::new(1));
                d.coords.push(geom::axpy(b.outside_position, length, dir));
                d.molecule.bonds.push(Bond::new(out, h, BondOrder::Single));
                d.added.push(h);
                if k == 0 {
                    d.substitutes.push((b.outside, b.inside, h));
                }
            }
            // The atom lost a pi bond to the removed region: its bond orders drop with it.
        }
    }
    Ok(d)
}

/// The retained atoms of `s` without `region`, with their bonds.
fn keep(s: &Structure, region: &BTreeSet<usize>) -> Draft {
    let m = &s.molecule;
    let mut old_to_new = vec![None; m.atoms.len()];
    let mut mol = Molecule::new();
    let mut coords = Vec::new();
    for (i, a) in m.atoms.iter().enumerate() {
        if !region.contains(&i) {
            old_to_new[i] = Some(mol.add_atom(a.clone()));
            coords.push(s.coords[i]);
        }
    }
    for b in &m.bonds {
        if let (Some(a), Some(c)) = (old_to_new[b.a], old_to_new[b.b]) {
            mol.bonds.push(Bond { a, b: c, ..*b });
        }
    }
    Draft {
        molecule: mol,
        coords,
        old_to_new,
        added: Vec::new(),
        substitutes: Vec::new(),
    }
}

/// Add the atoms and bonds of `f` at `pos`; the index of its first atom.
fn append_fragment(d: &mut Draft, f: &Fragment, pos: &[V3]) -> usize {
    let offset = d.molecule.atoms.len();
    for (a, p) in f.molecule.atoms.iter().zip(pos) {
        let i = d.molecule.add_atom(a.clone());
        d.coords.push(*p);
        d.added.push(i);
    }
    for b in &f.molecule.bonds {
        d.molecule.bonds.push(Bond {
            a: b.a + offset,
            b: b.b + offset,
            ..*b
        });
    }
    for t in &f.molecule.tetrahedral {
        d.molecule.tetrahedral.push(Tetrahedral {
            center: t.center + offset,
            neighbors: t
                .neighbors
                .map(|n| if n == IMPLICIT { n } else { n + offset }),
            clockwise: t.clockwise,
        });
    }
    for c in &f.molecule.cis_trans {
        d.molecule.cis_trans.push(CisTrans {
            a: c.a + offset,
            b: c.b + offset,
            ref_a: c.ref_a + offset,
            ref_b: c.ref_b + offset,
            trans: c.trans,
        });
    }
    offset
}

/// The configurations of the input carried into the draft: a removed neighbour is named by the
/// atom that took its place (`substitutes`), else the configuration is dropped.
fn carry_stereo(s: &Structure, d: &mut Draft) {
    let m = &s.molecule;
    let map = |of: usize, x: usize, d: &Draft| -> Option<usize> {
        if x == IMPLICIT {
            return Some(IMPLICIT);
        }
        d.substitutes
            .iter()
            .find(|&&(o, inside, _)| o == of && inside == x)
            .map(|&(_, _, n)| n)
            .or(d.old_to_new[x])
    };
    let mut tet = Vec::new();
    for t in &m.tetrahedral {
        let Some(center) = d.old_to_new[t.center] else {
            continue;
        };
        let nb = t.neighbors.map(|x| map(t.center, x, d));
        if let [Some(a), Some(b), Some(c), Some(e)] = nb {
            tet.push(Tetrahedral {
                center,
                neighbors: [a, b, c, e],
                clockwise: t.clockwise,
            });
        }
    }
    let mut ct = Vec::new();
    for c in &m.cis_trans {
        let (Some(a), Some(b)) = (d.old_to_new[c.a], d.old_to_new[c.b]) else {
            continue;
        };
        if let (Some(ra), Some(rb)) = (map(c.a, c.ref_a, d), map(c.b, c.ref_b, d)) {
            ct.push(CisTrans {
                a,
                b,
                ref_a: ra,
                ref_b: rb,
                trans: c.trans,
            });
        }
    }
    // Configurations brought by the fragment stay; the carried ones come first.
    tet.append(&mut d.molecule.tetrahedral);
    ct.append(&mut d.molecule.cis_trans);
    d.molecule.tetrahedral = tet;
    d.molecule.cis_trans = ct;
}

/// The sides of the retained double bonds (first other neighbour of each end, by index).
fn double_bond_sides(m: &Molecule, x: &[V3]) -> Vec<(usize, usize, usize, usize, f64)> {
    let adj = m.neighbors();
    let mut out = Vec::new();
    for b in &m.bonds {
        if b.kekule != BondOrder::Double || b.order == BondOrder::Aromatic {
            continue;
        }
        let first = |c: usize, other: usize| adj[c].iter().copied().filter(|&n| n != other).min();
        if let (Some(l), Some(r)) = (first(b.a, b.b), first(b.b, b.a)) {
            if let Some(o) = orientation(x, b.a, b.b, l, r) {
                out.push((b.a, b.b, l, r, o));
            }
        }
    }
    out
}

fn orientation(x: &[V3], a: usize, b: usize, l: usize, r: usize) -> Option<f64> {
    let axis = unit(sub(x[b], x[a]))?;
    let lv = sub(x[l], x[a]);
    let rv = sub(x[r], x[b]);
    let ln = unit(sub(lv, scale(axis, dot(lv, axis))))?;
    let rn = unit(sub(rv, scale(axis, dot(rv, axis))))?;
    let o = dot(ln, rn);
    (o.abs() > 1e-8).then_some(o)
}

/// Graph distances up to `limit` (larger: `usize::MAX`), from every atom.
fn within(m: &Molecule, limit: usize) -> Vec<Vec<usize>> {
    let adj = m.neighbors();
    (0..m.atoms.len())
        .map(|s| {
            let mut seen = vec![usize::MAX; m.atoms.len()];
            seen[s] = 0;
            let mut q = VecDeque::from([s]);
            let mut out = Vec::new();
            while let Some(v) = q.pop_front() {
                if seen[v] >= limit {
                    continue;
                }
                for &w in &adj[v] {
                    if seen[w] == usize::MAX {
                        seen[w] = seen[v] + 1;
                        out.push(w);
                        q.push_back(w);
                    }
                }
            }
            out.sort_unstable();
            out
        })
        .collect()
}

/// Move the new atoms off the others: overlaps beyond three bonds pushed apart, the bonds of
/// the new atoms held at their lengths (a soft repulsion, as mmff-rs before its force field).
fn soft_repulsion(d: &mut Draft, o: &EditOptions) {
    if d.added.is_empty() {
        return;
    }
    let n = d.coords.len();
    let mut mobile = vec![false; n];
    for &i in &d.added {
        mobile[i] = true;
    }
    let near = within(&d.molecule, 3);
    let pairs: Vec<(usize, usize, f64)> = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .filter(|&(i, j)| (mobile[i] || mobile[j]) && near[i].binary_search(&j).is_err())
        .map(|(i, j)| {
            let cut = o.clash_scale
                * (element::vdw_radius(d.molecule.atoms[i].z)
                    + element::vdw_radius(d.molecule.atoms[j].z));
            (i, j, cut)
        })
        .collect();
    let bonds: Vec<(usize, usize, f64)> = d
        .molecule
        .bonds
        .iter()
        .filter(|b| mobile[b.a] || mobile[b.b])
        .map(|b| (b.a, b.b, dist(d.coords[b.a], d.coords[b.b])))
        .collect();
    let opts = RelaxOptions {
        max_iterations: 50,
        gradient_tolerance: 1e-5,
        frozen: Vec::new(),
        max_step: 0.13,
    };
    let r = uff::minimize(&d.coords, &mobile, &opts, &mut |x: &[V3], g: &mut [V3]| {
        for v in g.iter_mut() {
            *v = [0.0; 3];
        }
        let mut e = 0.0;
        for &(i, j, cut) in &pairs {
            let dv = sub(x[j], x[i]);
            let r = norm(dv).max(1e-8);
            if r < cut {
                let ov = cut - r;
                e += 0.5 * ov * ov;
                let gi = scale(dv, ov / r);
                g[i] = add(g[i], gi);
                g[j] = sub(g[j], gi);
            }
        }
        for &(i, j, r0) in &bonds {
            let dv = sub(x[j], x[i]);
            let r = norm(dv).max(1e-8);
            let diff = r - r0;
            e += 10.0 * diff * diff;
            let gj = scale(dv, 20.0 * diff / r);
            g[i] = sub(g[i], gj);
            g[j] = add(g[j], gj);
        }
        e
    });
    d.coords = r.coords;
}

/// Hard-sphere overlaps of the new atoms beyond three bonds.
fn clash_score(d: &Draft, scale_: f64) -> f64 {
    let n = d.coords.len();
    let mut added = vec![false; n];
    for &i in &d.added {
        added[i] = true;
    }
    let near = within(&d.molecule, 3);
    let mut s = 0.0;
    for i in 0..n {
        for j in i + 1..n {
            if (!added[i] && !added[j]) || near[i].binary_search(&j).is_ok() {
                continue;
            }
            let cut = scale_
                * (element::vdw_radius(d.molecule.atoms[i].z)
                    + element::vdw_radius(d.molecule.atoms[j].z));
            let r = dist(d.coords[i], d.coords[j]);
            if r < cut {
                s += (cut - r).powi(2);
            }
        }
    }
    s
}

/// The common end of every edit: repulsion, UFF, checks.
fn finish(s: &Structure, mut d: Draft, o: &EditOptions) -> Result<EditResult, ChemError> {
    carry_stereo(s, &mut d);
    // The aromaticity of the new graph (a cut ring loses it, a fragment keeps its own).
    let sides = double_bond_sides(&s.molecule, &s.coords);
    soft_repulsion(&mut d, o);
    let mut energy = None;
    let mut converged = false;
    if o.relax {
        let mut work = d.molecule.clone();
        for a in &mut work.atoms {
            if a.z == 0 {
                a.z = 6;
            }
        }
        if let Ok(ff) = uff::Uff::new(&work) {
            let frozen: Vec<usize> = o
                .frozen
                .iter()
                .filter_map(|&i| d.old_to_new.get(i).copied().flatten())
                .collect();
            let r = uff::relax_with(
                &ff,
                &d.coords,
                &RelaxOptions {
                    max_iterations: o.relax_iterations,
                    gradient_tolerance: o.gradient_tolerance,
                    frozen,
                    max_step: 0.3,
                },
            );
            d.coords = r.coords;
            energy = Some(r.energy);
            converged = r.converged;
        }
    }
    if o.preserve_stereo {
        let lost = stereo_violations(&d.molecule, &d.coords);
        if !lost.is_empty() {
            return Err(ChemError::Edit(format!(
                "the edit lost configurations: {}",
                lost.join(", ")
            )));
        }
        for &(a, b, l, r, before) in &sides {
            let (Some(na), Some(nb)) = (d.old_to_new[a], d.old_to_new[b]) else {
                continue;
            };
            if !d
                .molecule
                .bonds
                .iter()
                .any(|x| x.joins(na, nb) && x.kekule == BondOrder::Double)
            {
                continue;
            }
            let adj = d.molecule.neighbors();
            let pick = |c: usize, other: usize, old: usize| -> Option<usize> {
                d.old_to_new[old]
                    .filter(|x| adj[c].contains(x))
                    .or_else(|| adj[c].iter().copied().filter(|&x| x != other).min())
            };
            let (Some(nl), Some(nr)) = (pick(na, nb, l), pick(nb, na, r)) else {
                continue;
            };
            // The substituent that replaced an old one keeps the old one's side.
            let same_l = d.old_to_new[l] == Some(nl)
                || d.substitutes
                    .iter()
                    .any(|&(o_, i_, n_)| o_ == a && i_ == l && n_ == nl);
            let same_r = d.old_to_new[r] == Some(nr)
                || d.substitutes
                    .iter()
                    .any(|&(o_, i_, n_)| o_ == b && i_ == r && n_ == nr);
            if !(same_l && same_r) {
                continue;
            }
            if let Some(after) = orientation(&d.coords, na, nb, nl, nr) {
                if after.signum() != before.signum() {
                    return Err(ChemError::Edit(format!(
                        "the edit turned the double bond {}={} over",
                        a + 1,
                        b + 1
                    )));
                }
            }
        }
    }
    let clash = clash_score(&d, o.clash_scale);
    if o.check_clashes && clash > 1e-10 {
        return Err(ChemError::Edit(format!(
            "the edit left atoms in contact (overlap score {clash:.3e} Angstrom^2)"
        )));
    }
    Ok(EditResult {
        structure: Structure {
            molecule: d.molecule,
            coords: d.coords,
        },
        old_to_new: d.old_to_new,
        added: d.added,
        energy,
        converged,
        clash_score: clash,
    })
}

/// Replace the group of `target` (grown into the smallest complete substituent whose bonds out
/// of it match the ports of `fragment`; hydrogens of selected atoms go with them) by
/// `fragment`.
pub fn replace(
    s: &Structure,
    target: &[usize],
    fragment: &Fragment,
    o: &EditOptions,
) -> Result<EditResult, ChemError> {
    check_indices(s, target)?;
    let selected: BTreeSet<usize> = target.iter().copied().collect();
    let regions = replacement_regions(
        &s.molecule,
        &selected,
        fragment.ports.len(),
        o.region_state_limit,
    )?;
    let region = regions
        .into_iter()
        .next()
        .ok_or_else(|| ChemError::Edit("no region to replace".into()))?;
    let d = rewrite(s, &region, Some(fragment), false, o)?;
    finish(s, d, o)
}

/// Delete `target` (with the hydrogens on it); every bond out of it gets a hydrogen (as many
/// as its order) when `caps`, else the atoms keep the open valences.
pub fn delete(
    s: &Structure,
    target: &[usize],
    caps: bool,
    o: &EditOptions,
) -> Result<EditResult, ChemError> {
    check_indices(s, target)?;
    let selected: BTreeSet<usize> = target.iter().copied().collect();
    let region = with_attached_hydrogens(&s.molecule, &selected);
    let d = rewrite(s, &region, None, caps, o)?;
    finish(s, d, o)
}

/// Insert the two-port `fragment` into the bond `left`-`right` (a methylene into a chain).
pub fn insert(
    s: &Structure,
    left: usize,
    right: usize,
    fragment: &Fragment,
    o: &EditOptions,
) -> Result<EditResult, ChemError> {
    check_indices(s, &[left, right])?;
    if fragment.ports.len() != 2 {
        return Err(ChemError::Edit("an inserted linker needs two ports".into()));
    }
    let Some(k) = s.molecule.bond_between(left, right) else {
        return Err(ChemError::Edit(format!(
            "atoms {} and {} are not bonded",
            left + 1,
            right + 1
        )));
    };
    let removed = s.molecule.bonds[k];
    let delta = sub(s.coords[right], s.coords[left]);
    let bs = vec![
        Boundary {
            outside: left,
            inside: right,
            outside_position: s.coords[left],
            target_position: geom::axpy(s.coords[left], 0.33, delta),
            order: removed.order,
        },
        Boundary {
            outside: right,
            inside: left,
            outside_position: s.coords[right],
            target_position: geom::axpy(s.coords[left], 0.67, delta),
            order: removed.order,
        },
    ];
    let assign = port_assignment(fragment, &bs, true)?;
    let assigned: Vec<Boundary> = assign.iter().map(|&b| bs[b].clone()).collect();
    let pos = place_fragment(fragment, &assigned)?;
    let mut d = keep(s, &BTreeSet::new());
    d.molecule.bonds.retain(|b| !b.joins(left, right));
    let offset = append_fragment(&mut d, fragment, &pos);
    for (p, b) in assigned.iter().enumerate() {
        let port_atom = offset + fragment.ports[p].atom;
        d.molecule
            .bonds
            .push(Bond::new(b.outside, port_atom, b.order));
        d.substitutes.push((b.outside, b.inside, port_atom));
    }
    let mut out = finish(s, d, o)?;
    out.old_to_new = (0..s.molecule.atoms.len()).map(Some).collect();
    Ok(out)
}

/// Replace the linker `target` by a shorter two-port `fragment`, or, without a fragment,
/// remove it and join the cut ends ([`excise`] with a single bond).
pub fn contract(
    s: &Structure,
    target: &[usize],
    fragment: Option<&Fragment>,
    o: &EditOptions,
) -> Result<EditResult, ChemError> {
    match fragment {
        Some(f) => replace(s, target, f, o),
        None => excise(s, target, BondOrder::Single, o),
    }
}

/// Replace the linker `target` by the two-port `fragment` (longer or shorter).
pub fn resize(
    s: &Structure,
    target: &[usize],
    fragment: &Fragment,
    o: &EditOptions,
) -> Result<EditResult, ChemError> {
    replace(s, target, fragment, o)
}

/// Remove the bridge `target` (with its hydrogens; exactly two bonds out of it) and bond the
/// two atoms it bridged by a bond of `order`; when they are no longer joined otherwise, one side
/// is moved rigidly so that the new bond has its length.
pub fn excise(
    s: &Structure,
    target: &[usize],
    order: BondOrder,
    o: &EditOptions,
) -> Result<EditResult, ChemError> {
    check_indices(s, target)?;
    let m = &s.molecule;
    let selected: BTreeSet<usize> = target.iter().copied().collect();
    let region = with_attached_hydrogens(m, &selected);
    if region.is_empty() || region.len() >= m.atoms.len() {
        return Err(ChemError::Edit(
            "an edit must keep at least one atom".into(),
        ));
    }
    let bs = boundaries_of(s, &region);
    if bs.len() != 2 {
        return Err(ChemError::Edit(format!(
            "excision joins the two atoms a bridge connects: the selection must have two bonds out \
             of it, it has {} (delete a terminal group instead)",
            bs.len()
        )));
    }
    let (left, right) = (bs[0].outside, bs[1].outside);
    if left == right {
        return Err(ChemError::Edit(
            "both bonds out of the selection reach the same atom".into(),
        ));
    }
    // The atoms that follow `right` once the bridge is gone.
    let adj = m.neighbors();
    let mut side = BTreeSet::from([right]);
    let mut stack = vec![right];
    while let Some(v) = stack.pop() {
        for &w in &adj[v] {
            if !region.contains(&w) && side.insert(w) {
                stack.push(w);
            }
        }
    }
    let mut moved = s.clone();
    if !side.contains(&left) {
        let o_ = order.numeric();
        let target_len = element::covalent_radius(m.atoms[left].z, o_)
            + element::covalent_radius(m.atoms[right].z, o_);
        let span = sub(s.coords[right], s.coords[left]);
        if let Some(dir) = unit(span) {
            let shift = scale(dir, target_len - norm(span));
            for &a in &side {
                moved.coords[a] = add(moved.coords[a], shift);
            }
        }
    }
    let mut d = keep(&moved, &region);
    if let (Some(a), Some(b)) = (d.old_to_new[left], d.old_to_new[right]) {
        d.molecule.bonds.push(Bond::new(a, b, order));
        d.substitutes.push((left, bs[0].inside, b));
        d.substitutes.push((right, bs[1].inside, a));
    }
    finish(s, d, o)
}

/// The atoms of the ligand of `center` that contains `atom` (all atoms reached from it without
/// passing the centre).
fn ligand_atoms(m: &Molecule, center: usize, atom: usize) -> BTreeSet<usize> {
    let adj = m.neighbors();
    let mut seen = BTreeSet::from([atom]);
    let mut stack = vec![atom];
    while let Some(v) = stack.pop() {
        for &w in &adj[v] {
            if w != center && seen.insert(w) {
                stack.push(w);
            }
        }
    }
    seen
}

/// Replace ligands of the metal `center`: remove the ligands that contain the atoms `remove`
/// (whole ligands, multidentate ones with all their donors), then bind the ligand fragments
/// `add` (one port per donor; the port's bond order is the bond to the centre, `->` for a
/// dative bond: `[*:1]->N` is ammine) at the free sites of `geometry`, the sites of the
/// removed donors first; `vacant_sites` sites are left empty.
pub fn ligand(
    s: &Structure,
    center: usize,
    remove: &[usize],
    add_: &[Fragment],
    geometry: &CoordinationGeometry,
    vacant_sites: usize,
    o: &EditOptions,
) -> Result<EditResult, ChemError> {
    check_indices(s, &[center])?;
    check_indices(s, remove)?;
    let m = &s.molecule;
    let mut region = BTreeSet::new();
    for &x in remove {
        if x == center {
            return Err(ChemError::Edit("the centre cannot be removed".into()));
        }
        region.extend(ligand_atoms(m, center, x));
    }
    if region.contains(&center) {
        return Err(ChemError::Edit(
            "the ligand to remove is joined to the rest through other atoms than the centre".into(),
        ));
    }
    let adj = m.neighbors();
    let cpos = s.coords[center];
    let removed_dirs: Vec<V3> = adj[center]
        .iter()
        .filter(|x| region.contains(x))
        .filter_map(|&x| unit(sub(s.coords[x], cpos)))
        .collect();
    let kept_dirs: Vec<V3> = adj[center]
        .iter()
        .filter(|x| !region.contains(x))
        .filter_map(|&x| unit(sub(s.coords[x], cpos)))
        .collect();
    let sites = geometry.directions()?;
    let wanted = kept_dirs.len() + add_.iter().map(|f| f.ports.len()).sum::<usize>() + vacant_sites;
    if wanted > sites.len() {
        return Err(ChemError::Edit(format!(
            "the coordination geometry has {} sites for {wanted}",
            sites.len()
        )));
    }
    // The polyhedron fitted to the donors that stay (else to the removed ones).
    let reference = if kept_dirs.is_empty() {
        &removed_dirs
    } else {
        &kept_dirs
    };
    let free = free_sites(&sites, reference, kept_dirs.len());
    // Removed donors' sites first.
    let mut free = free;
    free.sort_by(|a, b| {
        let near = |v: &V3| {
            removed_dirs
                .iter()
                .map(|r| dot(*r, *v))
                .fold(-2.0, f64::max)
        };
        near(b).total_cmp(&near(a))
    });
    let mut d = if region.is_empty() {
        keep(s, &BTreeSet::new())
    } else {
        keep(s, &region)
    };
    let Some(nc) = d.old_to_new[center] else {
        return Err(ChemError::Edit("the centre was removed".into()));
    };
    let mut taken = vec![false; free.len()];
    for f in add_ {
        let avail: Vec<usize> = (0..free.len()).filter(|&k| !taken[k]).collect();
        let bs: Vec<Boundary> = avail
            .iter()
            .map(|&k| {
                let donor_z = f.molecule.atoms[f.ports[0].atom].z;
                let len =
                    element::single_radius(m.atoms[center].z) + element::single_radius(donor_z);
                Boundary {
                    outside: center,
                    inside: center,
                    outside_position: cpos,
                    target_position: geom::axpy(cpos, len, free[k]),
                    order: BondOrder::Single,
                }
            })
            .collect();
        let assign = port_assignment(f, &bs, false)?;
        let assigned: Vec<Boundary> = assign.iter().map(|&b| bs[b].clone()).collect();
        for &b in &assign {
            taken[avail[b]] = true;
        }
        let mut pos = place_fragment(f, &assigned)?;
        repair_rotation(&mut pos, f, &d.coords, &assigned, o);
        let offset = append_fragment(&mut d, f, &pos);
        for p in &f.ports {
            d.molecule
                .bonds
                .push(Bond::new(offset + p.atom, nc, p.order));
        }
    }
    finish(s, d, o)
}

/// The sites of `sites` left free when `placed` (unit vectors) take `taken` of them, after the
/// best rotation of the sites onto the placed directions.
fn free_sites(sites: &[V3], placed: &[V3], taken: usize) -> Vec<V3> {
    if placed.is_empty() {
        return sites.to_vec();
    }
    let k = sites.len();
    let p = placed.len().min(k);
    let mut best: Option<(f64, Vec<usize>, geom::M3)> = None;
    let mut assign = Vec::new();
    let mut used = vec![false; k];
    fn rec(
        sites: &[V3],
        placed: &[V3],
        p: usize,
        assign: &mut Vec<usize>,
        used: &mut [bool],
        best: &mut Option<(f64, Vec<usize>, geom::M3)>,
    ) {
        if assign.len() == p {
            let (r, err) = if p == 1 {
                (rotation_between(sites[assign[0]], placed[0]), 0.0)
            } else {
                let mut src = Vec::new();
                let mut tgt = Vec::new();
                for (d, &a) in assign.iter().enumerate() {
                    src.push(sites[a]);
                    src.push(scale(sites[a], -1.0));
                    tgt.push(placed[d]);
                    tgt.push(scale(placed[d], -1.0));
                }
                let (r, _) = fit_rotation(&src, &tgt);
                let err = assign
                    .iter()
                    .enumerate()
                    .map(|(d, &a)| dist(mat_vec(&r, sites[a]), placed[d]).powi(2))
                    .sum();
                (r, err)
            };
            if best.as_ref().is_none_or(|(e, _, _)| err < *e - 1e-12) {
                *best = Some((err, assign.clone(), r));
            }
            return;
        }
        for v in 0..sites.len() {
            if !used[v] {
                used[v] = true;
                assign.push(v);
                rec(sites, placed, p, assign, used, best);
                assign.pop();
                used[v] = false;
            }
        }
    }
    rec(sites, &placed[..p], p, &mut assign, &mut used, &mut best);
    let Some((_, a, r)) = best else {
        return sites.to_vec();
    };
    let mut out: Vec<V3> = (0..k)
        .filter(|v| !a.contains(v))
        .map(|v| mat_vec(&r, sites[v]))
        .collect();
    // With the removed donors as reference, their sites are free too.
    if taken == 0 {
        out.extend(a.iter().map(|&v| mat_vec(&r, sites[v])));
    }
    out
}

/// Relax a structure with UFF, the atoms `frozen` fixed.
pub fn tidy(
    s: &Structure,
    frozen: &[usize],
    iterations: usize,
) -> Result<(Structure, f64), ChemError> {
    let ff = uff::Uff::new(&s.molecule)?;
    let r = uff::relax_with(
        &ff,
        &s.coords,
        &RelaxOptions {
            max_iterations: iterations,
            frozen: frozen.to_vec(),
            ..RelaxOptions::default()
        },
    );
    Ok((
        Structure {
            molecule: s.molecule.clone(),
            coords: r.coords,
        },
        r.energy,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::embed;
    use crate::smiles::parse;

    fn structure(s: &str) -> Structure {
        let (m, x) = embed(&parse(s).unwrap(), 0).unwrap();
        Structure::new(m, x).unwrap()
    }

    fn heavy_formula(s: &Structure) -> String {
        s.molecule.formula()
    }

    #[test]
    fn replace_a_hydrogen_of_methane() {
        let s = structure("C");
        let h = (0..s.molecule.atoms.len())
            .find(|&i| s.molecule.atoms[i].z == 1)
            .unwrap();
        for (name, formula) in [
            ("methyl", "C2H6"),
            ("phenyl", "C7H8"),
            ("tert-butyl", "C5H12"),
            ("hydroxy", "CH4O"),
            ("chloro", "CH3Cl"),
            ("nitro", "CH3NO2"),
        ] {
            let f = Fragment::builtin(name).unwrap();
            let r = replace(&s, &[h], &f, &EditOptions::default())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(heavy_formula(&r.structure), formula, "{name}");
        }
    }

    #[test]
    fn replace_grows_into_the_substituent() {
        // Selecting the carbon of the methyl of toluene replaces the whole methyl.
        let s = structure("Cc1ccccc1");
        let r = replace(
            &s,
            &[0],
            &Fragment::builtin("cf3").unwrap(),
            &EditOptions::default(),
        )
        .unwrap();
        assert_eq!(r.structure.molecule.formula(), "C7H5F3");
    }

    #[test]
    fn delete_caps_with_hydrogen() {
        let s = structure("CCO");
        let r = delete(&s, &[2], true, &EditOptions::default()).unwrap();
        assert_eq!(r.structure.molecule.formula(), "C2H6");
    }

    #[test]
    fn insert_and_excise_a_methylene() {
        let s = structure("CCCC");
        let f = Fragment::builtin("methylene").unwrap();
        let r = insert(&s, 1, 2, &f, &EditOptions::default()).unwrap();
        assert_eq!(r.structure.molecule.formula(), "C5H12");
        let s2 = structure("CCCC");
        let r2 = excise(&s2, &[1], BondOrder::Single, &EditOptions::default()).unwrap();
        assert_eq!(r2.structure.molecule.formula(), "C3H8");
        let r3 = contract(&s2, &[1, 2], Some(&f), &EditOptions::default()).unwrap();
        assert_eq!(r3.structure.molecule.formula(), "C3H8");
    }

    #[test]
    fn stereo_survives_a_replacement() {
        let s = structure("C[C@H](N)C(=O)O");
        let h = s.molecule.tetrahedral[0].neighbors[1];
        assert_eq!(s.molecule.atoms[h].z, 1);
        let r = replace(
            &s,
            &[h],
            &Fragment::builtin("methyl").unwrap(),
            &EditOptions::default(),
        )
        .unwrap();
        assert!(stereo_violations(&r.structure.molecule, &r.structure.coords).is_empty());
        assert_eq!(r.structure.molecule.tetrahedral.len(), 1);
    }

    #[test]
    fn bidentate_ligand_by_two_monodentate() {
        // [Pt] with ethylenediamine (bidentate) and two chlorides, square planar.
        let s = structure("Cl[Pt]1(Cl)<-NCCN->1");
        let pt = (0..s.molecule.atoms.len())
            .find(|&i| s.molecule.atoms[i].z == 78)
            .unwrap();
        let n = (0..s.molecule.atoms.len())
            .find(|&i| s.molecule.atoms[i].z == 7)
            .unwrap();
        let ammine = Fragment::from_smiles("ammine", "[*:1]->N").unwrap();
        let r = ligand(
            &s,
            pt,
            &[n],
            &[ammine.clone(), ammine],
            &CoordinationGeometry::SquarePlanar,
            0,
            &EditOptions::default(),
        )
        .unwrap();
        assert_eq!(r.structure.molecule.formula(), "Cl2H6N2Pt");
    }
}
