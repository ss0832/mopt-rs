//! The geometric and steric descriptors of a structure ([`mopt_descriptors`]) on the inputs the
//! bond graph gives, with exact gradients by the automatic differentiation of mopt-rs.
//!
//! **Inputs found from the bond graph** ([`BondGraph`], from `mopt_chem::perceive` with the
//! bonds to metals left out of the rings): the rings are the smallest set of smallest rings, each
//! in the order around it; for each class of descriptors [`auto_tasks`] takes
//!
//! - ring, aromaticity and puckering: every ring (HOMA and Bird's index where every bond of the
//!   ring has parameters, Bird's index for five and six members, the alternation around rings
//!   of an even number of members, `theta` for six members, `phi_2` from five);
//! - substituents: every atom outside a ring bonded to a ring atom (the next atom of the
//!   substituent for the torsion), and every pair of rings joined by a bond (biaryl torsion);
//! - stacking: every pair of rings without a common atom and with centroids closer than
//!   [`STACKING_CUTOFF_ANGSTROM`] (the plane angle also for rings joined by a bond);
//! - contacts: CH-pi for every hydrogen bonded to carbon (outside the ring) within
//!   [`CH_PI_CUTOFF_ANGSTROM`] of a ring centroid and [`CH_PI_OFFSET_ANGSTROM`] of its normal
//!   (over the ring); cation-pi for every atom with a positive formal
//!   charge and every alkali or alkaline-earth atom within [`CATION_PI_CUTOFF_ANGSTROM`];
//! - metal-ring: every other metal within [`METAL_RING_CUTOFF_ANGSTROM`] of a ring centroid;
//! - pyramidalization: every atom other than hydrogen with three neighbours;
//! - surfaces: both faces of every ring, buried by all atoms;
//! - sterics: for every metal (not alkali or alkaline earth) and each of its ligands (the parts
//!   of the graph without the metals that are bonded to it) the cone angle (ligands with one
//!   donor), the solid cone angle, G and the buried volume; Sterimol for the bonds the caller
//!   names (the substituent is the side of the second atom).
//!
//! - shape, MoRSE and RDF: all atoms of the structure (the gravitational index of the bonds:
//!   every bond of the graph).
//!
//! The descriptor chain `bla` has no automatic input; any descriptor can be given its inputs
//! explicitly ([`Task`]).
//!
//! **The molecular graph** of the descriptors of the graph ([`molecular_graph`]): the atoms,
//! bonds, bond orders, formal charges and aromaticity of the same perception, with the rings of
//! the graph without the bonds to metals, as the plain graph of `mopt_descriptors::graph`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use mopt_chem::mol::{BondOrder, Molecule};
use mopt_chem::rings::RingInfo;
use mopt_descriptors::graph::{BondKind, GraphAtom, MolGraph};
use mopt_descriptors::registry::{Class, Descriptor};
use mopt_descriptors::Structure;

use crate::domain::{Element, MolecularSystem, Units};
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{ad3, Ad, Dual};
use crate::parameters::vdw::alvarez_vdw_radius_bohr;

/// Ring pairs closer than this (centroids) get the stacking descriptors.
pub const STACKING_CUTOFF_ANGSTROM: f64 = 7.0;
/// Hydrogen atoms closer than this to a ring centroid get the CH-pi descriptors.
pub const CH_PI_CUTOFF_ANGSTROM: f64 = 3.5;
/// ... and at most this far from the normal through the centroid (the offset in the plane).
pub const CH_PI_OFFSET_ANGSTROM: f64 = 2.0;
/// Cations closer than this to a ring centroid get the cation-pi descriptors.
pub const CATION_PI_CUTOFF_ANGSTROM: f64 = 6.0;
/// Metals closer than this to a ring centroid get the metal-ring descriptors.
pub const METAL_RING_CUTOFF_ANGSTROM: f64 = 3.0;

/// The van der Waals radius (Bohr) of the descriptors: Bondi's where he gives one
/// ([`mopt_descriptors::elements::bondi_radius_angstrom`]), else Alvarez's
/// ([`alvarez_vdw_radius_bohr`]), else 2.0 Angstrom.
pub fn vdw_radius_bohr(e: Element) -> f64 {
    mopt_descriptors::elements::bondi_radius_angstrom(e.atomic_number())
        .map(|r| r * Units::ANGSTROM_TO_BOHR)
        .or_else(|| alvarez_vdw_radius_bohr(e))
        .unwrap_or(2.0 * Units::ANGSTROM_TO_BOHR)
}

/// Whether the element `z` is a metal (every element but hydrogen, the noble gases and the
/// nonmetals and metalloids B, C, N, O, F, Si, P, S, Cl, Ge, As, Se, Br, Sb, Te, I, Po, At).
pub fn is_metal(z: u8) -> bool {
    !matches!(z, 0..=2 | 5..=10 | 14..=18 | 32..=36 | 51..=54 | 84..=86)
}

/// Whether `z` is an alkali or alkaline-earth metal.
fn is_s_block(z: u8) -> bool {
    matches!(z, 3 | 4 | 11 | 12 | 19 | 20 | 37 | 38 | 55 | 56 | 87 | 88)
}

/// The bond graph of a structure.
#[derive(Debug, Clone)]
pub struct BondGraph {
    /// The neighbours of every atom (all bonds, to metals as well).
    pub neighbors: Vec<Vec<usize>>,
    /// The rings of the graph without the bonds to metals, each in the order around it.
    pub rings: Vec<Vec<usize>>,
    /// The formal charges of the perception.
    pub charges: Vec<i8>,
}

/// The perceived graph of `sys` and the rings of its graph without the bonds to metals.
fn perceived(sys: &MolecularSystem) -> MoptResult<(Molecule, Vec<Vec<usize>>)> {
    let z: Vec<u8> = sys.elements.iter().map(|e| e.atomic_number()).collect();
    let coords: Vec<[f64; 3]> = (0..sys.n_atoms())
        .map(|i| {
            let p = sys.position(crate::domain::AtomId::new(i)).value();
            p.map(|c| c * Units::BOHR_TO_ANGSTROM)
        })
        .collect();
    let mol = mopt_chem::perceive::from_geometry(&z, &coords, sys.spin_charge.charge)
        .map_err(|e| MoptError::config(format!("the bond graph: {e}")))?;
    let mut organic = Molecule::new();
    for a in &mol.atoms {
        organic.add_atom(a.clone());
    }
    for b in &mol.bonds {
        if !is_metal(z[b.a]) && !is_metal(z[b.b]) {
            organic.add_bond(b.a, b.b, BondOrder::Single);
        }
    }
    let rings = RingInfo::new(&organic).rings;
    Ok((mol, rings))
}

/// The bond graph of `sys` (bonds within 1.2 times the sums of the covalent radii).
pub fn bond_graph(sys: &MolecularSystem) -> MoptResult<BondGraph> {
    let (mol, rings) = perceived(sys)?;
    Ok(BondGraph {
        neighbors: mol.neighbors(),
        rings,
        charges: mol.atoms.iter().map(|a| a.charge).collect(),
    })
}

/// The molecular graph of `sys` for the descriptors of the graph (module text), with the
/// graph of mopt-chem it comes from.
pub fn molecular_graph(sys: &MolecularSystem) -> MoptResult<(Molecule, MolGraph)> {
    let (mol, rings) = perceived(sys)?;
    // The double bonds of the Kekule form of mopt-chem on the aromatic bonds (the multigraph
    // of Basak's BIC); unknown when the aromatic bonds have none.
    let aromatic = mol
        .bonds
        .iter()
        .filter(|b| b.order == BondOrder::Aromatic)
        .count();
    let kekule_double = mol
        .bonds
        .iter()
        .filter(|b| b.order == BondOrder::Aromatic && b.kekule == BondOrder::Double)
        .count();
    let aromatic_double_bonds = (aromatic == 0 || kekule_double > 0).then_some(kekule_double);
    let graph = MolGraph {
        atoms: mol
            .atoms
            .iter()
            .map(|a| GraphAtom {
                z: a.z,
                charge: a.charge,
                hydrogens: a.hydrogens,
                aromatic: a.aromatic,
            })
            .collect(),
        bonds: mol
            .bonds
            .iter()
            .map(|b| {
                let kind = match b.order {
                    BondOrder::Single => BondKind::Single,
                    BondOrder::Double => BondKind::Double,
                    BondOrder::Triple => BondKind::Triple,
                    BondOrder::Aromatic => BondKind::Aromatic,
                    BondOrder::Quadruple | BondOrder::Dative => BondKind::Other,
                };
                (b.a, b.b, kind)
            })
            .collect(),
        rings,
        aromatic_double_bonds,
    };
    Ok((mol, graph))
}

/// A descriptor on its inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct Task {
    /// The descriptor.
    pub descriptor: &'static Descriptor,
    /// Its inputs (atoms from 0).
    pub args: Vec<Vec<usize>>,
}

impl Task {
    /// The inputs as text: atoms from 1, a space between atoms, `;` between inputs.
    pub fn atoms_label(&self) -> String {
        self.args
            .iter()
            .map(|g| {
                g.iter()
                    .map(|a| (a + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect::<Vec<_>>()
            .join(";")
    }
}

/// Parse `NAME:ATOMS;ATOMS;...` (atoms from 1, `1-6` and `1,3,5` lists) into a task.
pub fn parse_task(text: &str) -> MoptResult<Task> {
    let (name, rest) = text.split_once(':').ok_or_else(|| {
        MoptError::config(format!(
            "'{text}': a descriptor on given atoms is NAME:ATOMS;ATOMS;... (atoms from 1)"
        ))
    })?;
    let d = mopt_descriptors::find(name.trim())
        .ok_or_else(|| MoptError::config(format!("no descriptor called '{}'", name.trim())))?;
    let args = rest
        .split(';')
        .map(|g| crate::core_infra::arg_parser::parse_atom_indices_zero_based(&g.replace(' ', ",")))
        .collect::<MoptResult<Vec<_>>>()?;
    Ok(Task {
        descriptor: d,
        args,
    })
}

/// Parse rings given as `1-6;7,8,9,10,11,12` (each in its order, atoms from 1).
pub fn parse_rings(text: &str) -> MoptResult<Vec<Vec<usize>>> {
    text.split(';')
        .filter(|r| !r.trim().is_empty())
        .map(|r| {
            let ring = crate::core_infra::arg_parser::parse_atom_indices_zero_based(r)?;
            if ring.len() < 3 {
                return Err(MoptError::config(format!(
                    "the ring '{r}' has fewer than three atoms"
                )));
            }
            Ok(ring)
        })
        .collect()
}

fn centroid(sys: &MolecularSystem, atoms: &[usize]) -> [f64; 3] {
    let mut c = [0.0; 3];
    for &a in atoms {
        let p = sys.position(crate::domain::AtomId::new(a)).value();
        for k in 0..3 {
            c[k] += p[k] / atoms.len() as f64;
        }
    }
    c
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The atoms of the side of `b` of the bond `a-b` (none if the bond is in a ring or absent).
pub fn side_of(graph: &BondGraph, a: usize, b: usize) -> Option<Vec<usize>> {
    if !graph.neighbors.get(a)?.contains(&b) {
        return None;
    }
    let mut seen = vec![false; graph.neighbors.len()];
    seen[a] = true;
    seen[b] = true;
    let mut stack = vec![b];
    let mut out = vec![b];
    while let Some(i) = stack.pop() {
        for &j in &graph.neighbors[i] {
            if i != b && j == a {
                return None;
            }
            if !seen[j] {
                seen[j] = true;
                out.push(j);
                stack.push(j);
            }
        }
    }
    Some(out)
}

/// The tasks of the descriptors `selected` on the inputs the bond graph gives (module
/// documentation); `sterimol` names the bonds `(A, B)` for Sterimol.
pub fn auto_tasks(
    sys: &MolecularSystem,
    graph: &BondGraph,
    selected: &[&'static Descriptor],
    sterimol: &[(usize, usize)],
) -> Vec<Task> {
    let z: Vec<u8> = sys.elements.iter().map(|e| e.atomic_number()).collect();
    let n = z.len();
    let ang = Units::ANGSTROM_TO_BOHR;
    let rings = &graph.rings;
    let centroids: Vec<[f64; 3]> = rings.iter().map(|r| centroid(sys, r)).collect();
    let pos = |a: usize| sys.position(crate::domain::AtomId::new(a)).value();
    let bonded_rings = |i: usize, j: usize| -> Option<(usize, usize)> {
        for &a in &rings[i] {
            for &b in &graph.neighbors[a] {
                if rings[j].contains(&b) && !rings[i].contains(&b) && !rings[j].contains(&a) {
                    return Some((a, b));
                }
            }
        }
        None
    };
    let has_params = |ring: &[usize], f: fn(u8, u8) -> Option<(f64, f64)>| {
        (0..ring.len()).all(|k| f(z[ring[k]], z[ring[(k + 1) % ring.len()]]).is_some())
    };
    let metals: Vec<usize> = (0..n)
        .filter(|&a| is_metal(z[a]) && !is_s_block(z[a]))
        .collect();
    let mut out = Vec::new();
    for &d in selected {
        let mut push = |args: Vec<Vec<usize>>| {
            out.push(Task {
                descriptor: d,
                args,
            })
        };
        match d.class {
            Class::Ring | Class::Aromaticity | Class::Puckering | Class::Surface => {
                if d.name == "bla" {
                    continue;
                }
                for r in rings {
                    let m = r.len();
                    let ok = match d.name {
                        "homa" | "homa_en" | "homa_geo" => {
                            has_params(r, mopt_descriptors::elements::homa_parameters)
                        }
                        "bird_index" => {
                            (m == 5 || m == 6)
                                && has_params(r, mopt_descriptors::elements::gordy_constants)
                        }
                        "ring_bla" => m.is_multiple_of(2),
                        "cp_amplitude" => m >= 4,
                        "cp_theta" => m == 6,
                        "cp_phi" => m >= 5,
                        _ => true,
                    };
                    if !ok {
                        continue;
                    }
                    if d.class == Class::Surface {
                        push(vec![r.clone(), (0..n).collect()]);
                    } else {
                        push(vec![r.clone()]);
                    }
                }
            }
            Class::Substituent => {
                if d.name == "biaryl_torsion" {
                    for i in 0..rings.len() {
                        for j in i + 1..rings.len() {
                            if let Some((a, b)) = bonded_rings(i, j) {
                                // Each ring from the atom of the bond on.
                                let start = |r: &Vec<usize>, x: usize| -> Vec<usize> {
                                    let k = r.iter().position(|&y| y == x).unwrap_or(0);
                                    (0..r.len()).map(|t| r[(k + t) % r.len()]).collect()
                                };
                                push(vec![start(&rings[i], a), start(&rings[j], b)]);
                            }
                        }
                    }
                    continue;
                }
                for r in rings {
                    for &a in r {
                        for &x in &graph.neighbors[a] {
                            if r.contains(&x) || z[x] == 1 || is_metal(z[x]) {
                                continue;
                            }
                            if d.name == "ipso_angle" {
                                push(vec![r.clone(), vec![x]]);
                                continue;
                            }
                            let mut next: Vec<usize> = graph.neighbors[x]
                                .iter()
                                .copied()
                                .filter(|&y| y != a && !is_metal(z[y]))
                                .collect();
                            next.sort_by_key(|&y| (z[y] == 1, y));
                            if let Some(&y) = next.first() {
                                push(vec![r.clone(), vec![x], vec![y]]);
                            }
                        }
                    }
                }
            }
            Class::Stacking => {
                for i in 0..rings.len() {
                    for j in i + 1..rings.len() {
                        if rings[i].iter().any(|a| rings[j].contains(a)) {
                            continue;
                        }
                        let bonded = bonded_rings(i, j).is_some();
                        let near =
                            distance(centroids[i], centroids[j]) < STACKING_CUTOFF_ANGSTROM * ang;
                        if (d.name == "ring_plane_angle" && (bonded || near)) || (near && !bonded) {
                            push(vec![rings[i].clone(), rings[j].clone()]);
                        }
                    }
                }
            }
            Class::Contact => {
                for (k, r) in rings.iter().enumerate() {
                    if d.name.starts_with("ch_pi") {
                        for h in (0..n).filter(|&h| z[h] == 1) {
                            let Some(&c) = graph.neighbors[h].iter().find(|&&c| z[c] == 6) else {
                                continue;
                            };
                            if r.contains(&c)
                                || distance(pos(h), centroids[k]) >= CH_PI_CUTOFF_ANGSTROM * ang
                            {
                                continue;
                            }
                            let ring: Vec<[f64; 3]> = r.iter().map(|&a| pos(a)).collect();
                            let over = mopt_descriptors::geometry::over_ring(&ring, pos(h));
                            if !over.is_ok_and(|o| o.offset < CH_PI_OFFSET_ANGSTROM * ang) {
                                continue;
                            }
                            push(vec![r.clone(), vec![c], vec![h]]);
                        }
                    } else {
                        for (a, &za) in z.iter().enumerate() {
                            let cation =
                                graph.charges.get(a).is_some_and(|&q| q > 0) || is_s_block(za);
                            if !cation
                                || r.contains(&a)
                                || distance(pos(a), centroids[k]) >= CATION_PI_CUTOFF_ANGSTROM * ang
                            {
                                continue;
                            }
                            push(vec![r.clone(), vec![a]]);
                        }
                    }
                }
            }
            Class::MetalRing => {
                for (k, r) in rings.iter().enumerate() {
                    for &m in &metals {
                        if distance(pos(m), centroids[k]) < METAL_RING_CUTOFF_ANGSTROM * ang {
                            push(vec![r.clone(), vec![m]]);
                        }
                    }
                }
            }
            Class::Pyramidalization => {
                for (a, &za) in z.iter().enumerate() {
                    if za != 1 && graph.neighbors[a].len() == 3 {
                        push(vec![vec![a], graph.neighbors[a].clone()]);
                    }
                }
            }
            Class::Shape | Class::Morse | Class::Rdf => {
                if d.name == "gravitational_bonds" {
                    let mut pairs = Vec::new();
                    for (a, nb) in graph.neighbors.iter().enumerate() {
                        for &b in nb {
                            if a < b {
                                pairs.extend([a, b]);
                            }
                        }
                    }
                    if !pairs.is_empty() {
                        push(vec![pairs]);
                    }
                } else {
                    push(vec![(0..n).collect()]);
                }
            }
            Class::Sterics => {
                if d.name.starts_with("sterimol") {
                    for &(a, b) in sterimol {
                        if let Some(side) = side_of(graph, a, b) {
                            push(vec![vec![a], vec![b], side]);
                        }
                    }
                    continue;
                }
                for &m in &metals {
                    for (donors, ligand) in ligands(graph, &z, m) {
                        if d.name == "cone_angle" {
                            if donors.len() == 1 {
                                push(vec![vec![m], vec![donors[0]], ligand]);
                            }
                        } else {
                            push(vec![vec![m], ligand]);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// The ligands of the metal `m`: the parts of the graph without metal atoms that hold an atom
/// bonded to `m`, each with those donor atoms.
fn ligands(graph: &BondGraph, z: &[u8], m: usize) -> Vec<(Vec<usize>, Vec<usize>)> {
    let n = z.len();
    let mut seen = vec![false; n];
    let mut out = Vec::new();
    for &d in &graph.neighbors[m] {
        if seen[d] || is_metal(z[d]) {
            continue;
        }
        let mut part = vec![d];
        seen[d] = true;
        let mut stack = vec![d];
        while let Some(i) = stack.pop() {
            for &j in &graph.neighbors[i] {
                if !seen[j] && !is_metal(z[j]) {
                    seen[j] = true;
                    part.push(j);
                    stack.push(j);
                }
            }
        }
        part.sort_unstable();
        let donors: Vec<usize> = part
            .iter()
            .copied()
            .filter(|a| graph.neighbors[m].contains(a))
            .collect();
        out.push((donors, part));
    }
    out
}

/// The value of a task: its components (atomic units) and, on request, the gradient of each
/// (the atoms of the task with their Cartesian derivatives).
#[derive(Debug, Clone)]
pub struct TaskValue {
    /// The task.
    pub task: Task,
    /// The components, or why there are none.
    pub values: Result<Vec<f64>, String>,
    /// The gradient of each component over the atoms of the task.
    pub gradients: Option<Vec<Vec<(usize, [f64; 3])>>>,
}

/// The atoms of a task, each once, in the order of its inputs.
fn task_atoms(task: &Task) -> Vec<usize> {
    let mut atoms = Vec::new();
    for a in task.args.iter().flatten() {
        if !atoms.contains(a) {
            atoms.push(*a);
        }
    }
    atoms
}

/// The value of `task` at `sys` with the parameters `overrides` (`(name, value)` for every
/// descriptor that has the parameter, `(descriptor.name, value)` for one), and with
/// `gradient` the exact gradient of every component (forward-mode automatic differentiation).
pub fn evaluate_task(
    sys: &MolecularSystem,
    task: &Task,
    overrides: &[(String, f64)],
    gradient: bool,
) -> TaskValue {
    let d = task.descriptor;
    let own: Vec<(String, f64)> = overrides
        .iter()
        .filter_map(|(k, v)| match k.split_once('.') {
            Some((name, p)) if name == d.name => Some((p.to_string(), *v)),
            Some(_) => None,
            None => Some((k.clone(), *v)),
        })
        .collect();
    let params = d.parameters(&own);
    let atoms = task_atoms(task);
    if let Some(bad) = atoms.iter().find(|&&a| a >= sys.n_atoms()) {
        return TaskValue {
            task: task.clone(),
            values: Err(format!(
                "atom {} is beyond the {} atoms",
                bad + 1,
                sys.n_atoms()
            )),
            gradients: None,
        };
    }
    let elements: Vec<u8> = atoms
        .iter()
        .map(|&a| sys.elements[a].atomic_number())
        .collect();
    let radii: Vec<f64> = atoms
        .iter()
        .map(|&a| vdw_radius_bohr(sys.elements[a]))
        .collect();
    let args: Vec<Vec<usize>> = task
        .args
        .iter()
        .map(|g| {
            g.iter()
                .map(|a| atoms.iter().position(|b| b == a).unwrap_or(0))
                .collect()
        })
        .collect();
    let x: Vec<f64> = atoms
        .iter()
        .flat_map(|&a| sys.position(crate::domain::AtomId::new(a)).value())
        .collect();
    let values = {
        let positions: Vec<[f64; 3]> = x.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
        let s = Structure {
            positions: &positions,
            elements: &elements,
            radii: Some(&radii),
        };
        mopt_descriptors::evaluate(d, &s, &args, &params).map_err(|e| e.to_string())
    };
    // Forward-mode derivatives, one coordinate at a time, of all components at once (the
    // numbers of one component at a time, as `eval_value_and_gradient` gives them).
    let gradients = match (&values, gradient) {
        (Ok(v), true) => {
            let mut g = vec![vec![f64::NAN; x.len()]; v.len()];
            let mut vars: Vec<Dual> = x.iter().map(|&c| Dual::constant(c)).collect();
            for i in 0..x.len() {
                vars[i].eps = 1.0;
                let positions: Vec<[Ad<Dual>; 3]> =
                    vars.chunks(3).map(|c| ad3([c[0], c[1], c[2]])).collect();
                let s = Structure {
                    positions: &positions,
                    elements: &elements,
                    radii: Some(&radii),
                };
                if let Ok(out) = mopt_descriptors::evaluate(d, &s, &args, &params) {
                    for (comp, value) in out.iter().enumerate().take(v.len()) {
                        g[comp][i] = value.0.eps;
                    }
                }
                vars[i].eps = 0.0;
            }
            Some(
                g.iter()
                    .map(|gc| {
                        atoms
                            .iter()
                            .enumerate()
                            .map(|(k, &a)| (a, [gc[3 * k], gc[3 * k + 1], gc[3 * k + 2]]))
                            .collect()
                    })
                    .collect(),
            )
        }
        _ => None,
    };
    TaskValue {
        task: task.clone(),
        values,
        gradients,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::{positions, Angstrom, SpinCharge};
    use crate::math::ad::{eval_value_and_gradient, eval_value_grad_hessian, HyperDual};

    /// Benzene with a methyl group (toluene), a second benzene stacked over it and a sodium
    /// cation under it.
    fn stacked_toluene() -> MolecularSystem {
        let mut el = Vec::new();
        let mut p = Vec::new();
        for j in 0..6 {
            let t = std::f64::consts::PI / 3.0 * j as f64;
            el.push(Element::C);
            p.push([1.39 * t.cos(), 1.39 * t.sin(), 0.0]);
        }
        for j in 1..6 {
            let t = std::f64::consts::PI / 3.0 * j as f64;
            el.push(Element::H);
            p.push([2.47 * t.cos(), 2.47 * t.sin(), 0.0]);
        }
        el.push(Element::C);
        p.push([2.90, 0.0, 0.0]);
        for k in 0..3 {
            let t = 2.0 * std::f64::consts::PI / 3.0 * k as f64;
            el.push(Element::H);
            p.push([3.26, 1.02 * t.cos(), 1.02 * t.sin()]);
        }
        for j in 0..6 {
            let t = std::f64::consts::PI / 3.0 * j as f64 + 0.2;
            el.push(Element::C);
            p.push([0.9 + 1.39 * t.cos(), 1.39 * t.sin(), 3.6]);
        }
        for j in 0..6 {
            let t = std::f64::consts::PI / 3.0 * j as f64 + 0.2;
            el.push(Element::H);
            p.push([0.9 + 2.47 * t.cos(), 2.47 * t.sin(), 3.6]);
        }
        el.push(Element::parse_token("Na").unwrap());
        p.push([0.0, 0.0, -2.6]);
        // Away from the points where descriptors are not differentiable (planar rings, equal
        // bonds, the cation on the normal).
        for (i, q) in p.iter_mut().enumerate() {
            for (k, c) in q.iter_mut().enumerate() {
                *c += 0.04 * (1.7 * i as f64 + 2.3 * k as f64 + 0.5).sin();
            }
        }
        MolecularSystem::new(el, &positions::<Angstrom>(&p), SpinCharge::new(1, 1), None).unwrap()
    }

    /// The page `descriptor_catalogue.md` holds the table of the registry of the crate
    /// (`MOPT_UPDATE_DOCS=1` writes it there).
    #[test]
    fn the_catalogue_page_holds_the_registry() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../docs/source/descriptor_catalogue.md"
        );
        let text = std::fs::read_to_string(path).unwrap();
        let (begin, end) = (
            "<!-- registry table: begin -->\n",
            "<!-- registry table: end -->",
        );
        let a = text.find(begin).unwrap() + begin.len();
        let b = text.find(end).unwrap();
        let table = mopt_descriptors::registry::table_markdown();
        if std::env::var_os("MOPT_UPDATE_DOCS").is_some() && text[a..b] != table {
            let new = format!("{}{}{}", &text[..a], table, &text[b..]);
            std::fs::write(path, new).unwrap();
            return;
        }
        assert_eq!(&text[a..b], table, "run the test with MOPT_UPDATE_DOCS=1");
    }

    #[test]
    fn rings_and_inputs_come_from_the_bond_graph() {
        let sys = stacked_toluene();
        let g = bond_graph(&sys).unwrap();
        assert_eq!(g.rings.len(), 2, "{:?}", g.rings);
        let all: Vec<&'static Descriptor> = mopt_descriptors::registry::geometric().collect();
        let tasks = auto_tasks(&sys, &g, &all, &[(0, 11)]);
        let count = |name: &str| tasks.iter().filter(|t| t.descriptor.name == name).count();
        assert_eq!(count("homa"), 2);
        assert_eq!(count("cp_theta"), 2);
        assert_eq!(count("stack_height"), 1);
        assert_eq!(count("substituent_torsion"), 1);
        assert_eq!(
            count("cation_pi_distance"),
            1,
            "the sodium cation under the first ring"
        );
        assert!(count("ch_pi_distance") == 0);
        assert_eq!(count("sterimol_b5"), 1);
        let st = tasks
            .iter()
            .find(|t| t.descriptor.name == "sterimol_l")
            .unwrap();
        assert_eq!(st.args[2].len(), 4, "{:?}", st.args);
        // Values: benzene HOMA near 1 at 1.39 Angstrom, the stack height 3.6 Angstrom.
        let homa = tasks.iter().find(|t| t.descriptor.name == "homa").unwrap();
        let v = evaluate_task(&sys, homa, &[], true);
        let h = v.values.unwrap()[0];
        // The ring is distorted by up to 0.04 Angstrom per atom: HOMA well below 1.
        assert!(h > 0.1 && h < 1.0, "{h}");
        let stack = tasks
            .iter()
            .find(|t| t.descriptor.name == "stack_height")
            .unwrap();
        let v = evaluate_task(&sys, stack, &[], false);
        assert!((v.values.unwrap()[0] * Units::BOHR_TO_ANGSTROM - 3.6).abs() < 0.1);
        let mut ring = homa.args[0].clone();
        ring.sort_unstable();
        assert_eq!(ring, (0..6).collect::<Vec<_>>());
        let t = Task {
            descriptor: homa.descriptor,
            args: vec![vec![0, 1, 2], vec![5]],
        };
        assert_eq!(t.atoms_label(), "1 2 3;6");
        let t = parse_task("cone_angle:23;1;1-6").unwrap();
        assert_eq!(t.args, vec![vec![22], vec![0], (0..6).collect::<Vec<_>>()]);
        assert!(parse_task("nothing:1").is_err());
        assert_eq!(parse_rings("1-6;7,9,8").unwrap()[1], vec![6, 8, 7]);
    }

    /// The exact gradients and Hessians of every geometric descriptor through the scalars of
    /// mopt-rs agree with central differences of the values and of the gradients.
    #[test]
    fn gradients_and_hessians_of_every_descriptor() {
        let sys = stacked_toluene();
        let g = bond_graph(&sys).unwrap();
        let mut all: Vec<&'static Descriptor> = mopt_descriptors::registry::geometric().collect();
        all.retain(|d| d.scalar());
        let mut tasks = auto_tasks(&sys, &g, &all, &[(0, 11)]);
        // The descriptors without automatic inputs here, on given atoms (the sodium atom, 28,
        // stands for a metal).
        for t in [
            "bla:12,1,2,3,4",
            "biaryl_torsion:1-6;16-21",
            "ch_pi_distance:1-6;12;13",
            "ch_pi_height:1-6;12;13",
            "ch_pi_angle:1-6;12;13",
            "metal_ring_distance:1-6;28",
            "metal_ring_height:1-6;28",
            "metal_ring_slip:1-6;28",
            "metal_ring_mean:1-6;28",
            "metal_ring_spread:1-6;28",
            "cone_angle:28;12;12-15",
            "solid_cone_angle:28;12-15",
            "shielding_g:28;12-15",
            "buried_volume:28;12-15",
        ] {
            tasks.push(parse_task(t).unwrap());
        }
        // Lighter grids.
        let overrides = vec![("points".to_string(), 150.0), ("spacing".to_string(), 0.5)];
        let mut seen = std::collections::BTreeSet::new();
        for task in &tasks {
            if !seen.insert(task.descriptor.name) {
                continue;
            }
            let v = evaluate_task(&sys, task, &overrides, true);
            let values = v
                .values
                .as_ref()
                .unwrap_or_else(|e| panic!("{}: {e}", task.descriptor.name));
            assert!(values[0].is_finite(), "{}", task.descriptor.name);
            let grad = &v.gradients.unwrap()[0];
            let x0 = sys.coords_flat_bohr();
            let value_at = |x: &[f64]| -> f64 {
                let s = sys
                    .with_flat_coords_bohr(&faer::Col::from_fn(x.len(), |i| x[i]))
                    .unwrap();
                evaluate_task(&s, task, &overrides, false).values.unwrap()[0]
            };
            let h = 1e-5;
            for (a, ga) in grad {
                for (c, &gac) in ga.iter().enumerate() {
                    let i = 3 * a + c;
                    let mut up: Vec<f64> = (0..x0.nrows()).map(|k| x0[k]).collect();
                    let mut down = up.clone();
                    up[i] += h;
                    down[i] -= h;
                    let fd = (value_at(&up) - value_at(&down)) / (2.0 * h);
                    assert!(
                        (fd - gac).abs() < 1e-6 * (1.0 + gac.abs()),
                        "{} atom {a} {c}: AD {gac} differences {fd}",
                        task.descriptor.name
                    );
                }
            }
            // The Hessian by hyper-dual numbers against differences of the AD gradient,
            // on the first two atoms of the task.
            let atoms = task_atoms(task);
            let d = task.descriptor;
            let params = d.parameters(&overrides);
            let elements: Vec<u8> = atoms
                .iter()
                .map(|&a| sys.elements[a].atomic_number())
                .collect();
            let radii: Vec<f64> = atoms
                .iter()
                .map(|&a| vdw_radius_bohr(sys.elements[a]))
                .collect();
            let args: Vec<Vec<usize>> = task
                .args
                .iter()
                .map(|g| {
                    g.iter()
                        .map(|a| atoms.iter().position(|b| b == a).unwrap())
                        .collect()
                })
                .collect();
            let x: Vec<f64> = atoms
                .iter()
                .flat_map(|&a| sys.position(crate::domain::AtomId::new(a)).value())
                .collect();
            let active: Vec<usize> = (0..6.min(x.len())).collect();
            let (_, _, hess) =
                eval_value_grad_hessian(&x, Some(&active), |vars: &[HyperDual]| {
                    let positions: Vec<[Ad<HyperDual>; 3]> =
                        vars.chunks(3).map(|c| ad3([c[0], c[1], c[2]])).collect();
                    let s = Structure {
                        positions: &positions,
                        elements: &elements,
                        radii: Some(&radii),
                    };
                    mopt_descriptors::evaluate(d, &s, &args, &params).unwrap()[0].0
                });
            let grad_at = |y: &[f64]| -> Vec<f64> {
                let (_, g) = eval_value_and_gradient(y, |vars: &[Dual]| {
                    let positions: Vec<[Ad<Dual>; 3]> =
                        vars.chunks(3).map(|c| ad3([c[0], c[1], c[2]])).collect();
                    let s = Structure {
                        positions: &positions,
                        elements: &elements,
                        radii: Some(&radii),
                    };
                    mopt_descriptors::evaluate(d, &s, &args, &params).unwrap()[0].0
                });
                (0..g.nrows()).map(|k| g[k]).collect()
            };
            let scale = (0..hess.nrows())
                .flat_map(|i| (0..hess.ncols()).map(move |j| (i, j)))
                .fold(1.0f64, |m, (i, j)| m.max(hess[(i, j)].abs()));
            for &j in &active {
                let mut up = x.clone();
                let mut down = x.clone();
                up[j] += h;
                down[j] -= h;
                let (gu, gd) = (grad_at(&up), grad_at(&down));
                for &i in &active {
                    let fd = (gu[i] - gd[i]) / (2.0 * h);
                    assert!(
                        (fd - hess[(i, j)]).abs() < 1e-5 * scale,
                        "{} H[{i},{j}]: AD {} differences {fd}",
                        d.name,
                        hess[(i, j)]
                    );
                }
            }
        }
        assert!(seen.len() >= 38, "{}: {seen:?}", seen.len());
    }

    /// The cost of the descriptors on grids as terms of a bias (for the documentation):
    /// `cargo test ... cost_of_the_grid_descriptors -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn cost_of_the_grid_descriptors() {
        use crate::pes::bias::ExpressionBias;
        use crate::pes::term::TermContext;
        let sys = stacked_toluene();
        for src in [
            "buried_volume(28, [1-15])",
            "solid_cone_angle(28, [1-15])",
            "face_area_up([1-6], [1-27])",
            "cone_angle(28, 12, [12-15])",
            "homa([1-6])",
        ] {
            let term = ExpressionBias::parse(src).unwrap().into_term();
            let ctx = TermContext::at_iteration(0, &sys);
            for hessian in [false, true] {
                let start = std::time::Instant::now();
                let out = term.evaluate(&sys, &ctx, hessian).unwrap();
                println!(
                    "{src}: value {:.6}, {} {:.3} s",
                    out.energy.value(),
                    if hessian {
                        "gradient and Hessian"
                    } else {
                        "gradient"
                    },
                    start.elapsed().as_secs_f64()
                );
            }
        }
    }
}
