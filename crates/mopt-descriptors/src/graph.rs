//! The molecular graph as the descriptors of the graph take it ([`MolGraph`]): atoms (element,
//! formal charge, hydrogens that are not atoms of the graph, aromaticity), bonds with their
//! orders, and the rings (the smallest set of smallest rings, from the perception of the
//! caller). The crate does no perception itself: mopt-rs fills the graph from the bond graph of
//! `mopt_chem::perceive` (bonds, bond orders, formal charges, aromaticity) and its rings.
//!
//! The views the descriptors use:
//!
//! - the **hydrogen-filled graph** ([`MolGraph::with_explicit_hydrogens`]): every hydrogen an
//!   atom (the constitutional counts, the autocorrelations, the information indices);
//! - the **hydrogen-depleted graph** ([`HeavyGraph`]): the atoms other than hydrogen with the
//!   number of hydrogens on each (the topological indices, the connectivity indices, BCUT),
//!   and its largest connected part ([`HeavyGraph::largest_part`]) for the indices of distances;
//! - topological distances (the number of bonds of a shortest path, [`distances`]), simple
//!   paths ([`for_each_path`]) and a refinement of the atoms into classes that tells
//!   topologically different neighbours apart ([`refined_classes`]: the colour refinement of
//!   B. Weisfeiler and A. Leman, Nauchno-Tekhnicheskaya Informatsia 1968, 2(9), 12; the extended
//!   connectivity of H. L. Morgan, J. Chem. Doc. 1965, 5, 107, DOI: 10.1021/c160017a018).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, VecDeque};

use crate::error::{DescriptorError, Result};

/// The order of a bond.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BondKind {
    /// A single bond.
    Single,
    /// A double bond.
    Double,
    /// A triple bond.
    Triple,
    /// A bond of an aromatic ring.
    Aromatic,
    /// Any other bond (dative, quadruple): counted as one bond, conventional order 1.
    Other,
}

impl BondKind {
    /// The conventional bond order: 1, 2, 3, 1.5 for aromatic, 1 for the others.
    pub fn conventional_order(self) -> f64 {
        match self {
            Self::Single | Self::Other => 1.0,
            Self::Double => 2.0,
            Self::Triple => 3.0,
            Self::Aromatic => 1.5,
        }
    }

    /// A short code (`-`, `=`, `#`, `:`, `~`).
    pub fn code(self) -> char {
        match self {
            Self::Single => '-',
            Self::Double => '=',
            Self::Triple => '#',
            Self::Aromatic => ':',
            Self::Other => '~',
        }
    }
}

/// An atom of the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphAtom {
    /// The atomic number.
    pub z: u8,
    /// The formal charge.
    pub charge: i8,
    /// The hydrogens bonded to the atom that are not atoms of the graph.
    pub hydrogens: u8,
    /// Whether the atom is in an aromatic ring.
    pub aromatic: bool,
}

impl GraphAtom {
    /// A neutral atom of element `z` without hydrogens, not aromatic.
    pub fn new(z: u8) -> Self {
        Self {
            z,
            charge: 0,
            hydrogens: 0,
            aromatic: false,
        }
    }
}

/// A molecular graph (one molecule or several).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MolGraph {
    /// The atoms.
    pub atoms: Vec<GraphAtom>,
    /// The bonds `(a, b, order)`.
    pub bonds: Vec<(usize, usize, BondKind)>,
    /// The rings of the smallest set of smallest rings, each in the order around it.
    pub rings: Vec<Vec<usize>>,
    /// The double bonds that a Kekule form puts on the aromatic bonds (`None`: not known; an
    /// aromatic bond then counts 1.5 where a multigraph is counted).
    pub aromatic_double_bonds: Option<usize>,
}

impl MolGraph {
    /// Check the indices of the bonds and rings.
    pub fn check(&self) -> Result<()> {
        let n = self.atoms.len();
        if n == 0 {
            return Err(DescriptorError::new("the graph has no atoms"));
        }
        for &(a, b, _) in &self.bonds {
            if a >= n || b >= n || a == b {
                return Err(DescriptorError::new(format!(
                    "a bond {}-{} of a graph of {n} atoms",
                    a + 1,
                    b + 1
                )));
            }
        }
        if self.rings.iter().flatten().any(|&a| a >= n) {
            return Err(DescriptorError::new("a ring atom beyond the atoms"));
        }
        Ok(())
    }

    /// The neighbours of every atom with the order of the bond.
    pub fn adjacency(&self) -> Vec<Vec<(usize, BondKind)>> {
        let mut adj = vec![Vec::new(); self.atoms.len()];
        for &(a, b, k) in &self.bonds {
            if a < adj.len() && b < adj.len() {
                adj[a].push((b, k));
                adj[b].push((a, k));
            }
        }
        adj
    }

    /// The graph with every hydrogen of [`GraphAtom::hydrogens`] as an atom (added after the
    /// others, in the order of their heavy atoms, bonded by single bonds).
    pub fn with_explicit_hydrogens(&self) -> MolGraph {
        let mut out = self.clone();
        for i in 0..self.atoms.len() {
            for _ in 0..self.atoms[i].hydrogens {
                out.atoms.push(GraphAtom::new(1));
                let h = out.atoms.len() - 1;
                out.bonds.push((i, h, BondKind::Single));
            }
            out.atoms[i].hydrogens = 0;
        }
        out
    }

    /// The hydrogen-depleted graph.
    pub fn heavy(&self) -> HeavyGraph {
        let full = self.adjacency();
        let keep: Vec<usize> = (0..self.atoms.len())
            .filter(|&i| self.atoms[i].z != 1)
            .collect();
        let mut index = vec![usize::MAX; self.atoms.len()];
        for (k, &i) in keep.iter().enumerate() {
            index[i] = k;
        }
        let adj = keep
            .iter()
            .map(|&i| {
                full[i]
                    .iter()
                    .filter(|&&(j, _)| index[j] != usize::MAX)
                    .map(|&(j, k)| (index[j], k))
                    .collect()
            })
            .collect();
        let hydrogens = keep
            .iter()
            .map(|&i| {
                u32::from(self.atoms[i].hydrogens)
                    + full[i]
                        .iter()
                        .filter(|&&(j, _)| self.atoms[j].z == 1)
                        .count() as u32
            })
            .collect();
        HeavyGraph {
            atoms: keep.iter().map(|&i| self.atoms[i]).collect(),
            origin: keep,
            adj,
            hydrogens,
        }
    }
}

/// The hydrogen-depleted graph: the atoms other than hydrogen.
#[derive(Debug, Clone, PartialEq)]
pub struct HeavyGraph {
    /// The atoms.
    pub atoms: Vec<GraphAtom>,
    /// The index of each in the graph it was taken from.
    pub origin: Vec<usize>,
    /// The neighbours of every atom with the order of the bond.
    pub adj: Vec<Vec<(usize, BondKind)>>,
    /// The hydrogens on every atom (explicit and implicit).
    pub hydrogens: Vec<u32>,
}

impl HeavyGraph {
    /// The number of atoms.
    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    /// Whether there are no atoms.
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// The neighbours of every atom.
    pub fn neighbors(&self) -> Vec<Vec<usize>> {
        self.adj
            .iter()
            .map(|l| l.iter().map(|&(j, _)| j).collect())
            .collect()
    }

    /// The vertex degrees (heavy neighbours).
    pub fn degrees(&self) -> Vec<usize> {
        self.adj.iter().map(Vec::len).collect()
    }

    /// The bonds `(a, b, order)` with `a < b`.
    pub fn edges(&self) -> Vec<(usize, usize, BondKind)> {
        let mut out = Vec::new();
        for (a, l) in self.adj.iter().enumerate() {
            for &(b, k) in l {
                if a < b {
                    out.push((a, b, k));
                }
            }
        }
        out
    }

    /// Its largest connected part (the first of the largest, by their first atom); the whole
    /// graph if it is connected.
    pub fn largest_part(&self) -> HeavyGraph {
        let parts = components(&self.neighbors());
        let Some(best) = parts
            .iter()
            .enumerate()
            .max_by(|(i, a), (j, b)| a.len().cmp(&b.len()).then(j.cmp(i)))
            .map(|(_, p)| p.clone())
        else {
            return self.clone();
        };
        if best.len() == self.len() {
            return self.clone();
        }
        let mut index = vec![usize::MAX; self.len()];
        for (k, &i) in best.iter().enumerate() {
            index[i] = k;
        }
        HeavyGraph {
            atoms: best.iter().map(|&i| self.atoms[i]).collect(),
            origin: best.iter().map(|&i| self.origin[i]).collect(),
            adj: best
                .iter()
                .map(|&i| {
                    self.adj[i]
                        .iter()
                        .filter(|&&(j, _)| index[j] != usize::MAX)
                        .map(|&(j, k)| (index[j], k))
                        .collect()
                })
                .collect(),
            hydrogens: best.iter().map(|&i| self.hydrogens[i]).collect(),
        }
    }
}

/// The connected parts of a graph (atoms of each ascending, in the order of their first atom).
pub fn components(adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut seen = vec![false; adj.len()];
    let mut out = Vec::new();
    for s in 0..adj.len() {
        if seen[s] {
            continue;
        }
        seen[s] = true;
        let mut part = vec![s];
        let mut stack = vec![s];
        while let Some(i) = stack.pop() {
            for &j in &adj[i] {
                if !seen[j] {
                    seen[j] = true;
                    part.push(j);
                    stack.push(j);
                }
            }
        }
        part.sort_unstable();
        out.push(part);
    }
    out
}

/// The unreachable distance of [`distances`].
pub const UNREACHABLE: u32 = u32::MAX;

/// The topological distances (bonds of a shortest path) between all atoms, by breadth-first
/// search; [`UNREACHABLE`] between atoms of different parts.
pub fn distances(adj: &[Vec<usize>]) -> Vec<Vec<u32>> {
    let n = adj.len();
    let mut d = vec![vec![UNREACHABLE; n]; n];
    let mut queue = VecDeque::new();
    for (s, row) in d.iter_mut().enumerate() {
        row[s] = 0;
        queue.clear();
        queue.push_back(s);
        while let Some(i) = queue.pop_front() {
            for &j in &adj[i] {
                if row[j] == UNREACHABLE {
                    row[j] = row[i] + 1;
                    queue.push_back(j);
                }
            }
        }
    }
    d
}

/// Call `visit(path)` for every simple path of one to `max_bonds` bonds of the graph, each
/// once (from its smaller end atom; a path is the list of its atoms). Stops and returns `false`
/// when more than `limit` paths were visited.
pub fn for_each_path(
    adj: &[Vec<usize>],
    max_bonds: usize,
    limit: usize,
    visit: &mut dyn FnMut(&[usize]),
) -> bool {
    let n = adj.len();
    let mut on_path = vec![false; n];
    let mut path: Vec<usize> = Vec::new();
    let mut count = 0usize;
    // Depth-first search with an explicit stack of the next neighbour to try at each depth.
    for start in 0..n {
        path.clear();
        path.push(start);
        on_path[start] = true;
        let mut next: Vec<usize> = vec![0];
        while let Some(k) = next.last().copied() {
            let Some(&tail) = path.last() else { break };
            if path.len() - 1 < max_bonds && k < adj[tail].len() {
                if let Some(slot) = next.last_mut() {
                    *slot += 1;
                }
                let j = adj[tail][k];
                if on_path[j] {
                    continue;
                }
                path.push(j);
                on_path[j] = true;
                if start < j {
                    count += 1;
                    if count > limit {
                        for &a in &path {
                            on_path[a] = false;
                        }
                        return false;
                    }
                    visit(&path);
                }
                next.push(0);
            } else {
                next.pop();
                if let Some(a) = path.pop() {
                    on_path[a] = false;
                }
            }
        }
    }
    true
}

/// The classes of the atoms after refining `initial` by the classes and bond orders of the
/// neighbours until nothing changes (the colour refinement): atoms in different classes are
/// topologically different; atoms in one class are equivalent for every tree and for most
/// graphs with rings. The classes are numbered from 0 in the order of their codes, so equal
/// graphs give equal numbers whatever the numbering of the atoms.
pub fn refined_classes(adj: &[Vec<(usize, BondKind)>], initial: &[u64]) -> Vec<usize> {
    let n = adj.len();
    let number = |codes: &[Vec<u64>]| -> (Vec<usize>, usize) {
        let mut sorted: Vec<&Vec<u64>> = codes.iter().collect();
        sorted.sort();
        sorted.dedup();
        let map: BTreeMap<&Vec<u64>, usize> =
            sorted.iter().enumerate().map(|(k, c)| (*c, k)).collect();
        (
            codes
                .iter()
                .map(|c| map.get(c).copied().unwrap_or(0))
                .collect(),
            sorted.len(),
        )
    };
    let codes: Vec<Vec<u64>> = initial.iter().map(|&c| vec![c]).collect();
    let (mut class, mut count) = number(&codes);
    for _ in 0..n {
        let codes: Vec<Vec<u64>> = (0..n)
            .map(|i| {
                let mut nb: Vec<u64> = adj[i]
                    .iter()
                    .map(|&(j, k)| (class[j] as u64) * 8 + k as u64)
                    .collect();
                nb.sort_unstable();
                let mut c = vec![class[i] as u64];
                c.extend(nb);
                c
            })
            .collect();
        let (next, next_count) = number(&codes);
        class = next;
        if next_count == count {
            break;
        }
        count = next_count;
    }
    class
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Isobutane without hydrogens: a centre and three methyls.
    fn star() -> MolGraph {
        let mut g = MolGraph::default();
        for h in [1u8, 3, 3, 3] {
            g.atoms.push(GraphAtom {
                hydrogens: h,
                ..GraphAtom::new(6)
            });
        }
        for k in 1..4 {
            g.bonds.push((0, k, BondKind::Single));
        }
        g
    }

    #[test]
    fn views_of_the_graph() {
        let g = star();
        assert!(g.check().is_ok());
        let full = g.with_explicit_hydrogens();
        assert_eq!(full.atoms.len(), 14);
        assert_eq!(full.bonds.len(), 13);
        let h = full.heavy();
        assert_eq!(h.len(), 4);
        assert_eq!(h.hydrogens, vec![1, 3, 3, 3]);
        assert_eq!(h.degrees(), vec![3, 1, 1, 1]);
        let d = distances(&h.neighbors());
        assert_eq!(d[1][2], 2);
        let mut lengths = vec![0usize; 4];
        assert!(for_each_path(&h.neighbors(), 3, 1000, &mut |p| {
            lengths[p.len() - 1] += 1;
        }));
        // Three bonds and three paths of two bonds; none of three.
        assert_eq!(lengths, vec![0, 3, 3, 0]);
        assert!(!for_each_path(&h.neighbors(), 3, 2, &mut |_| {}));
        // The three methyls are one class, the centre another.
        let c = refined_classes(&h.adj, &[6, 6, 6, 6]);
        assert!(c[1] == c[2] && c[2] == c[3] && c[0] != c[1]);
        // Two parts: the largest is kept.
        let mut two = g.clone();
        two.atoms.push(GraphAtom::new(17));
        let hp = two.heavy().largest_part();
        assert_eq!(hp.len(), 4);
        assert_eq!(components(&two.heavy().neighbors()).len(), 2);
        assert!(MolGraph::default().check().is_err());
    }
}
