//! Rings of a molecular graph: the bonds in rings (the bonds that are not bridges of the graph),
//! and the smallest set of smallest rings (SSSR) as a minimum cycle basis.
//!
//! The basis is found as by J. D. Horton, SIAM J. Comput. 1987, 16, 358-366: every cycle made
//! of the shortest paths from a vertex to the two ends of an edge is a candidate, the candidates
//! are taken shortest first, and a candidate is kept when it is independent (over GF(2), as a
//! set of edges) of those kept before it, until there are `E - V + C` rings (the cyclomatic
//! number). Only the bonds in rings are searched. For a graph whose minimum cycle basis is not
//! unique (cubane, the fullerenes) the rings depend on the numbering of the atoms.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::VecDeque;

use crate::mol::Molecule;

/// The rings of a molecule.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RingInfo {
    /// The smallest set of smallest rings: the atoms of each ring in the order around it.
    pub rings: Vec<Vec<usize>>,
    /// The bonds of each ring (indices into [`Molecule::bonds`]).
    pub ring_bonds: Vec<Vec<usize>>,
    /// Whether each bond lies in a ring.
    pub bond_in_ring: Vec<bool>,
    /// Whether each atom lies in a ring.
    pub atom_in_ring: Vec<bool>,
}

impl RingInfo {
    /// The rings of `mol`.
    pub fn new(mol: &Molecule) -> Self {
        let n = mol.atoms.len();
        let cyclic = cyclic_bonds(mol);
        let mut atom_in_ring = vec![false; n];
        for (k, b) in mol.bonds.iter().enumerate() {
            if cyclic[k] {
                atom_in_ring[b.a] = true;
                atom_in_ring[b.b] = true;
            }
        }
        let (rings, ring_bonds) = sssr(mol, &cyclic);
        Self {
            rings,
            ring_bonds,
            bond_in_ring: cyclic,
            atom_in_ring,
        }
    }

    /// The size of the smallest ring of the SSSR that contains atom `i` (0 if none).
    pub fn smallest_ring_of_atom(&self, i: usize) -> usize {
        self.rings
            .iter()
            .filter(|r| r.contains(&i))
            .map(Vec::len)
            .min()
            .unwrap_or(0)
    }

    /// The size of the smallest ring of the SSSR that contains bond `k` (0 if none).
    pub fn smallest_ring_of_bond(&self, k: usize) -> usize {
        self.ring_bonds
            .iter()
            .filter(|r| r.contains(&k))
            .map(Vec::len)
            .min()
            .unwrap_or(0)
    }

    /// The number of rings of the SSSR that contain atom `i`.
    pub fn ring_count_of_atom(&self, i: usize) -> usize {
        self.rings.iter().filter(|r| r.contains(&i)).count()
    }
}

/// Whether each bond lies on a cycle (is not a bridge), by the low-link numbers of a depth-first
/// search (R. E. Tarjan, SIAM J. Comput. 1972, 1, 146-160), without recursion.
pub fn cyclic_bonds(mol: &Molecule) -> Vec<bool> {
    let n = mol.atoms.len();
    let adj = mol.adjacency();
    let mut disc = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut bridge = vec![false; mol.bonds.len()];
    let mut clock = 0;
    for root in 0..n {
        if disc[root] != usize::MAX {
            continue;
        }
        // Stack of (vertex, bond it was reached by, next neighbour position).
        let mut stack: Vec<(usize, usize, usize)> = vec![(root, usize::MAX, 0)];
        disc[root] = clock;
        low[root] = clock;
        clock += 1;
        while let Some(&mut (v, via, ref mut pos)) = stack.last_mut() {
            if *pos < adj[v].len() {
                let (w, k) = adj[v][*pos];
                *pos += 1;
                if k == via {
                    continue;
                }
                if disc[w] == usize::MAX {
                    disc[w] = clock;
                    low[w] = clock;
                    clock += 1;
                    stack.push((w, k, 0));
                } else {
                    low[v] = low[v].min(disc[w]);
                }
            } else {
                stack.pop();
                if let Some(&(p, _, _)) = stack.last() {
                    low[p] = low[p].min(low[v]);
                    if low[v] > disc[p] {
                        bridge[via] = true;
                    }
                }
            }
        }
    }
    bridge.iter().map(|b| !b).collect()
}

/// A set of bonds as bits.
type Bits = Vec<u64>;

fn bits_of(bonds: &[usize], words: usize) -> Bits {
    let mut v = vec![0u64; words];
    for &k in bonds {
        v[k / 64] ^= 1 << (k % 64);
    }
    v
}

/// The SSSR (atoms in order around each ring, and the bonds of each ring).
fn sssr(mol: &Molecule, cyclic: &[bool]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = mol.atoms.len();
    let m = mol.bonds.len();
    if m == 0 {
        return (Vec::new(), Vec::new());
    }
    // The graph of the bonds in rings.
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut ring_atoms = Vec::new();
    let mut edges = 0usize;
    for (k, b) in mol.bonds.iter().enumerate() {
        if cyclic[k] && b.a != b.b {
            adj[b.a].push((b.b, k));
            adj[b.b].push((b.a, k));
            edges += 1;
        }
    }
    for (i, l) in adj.iter().enumerate() {
        if !l.is_empty() {
            ring_atoms.push(i);
        }
    }
    if edges == 0 {
        return (Vec::new(), Vec::new());
    }
    // Cyclomatic number: E - V + C over the ring graph.
    let mut comp = vec![usize::MAX; n];
    let mut ncomp = 0;
    for &s in &ring_atoms {
        if comp[s] != usize::MAX {
            continue;
        }
        comp[s] = ncomp;
        let mut stack = vec![s];
        while let Some(v) = stack.pop() {
            for &(w, _) in &adj[v] {
                if comp[w] == usize::MAX {
                    comp[w] = ncomp;
                    stack.push(w);
                }
            }
        }
        ncomp += 1;
    }
    let needed = edges + ncomp - ring_atoms.len();
    let words = m.div_ceil(64);

    // Horton's candidates.
    let mut candidates: Vec<(usize, Vec<usize>, Bits)> = Vec::new();
    let mut seen_sets: std::collections::BTreeSet<Bits> = std::collections::BTreeSet::new();
    for &v in &ring_atoms {
        // Breadth-first tree from v.
        let mut parent = vec![(usize::MAX, usize::MAX); n];
        let mut depth = vec![usize::MAX; n];
        depth[v] = 0;
        let mut queue = VecDeque::from([v]);
        while let Some(x) = queue.pop_front() {
            for &(y, k) in &adj[x] {
                if depth[y] == usize::MAX {
                    depth[y] = depth[x] + 1;
                    parent[y] = (x, k);
                    queue.push_back(y);
                }
            }
        }
        let path_to_root = |mut x: usize| -> (Vec<usize>, Vec<usize>) {
            let mut atoms = vec![x];
            let mut bonds = Vec::new();
            while x != v {
                let (p, k) = parent[x];
                bonds.push(k);
                atoms.push(p);
                x = p;
            }
            (atoms, bonds)
        };
        for (k, b) in mol.bonds.iter().enumerate() {
            let (x, y) = (b.a, b.b);
            // The non-tree edges of the ring graph reached from v.
            if !cyclic[k] || x == y || depth[x] == usize::MAX || depth[y] == usize::MAX {
                continue;
            }
            if parent[x].1 == k || parent[y].1 == k {
                continue;
            }
            let (pa, ba) = path_to_root(x);
            let (pb, bb) = path_to_root(y);
            // The two paths must meet only at v.
            let inner_a = &pa[..pa.len() - 1];
            if pb[..pb.len() - 1].iter().any(|q| inner_a.contains(q)) {
                continue;
            }
            let mut bonds = ba;
            bonds.extend(&bb);
            bonds.push(k);
            let bits = bits_of(&bonds, words);
            if !seen_sets.insert(bits.clone()) {
                continue;
            }
            // Atoms around the ring: x .. v (pa), then v .. y (reverse of pb without v).
            let mut atoms = pa;
            for q in pb.iter().rev().skip(1) {
                atoms.push(*q);
            }
            candidates.push((bonds.len(), atoms, bits));
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    // Greedy independent selection (Gaussian elimination over GF(2)).
    let mut basis: Vec<(usize, Bits)> = Vec::new(); // (pivot bit, reduced row)
    let mut rings = Vec::new();
    let mut ring_bonds = Vec::new();
    for (_, atoms, bits) in candidates {
        if rings.len() == needed {
            break;
        }
        let mut row = bits.clone();
        for (pivot, b) in &basis {
            if row[pivot / 64] >> (pivot % 64) & 1 == 1 {
                for (r, x) in row.iter_mut().zip(b) {
                    *r ^= x;
                }
            }
        }
        let Some(pivot) = (0..m).find(|&k| row[k / 64] >> (k % 64) & 1 == 1) else {
            continue;
        };
        // Keep the basis reduced on the new pivot.
        for (_, b) in &mut basis {
            if b[pivot / 64] >> (pivot % 64) & 1 == 1 {
                for (x, r) in b.iter_mut().zip(&row) {
                    *x ^= r;
                }
            }
        }
        basis.push((pivot, row));
        let bonds: Vec<usize> = (0..m)
            .filter(|&k| bits[k / 64] >> (k % 64) & 1 == 1)
            .collect();
        rings.push(atoms);
        ring_bonds.push(bonds);
    }
    (rings, ring_bonds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smiles::parse;

    fn sizes(s: &str) -> Vec<usize> {
        let m = parse(s).unwrap();
        let mut v: Vec<usize> = RingInfo::new(&m).rings.iter().map(Vec::len).collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn ring_sets() {
        assert_eq!(sizes("CCCC"), Vec::<usize>::new());
        assert_eq!(sizes("C1CCCCC1"), vec![6]);
        assert_eq!(sizes("c1ccc2ccccc2c1"), vec![6, 6]);
        assert_eq!(sizes("C1CC2CCC1C2"), vec![5, 5]);
        assert_eq!(sizes("C12C3C4C1C5C2C3C45"), vec![4, 4, 4, 4, 4]);
        assert_eq!(sizes("C1CC2(CC1)CCC2"), vec![4, 5]);
        assert_eq!(sizes("C1CC1C1CC1"), vec![3, 3]);
        assert_eq!(sizes("C12CC3CC(CC(C3)C1)C2"), vec![6, 6, 6]);
    }

    #[test]
    fn ring_atoms_are_in_order() {
        let m = parse("C1CCCCC1").unwrap();
        let info = RingInfo::new(&m);
        let r = &info.rings[0];
        for k in 0..r.len() {
            assert!(m.bond_between(r[k], r[(k + 1) % r.len()]).is_some());
        }
    }
}
