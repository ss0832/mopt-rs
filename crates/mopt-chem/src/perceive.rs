//! Perception on a molecular graph: a Kekule form of the aromatic bonds, the implicit
//! hydrogens of the organic subset, aromaticity, and the bonds, bond orders and charges of a
//! structure that has coordinates only.
//!
//! **Kekule form.** An atom of an aromatic bond needs a double bond when the usual valence of
//! its element (with its charge) exceeds the valence its bonds and hydrogens take, the aromatic
//! bonds counted as single (`c`, `n` of pyridine, `[nH+]`); it does not when it gives a lone
//! pair or an exocyclic pi bond (`o`, `s`, `[nH]`, N with three bonds, `c(=O)`). The double
//! bonds are a perfect matching of the atoms that need one over the aromatic bonds between them,
//! found with the blossom algorithm of J. Edmonds (Can. J. Math. 1965, 17, 449-467) in the form
//! of the Kekule step of chematic-core 0.4.29 (kent-tokyo, MIT; vendored by mmff-rs 0.2.9). An
//! `n` with two aromatic bonds that the matching cannot place is read as `[nH]` (pyrrole
//! written without its hydrogen), and the matching is tried again.
//!
//! **Aromaticity.** E. Hueckel's 4n+2 rule on the Kekule form, ring by ring of the SSSR, then on
//! pairs of fused rings, then on whole fused systems (azulene): every atom must take part (an
//! sp2 atom of the ring), and the electrons are counted per atom: 1 for a double bond in a ring,
//! 0 for an exocyclic double bond to N, O or S (the carbon of 2-pyridone), 2 for a lone pair (N
//! with three bonds, O, S, Se, P, a carbanion), 0 for an empty orbital (B, a carbocation). An
//! atom with an exocyclic C=C, a triple bond or four bonds keeps its ring from being aromatic.
//!
//! **From coordinates** ([`from_geometry`]): bonds within 1.2 times the sums of the covalent
//! radii (Pyykko and Atsumi, as `mopt_rs::workflow::explore::smiles` and its bond graph); bonds
//! to metals are dative; bond orders from the usual valences, raised a maximum matching at a
//! time between atoms that lack a bond (shorter bonds first), then the extra bonds of N, P, S to
//! terminal O and S (nitro as `[N+](=O)[O-]`, sulfone, phosphate), then the charges of the usual
//! ions and the rest of the total charge on atoms that still lack a bond; the same rules as the
//! SMILES writer of mopt-rs (`crates/mopt-rs/src/workflow/explore/smiles.rs`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeSet, VecDeque};

use crate::element;
use crate::error::ChemError;
use crate::geom::{dist, V3};
use crate::mol::{Atom, BondOrder, Molecule};
use crate::rings::RingInfo;

/// Whether the hydrogens of each atom are known (bracket atoms of SMILES, atoms read from
/// coordinates) or follow from the default valences of the organic subset.
#[derive(Clone, Debug)]
pub struct HydrogenRule {
    /// `true` where [`Atom::hydrogens`] is given and must not be changed.
    pub fixed: Vec<bool>,
}

/// The usual valence of an atom with its charge for the needs of the Kekule form.
fn kekule_valence(atom: &Atom, sum: u32, fixed: bool) -> Option<u32> {
    if fixed || atom.charge != 0 {
        return element::usual_valence(atom.z, atom.charge);
    }
    element::default_valences(atom.z)
        .iter()
        .copied()
        .find(|&v| v >= sum)
        .or_else(|| element::usual_valence(atom.z, 0))
}

/// Give the aromatic bonds of `mol` a Kekule form (their [`crate::mol::Bond::kekule`] orders);
/// atoms whose hydrogens are not fixed may get one hydrogen (`n` read as `[nH]`).
pub fn kekulize(mol: &mut Molecule, rule: &mut HydrogenRule) -> Result<(), ChemError> {
    let n = mol.atoms.len();
    let adj = mol.adjacency();
    let aromatic_bond: Vec<bool> = mol
        .bonds
        .iter()
        .map(|b| b.order == BondOrder::Aromatic)
        .collect();
    if !aromatic_bond.iter().any(|&a| a) {
        return Ok(());
    }
    // The valence taken by every atom: aromatic bonds as single.
    let mut needs = vec![false; n];
    let mut in_system = vec![false; n];
    for (k, b) in mol.bonds.iter().enumerate() {
        if aromatic_bond[k] {
            in_system[b.a] = true;
            in_system[b.b] = true;
        }
    }
    for i in 0..n {
        if !in_system[i] {
            continue;
        }
        let atom = &mol.atoms[i];
        let sum: u32 = adj[i]
            .iter()
            .map(|&(_, k)| {
                if aromatic_bond[k] {
                    1
                } else {
                    mol.bonds[k].kekule.valence()
                }
            })
            .sum::<u32>()
            + if rule.fixed[i] {
                u32::from(atom.hydrogens)
            } else {
                0
            };
        let Some(v) = kekule_valence(atom, sum, rule.fixed[i]) else {
            continue;
        };
        needs[i] = v > sum;
    }
    // Aromatic `n` of two aromatic bonds whose hydrogens are not given: pyrrole nitrogens
    // written without their H, if the matching needs that.
    let pyrrole: Vec<usize> = (0..n)
        .filter(|&i| {
            needs[i]
                && mol.atoms[i].z == 7
                && !rule.fixed[i]
                && mol.atoms[i].charge == 0
                && adj[i].len() == 2
                && adj[i].iter().all(|&(_, k)| aromatic_bond[k])
        })
        .collect();
    let mate_of = |needs: &[bool]| -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let atoms: Vec<usize> = (0..n).filter(|&i| needs[i]).collect();
        let mut index = vec![usize::MAX; n];
        for (k, &i) in atoms.iter().enumerate() {
            index[i] = k;
        }
        let graph: Vec<Vec<usize>> = atoms
            .iter()
            .map(|&i| {
                adj[i]
                    .iter()
                    .filter(|&&(j, k)| aromatic_bond[k] && needs[j])
                    .map(|&(j, _)| index[j])
                    .collect()
            })
            .collect();
        let mate = maximum_matching(&graph);
        let unmatched = (0..atoms.len())
            .filter(|&k| mate[k] == usize::MAX)
            .map(|k| atoms[k])
            .collect();
        (mate, index, unmatched)
    };
    let (mut mate, mut index, mut unmatched) = mate_of(&needs);
    while !unmatched.is_empty() {
        // The first nitrogen whose hydrogen leaves fewer atoms without a double bond.
        let mut better = None;
        for &c in pyrrole.iter().filter(|&&c| needs[c]) {
            let mut trial = needs.clone();
            trial[c] = false;
            let result = mate_of(&trial);
            if result.2.len() < unmatched.len() {
                better = Some((c, trial, result));
                break;
            }
        }
        let Some((c, trial, result)) = better else {
            let i = unmatched[0];
            return Err(ChemError::Kekule(format!(
                "no Kekule form: atom {} ({}) of an aromatic ring cannot get a double bond",
                i + 1,
                mol.atoms[i].symbol()
            )));
        };
        mol.atoms[c].hydrogens = 1;
        rule.fixed[c] = true;
        needs = trial;
        (mate, index, unmatched) = result;
    }
    for (k, b) in mol.bonds.iter_mut().enumerate() {
        if aromatic_bond[k] {
            let (ia, ib) = (index[b.a], index[b.b]);
            let double = ia != usize::MAX && ib != usize::MAX && mate[ia] == ib;
            b.kekule = if double {
                BondOrder::Double
            } else {
                BondOrder::Single
            };
        }
    }
    Ok(())
}

/// A maximum matching of a general graph (adjacency lists); `mate[v]` is the partner of `v` or
/// `usize::MAX`. Edmonds' blossom algorithm with breadth-first search from every free vertex.
pub fn maximum_matching(adj: &[Vec<usize>]) -> Vec<usize> {
    const NONE: usize = usize::MAX;
    let n = adj.len();
    let mut mate = vec![NONE; n];
    // A greedy start: lower-degree vertices first.
    let mut by_degree: Vec<usize> = (0..n).collect();
    by_degree.sort_by_key(|&v| (adj[v].len(), v));
    for &v in &by_degree {
        if mate[v] != NONE {
            continue;
        }
        if let Some(&w) = adj[v].iter().find(|&&w| mate[w] == NONE && w != v) {
            mate[v] = w;
            mate[w] = v;
        }
    }
    for root in 0..n {
        if mate[root] == NONE {
            augment_from(root, adj, &mut mate);
        }
    }
    mate
}

/// One search for an augmenting path from the free vertex `root` (contracting blossoms).
fn augment_from(root: usize, adj: &[Vec<usize>], mate: &mut [usize]) {
    const NONE: usize = usize::MAX;
    let n = adj.len();
    let mut base: Vec<usize> = (0..n).collect();
    let mut parent = vec![NONE; n];
    let mut outer = vec![false; n];
    outer[root] = true;
    let mut queue = VecDeque::from([root]);
    while let Some(v) = queue.pop_front() {
        for &w in &adj[v] {
            if base[v] == base[w] || mate[v] == w {
                continue;
            }
            if w == root || (mate[w] != NONE && parent[mate[w]] != NONE) || outer[w] {
                // An odd cycle: contract the blossom.
                let b = lowest_common_ancestor(v, w, &base, &parent, mate);
                let mut in_blossom = vec![false; n];
                mark_path(v, b, w, &mut base, &mut parent, &mut in_blossom, mate);
                mark_path(w, b, v, &mut base, &mut parent, &mut in_blossom, mate);
                for u in 0..n {
                    if in_blossom[base[u]] {
                        base[u] = b;
                        if !outer[u] {
                            outer[u] = true;
                            queue.push_back(u);
                        }
                    }
                }
            } else if parent[w] == NONE {
                parent[w] = v;
                if mate[w] == NONE {
                    // Augment along the path.
                    let mut cur = w;
                    while cur != NONE {
                        let p = parent[cur];
                        let next = mate[p];
                        mate[cur] = p;
                        mate[p] = cur;
                        cur = next;
                    }
                    return;
                }
                let u = mate[w];
                outer[u] = true;
                queue.push_back(u);
            }
        }
    }
}

fn lowest_common_ancestor(
    mut a: usize,
    mut b: usize,
    base: &[usize],
    parent: &[usize],
    mate: &[usize],
) -> usize {
    const NONE: usize = usize::MAX;
    let mut seen = vec![false; base.len()];
    loop {
        a = base[a];
        seen[a] = true;
        if mate[a] == NONE {
            break;
        }
        a = parent[mate[a]];
    }
    loop {
        b = base[b];
        if seen[b] {
            return b;
        }
        b = parent[mate[b]];
    }
}

fn mark_path(
    mut v: usize,
    b: usize,
    mut child: usize,
    base: &mut [usize],
    parent: &mut [usize],
    in_blossom: &mut [bool],
    mate: &[usize],
) {
    while base[v] != b {
        in_blossom[base[v]] = true;
        in_blossom[base[mate[v]]] = true;
        parent[v] = child;
        child = mate[v];
        v = parent[mate[v]];
    }
}

/// The implicit hydrogens of the atoms whose hydrogens are not fixed: the smallest default
/// valence of the organic subset that the bonds (Kekule orders) do not exceed, less those bonds
/// (none for other elements and the wildcard).
pub fn assign_implicit_hydrogens(mol: &mut Molecule, rule: &HydrogenRule) {
    for i in 0..mol.atoms.len() {
        if rule.fixed[i] {
            continue;
        }
        let sum = mol.bond_valence(i);
        let h = element::default_valences(mol.atoms[i].z)
            .iter()
            .copied()
            .find(|&v| v >= sum)
            .map_or(0, |v| v - sum);
        mol.atoms[i].hydrogens = u8::try_from(h).unwrap_or(0);
    }
}

/// The pi electrons atom `i` gives to a ring, from its Kekule bonds: `None` when it cannot be
/// part of an aromatic ring.
fn pi_electrons(
    mol: &Molecule,
    adj: &[Vec<(usize, usize)>],
    info: &RingInfo,
    i: usize,
) -> Option<u32> {
    let atom = &mol.atoms[i];
    let degree = adj[i].len() + usize::from(atom.hydrogens);
    let mut ring_double = false;
    let mut exo_double = None;
    for &(j, k) in &adj[i] {
        match mol.bonds[k].kekule {
            BondOrder::Double => {
                if info.bond_in_ring[k] {
                    ring_double = true;
                } else {
                    exo_double = Some(j);
                }
            }
            BondOrder::Triple | BondOrder::Quadruple => return None,
            _ => {}
        }
    }
    if ring_double {
        return (degree <= 3).then_some(1);
    }
    if let Some(j) = exo_double {
        // C=O, C=N, C=S out of the ring: the carbon takes part with no electrons.
        return (matches!(mol.atoms[j].z, 7 | 8 | 16 | 34) && degree <= 3).then_some(0);
    }
    match (atom.z, atom.charge) {
        (7 | 15 | 33, 0) if degree == 3 => Some(2),
        (7 | 15, -1) if degree == 2 => Some(2),
        (8 | 16 | 34 | 52, 0) if degree == 2 => Some(2),
        (6, -1) if degree == 3 => Some(2),
        (6, 1) if degree == 3 => Some(0),
        (5, 0) if degree == 3 => Some(0),
        _ => None,
    }
}

/// Set [`Atom::aromatic`] and the aromatic bond orders from the Kekule form (see the module
/// text); the other bonds take their Kekule orders.
pub fn perceive_aromaticity(mol: &mut Molecule) {
    let info = RingInfo::new(mol);
    perceive_aromaticity_with(mol, &info);
}

/// [`perceive_aromaticity`] with the rings already found.
pub fn perceive_aromaticity_with(mol: &mut Molecule, info: &RingInfo) {
    let adj = mol.adjacency();
    let n = mol.atoms.len();
    let electrons: Vec<Option<u32>> = (0..n).map(|i| pi_electrons(mol, &adj, info, i)).collect();
    let mut aromatic_bond = vec![false; mol.bonds.len()];
    let mut aromatic_atom = vec![false; n];
    let candidate = |ring: &[usize]| ring.iter().all(|&i| electrons[i].is_some());
    let huckel = |atoms: &BTreeSet<usize>| {
        let total: u32 = atoms.iter().map(|&i| electrons[i].unwrap_or(0)).sum();
        total % 4 == 2
    };
    let mut done = vec![false; info.rings.len()];
    let mark = |r: usize, aromatic_bond: &mut [bool], aromatic_atom: &mut [bool]| {
        for &k in &info.ring_bonds[r] {
            aromatic_bond[k] = true;
        }
        for &i in &info.rings[r] {
            aromatic_atom[i] = true;
        }
    };
    for (r, ring) in info.rings.iter().enumerate() {
        if candidate(ring) && huckel(&ring.iter().copied().collect()) {
            done[r] = true;
            mark(r, &mut aromatic_bond, &mut aromatic_atom);
        }
    }
    // Pairs of fused candidate rings, then fused systems of candidate rings.
    let rings = info.rings.len();
    for r in 0..rings {
        for s in r + 1..rings {
            if done[r] && done[s] {
                continue;
            }
            if !candidate(&info.rings[r]) || !candidate(&info.rings[s]) {
                continue;
            }
            let shared = info.ring_bonds[r]
                .iter()
                .any(|k| info.ring_bonds[s].contains(k));
            if !shared {
                continue;
            }
            let atoms: BTreeSet<usize> = info.rings[r]
                .iter()
                .chain(&info.rings[s])
                .copied()
                .collect();
            if huckel(&atoms) {
                for q in [r, s] {
                    done[q] = true;
                    mark(q, &mut aromatic_bond, &mut aromatic_atom);
                }
            }
        }
    }
    // Whole fused systems of candidate rings not yet aromatic.
    let mut group = vec![usize::MAX; rings];
    for r in 0..rings {
        if done[r] || !candidate(&info.rings[r]) || group[r] != usize::MAX {
            continue;
        }
        group[r] = r;
        let mut members = vec![r];
        let mut stack = vec![r];
        while let Some(q) = stack.pop() {
            for s in 0..rings {
                if group[s] == usize::MAX
                    && !done[s]
                    && candidate(&info.rings[s])
                    && info.ring_bonds[q]
                        .iter()
                        .any(|k| info.ring_bonds[s].contains(k))
                {
                    group[s] = r;
                    members.push(s);
                    stack.push(s);
                }
            }
        }
        if members.len() > 2 {
            let atoms: BTreeSet<usize> = members
                .iter()
                .flat_map(|&q| info.rings[q].iter().copied())
                .collect();
            if huckel(&atoms) {
                for &q in &members {
                    mark(q, &mut aromatic_bond, &mut aromatic_atom);
                }
            }
        }
    }
    for (i, a) in mol.atoms.iter_mut().enumerate() {
        a.aromatic = aromatic_atom[i];
    }
    for (k, b) in mol.bonds.iter_mut().enumerate() {
        b.order = if aromatic_bond[k] {
            BondOrder::Aromatic
        } else {
            b.kekule
        };
    }
}

/// The valences the bond orders are fitted to (ascending), as the SMILES writer of mopt-rs.
fn fit_valences(z: u8) -> &'static [u32] {
    match z {
        1 | 9 | 17 | 35 | 53 => &[1],
        5 | 13 => &[3],
        6 | 14 | 32 => &[4],
        7 | 15 | 33 => &[3, 5],
        8 => &[2],
        16 | 34 => &[2, 4, 6],
        _ => &[],
    }
}

/// Whether element `z` is a metal for bond perception (bonds to it are dative).
fn is_metal(z: u8) -> bool {
    !matches!(
        z,
        0..=2 | 5..=10 | 14..=18 | 32..=36 | 51..=54 | 84..=86
    )
}

/// The molecular graph of a structure given by its elements, coordinates (Angstrom) and total
/// charge: bonds, bond orders, formal charges, aromaticity (see the module text). The atoms of
/// the result are the atoms of the input in their order, hydrogens included as atoms.
pub fn from_geometry(elements: &[u8], coords: &[V3], charge: i32) -> Result<Molecule, ChemError> {
    from_geometry_with_scale(elements, coords, charge, 1.2)
}

/// [`from_geometry`] with bonds within `scale` times the sums of the covalent radii.
pub fn from_geometry_with_scale(
    elements: &[u8],
    coords: &[V3],
    charge: i32,
    scale: f64,
) -> Result<Molecule, ChemError> {
    if elements.len() != coords.len() {
        return Err(ChemError::Input(format!(
            "{} elements and {} positions",
            elements.len(),
            coords.len()
        )));
    }
    if let Some(&z) = elements.iter().find(|&&z| z == 0 || z > element::MAX_Z) {
        return Err(ChemError::Input(format!("no element of atomic number {z}")));
    }
    let n = elements.len();
    let mut mol = Molecule::new();
    for &z in elements {
        mol.add_atom(Atom::new(z));
    }
    // Bonds, with their length against the sum of the radii.
    let mut shortness = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let limit = element::single_radius(elements[i]) + element::single_radius(elements[j]);
            let d = dist(coords[i], coords[j]);
            if d < scale * limit {
                let metal = is_metal(elements[i]) || is_metal(elements[j]);
                mol.add_bond(
                    i,
                    j,
                    if metal {
                        BondOrder::Dative
                    } else {
                        BondOrder::Single
                    },
                );
                shortness.push(d / limit);
            }
        }
    }
    assign_orders(&mut mol, &shortness, charge);
    perceive_aromaticity(&mut mol);
    Ok(mol)
}

/// Bond orders and charges of a graph of single and dative bonds (see the module text).
fn assign_orders(mol: &mut Molecule, shortness: &[f64], charge: i32) {
    let n = mol.atoms.len();
    let adj = mol.adjacency();
    let covalent = |k: usize| mol.bonds[k].kekule != BondOrder::Dative;
    let degree: Vec<u32> = (0..n)
        .map(|i| adj[i].iter().filter(|&&(_, k)| covalent(k)).count() as u32)
        .collect();
    let mut need: Vec<u32> = (0..n)
        .map(|i| {
            fit_valences(mol.atoms[i].z)
                .iter()
                .copied()
                .find(|&v| v >= degree[i])
                .map_or(0, |v| v - degree[i])
        })
        .collect();
    let mut order: Vec<u32> = mol
        .bonds
        .iter()
        .map(|b| u32::from(b.kekule != BondOrder::Dative))
        .collect();
    // Raise bonds between atoms that lack one: a maximum matching at a time, the shortest
    // bonds tried first.
    loop {
        let open: Vec<usize> = (0..n).filter(|&i| need[i] > 0).collect();
        let mut index = vec![usize::MAX; n];
        for (k, &i) in open.iter().enumerate() {
            index[i] = k;
        }
        let graph: Vec<Vec<usize>> = open
            .iter()
            .map(|&i| {
                let mut l: Vec<(usize, usize)> = adj[i]
                    .iter()
                    .filter(|&&(j, k)| covalent(k) && need[j] > 0 && order[k] < 3)
                    .map(|&(j, k)| (j, k))
                    .collect();
                l.sort_by(|x, y| shortness[x.1].total_cmp(&shortness[y.1]));
                l.into_iter().map(|(j, _)| index[j]).collect()
            })
            .collect();
        let mate = maximum_matching(&graph);
        let mut raised = false;
        for (k, &i) in open.iter().enumerate() {
            let m = mate[k];
            if m == usize::MAX || open[m] < i {
                continue;
            }
            let j = open[m];
            if let Some(&(_, bond)) = adj[i].iter().find(|&&(x, _)| x == j) {
                order[bond] += 1;
                need[i] -= 1;
                need[j] -= 1;
                raised = true;
            }
        }
        if !raised {
            break;
        }
    }
    let bond_sum = |i: usize, order: &[u32]| -> u32 { adj[i].iter().map(|&(_, k)| order[k]).sum() };
    // Two more bonds of N, P, S, Se from terminal O or S that lack one.
    for x in 0..n {
        let allowed = fit_valences(mol.atoms[x].z);
        if allowed.len() < 2 || need[x] > 0 {
            continue;
        }
        let most = allowed[allowed.len() - 1];
        let room = most.saturating_sub(bond_sum(x, &order));
        let ends: Vec<(usize, usize)> = adj[x]
            .iter()
            .copied()
            .filter(|&(j, k)| {
                covalent(k)
                    && matches!(mol.atoms[j].z, 8 | 16 | 34)
                    && degree[j] == 1
                    && need[j] == 1
            })
            .collect();
        let raises = 2 * (room.min(ends.len() as u32) / 2);
        for &(j, k) in ends.iter().take(raises as usize) {
            order[k] += 1;
            need[j] = 0;
        }
    }
    let mut charges = vec![0i32; n];
    // Nitro and N-oxides of pentavalent nitrogen as charge-separated forms.
    for x in 0..n {
        if mol.atoms[x].z != 7 || bond_sum(x, &order) != 5 {
            continue;
        }
        if let Some(&(j, k)) = adj[x]
            .iter()
            .find(|&&(j, k)| order[k] == 2 && mol.atoms[j].z == 8 && degree[j] == 1)
        {
            order[k] = 1;
            charges[x] += 1;
            charges[j] -= 1;
        }
    }
    let mut left = charge - charges.iter().sum::<i32>();
    for i in 0..n {
        let sum = bond_sum(i, &order);
        let formal = match mol.atoms[i].z {
            7 | 15 | 33 if sum == 4 && charges[i] == 0 => 1,
            8 | 16 | 34 if sum == 3 && charges[i] == 0 => 1,
            5 | 13 if sum == 4 => -1,
            _ => 0,
        };
        if formal != 0 {
            charges[i] = formal;
            need[i] = 0;
            left -= formal;
        }
    }
    let anion_rank = |z: u8| match z {
        8 => 0,
        16 => 1,
        7 => 2,
        9 => 3,
        17 => 4,
        35 => 5,
        53 => 6,
        6 => 7,
        _ => 8,
    };
    let cation_rank = |z: u8| match z {
        6 => 0,
        14 => 1,
        1 => 2,
        7 => 3,
        15 => 4,
        16 => 5,
        8 => 6,
        _ => 7,
    };
    while left != 0 {
        let site = (0..n)
            .filter(|&i| need[i] > 0 && charges[i] == 0)
            .min_by_key(|&i| {
                let z = mol.atoms[i].z;
                (
                    if left < 0 {
                        anion_rank(z)
                    } else {
                        cation_rank(z)
                    },
                    i,
                )
            });
        let Some(i) = site else {
            break;
        };
        let unit = left.signum();
        charges[i] = unit;
        need[i] -= 1;
        left -= unit;
    }
    // Whatever charge is left goes to a metal, if any.
    if left != 0 {
        if let Some(i) = (0..n).find(|&i| is_metal(mol.atoms[i].z)) {
            charges[i] += left;
        }
    }
    for (b, &o) in mol.bonds.iter_mut().zip(&order) {
        if b.kekule == BondOrder::Dative {
            continue;
        }
        let k = match o {
            1 => BondOrder::Single,
            2 => BondOrder::Double,
            3 => BondOrder::Triple,
            _ => BondOrder::Quadruple,
        };
        b.kekule = k;
        b.order = k;
    }
    for (a, &q) in mol.atoms.iter_mut().zip(&charges) {
        a.charge = i8::try_from(q).unwrap_or(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_of_odd_cycles() {
        // Two triangles joined by an edge: perfect matching needs a blossom.
        let adj = vec![
            vec![1, 2],
            vec![0, 2],
            vec![0, 1, 3],
            vec![2, 4, 5],
            vec![3, 5],
            vec![3, 4],
        ];
        let mate = maximum_matching(&adj);
        assert!(mate.iter().all(|&m| m != usize::MAX), "{mate:?}");
        for (v, &m) in mate.iter().enumerate() {
            assert_eq!(mate[m], v);
            assert!(adj[v].contains(&m));
        }
    }

    #[test]
    fn matching_of_azulene() {
        // c1ccc2cccc2cc1
        let edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 0),
            (3, 7),
        ];
        let mut adj = vec![Vec::new(); 10];
        for (a, b) in edges {
            adj[a].push(b);
            adj[b].push(a);
        }
        let mate = maximum_matching(&adj);
        assert!(mate.iter().all(|&m| m != usize::MAX), "{mate:?}");
    }

    #[test]
    fn benzene_from_coordinates() {
        let mut els = Vec::new();
        let mut xyz = Vec::new();
        for k in 0..6 {
            let a = std::f64::consts::PI / 3.0 * f64::from(k);
            els.push(6);
            xyz.push([1.39 * a.cos(), 1.39 * a.sin(), 0.0]);
            els.push(1);
            xyz.push([2.48 * a.cos(), 2.48 * a.sin(), 0.0]);
        }
        let m = from_geometry(&els, &xyz, 0).unwrap();
        assert_eq!(m.bonds.len(), 12);
        assert_eq!(m.atoms.iter().filter(|a| a.aromatic).count(), 6);
        let doubles = m
            .bonds
            .iter()
            .filter(|b| b.kekule == BondOrder::Double)
            .count();
        assert_eq!(doubles, 3);
    }

    #[test]
    fn nitro_group_is_charge_separated() {
        // Nitromethane.
        let els = [6, 7, 8, 8, 1, 1, 1];
        let xyz = [
            [0.0, 0.0, 0.0],
            [1.49, 0.0, 0.0],
            [2.08, 1.07, 0.0],
            [2.08, -1.07, 0.0],
            [-0.36, 1.03, 0.0],
            [-0.36, -0.51, 0.89],
            [-0.36, -0.51, -0.89],
        ];
        let m = from_geometry(&els, &xyz, 0).unwrap();
        assert_eq!(m.atoms[1].charge, 1);
        assert_eq!(m.total_charge(), 0);
        assert_eq!(m.atoms[2].charge + m.atoms[3].charge, -1);
    }
}
