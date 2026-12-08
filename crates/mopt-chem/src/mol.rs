//! The molecular graph: atoms (element, charge, isotope, hydrogens that are not atoms of the
//! graph, aromaticity), bonds (the order as perceived and the order of one Kekule form), and the
//! stereo descriptors of the graph (tetrahedral centres, cis/trans double bonds).
//!
//! Tetrahedral centres follow the convention of SMILES (OpenSMILES specification, "Chirality"):
//! looking from the first of the four neighbours towards the centre, the other three follow
//! anticlockwise (`@`) or clockwise (`@@`). A neighbour that is not an atom of the graph (an
//! implicit hydrogen, or the lone pair of a three-coordinate centre) is [`IMPLICIT`].
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::element;

/// The neighbour of a stereo centre that is not an atom of the graph: an implicit hydrogen, or
/// the lone pair of a three-coordinate centre.
pub const IMPLICIT: usize = usize::MAX;

/// The order of a bond.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BondOrder {
    /// A single bond.
    Single,
    /// A double bond.
    Double,
    /// A triple bond.
    Triple,
    /// A quadruple bond (`$` of SMILES).
    Quadruple,
    /// A bond of an aromatic ring.
    Aromatic,
    /// A dative (coordination) bond: it holds the atoms together but takes no valence of
    /// either (`->` of SMILES; the bonds of a ligand to a metal centre).
    Dative,
}

impl BondOrder {
    /// The bond order as a number: 1, 2, 3, 4, 1.5 for aromatic and 1 for dative bonds (the
    /// order the force field and the bond lengths use).
    pub fn numeric(self) -> f64 {
        match self {
            Self::Single | Self::Dative => 1.0,
            Self::Double => 2.0,
            Self::Triple => 3.0,
            Self::Quadruple => 4.0,
            Self::Aromatic => 1.5,
        }
    }

    /// The valence the bond takes of each atom (aromatic 1, dative 0).
    pub fn valence(self) -> u32 {
        match self {
            Self::Single | Self::Aromatic => 1,
            Self::Double => 2,
            Self::Triple => 3,
            Self::Quadruple => 4,
            Self::Dative => 0,
        }
    }

    /// The name used in JSON: `single`, `double`, `triple`, `quadruple`, `aromatic`, `dative`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Double => "double",
            Self::Triple => "triple",
            Self::Quadruple => "quadruple",
            Self::Aromatic => "aromatic",
            Self::Dative => "dative",
        }
    }

    /// The order of a name of [`BondOrder::name`] or of a number (1, 1.5, 2, 3, 4, 0 = dative).
    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "single" | "1" | "1.0" | "-" => Self::Single,
            "double" | "2" | "2.0" | "=" => Self::Double,
            "triple" | "3" | "3.0" | "#" => Self::Triple,
            "quadruple" | "4" | "4.0" | "$" => Self::Quadruple,
            "aromatic" | "1.5" | ":" => Self::Aromatic,
            "dative" | "0" | "0.0" | "->" => Self::Dative,
            _ => return None,
        })
    }
}

/// An atom of the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Atom {
    /// The atomic number (0 for the wildcard atom `*`).
    pub z: u8,
    /// The formal charge.
    pub charge: i8,
    /// The mass number of an isotope (0: the natural composition).
    pub isotope: u16,
    /// The hydrogens bonded to the atom that are not atoms of the graph.
    pub hydrogens: u8,
    /// Whether the atom is in an aromatic ring.
    pub aromatic: bool,
    /// The atom class of SMILES (`[CH3:1]`), 0 for none.
    pub map: u16,
}

impl Atom {
    /// A neutral atom of element `z` without hydrogens.
    pub fn new(z: u8) -> Self {
        Self {
            z,
            charge: 0,
            isotope: 0,
            hydrogens: 0,
            aromatic: false,
            map: 0,
        }
    }

    /// The element symbol.
    pub fn symbol(&self) -> &'static str {
        element::symbol(self.z).unwrap_or("*")
    }
}

/// A bond of the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bond {
    /// The first atom.
    pub a: usize,
    /// The second atom.
    pub b: usize,
    /// The order as perceived (aromatic for the bonds of aromatic rings).
    pub order: BondOrder,
    /// The order in one Kekule form (never aromatic).
    pub kekule: BondOrder,
}

impl Bond {
    /// A bond of order `order` (also its Kekule order unless that is aromatic, then single).
    pub fn new(a: usize, b: usize, order: BondOrder) -> Self {
        let kekule = if order == BondOrder::Aromatic {
            BondOrder::Single
        } else {
            order
        };
        Self {
            a,
            b,
            order,
            kekule,
        }
    }

    /// The other atom of the bond seen from `i`.
    pub fn other(&self, i: usize) -> usize {
        if self.a == i {
            self.b
        } else {
            self.a
        }
    }

    /// Whether the bond joins `i` and `j`.
    pub fn joins(&self, i: usize, j: usize) -> bool {
        (self.a == i && self.b == j) || (self.a == j && self.b == i)
    }
}

/// A tetrahedral centre: looking from `neighbors[0]` towards `center`, the other three follow
/// clockwise (`@@`) when `clockwise`, else anticlockwise (`@`). [`IMPLICIT`] stands for an
/// implicit hydrogen or a lone pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tetrahedral {
    /// The centre.
    pub center: usize,
    /// The four neighbours in the order of the descriptor.
    pub neighbors: [usize; 4],
    /// `@@` (clockwise) or `@` (anticlockwise).
    pub clockwise: bool,
}

impl Tetrahedral {
    /// The parity of the centre with its neighbours in the order `order` (a permutation of
    /// `neighbors`): `Some(clockwise)` in that order, `None` if `order` is not a permutation.
    pub fn clockwise_in(&self, order: [usize; 4]) -> Option<bool> {
        let mut perm = [0usize; 4];
        for (k, n) in order.iter().enumerate() {
            perm[k] = self.neighbors.iter().position(|m| m == n)?;
        }
        let mut seen = [false; 4];
        for &p in &perm {
            if std::mem::replace(&mut seen[p], true) {
                return None;
            }
        }
        // Parity of the permutation by counting inversions.
        let mut inversions = 0;
        for i in 0..4 {
            for j in i + 1..4 {
                if perm[i] > perm[j] {
                    inversions += 1;
                }
            }
        }
        Some(self.clockwise ^ (inversions % 2 == 1))
    }
}

/// The configuration of a double bond `a`=`b`: the neighbours `ref_a` of `a` and `ref_b` of `b`
/// lie on opposite sides (`trans`) or on the same side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CisTrans {
    /// The first atom of the double bond.
    pub a: usize,
    /// The second atom of the double bond.
    pub b: usize,
    /// A neighbour of `a` (not `b`).
    pub ref_a: usize,
    /// A neighbour of `b` (not `a`).
    pub ref_b: usize,
    /// Whether `ref_a` and `ref_b` lie on opposite sides of the double bond.
    pub trans: bool,
}

/// A molecular graph (one molecule or several, as SMILES with `.`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Molecule {
    /// The atoms.
    pub atoms: Vec<Atom>,
    /// The bonds.
    pub bonds: Vec<Bond>,
    /// The tetrahedral centres with a configuration.
    pub tetrahedral: Vec<Tetrahedral>,
    /// The double bonds with a configuration.
    pub cis_trans: Vec<CisTrans>,
}

impl Molecule {
    /// An empty molecule.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of atoms.
    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    /// Whether there are no atoms.
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// Add an atom; its index.
    pub fn add_atom(&mut self, atom: Atom) -> usize {
        self.atoms.push(atom);
        self.atoms.len() - 1
    }

    /// Add a bond; its index.
    pub fn add_bond(&mut self, a: usize, b: usize, order: BondOrder) -> usize {
        self.bonds.push(Bond::new(a, b, order));
        self.bonds.len() - 1
    }

    /// The neighbours of every atom with the index of the bond to each.
    pub fn adjacency(&self) -> Vec<Vec<(usize, usize)>> {
        let mut adj = vec![Vec::new(); self.atoms.len()];
        for (k, b) in self.bonds.iter().enumerate() {
            if b.a < adj.len() && b.b < adj.len() {
                adj[b.a].push((b.b, k));
                adj[b.b].push((b.a, k));
            }
        }
        adj
    }

    /// The neighbours of every atom.
    pub fn neighbors(&self) -> Vec<Vec<usize>> {
        self.adjacency()
            .into_iter()
            .map(|l| l.into_iter().map(|(n, _)| n).collect())
            .collect()
    }

    /// The index of the bond between `i` and `j`.
    pub fn bond_between(&self, i: usize, j: usize) -> Option<usize> {
        self.bonds.iter().position(|b| b.joins(i, j))
    }

    /// The sum of the formal charges.
    pub fn total_charge(&self) -> i32 {
        self.atoms.iter().map(|a| i32::from(a.charge)).sum()
    }

    /// The valence taken by the bonds of atom `i` in the Kekule form (dative bonds take none).
    pub fn bond_valence(&self, i: usize) -> u32 {
        self.bonds
            .iter()
            .filter(|b| b.a == i || b.b == i)
            .map(|b| b.kekule.valence())
            .sum()
    }

    /// The connected parts (atoms of each, ascending), in the order of their first atom.
    pub fn components(&self) -> Vec<Vec<usize>> {
        let nb = self.neighbors();
        let mut seen = vec![false; self.atoms.len()];
        let mut out = Vec::new();
        for s in 0..self.atoms.len() {
            if seen[s] {
                continue;
            }
            seen[s] = true;
            let mut part = vec![s];
            let mut stack = vec![s];
            while let Some(i) = stack.pop() {
                for &j in &nb[i] {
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

    /// The molecule with every hydrogen of [`Atom::hydrogens`] as an atom of the graph (bonded
    /// by single bonds, added after the other atoms in the order of their heavy atoms), and the
    /// stereo descriptors that named an implicit hydrogen naming its new atom. Isotopes and
    /// charges are kept; the new hydrogens have none.
    pub fn with_explicit_hydrogens(&self) -> Molecule {
        let mut out = self.clone();
        let mut first_h = vec![IMPLICIT; self.atoms.len()];
        for (i, first) in first_h.iter_mut().enumerate() {
            for k in 0..self.atoms[i].hydrogens {
                let j = out.add_atom(Atom::new(1));
                out.add_bond(i, j, BondOrder::Single);
                if k == 0 {
                    *first = j;
                }
            }
            out.atoms[i].hydrogens = 0;
        }
        for t in &mut out.tetrahedral {
            if first_h[t.center] != IMPLICIT {
                for n in &mut t.neighbors {
                    if *n == IMPLICIT {
                        *n = first_h[t.center];
                        break;
                    }
                }
            }
        }
        out
    }

    /// The molecule without the hydrogen atoms that are bonded to exactly one heavy atom and
    /// carry no charge, isotope or atom class (they become [`Atom::hydrogens`] of that atom),
    /// and the map from the old atom indices to the new ones (`None` for a removed hydrogen).
    pub fn with_implicit_hydrogens(&self) -> (Molecule, Vec<Option<usize>>) {
        let adj = self.adjacency();
        let removable: Vec<bool> = (0..self.atoms.len())
            .map(|i| {
                let a = &self.atoms[i];
                a.z == 1
                    && a.charge == 0
                    && a.isotope == 0
                    && a.map == 0
                    && a.hydrogens == 0
                    && adj[i].len() == 1
                    && self.atoms[adj[i][0].0].z > 1
                    && self.bonds[adj[i][0].1].kekule == BondOrder::Single
            })
            .collect();
        let mut map = vec![None; self.atoms.len()];
        let mut out = Molecule::new();
        for (i, a) in self.atoms.iter().enumerate() {
            if !removable[i] {
                map[i] = Some(out.add_atom(a.clone()));
            }
        }
        for (i, r) in removable.iter().enumerate() {
            if *r {
                if let Some(h) = map[adj[i][0].0] {
                    out.atoms[h].hydrogens = out.atoms[h].hydrogens.saturating_add(1);
                }
            }
        }
        for b in &self.bonds {
            if let (Some(a), Some(c)) = (map[b.a], map[b.b]) {
                out.bonds.push(Bond { a, b: c, ..*b });
            }
        }
        for t in &self.tetrahedral {
            let Some(center) = map[t.center] else {
                continue;
            };
            let mut neighbors = [IMPLICIT; 4];
            let mut ok = true;
            let mut implicit_seen = false;
            for (k, n) in t.neighbors.iter().enumerate() {
                if *n == IMPLICIT {
                    implicit_seen = true;
                    continue;
                }
                match map[*n] {
                    Some(m) => neighbors[k] = m,
                    None if !implicit_seen => implicit_seen = true,
                    None => ok = false,
                }
            }
            if ok {
                out.tetrahedral.push(Tetrahedral {
                    center,
                    neighbors,
                    clockwise: t.clockwise,
                });
            }
        }
        for c in &self.cis_trans {
            if let (Some(a), Some(b), Some(ra), Some(rb)) =
                (map[c.a], map[c.b], map[c.ref_a], map[c.ref_b])
            {
                out.cis_trans.push(CisTrans {
                    a,
                    b,
                    ref_a: ra,
                    ref_b: rb,
                    trans: c.trans,
                });
            }
        }
        (out, map)
    }

    /// The molecular formula in the Hill order (C, H, then the others alphabetically; all
    /// alphabetically without carbon), counting [`Atom::hydrogens`], with the total charge
    /// appended (`+`, `2-`).
    pub fn formula(&self) -> String {
        let mut counts = std::collections::BTreeMap::<&str, u32>::new();
        for a in &self.atoms {
            if a.z == 0 {
                continue;
            }
            *counts.entry(a.symbol()).or_default() += 1;
            if a.hydrogens > 0 {
                *counts.entry("H").or_default() += u32::from(a.hydrogens);
            }
        }
        let mut out = String::new();
        let mut push = |s: &str, n: u32| {
            out.push_str(s);
            if n > 1 {
                out.push_str(&n.to_string());
            }
        };
        if let Some(c) = counts.remove("C") {
            push("C", c);
            if let Some(h) = counts.remove("H") {
                push("H", h);
            }
        }
        for (s, n) in counts {
            push(s, n);
        }
        let q = self.total_charge();
        match q {
            0 => {}
            1 => out.push('+'),
            -1 => out.push('-'),
            q if q > 0 => out.push_str(&format!("{q}+")),
            q => out.push_str(&format!("{}-", -q)),
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_of_permutations() {
        let t = Tetrahedral {
            center: 0,
            neighbors: [1, 2, 3, 4],
            clockwise: false,
        };
        assert_eq!(t.clockwise_in([1, 2, 3, 4]), Some(false));
        assert_eq!(t.clockwise_in([2, 1, 3, 4]), Some(true));
        assert_eq!(t.clockwise_in([2, 3, 1, 4]), Some(false));
        assert_eq!(t.clockwise_in([1, 2, 3, 5]), None);
    }
}
