//! The fragments of a structure for the analysis of the interactions between its parts (the
//! regions of IGM and IGMH in `moledit`), shared by the command and its page:
//!
//! - `molecules`: the connected parts of the structure, atoms closer than 1.2 times the sum of
//!   their single-bond covalent radii joined (as the page of `moledit` has always found them);
//! - `groups`: the rigid groups of each molecule: the bond graph perceived by
//!   [`crate::perceive::from_geometry`] cut at every single bond between two heavy atoms that is
//!   in no ring (rings, double and triple bonds and aromatic systems stay whole); every hydrogen
//!   stays with the atom it is bonded to;
//! - `atoms`: every heavy atom with its hydrogens;
//! - `auto`: the molecules where there are several, the rigid groups of a single molecule.
//!
//! The choice for one molecule: the rigid groups keep a ring, a carbonyl or an amide whole, so
//! the regions between two groups (hydrogen bonds, the contacts of substituents, the clash of
//! peri groups) are those of `dg_inter` without the regions inside every ring that one fragment
//! per atom adds (the ring centres and the 1,3 contacts of every ring); a contact between two
//! atoms of one rigid group (the peri hydrogens of naphthalene) is in `dg_intra`, or with
//! `atoms`. The cut bonds are listed, so that the regions of their densities can be hidden.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::element::single_radius;
use crate::error::ChemError;
use crate::geom::V3;
use crate::mol::{BondOrder, Molecule};
use crate::perceive;

/// How the atoms are put into fragments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FragmentMode {
    /// The molecules, or the rigid groups of a single molecule.
    Auto,
    /// The molecules.
    Molecules,
    /// The rigid groups.
    Groups,
    /// Every heavy atom with its hydrogens.
    Atoms,
}

impl FragmentMode {
    /// `auto`, `molecules`, `groups` or `atoms` (any case); `None` for another word.
    pub fn parse(word: &str) -> Option<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(Self::Auto),
            "molecules" | "molecule" => Some(Self::Molecules),
            "groups" | "group" | "rigid" => Some(Self::Groups),
            "atoms" | "atom" => Some(Self::Atoms),
            _ => None,
        }
    }

    /// The word of the mode.
    pub fn word(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Molecules => "molecules",
            Self::Groups => "groups",
            Self::Atoms => "atoms",
        }
    }
}

/// The fragments of a structure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fragmentation {
    /// The fragment of every atom (numbered in the order of their first atoms).
    pub fragment_of: Vec<usize>,
    /// The mode that made them (never [`FragmentMode::Auto`]).
    pub mode: FragmentMode,
    /// The covalent bonds between two fragments (atoms from 0, the lower first).
    pub cut_bonds: Vec<(usize, usize)>,
}

impl Fragmentation {
    /// The number of fragments.
    pub fn count(&self) -> usize {
        self.fragment_of.iter().max().map_or(0, |m| m + 1)
    }
}

/// The parts of `n` atoms joined where `joined(i, j)`, numbered in the order of their first
/// atoms.
fn parts(n: usize, joined: impl Fn(usize, usize) -> bool) -> Vec<usize> {
    let mut part = vec![usize::MAX; n];
    let mut count = 0;
    for start in 0..n {
        if part[start] != usize::MAX {
            continue;
        }
        part[start] = count;
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            for (j, p) in part.iter_mut().enumerate() {
                if *p == usize::MAX && joined(i, j) {
                    *p = count;
                    stack.push(j);
                }
            }
        }
        count += 1;
    }
    part
}

/// Whether atoms `i` and `j` at `x` (Angstrom) are closer than 1.2 times the sum of their
/// single-bond covalent radii.
fn close(z: &[u8], x: &[V3], i: usize, j: usize) -> bool {
    let d2: f64 = (0..3).map(|k| (x[i][k] - x[j][k]).powi(2)).sum();
    let r = 1.2 * (single_radius(z[i]) + single_radius(z[j]));
    i != j && d2 < r * r
}

/// The molecules of the atoms `z` at `x` (Angstrom; module documentation).
pub fn molecules(z: &[u8], x: &[V3]) -> Vec<usize> {
    parts(z.len(), |i, j| close(z, x, i, j))
}

/// The covalent bonds (the distance rule of [`molecules`]) between atoms of different fragments.
pub fn cut_bonds(z: &[u8], x: &[V3], fragment_of: &[usize]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for i in 0..z.len() {
        for j in i + 1..z.len() {
            if fragment_of.get(i) != fragment_of.get(j) && close(z, x, i, j) {
                out.push((i, j));
            }
        }
    }
    out
}

/// For every bond of `mol`, whether it lies in a ring (its atoms stay connected without it).
pub fn ring_bonds(mol: &Molecule) -> Vec<bool> {
    let n = mol.atoms.len();
    let mut adjacency: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (k, b) in mol.bonds.iter().enumerate() {
        if b.a < n && b.b < n {
            adjacency[b.a].push((b.b, k));
            adjacency[b.b].push((b.a, k));
        }
    }
    mol.bonds
        .iter()
        .enumerate()
        .map(|(k, b)| {
            if b.a >= n || b.b >= n {
                return false;
            }
            let mut seen = vec![false; n];
            seen[b.a] = true;
            let mut stack = vec![b.a];
            while let Some(i) = stack.pop() {
                for &(j, kb) in &adjacency[i] {
                    if kb != k && !seen[j] {
                        if j == b.b {
                            return true;
                        }
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
            false
        })
        .collect()
}

/// The parts of `mol` when the bonds with `cut` are taken away, and those bonds.
fn without(mol: &Molecule, cut: &[bool]) -> (Vec<usize>, Vec<(usize, usize)>) {
    let n = mol.atoms.len();
    let mut kept: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut gone = Vec::new();
    for (b, &c) in mol.bonds.iter().zip(cut) {
        if b.a >= n || b.b >= n {
            continue;
        }
        if c {
            gone.push((b.a.min(b.b), b.a.max(b.b)));
        } else {
            kept[b.a].push(b.b);
            kept[b.b].push(b.a);
        }
    }
    gone.sort_unstable();
    (parts(n, |i, j| kept[i].contains(&j)), gone)
}

/// The rigid groups of `mol` (module documentation) and the bonds cut between them.
pub fn rigid_groups(mol: &Molecule) -> (Vec<usize>, Vec<(usize, usize)>) {
    let ring = ring_bonds(mol);
    let heavy = |a: usize| mol.atoms.get(a).is_some_and(|x| x.z > 1);
    let cut: Vec<bool> = mol
        .bonds
        .iter()
        .zip(&ring)
        .map(|(b, &r)| !r && b.order == BondOrder::Single && heavy(b.a) && heavy(b.b))
        .collect();
    without(mol, &cut)
}

/// Every heavy atom of `mol` with its hydrogens, and the bonds cut between them.
pub fn heavy_atoms(mol: &Molecule) -> (Vec<usize>, Vec<(usize, usize)>) {
    let heavy = |a: usize| mol.atoms.get(a).is_some_and(|x| x.z > 1);
    let cut: Vec<bool> = mol.bonds.iter().map(|b| heavy(b.a) && heavy(b.b)).collect();
    without(mol, &cut)
}

/// The fragments of the atoms `z` at `x` (Angstrom) of total charge `charge` by `mode`
/// (module documentation); the bond graph of `groups` and `atoms` is perceived from the
/// geometry.
pub fn fragments(
    z: &[u8],
    x: &[V3],
    charge: i32,
    mode: FragmentMode,
) -> Result<Fragmentation, ChemError> {
    let by_molecules = || Fragmentation {
        fragment_of: molecules(z, x),
        mode: FragmentMode::Molecules,
        cut_bonds: Vec::new(),
    };
    let perceived = |groups: bool| -> Result<Fragmentation, ChemError> {
        let mol = perceive::from_geometry(z, x, charge)?;
        let (fragment_of, cut_bonds) = if groups {
            rigid_groups(&mol)
        } else {
            heavy_atoms(&mol)
        };
        Ok(Fragmentation {
            fragment_of,
            mode: if groups {
                FragmentMode::Groups
            } else {
                FragmentMode::Atoms
            },
            cut_bonds,
        })
    };
    match mode {
        FragmentMode::Molecules => Ok(by_molecules()),
        FragmentMode::Groups => perceived(true),
        FragmentMode::Atoms => perceived(false),
        FragmentMode::Auto => {
            let m = by_molecules();
            if m.count() > 1 {
                Ok(m)
            } else {
                perceived(true)
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::build::{embed_with, EmbedOptions};
    use crate::smiles;

    fn built(text: &str) -> (Vec<u8>, Vec<V3>) {
        let mol = smiles::parse(text).unwrap();
        let options = EmbedOptions {
            relax: true,
            ..EmbedOptions::default()
        };
        let e = embed_with(&mol, &options).unwrap();
        (e.molecule.atoms.iter().map(|a| a.z).collect(), e.coords)
    }

    #[test]
    fn groups_of_salicylaldehyde_and_dimethylnaphthalene() {
        // 2-hydroxybenzaldehyde: the ring (with its H), CHO, OH.
        let (z, x) = built("O=Cc1ccccc1O");
        let f = fragments(&z, &x, 0, FragmentMode::Auto).unwrap();
        assert_eq!(f.mode, FragmentMode::Groups);
        assert_eq!(f.count(), 3, "{f:?}");
        assert_eq!(f.cut_bonds.len(), 2);
        for &(a, b) in &f.cut_bonds {
            assert!(z[a] > 1 && z[b] > 1);
            assert_ne!(f.fragment_of[a], f.fragment_of[b]);
        }
        // Every hydrogen with the atom it is bonded to.
        let mol = perceive::from_geometry(&z, &x, 0).unwrap();
        for b in &mol.bonds {
            if z[b.a] == 1 || z[b.b] == 1 {
                assert_eq!(f.fragment_of[b.a], f.fragment_of[b.b]);
            }
        }
        let a = fragments(&z, &x, 0, FragmentMode::Atoms).unwrap();
        assert_eq!(a.count(), 9);
        // 1,8-dimethylnaphthalene: the ring system and two methyl groups.
        let (z, x) = built("Cc1cccc2cccc(C)c12");
        let g = fragments(&z, &x, 0, FragmentMode::Groups).unwrap();
        assert_eq!(g.count(), 3);
        // Two molecules: the molecules, nothing cut.
        let mut z2 = z.clone();
        z2.extend_from_slice(&z);
        let mut x2 = x.clone();
        x2.extend(x.iter().map(|p| [p[0] + 20.0, p[1], p[2]]));
        let m = fragments(&z2, &x2, 0, FragmentMode::Auto).unwrap();
        assert_eq!(
            (m.mode, m.count(), m.cut_bonds.len()),
            (FragmentMode::Molecules, 2, 0)
        );
        assert_eq!(cut_bonds(&z2, &x2, &m.fragment_of), Vec::new());
        assert_eq!(FragmentMode::parse("Groups"), Some(FragmentMode::Groups));
        assert!(FragmentMode::parse("1-3").is_none());
    }
}
