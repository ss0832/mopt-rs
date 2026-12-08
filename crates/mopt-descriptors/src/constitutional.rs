//! Constitutional descriptors: counts and sums over the atoms, bonds and rings of the
//! hydrogen-filled molecular graph ([`crate::graph::MolGraph`]).
//!
//! - Counts of the atoms (all, by element, heteroatoms: every element but C and H, halogens:
//!   F, Cl, Br, I, At), of the bonds (all, and single, double, triple and aromatic; the bonds to
//!   hydrogens are single bonds; other bonds, such as dative bonds to metals, are in the total
//!   only), of the rings of the smallest set of smallest rings by size (3 to 11 and 12 or more)
//!   and of the heteroaromatic rings (every bond of the ring aromatic, at least one ring atom
//!   other than carbon).
//! - Stereocentres: the tetrahedral centres of the graph, atoms of C, Si, Ge, Sn, N, P, As, S
//!   and Se with four neighbours (no triple bond), and atoms of S and Se with three neighbours
//!   and one double bond (sulfoxides) and of P and As with three neighbours by single bonds
//!   (phosphines), whose neighbours (with the lone pair as a fourth) all differ: two
//!   neighbours are the same when the refinement of the graph ([`crate::graph::refined_classes`])
//!   puts them in one class. Centres that are stereogenic only together with another (the ring
//!   atoms of 1,4-disubstituted cyclohexanes) are not counted; nor are double bonds.
//! - The monoisotopic mass (the most abundant isotope of every atom), and the sums and means
//!   over all atoms of the van der Waals volume, Sanderson's electronegativity, the
//!   polarizability and the first ionization energy, and the mean atomic mass
//!   ([`crate::properties`]). The sum of the atomic masses is the molecular weight, which
//!   mopt-chem already gives (`mopt_chem::descriptors`), as it gives the counts of heavy atoms,
//!   rings and aromatic rings and the fraction of sp3 carbons (F. Lovering, J. Bikker,
//!   C. Humblet, J. Med. Chem. 2009, 52, 6752, DOI: 10.1021/jm901241e); they are not repeated
//!   here.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::elements::symbol;
use crate::error::{DescriptorError, Result};
use crate::graph::{refined_classes, BondKind, MolGraph};
use crate::properties::{monoisotopic_mass, Weight};

/// The elements of the counts by element, in their order.
pub const COUNTED_ELEMENTS: [u8; 12] = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53];

/// The number of atoms, hydrogens included.
pub fn atom_count(g: &MolGraph) -> usize {
    g.atoms.len()
        + g.atoms
            .iter()
            .map(|a| usize::from(a.hydrogens))
            .sum::<usize>()
}

/// The atoms of every element of [`COUNTED_ELEMENTS`].
pub fn element_counts(g: &MolGraph) -> Vec<f64> {
    let mut out = vec![0.0; COUNTED_ELEMENTS.len()];
    for a in &g.atoms {
        if let Some(k) = COUNTED_ELEMENTS.iter().position(|&z| z == a.z) {
            out[k] += 1.0;
        }
        out[0] += f64::from(a.hydrogens);
    }
    out
}

/// The atoms other than carbon and hydrogen.
pub fn heteroatom_count(g: &MolGraph) -> usize {
    g.atoms.iter().filter(|a| a.z != 1 && a.z != 6).count()
}

/// The halogen atoms.
pub fn halogen_count(g: &MolGraph) -> usize {
    g.atoms
        .iter()
        .filter(|a| matches!(a.z, 9 | 17 | 35 | 53 | 85))
        .count()
}

/// The bonds of the hydrogen-filled graph, and of them the single, double, triple and aromatic
/// ones.
pub fn bond_counts(g: &MolGraph) -> (usize, [f64; 4]) {
    let implicit: usize = g.atoms.iter().map(|a| usize::from(a.hydrogens)).sum();
    let mut by = [0.0; 4];
    by[0] = implicit as f64;
    for &(_, _, k) in &g.bonds {
        match k {
            BondKind::Single => by[0] += 1.0,
            BondKind::Double => by[1] += 1.0,
            BondKind::Triple => by[2] += 1.0,
            BondKind::Aromatic => by[3] += 1.0,
            BondKind::Other => {}
        }
    }
    (g.bonds.len() + implicit, by)
}

/// The rings of 3, 4, ..., 11 and 12 or more atoms.
pub fn ring_size_counts(g: &MolGraph) -> Vec<f64> {
    let mut out = vec![0.0; 10];
    for r in &g.rings {
        if r.len() >= 3 {
            out[(r.len() - 3).min(9)] += 1.0;
        }
    }
    out
}

/// The order of the bond between `a` and `b`.
fn bond_of(g: &MolGraph, a: usize, b: usize) -> Option<BondKind> {
    g.bonds
        .iter()
        .find(|&&(x, y, _)| (x == a && y == b) || (x == b && y == a))
        .map(|&(_, _, k)| k)
}

/// The rings whose bonds are all aromatic and that hold an atom other than carbon.
pub fn heteroaromatic_ring_count(g: &MolGraph) -> usize {
    g.rings
        .iter()
        .filter(|r| {
            let n = r.len();
            n >= 3
                && (0..n).all(|k| bond_of(g, r[k], r[(k + 1) % n]) == Some(BondKind::Aromatic))
                && r.iter().any(|&a| g.atoms[a].z != 6)
        })
        .count()
}

/// The tetrahedral stereocentres (module text).
pub fn stereocentre_count(g: &MolGraph) -> usize {
    let full = g.with_explicit_hydrogens();
    let adj = full.adjacency();
    let initial: Vec<u64> = full
        .atoms
        .iter()
        .map(|a| {
            (u64::from(a.z) << 16)
                | (((i64::from(a.charge) + 128) as u64) << 8)
                | u64::from(a.aromatic)
        })
        .collect();
    let class = refined_classes(&adj, &initial);
    let mut count = 0;
    for (i, a) in full.atoms.iter().enumerate() {
        let nb = &adj[i];
        if nb.iter().any(|&(_, k)| k == BondKind::Triple) {
            continue;
        }
        let doubles = nb.iter().filter(|&&(_, k)| k == BondKind::Double).count();
        let candidate = match (a.z, nb.len()) {
            (6 | 14 | 32 | 50 | 7 | 15 | 33 | 16 | 34, 4) => true,
            (16 | 34, 3) => doubles == 1,
            (15 | 33, 3) => nb.iter().all(|&(_, k)| k == BondKind::Single),
            _ => false,
        };
        if !candidate {
            continue;
        }
        let mut classes: Vec<usize> = nb.iter().map(|&(j, _)| class[j]).collect();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() == nb.len() {
            count += 1;
        }
    }
    count
}

/// The monoisotopic mass (u).
pub fn monoisotopic(g: &MolGraph) -> Result<f64> {
    let mut m = 0.0;
    for a in &g.atoms {
        m += monoisotopic_mass(a.z)
            .ok_or_else(|| DescriptorError::new(format!("no isotope mass for {}", symbol(a.z))))?;
        m += f64::from(a.hydrogens) * monoisotopic_mass(1).unwrap_or(f64::NAN);
    }
    Ok(m)
}

/// The sum over all atoms (hydrogens included) of the weight `w`, in the unit of the table, and
/// the number of atoms.
pub fn property_sum(g: &MolGraph, w: Weight) -> Result<(f64, usize)> {
    let mut sum = 0.0;
    for (k, a) in g.atoms.iter().enumerate() {
        let v = w.of(a.z).ok_or_else(|| {
            DescriptorError::new(format!(
                "no {} for {} (atom {}) in the table of this crate",
                w.label(),
                symbol(a.z),
                k + 1
            ))
        })?;
        sum += v;
        if a.hydrogens > 0 {
            sum += f64::from(a.hydrogens) * w.of(1).unwrap_or(f64::NAN);
        }
    }
    Ok((sum, atom_count(g)))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::graph::GraphAtom;

    fn atom(z: u8, h: u8) -> GraphAtom {
        GraphAtom {
            hydrogens: h,
            ..GraphAtom::new(z)
        }
    }

    /// 2-butanol, CH3-CH(OH)-CH2-CH3, with implicit hydrogens: one stereocentre.
    fn butanol() -> MolGraph {
        MolGraph {
            atoms: vec![atom(6, 3), atom(6, 1), atom(8, 1), atom(6, 2), atom(6, 3)],
            bonds: vec![
                (0, 1, BondKind::Single),
                (1, 2, BondKind::Single),
                (1, 3, BondKind::Single),
                (3, 4, BondKind::Single),
            ],
            rings: vec![],
            aromatic_double_bonds: None,
        }
    }

    #[test]
    fn counts_of_butanol_and_pyridine() {
        let g = butanol();
        assert_eq!(atom_count(&g), 15);
        let e = element_counts(&g);
        assert_eq!((e[0], e[2], e[4]), (10.0, 4.0, 1.0));
        assert_eq!(heteroatom_count(&g), 1);
        assert_eq!(bond_counts(&g).0, 14);
        assert_eq!(stereocentre_count(&g), 1);
        // 2-propanol has none (two methyls).
        let mut p = g.clone();
        p.atoms[3] = atom(6, 3);
        p.atoms.pop();
        p.bonds.pop();
        assert_eq!(stereocentre_count(&p), 0);
        // C4H10O: 4 x 12 + 10 x 1.00782503 + 15.99491462.
        let m = monoisotopic(&g).unwrap();
        assert!((m - 74.073_164_9).abs() < 1e-6, "{m}");
        // Pyridine: one heteroaromatic ring of six.
        let mut py = MolGraph::default();
        for k in 0..6 {
            py.atoms.push(GraphAtom {
                aromatic: true,
                ..atom(if k == 0 { 7 } else { 6 }, u8::from(k != 0))
            });
            py.bonds.push((k, (k + 1) % 6, BondKind::Aromatic));
        }
        py.rings.push((0..6).collect());
        assert_eq!(heteroaromatic_ring_count(&py), 1);
        assert_eq!(ring_size_counts(&py)[3], 1.0);
        assert_eq!(bond_counts(&py).1, [5.0, 0.0, 0.0, 6.0]);
        let (en, n) = property_sum(&py, Weight::Electronegativity).unwrap();
        assert_eq!(n, 11);
        assert!((en - (3.194 + 5.0 * 2.746 + 5.0 * 2.592)).abs() < 1e-12);
    }
}
