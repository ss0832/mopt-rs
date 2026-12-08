//! Descriptors from the molecular graph alone: the octanol/water partition coefficient by atomic
//! contributions, and counts (formula, weight, rings, rotatable bonds, hydrogen-bond donors and
//! acceptors).
//!
//! **logP**: S. A. Wildman, G. M. Crippen, J. Chem. Inf. Comput. Sci. 1999, 39, 868-873
//! (DOI 10.1021/ci990307l). Every atom, hydrogens included, takes the first of the 72 atom
//! types of Table 1 of the paper whose definition it meets, in the order of the table, and logP
//! is the sum of the contributions of the types. The definitions are written here as tests on
//! the graph (element, aromaticity, charge, hydrogens, neighbours and bond orders); the table
//! states them as SMARTS. The table gives no definition of Me1 and Me2: Me1 is taken as the
//! main-group metals and metalloids (groups 1 and 2, B to Tl, Si to Pb, As to Bi, Se to Po) and
//! Me2 as the transition metals, lanthanides and actinides, the reading of RDKit's Crippen.txt;
//! the noble gases and At contribute 0. O12 (carboxylate) is tested before O7, which would
//! otherwise take it. Sulfur bonded to O by a double bond stays S1, and its oxygen OS, as in the
//! table (RDKit widens S2 and O6 to them); alkali cations are Me1 (RDKit puts them in Hal).
//!
//! **Counts**: hydrogen-bond donors and acceptors as C. A. Lipinski et al., Adv. Drug Deliv. Rev.
//! 1997, 23, 3-25 (N and O with hydrogens; all N and O); rotatable bonds: single bonds outside
//! rings between two atoms with another heavy neighbour each, not to a triple-bonded atom.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::element;
use crate::mol::{BondOrder, Molecule};
use crate::rings::RingInfo;

/// The contribution to logP of every atom type of Wildman and Crippen (Table 1).
pub const LOGP_TYPES: [(&str, f64); 72] = [
    ("C1", 0.1441),
    ("C2", 0.0),
    ("C3", -0.2035),
    ("C4", -0.2051),
    ("C5", -0.2783),
    ("C6", 0.1551),
    ("C7", 0.00170),
    ("C8", 0.08452),
    ("C9", -0.1444),
    ("C10", -0.0516),
    ("C11", 0.1193),
    ("C12", -0.0967),
    ("C13", -0.5443),
    ("C14", 0.0),
    ("C15", 0.2450),
    ("C16", 0.1980),
    ("C17", 0.0),
    ("C18", 0.1581),
    ("C19", 0.2955),
    ("C20", 0.2713),
    ("C21", 0.1360),
    ("C22", 0.4619),
    ("C23", 0.5437),
    ("C24", 0.1893),
    ("C25", -0.8186),
    ("C26", 0.2640),
    ("C27", 0.2148),
    ("CS", 0.08129),
    ("H1", 0.1230),
    ("H2", -0.2677),
    ("H3", 0.2142),
    ("H4", 0.2980),
    ("HS", 0.1125),
    ("N1", -1.0190),
    ("N2", -0.7096),
    ("N3", -1.0270),
    ("N4", -0.5188),
    ("N5", 0.08387),
    ("N6", 0.1836),
    ("N7", -0.3187),
    ("N8", -0.4458),
    ("N9", 0.01508),
    ("N10", -1.950),
    ("N11", -0.3239),
    ("N12", -1.119),
    ("N13", -0.3396),
    ("N14", 0.2887),
    ("NS", -0.4806),
    ("O1", 0.1552),
    ("O2", -0.2893),
    ("O3", -0.0684),
    ("O4", -0.4195),
    ("O5", 0.0335),
    ("O6", -0.3339),
    ("O7", -1.189),
    ("O8", 0.1788),
    ("O9", -0.1526),
    ("O10", 0.1129),
    ("O11", 0.4833),
    ("O12", -1.326),
    ("OS", -0.1188),
    ("F", 0.4202),
    ("Cl", 0.6895),
    ("Br", 0.8456),
    ("I", 0.8857),
    ("Hal", -2.996),
    ("P", 0.8612),
    ("S1", 0.6482),
    ("S2", -0.0024),
    ("S3", 0.6237),
    ("Me1", -0.3808),
    ("Me2", -0.0025),
];

/// The contribution of a type name (0 for an unknown name).
pub fn logp_contribution(t: &str) -> f64 {
    LOGP_TYPES
        .iter()
        .find(|(n, _)| *n == t)
        .map_or(0.0, |&(_, v)| v)
}

/// A neighbour seen from an atom: element, aromatic, bond, charge, hydrogens, heavy degree.
#[derive(Clone, Copy)]
struct Nb {
    z: u8,
    aromatic: bool,
    bond: BondOrder,
    charge: i8,
    index: usize,
}

struct View<'a> {
    m: &'a Molecule,
    adj: Vec<Vec<(usize, usize)>>,
}

const HETERO: [u8; 8] = [7, 8, 15, 16, 9, 17, 35, 53];

impl View<'_> {
    fn h(&self, i: usize) -> u32 {
        u32::from(self.m.atoms[i].hydrogens)
            + self.adj[i]
                .iter()
                .filter(|&&(j, _)| self.m.atoms[j].z == 1)
                .count() as u32
    }

    fn heavy(&self, i: usize) -> Vec<Nb> {
        self.adj[i]
            .iter()
            .filter(|&&(j, _)| self.m.atoms[j].z != 1)
            .map(|&(j, k)| {
                let a = &self.m.atoms[j];
                Nb {
                    z: a.z,
                    aromatic: a.aromatic,
                    bond: self.m.bonds[k].order,
                    charge: a.charge,
                    index: j,
                }
            })
            .collect()
    }

    /// The total connections (heavy neighbours and hydrogens), SMARTS X.
    fn x(&self, i: usize) -> u32 {
        self.heavy(i).len() as u32 + self.h(i)
    }

    fn single(b: BondOrder) -> bool {
        matches!(b, BondOrder::Single | BondOrder::Dative)
    }

    /// The type of the heavy atom `i`.
    fn heavy_type(&self, i: usize) -> Option<&'static str> {
        let a = &self.m.atoms[i];
        let h = self.h(i);
        let nb = self.heavy(i);
        let x = self.x(i);
        let aliph = |n: &Nb| !n.aromatic;
        let hetero = |n: &Nb| HETERO.contains(&n.z);
        Some(match a.z {
            6 if !a.aromatic => {
                let single_nb: Vec<&Nb> = nb.iter().filter(|n| Self::single(n.bond)).collect();
                let all_single = single_nb.len() == nb.len();
                let c_single = |n: &&Nb| n.z == 6 && aliph(n);
                let primary = all_single && h == 3 && single_nb.iter().any(c_single);
                let secondary =
                    all_single && h == 2 && nb.len() == 2 && single_nb.iter().all(c_single);
                let tertiary =
                    all_single && h == 1 && nb.len() == 3 && single_nb.iter().all(c_single);
                let quaternary =
                    all_single && h == 0 && nb.len() == 4 && single_nb.iter().all(c_single);
                if h == 4 || primary || secondary {
                    "C1"
                } else if tertiary || quaternary {
                    "C2"
                } else if all_single
                    && x == 4
                    && h >= 2
                    && nb.iter().any(|n| hetero(n) && aliph(n))
                    && !(h == 2 && nb.iter().any(|n| n.aromatic))
                {
                    "C3"
                } else if all_single
                    && x == 4
                    && h <= 1
                    && nb.iter().any(|n| hetero(n) && aliph(n))
                    && !nb.iter().any(|n| n.aromatic)
                {
                    "C4"
                } else if nb
                    .iter()
                    .any(|n| n.bond == BondOrder::Double && n.z != 6 && n.z != 1 && aliph(n))
                {
                    "C5"
                } else if let Some(t) = c6(h, &nb) {
                    t
                } else if x == 2 && nb.iter().any(|n| n.bond == BondOrder::Triple && aliph(n)) {
                    "C7"
                } else if all_single && h == 3 && nb.iter().any(|n| n.z == 6 && n.aromatic) {
                    "C8"
                } else if all_single && h == 3 && nb.iter().any(|n| n.aromatic) {
                    "C9"
                } else if all_single && x == 4 && h == 2 && nb.iter().any(|n| n.aromatic) {
                    "C10"
                } else if all_single && x == 4 && h == 1 && nb.iter().any(|n| n.aromatic) {
                    "C11"
                } else if all_single && x == 4 && h == 0 && nb.iter().any(|n| n.aromatic) {
                    "C12"
                } else if c26(&nb) {
                    "C26"
                } else if x == 4
                    && nb
                        .iter()
                        .any(|n| aliph(n) && !matches!(n.z, 6 | 7 | 8 | 15 | 16 | 9 | 17 | 35 | 53))
                {
                    "C27"
                } else {
                    "CS"
                }
            }
            6 => {
                let ring: Vec<&Nb> = nb
                    .iter()
                    .filter(|n| n.bond == BondOrder::Aromatic)
                    .collect();
                let exo: Vec<&Nb> = nb
                    .iter()
                    .filter(|n| n.bond != BondOrder::Aromatic)
                    .collect();
                let exo_single = |pred: &dyn Fn(&Nb) -> bool| {
                    exo.iter().any(|n| Self::single(n.bond) && pred(n))
                };
                if h == 0
                    && exo_single(&|n: &Nb| {
                        !n.aromatic && !matches!(n.z, 6 | 7 | 8 | 16 | 9 | 17 | 35 | 53 | 1)
                    })
                {
                    "C13"
                } else if nb.iter().any(|n| n.z == 9) {
                    "C14"
                } else if nb.iter().any(|n| n.z == 17) {
                    "C15"
                } else if nb.iter().any(|n| n.z == 35) {
                    "C16"
                } else if nb.iter().any(|n| n.z == 53) {
                    "C17"
                } else if h == 1 {
                    "C18"
                } else if ring.len() >= 3 {
                    "C19"
                } else if ring.len() >= 2 && exo_single(&|n: &Nb| n.aromatic) {
                    "C20"
                } else if ring.len() >= 2 && exo_single(&|n: &Nb| n.z == 6 && !n.aromatic) {
                    "C21"
                } else if ring.len() >= 2 && exo_single(&|n: &Nb| n.z == 7 && !n.aromatic) {
                    "C22"
                } else if ring.len() >= 2 && exo_single(&|n: &Nb| n.z == 8 && !n.aromatic) {
                    "C23"
                } else if ring.len() >= 2 && exo_single(&|n: &Nb| n.z == 16 && !n.aromatic) {
                    "C24"
                } else if ring.len() >= 2
                    && exo
                        .iter()
                        .any(|n| n.bond == BondOrder::Double && matches!(n.z, 6..=8))
                {
                    "C25"
                } else {
                    "CS"
                }
            }
            7 => self.nitrogen(i, h, &nb),
            8 => self.oxygen(i, h, &nb),
            9 if a.charge == 0 => "F",
            17 if a.charge == 0 => "Cl",
            35 if a.charge == 0 => "Br",
            53 if a.charge == 0 => "I",
            9 | 17 | 35 => {
                if a.charge < 0 {
                    "Hal"
                } else {
                    return None;
                }
            }
            53 => "Hal",
            15 => "P",
            16 if a.aromatic => "S3",
            16 if a.charge == 0 => "S1",
            16 => "S2",
            // Main-group metals and metalloids.
            3..=5
            | 11..=14
            | 19
            | 20
            | 31..=34
            | 37
            | 38
            | 49..=52
            | 55
            | 56
            | 81..=84
            | 87
            | 88 => "Me1",
            // Transition metals, lanthanides and actinides.
            z if !matches!(z, 0..=2 | 6..=10 | 15..=18 | 35 | 36 | 53 | 54 | 85 | 86) => "Me2",
            _ => return None,
        })
    }

    fn nitrogen(&self, i: usize, h: u32, nb: &[Nb]) -> &'static str {
        let a = &self.m.atoms[i];
        let q = a.charge;
        if a.aromatic {
            return if q == 0 {
                "N11"
            } else if q > 0 {
                "N12"
            } else {
                "N14"
            };
        }
        if q == 0 {
            let singles: Vec<&Nb> = nb.iter().filter(|n| Self::single(n.bond)).collect();
            let doubles: Vec<&Nb> = nb.iter().filter(|n| n.bond == BondOrder::Double).collect();
            let triple = nb.iter().any(|n| n.bond == BondOrder::Triple);
            let n_al = singles.iter().filter(|n| !n.aromatic).count();
            let n_ar = singles.iter().filter(|n| n.aromatic).count();
            let all_single = singles.len() == nb.len();
            return match (h, nb.len()) {
                (2, 1) if all_single && n_al == 1 => "N1",
                (1, 2) if all_single && n_al == 2 => "N2",
                (2, 1) if all_single && n_ar == 1 => "N3",
                (1, 2) if all_single && n_ar >= 1 => "N4",
                (1, 1) if doubles.len() == 1 => "N5",
                (0, 2) if doubles.len() == 1 && singles.len() == 1 => "N6",
                (0, 3) if all_single && n_al == 3 => "N7",
                (0, 3) if all_single && n_ar >= 1 => "N8",
                (0, 1) if triple => "N9",
                _ => "NS",
            };
        }
        // N10 is [NH3+], [NH2+] and [NH+]: the ammonium ion falls through to NS.
        if q > 0 && (1..=3).contains(&h) {
            return "N10";
        }
        if q > 0 && h > 3 {
            return "NS";
        }
        if q > 0 {
            let doubles: Vec<&Nb> = nb.iter().filter(|n| n.bond == BondOrder::Double).collect();
            let singles = nb.iter().filter(|n| Self::single(n.bond)).count();
            if nb.len() == 4 && singles == 4 && nb.iter().all(|n| !n.aromatic) {
                return "N13";
            }
            if doubles.len() == 1 && singles == 2 && !doubles[0].aromatic {
                let aromatic_single = nb
                    .iter()
                    .filter(|n| Self::single(n.bond) && n.aromatic)
                    .count();
                if aromatic_single <= 1 {
                    return "N13";
                }
            }
            if doubles.len() == 2
                && doubles.iter().any(|n| n.z == 6)
                && doubles.iter().any(|n| n.z == 7)
            {
                return "N13";
            }
            if nb.iter().any(|n| n.bond == BondOrder::Triple) {
                return "N14";
            }
            if doubles.len() == 2
                && doubles.iter().any(|n| n.z == 7 && n.charge < 0)
                && doubles.iter().any(|n| n.z == 7)
            {
                return "N14";
            }
            return "NS";
        }
        "N14"
    }

    fn oxygen(&self, i: usize, h: u32, nb: &[Nb]) -> &'static str {
        let a = &self.m.atoms[i];
        if a.aromatic {
            return "O1";
        }
        if h == 1 || h == 2 {
            return "O2";
        }
        let singles: Vec<&Nb> = nb.iter().filter(|n| Self::single(n.bond)).collect();
        if a.charge == 0 && h == 0 && nb.len() == 2 && singles.len() == 2 {
            let n_ar = singles.iter().filter(|n| n.aromatic).count();
            return if n_ar == 0 { "O3" } else { "O4" };
        }
        if nb.len() == 1 && h == 0 {
            let n = nb[0];
            if n.bond == BondOrder::Double && matches!(n.z, 7 | 8) {
                return "O5";
            }
            if a.charge < 0 && n.z == 7 {
                return "O5";
            }
            if a.charge < 0 && n.z == 16 {
                return "O6";
            }
            if a.charge < 0 && n.z != 6 {
                return "O7";
            }
            if n.bond == BondOrder::Double && n.z == 6 && n.aromatic {
                return "O8";
            }
            if n.bond == BondOrder::Double && n.z == 6 {
                return self.carbonyl_oxygen(n.index, i);
            }
            if a.charge < 0 && n.z == 6 {
                // Carboxylate: the carbon carries another oxygen by a double bond. O12 is
                // tested before O7, which would otherwise take every carboxylate oxygen.
                let c = self.heavy(n.index);
                if c.iter()
                    .any(|m| m.z == 8 && m.index != i && m.bond == BondOrder::Double)
                {
                    return "O12";
                }
                return "O7";
            }
        }
        "OS"
    }

    /// O9, O10 or O11 for the oxygen `o` of the carbonyl carbon `c`.
    fn carbonyl_oxygen(&self, c: usize, o: usize) -> &'static str {
        let h = self.h(c);
        let subs: Vec<Nb> = self.heavy(c).into_iter().filter(|n| n.index != o).collect();
        let is_c = |n: &Nb| n.z == 6;
        let hetero = |n: &Nb| n.z != 6 && n.z != 1;
        // Carbon dioxide.
        if subs.len() == 1 && subs[0].z == 8 && subs[0].bond == BondOrder::Double {
            return "O9";
        }
        if h == 2 && subs.is_empty() {
            return "O9";
        }
        if h == 1 && subs.len() == 1 {
            let s = &subs[0];
            if is_c(s) && !s.aromatic {
                return "O9";
            }
            if matches!(s.z, 7 | 8) && !s.aromatic {
                return "O9";
            }
            if is_c(s) && s.aromatic {
                return "O10";
            }
            return "OS";
        }
        if subs.len() == 2 {
            let (a, b) = (&subs[0], &subs[1]);
            let al_c = |n: &Nb| is_c(n) && !n.aromatic;
            let ar_c = |n: &Nb| is_c(n) && n.aromatic;
            if (al_c(a) && !b.aromatic) || (al_c(b) && !a.aromatic) {
                return "O9";
            }
            if ar_c(a) || ar_c(b) || (al_c(a) && b.aromatic) || (al_c(b) && a.aromatic) {
                return "O10";
            }
            if hetero(a) && hetero(b) {
                return "O11";
            }
        }
        "OS"
    }

    /// The type of a hydrogen bonded to `heavy` (`None`: a lone H).
    fn hydrogen_type(&self, heavy: Option<usize>) -> &'static str {
        let Some(p) = heavy else {
            return "HS";
        };
        let pa = &self.m.atoms[p];
        match pa.z {
            6 | 1 => "H1",
            8 => {
                let others = self.heavy(p);
                let carbon_sp3 = others
                    .iter()
                    .any(|n| n.z == 6 && !n.aromatic && self.x(n.index) == 4);
                let aromatic_c = others.iter().any(|n| n.z == 6 && n.aromatic);
                let odd = others.iter().any(|n| !matches!(n.z, 6 | 7 | 8 | 16));
                // [#1]O[#1]: water and the hydronium ion; the hydroxide H is HS.
                let other_h = self.h(p) >= 2;
                if other_h || carbon_sp3 || aromatic_c || odd {
                    return "H2";
                }
                if others.iter().any(|n| n.z == 7) {
                    return "H3";
                }
                let acid = others.iter().any(|n| {
                    if matches!(n.z, 8 | 16) {
                        return true;
                    }
                    n.z == 6
                        && self
                            .heavy(n.index)
                            .iter()
                            .any(|m| m.bond == BondOrder::Double && matches!(m.z, 6 | 7 | 8 | 16))
                });
                if acid {
                    "H4"
                } else {
                    "HS"
                }
            }
            7 => "H3",
            _ => "H2",
        }
    }
}

/// C6: aliphatic C=C with only aliphatic other neighbours (or an allene centre).
fn c6(h: u32, nb: &[Nb]) -> Option<&'static str> {
    let dbl_c: Vec<&Nb> = nb
        .iter()
        .filter(|n| n.bond == BondOrder::Double && n.z == 6 && !n.aromatic)
        .collect();
    if dbl_c.is_empty() {
        return None;
    }
    if dbl_c.len() == 2 {
        return Some("C6");
    }
    let others: Vec<&Nb> = nb
        .iter()
        .filter(|n| !(n.bond == BondOrder::Double && n.z == 6 && !n.aromatic))
        .collect();
    let ok = match h {
        2 => others.is_empty(),
        1 => others.len() == 1 && !others[0].aromatic,
        0 => others.len() == 2 && others.iter().all(|n| !n.aromatic),
        _ => false,
    };
    ok.then_some("C6")
}

/// C26: aliphatic C=C next to an aromatic atom, or C= an aromatic carbon.
fn c26(nb: &[Nb]) -> bool {
    let has_dbl_c = nb
        .iter()
        .any(|n| n.bond == BondOrder::Double && n.z == 6 && !n.aromatic);
    let dbl_aromatic_c = nb
        .iter()
        .any(|n| n.bond == BondOrder::Double && n.z == 6 && n.aromatic);
    (has_dbl_c && nb.iter().any(|n| n.aromatic)) || dbl_aromatic_c
}

/// The Wildman-Crippen type of every atom of `mol` and, for each atom, the types of the
/// hydrogens of [`crate::mol::Atom::hydrogens`] (empty for none).
pub fn crippen_types(mol: &Molecule) -> Vec<(Option<&'static str>, Vec<&'static str>)> {
    let v = View {
        m: mol,
        adj: mol.adjacency(),
    };
    (0..mol.atoms.len())
        .map(|i| {
            let a = &mol.atoms[i];
            let own = if a.z == 1 {
                let heavy = v.adj[i].iter().map(|&(j, _)| j).next();
                Some(v.hydrogen_type(heavy))
            } else {
                v.heavy_type(i)
            };
            let hs = (0..a.hydrogens).map(|_| v.hydrogen_type(Some(i))).collect();
            (own, hs)
        })
        .collect()
}

/// The octanol/water logP of Wildman and Crippen.
pub fn crippen_logp(mol: &Molecule) -> f64 {
    crippen_types(mol)
        .iter()
        .map(|(t, hs)| {
            t.map_or(0.0, logp_contribution) + hs.iter().map(|h| logp_contribution(h)).sum::<f64>()
        })
        .sum()
}

/// Counts of the graph.
#[derive(Clone, Debug, PartialEq)]
pub struct Descriptors {
    /// The molecular formula (Hill order, with the charge).
    pub formula: String,
    /// The molecular weight (g/mol; isotopes by their mass numbers).
    pub molecular_weight: f64,
    /// The atoms other than hydrogen.
    pub heavy_atoms: usize,
    /// The total formal charge.
    pub charge: i32,
    /// The rings of the SSSR.
    pub rings: usize,
    /// The aromatic rings of the SSSR.
    pub aromatic_rings: usize,
    /// The rotatable bonds.
    pub rotatable_bonds: usize,
    /// Hydrogen-bond donors (N and O with hydrogens).
    pub hbond_donors: usize,
    /// Hydrogen-bond acceptors (N and O).
    pub hbond_acceptors: usize,
    /// The fraction of the carbons that are sp3 (four single bonds).
    pub fraction_sp3: f64,
    /// Wildman-Crippen logP.
    pub logp: f64,
}

/// The descriptors of `mol`.
pub fn descriptors(mol: &Molecule) -> Descriptors {
    let info = RingInfo::new(mol);
    let adj = mol.adjacency();
    let h_of = |i: usize| {
        usize::from(mol.atoms[i].hydrogens)
            + adj[i].iter().filter(|&&(j, _)| mol.atoms[j].z == 1).count()
    };
    let mut weight = 0.0;
    for a in &mol.atoms {
        weight += if a.isotope > 0 {
            f64::from(a.isotope)
        } else {
            element::atomic_weight(a.z)
        };
        weight += f64::from(a.hydrogens) * element::atomic_weight(1);
    }
    let heavy_degree = |i: usize| adj[i].iter().filter(|&&(j, _)| mol.atoms[j].z > 1).count();
    let rotatable = mol
        .bonds
        .iter()
        .enumerate()
        .filter(|&(k, b)| {
            b.order == BondOrder::Single
                && !info.bond_in_ring[k]
                && mol.atoms[b.a].z > 1
                && mol.atoms[b.b].z > 1
                && heavy_degree(b.a) > 1
                && heavy_degree(b.b) > 1
                && ![b.a, b.b].iter().any(|&x| {
                    adj[x]
                        .iter()
                        .any(|&(_, kk)| mol.bonds[kk].kekule == BondOrder::Triple)
                })
        })
        .count();
    let carbons: Vec<usize> = (0..mol.atoms.len())
        .filter(|&i| mol.atoms[i].z == 6)
        .collect();
    let sp3 = carbons
        .iter()
        .filter(|&&i| {
            adj[i]
                .iter()
                .all(|&(_, k)| mol.bonds[k].kekule == BondOrder::Single)
                && adj[i].len() + usize::from(mol.atoms[i].hydrogens) == 4
        })
        .count();
    let aromatic_rings = info
        .ring_bonds
        .iter()
        .filter(|r| r.iter().all(|&k| mol.bonds[k].order == BondOrder::Aromatic))
        .count();
    Descriptors {
        formula: mol.formula(),
        molecular_weight: weight,
        heavy_atoms: mol.atoms.iter().filter(|a| a.z > 1).count(),
        charge: mol.total_charge(),
        rings: info.rings.len(),
        aromatic_rings,
        rotatable_bonds: rotatable,
        hbond_donors: (0..mol.atoms.len())
            .filter(|&i| matches!(mol.atoms[i].z, 7 | 8) && h_of(i) > 0)
            .count(),
        hbond_acceptors: mol.atoms.iter().filter(|a| matches!(a.z, 7 | 8)).count(),
        fraction_sp3: if carbons.is_empty() {
            0.0
        } else {
            sp3 as f64 / carbons.len() as f64
        },
        logp: crippen_logp(mol),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smiles::parse;

    fn logp(s: &str) -> f64 {
        crippen_logp(&parse(s).unwrap())
    }

    #[test]
    fn hand_counted_values() {
        // Methane: C1 + 4 H1.
        assert!((logp("C") - (0.1441 + 4.0 * 0.1230)).abs() < 1e-12);
        // Benzene: 6 (C18 + H1).
        assert!((logp("c1ccccc1") - 6.0 * (0.1581 + 0.1230)).abs() < 1e-12);
        // Ethanol: C1 (CH3-C), C3 (CH2-O), O2, 5 H1, H2.
        let e = 0.1441 - 0.2035 - 0.2893 + 5.0 * 0.1230 - 0.2677;
        assert!((logp("CCO") - e).abs() < 1e-12);
        // Explicit hydrogens give the same value.
        let m = parse("CCO").unwrap().with_explicit_hydrogens();
        assert!((crippen_logp(&m) - e).abs() < 1e-12);
        // Hydroxide: O2 + HS; ammonium: NS + 4 H3; water: O2 + 2 H2.
        assert!((logp("[OH-]") - (-0.2893 + 0.1125)).abs() < 1e-12);
        assert!((logp("[NH4+]") - (-0.4806 + 4.0 * 0.2142)).abs() < 1e-12);
        assert!((logp("O") - (-0.2893 - 2.0 * 0.2677)).abs() < 1e-12);
        // Methoxide O is O7, acetate O12 and O9; Si is Me1.
        let t = crippen_types(&parse("C[O-]").unwrap());
        assert_eq!(t[1].0, Some("O7"));
        let t = crippen_types(&parse("CC(=O)[O-]").unwrap());
        assert_eq!((t[2].0, t[3].0), (Some("O9"), Some("O12")));
        assert_eq!(
            crippen_types(&parse("C[Si](C)(C)C").unwrap())[1].0,
            Some("Me1")
        );
        assert_eq!(crippen_types(&parse("[Fe]").unwrap())[0].0, Some("Me2"));
    }

    #[test]
    fn counts() {
        let d = descriptors(&parse("CC(=O)Oc1ccccc1C(=O)O").unwrap());
        assert_eq!(d.formula, "C9H8O4");
        assert!((d.molecular_weight - 180.159).abs() < 0.01);
        assert_eq!(d.hbond_donors, 1);
        assert_eq!(d.hbond_acceptors, 4);
        assert_eq!(d.rings, 1);
        assert_eq!(d.aromatic_rings, 1);
    }
}
