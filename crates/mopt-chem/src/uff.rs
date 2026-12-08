//! The Universal Force Field (UFF): atom typing, the energy and its gradient, and a relaxation
//! with frozen atoms.
//!
//! A. K. Rappe, C. J. Casewit, K. S. Colwell, W. A. Goddard III, W. M. Skiff, J. Am. Chem. Soc.
//! 1992, 114, 10024-10035 (DOI 10.1021/ja00051a040). Ported from `src/uff.rs` of mmff-rs 0.2.9
//! (github.com/ss0832/mmff-rs, ss0832, GPL-3.0-or-later), whose parameter table
//! (`data/uff_1992.tsv`, here `src/data/uff_1992.tsv`) is the transcription of RDKit
//! (`Code/ForceField/UFF/Params.cpp`, commit 56506230, BSD-3-Clause):
//!
//! - typing from the elements and bond orders (C_1 for a triple bond or two cumulated double
//!   bonds, C_R for an aromatic bond, C_2 for a double bond, C_3 otherwise; N, O, B, P, S
//!   alike; other elements by their charge and coordination number);
//! - bond stretching: harmonic about `r_ij = r_i + r_j + r_BO - r_EN` (eq. 2-4) with
//!   `k = 664.12 Z_i Z_j / r_ij^3` (eq. 6);
//! - angle bending: the three-term cosine expansion (eq. 10, 13) or, for linear, trigonal,
//!   square-planar and octahedral centres, `k/n^2 [1 - cos(n theta0) cos(n theta)]` (eq. 18),
//!   evaluated through Chebyshev polynomials of `cos theta`;
//! - torsions: `V/2 [1 - cos(n phi0) cos(n phi)]` with the sp3-sp3, sp2-sp2 and sp2-sp3 rules,
//!   the group-16 exceptions and the propene case (eq. 16-17), divided by the number of
//!   torsions about the bond;
//! - inversions of C, N, O (sp2), P, As, Sb, Bi with three neighbours (eq. 19-22; 50 kcal/mol
//!   for a carbonyl carbon);
//! - van der Waals: `D_ij [(x_ij/r)^12 - 2 (x_ij/r)^6]` with geometric means, beyond 1-3 pairs,
//!   switched off smoothly between 10.8 and 12 Angstrom as in mmff-rs.
//!
//! There are no electrostatics (UFF has no charge model). Energies are in kcal/mol, lengths in
//! Angstrom (mmff-rs reports Hartree and bohr). Where the typing of a metal is ambiguous,
//! mmff-rs refuses; here the type of the right coordination number (else the first) is taken.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::OnceLock;

use crate::element;
use crate::error::ChemError;
use crate::geom::{self, add, cross, dot, norm, scale, sub, V3};
use crate::mol::{BondOrder, Molecule};

const LAMBDA: f64 = 0.1332;
const G: f64 = 332.06;
/// Start and end of the switch of the van der Waals term (Angstrom).
const VDW_ON: f64 = 10.8;
const VDW_CUT: f64 = 12.0;

/// The parameters of one UFF atom type.
#[derive(Clone, Debug, PartialEq)]
pub struct TypeParameters {
    /// The label (`C_3`, `Fe3+2`).
    pub label: String,
    /// The atomic number.
    pub z: u8,
    /// Bond radius `r_i` (Angstrom).
    pub r1: f64,
    /// Natural angle `theta0` (radians).
    pub theta0: f64,
    /// Van der Waals distance `x_i` (Angstrom).
    pub x1: f64,
    /// Van der Waals energy `D_i` (kcal/mol).
    pub d1: f64,
    /// Effective charge `Z_i`.
    pub z1: f64,
    /// sp3 torsional barrier `V_i` (kcal/mol).
    pub v1: f64,
    /// sp2 torsional barrier `U_i` (kcal/mol).
    pub u1: f64,
    /// Electronegativity `chi_i` (GMP scale, eV).
    pub chi: f64,
}

/// The embedded parameter table (127 types).
pub fn parameter_table() -> &'static [TypeParameters] {
    static TABLE: OnceLock<Vec<TypeParameters>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut out = Vec::new();
        for line in include_str!("data/uff_1992.tsv").lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() != 12 {
                continue;
            }
            let num = |k: usize| f[k].parse::<f64>().unwrap_or(f64::NAN);
            let Some(z) = z_of_label(f[0]) else {
                continue;
            };
            out.push(TypeParameters {
                label: f[0].to_string(),
                z,
                r1: num(1),
                theta0: num(2).to_radians(),
                x1: num(3),
                d1: num(4),
                z1: num(6),
                v1: num(7),
                u1: num(8),
                chi: num(9),
            });
        }
        out
    })
}

/// The element a type label starts with (two letters first; `Lw` is lawrencium).
fn z_of_label(label: &str) -> Option<u8> {
    if label.starts_with("Lw") {
        return Some(103);
    }
    if label.len() >= 2 {
        if let Some(z) = element::atomic_number(&label[..2]) {
            return Some(z);
        }
    }
    element::atomic_number(label.get(..1)?)
}

fn type_index(label: &str) -> Option<usize> {
    parameter_table().iter().position(|t| t.label == label)
}

/// The hybridization a label names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hybrid {
    Sp,
    Sp2,
    Sp3,
    Sp2d,
    Sp3d,
    Sp3d2,
    Other,
}

fn label_suffix(label: &str) -> &str {
    let z = z_of_label(label).unwrap_or(0);
    let sym = if label.starts_with("Lw") {
        "Lw"
    } else {
        element::symbol(z).unwrap_or("")
    };
    let rest = label.strip_prefix(sym).unwrap_or("");
    rest.strip_prefix('_').unwrap_or(rest)
}

fn hybrid(label: &str) -> Hybrid {
    match label_suffix(label).chars().next() {
        Some('1') => Hybrid::Sp,
        Some('2' | 'R') => Hybrid::Sp2,
        Some('3') => Hybrid::Sp3,
        Some('4') => Hybrid::Sp2d,
        Some('5') => Hybrid::Sp3d,
        Some('6') => Hybrid::Sp3d2,
        _ => Hybrid::Other,
    }
}

fn coordination_digit(label: &str) -> Option<usize> {
    label_suffix(label)
        .chars()
        .next()?
        .to_digit(10)
        .map(|d| d as usize)
}

/// The UFF type labels of the atoms of `mol` (hydrogens as atoms of the graph).
pub fn assign_types(mol: &Molecule) -> Result<Vec<String>, ChemError> {
    let table = parameter_table();
    let adj = mol.adjacency();
    let mut out = Vec::with_capacity(mol.atoms.len());
    for (i, atom) in mol.atoms.iter().enumerate() {
        let orders: Vec<f64> = adj[i]
            .iter()
            .map(|&(_, k)| mol.bonds[k].order.numeric())
            .collect();
        let aromatic = adj[i]
            .iter()
            .any(|&(_, k)| mol.bonds[k].order == BondOrder::Aromatic);
        let triple = orders.iter().any(|&o| o >= 2.75);
        let doubles = orders
            .iter()
            .filter(|&&o| (1.75..2.75).contains(&o))
            .count();
        let double = doubles > 0;
        let cumulated = doubles >= 2;
        let valence = orders.iter().sum::<f64>().round() as i64;
        let common = match atom.z {
            1 => Some("H_"),
            5 => Some(if aromatic || double { "B_2" } else { "B_3" }),
            6 => Some(if triple || cumulated {
                "C_1"
            } else if aromatic {
                "C_R"
            } else if double {
                "C_2"
            } else {
                "C_3"
            }),
            7 => Some(if triple || cumulated {
                "N_1"
            } else if aromatic {
                "N_R"
            } else if double {
                "N_2"
            } else {
                "N_3"
            }),
            8 => Some(if triple {
                "O_1"
            } else if aromatic {
                "O_R"
            } else if double {
                "O_2"
            } else {
                "O_3"
            }),
            15 => Some(if valence <= 3 { "P_3+3" } else { "P_3+5" }),
            16 => Some(if aromatic {
                "S_R"
            } else if double && valence <= 2 {
                "S_2"
            } else if valence <= 2 {
                "S_3+2"
            } else if valence <= 4 {
                "S_3+4"
            } else {
                "S_3+6"
            }),
            _ => None,
        };
        if let Some(label) = common {
            out.push(label.to_string());
            continue;
        }
        let mut candidates: Vec<&str> = table
            .iter()
            .filter(|t| t.z == atom.z)
            .map(|t| t.label.as_str())
            .collect();
        candidates.sort_unstable();
        if candidates.is_empty() {
            return Err(ChemError::ForceField(format!(
                "no UFF type for atom {} ({})",
                i + 1,
                atom.symbol()
            )));
        }
        if candidates.len() == 1 {
            out.push(candidates[0].to_string());
            continue;
        }
        let coordination = adj[i].len();
        let charge = if atom.charge != 0 {
            i64::from(atom.charge).abs()
        } else {
            valence
        };
        let suffix = format!("+{charge}");
        let narrowed: Vec<&str> = candidates
            .iter()
            .copied()
            .filter(|l| l.ends_with(&suffix))
            .filter(|l| {
                coordination == 0 || coordination_digit(l).is_none_or(|d| d == coordination)
            })
            .collect();
        let chosen = match narrowed.as_slice() {
            [only] => *only,
            _ => candidates
                .iter()
                .copied()
                .find(|l| coordination_digit(l) == Some(coordination))
                .unwrap_or(candidates[0]),
        };
        out.push(chosen.to_string());
    }
    Ok(out)
}

/// One term of the force field.
#[derive(Clone, Debug)]
enum Term {
    Bond {
        i: usize,
        j: usize,
        k: f64,
        r0: f64,
    },
    Angle {
        i: usize,
        j: usize,
        k: usize,
        force: f64,
        order: u32,
        phase: f64,
        c: [f64; 3],
    },
    Torsion {
        i: usize,
        j: usize,
        k: usize,
        l: usize,
        amplitude: f64,
        n: u32,
        /// `+1`: `A (1 + cos n phi)`, `-1`: `A (1 - cos n phi)`.
        sign: f64,
    },
    Inversion {
        center: usize,
        outer: [usize; 3],
        force: f64,
        c: [f64; 3],
    },
    Vdw {
        i: usize,
        j: usize,
        d: f64,
        x: f64,
    },
}

/// The energy of a structure by component (kcal/mol).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Components {
    /// Bond stretching.
    pub bond: f64,
    /// Angle bending.
    pub angle: f64,
    /// Torsions.
    pub torsion: f64,
    /// Inversions.
    pub inversion: f64,
    /// Van der Waals.
    pub vdw: f64,
}

impl Components {
    /// The total energy.
    pub fn total(&self) -> f64 {
        self.bond + self.angle + self.torsion + self.inversion + self.vdw
    }
}

/// The force field set up for one molecular graph (hydrogens as atoms).
#[derive(Clone, Debug)]
pub struct Uff {
    types: Vec<String>,
    terms: Vec<Term>,
    n: usize,
}

fn bond_rest_length(order: f64, a: &TypeParameters, b: &TypeParameters) -> f64 {
    let r_bo = -LAMBDA * (a.r1 + b.r1) * geom::ln(order);
    let r_en = a.r1 * b.r1 * (a.chi.sqrt() - b.chi.sqrt()).powi(2) / (a.chi * a.r1 + b.chi * b.r1);
    a.r1 + b.r1 + r_bo - r_en
}

/// The UFF rest length (Angstrom) of a bond of order `order` between atoms of the types
/// `a` and `b` (eq. 2-4).
pub fn rest_length(order: f64, a: &str, b: &str) -> Option<f64> {
    let table = parameter_table();
    let (pa, pb) = (&table[type_index(a)?], &table[type_index(b)?]);
    let r = bond_rest_length(order, pa, pb);
    (r.is_finite() && r > 0.0).then_some(r)
}

fn equation_17(order: f64, a: &TypeParameters, b: &TypeParameters) -> f64 {
    5.0 * (a.u1 * b.u1).sqrt() * (1.0 + 4.18 * geom::ln(order))
}

fn group_16(z: u8) -> bool {
    matches!(z, 8 | 16 | 34 | 52 | 84)
}

impl Uff {
    /// The force field of `mol` with the types of [`assign_types`].
    pub fn new(mol: &Molecule) -> Result<Self, ChemError> {
        let types = assign_types(mol)?;
        Self::with_types(mol, types)
    }

    /// The force field of `mol` with the given type labels (one per atom).
    pub fn with_types(mol: &Molecule, types: Vec<String>) -> Result<Self, ChemError> {
        let n = mol.atoms.len();
        if types.len() != n {
            return Err(ChemError::Input(format!(
                "{} types for {n} atoms",
                types.len()
            )));
        }
        let table = parameter_table();
        let mut p: Vec<&TypeParameters> = Vec::with_capacity(n);
        for (i, t) in types.iter().enumerate() {
            let k = type_index(t).ok_or_else(|| {
                ChemError::ForceField(format!("unknown UFF type {t} of atom {}", i + 1))
            })?;
            p.push(&table[k]);
        }
        let adj = mol.adjacency();
        let hyb: Vec<Hybrid> = types.iter().map(|t| hybrid(t)).collect();
        let mut terms = Vec::new();
        // Bonds.
        for b in &mol.bonds {
            if b.a == b.b {
                continue;
            }
            let r0 = bond_rest_length(b.order.numeric(), p[b.a], p[b.b]);
            if !(r0.is_finite() && r0 > 0.0) {
                return Err(ChemError::ForceField(format!(
                    "no rest length for the bond {}-{}",
                    b.a + 1,
                    b.b + 1
                )));
            }
            let k = 2.0 * G * p[b.a].z1 * p[b.b].z1 / r0.powi(3);
            terms.push(Term::Bond {
                i: b.a,
                j: b.b,
                k,
                r0,
            });
        }
        // Angles.
        for (j, list) in adj.iter().enumerate() {
            for x in 0..list.len() {
                for y in x + 1..list.len() {
                    let (i, k) = (list[x].0, list[y].0);
                    let center = p[j];
                    let r12 = bond_rest_length(mol.bonds[list[x].1].order.numeric(), p[i], center);
                    let r23 = bond_rest_length(mol.bonds[list[y].1].order.numeric(), center, p[k]);
                    let c0s = geom::cos(center.theta0);
                    let r13 = (r12 * r12 + r23 * r23 - 2.0 * r12 * r23 * c0s).sqrt();
                    let beta = 2.0 * G / (r12 * r23);
                    let inner = 3.0 * r12 * r23 * (1.0 - c0s * c0s) - r13 * r13 * c0s;
                    let force = beta * p[i].z1 * p[k].z1 / r13.powi(5) * r12 * r23 * inner;
                    let order = if (center.theta0 - std::f64::consts::PI).abs() < 1e-9 {
                        1
                    } else {
                        match hyb[j] {
                            Hybrid::Sp => 1,
                            Hybrid::Sp2 => 3,
                            Hybrid::Sp2d | Hybrid::Sp3d2 => 4,
                            _ => 0,
                        }
                    };
                    let phase = geom::cos(f64::from(order) * center.theta0).signum();
                    let sin2 = geom::sin(center.theta0).powi(2);
                    if order == 0 && sin2 < 1e-12 {
                        return Err(ChemError::ForceField(format!(
                            "UFF type {} has no angle form",
                            types[j]
                        )));
                    }
                    let c2 = 1.0 / (4.0 * sin2.max(1e-12));
                    let c1 = -4.0 * c2 * c0s;
                    let c0 = c2 * (2.0 * c0s * c0s + 1.0);
                    terms.push(Term::Angle {
                        i,
                        j,
                        k,
                        force,
                        order,
                        phase,
                        c: [c0, c1, c2],
                    });
                }
            }
        }
        // Torsions about every bond between sp2 or sp3 centres.
        for b in &mol.bonds {
            let (j, k) = (b.a, b.b);
            if !matches!(hyb[j], Hybrid::Sp2 | Hybrid::Sp3)
                || !matches!(hyb[k], Hybrid::Sp2 | Hybrid::Sp3)
            {
                continue;
            }
            let mut quads = Vec::new();
            for &(i, _) in &adj[j] {
                if i == k {
                    continue;
                }
                for &(l, _) in &adj[k] {
                    if l == j || l == i {
                        continue;
                    }
                    quads.push((i, l));
                }
            }
            if quads.is_empty() {
                continue;
            }
            let count = quads.len() as f64;
            let order = b.order.numeric();
            let (zj, zk) = (mol.atoms[j].z, mol.atoms[k].z);
            for (i, l) in quads {
                let conjugated_end = if hyb[j] == Hybrid::Sp2 { i } else { l };
                let end_sp2 = hyb[conjugated_end] == Hybrid::Sp2;
                let (v, n, cosine_term) = if hyb[j] == Hybrid::Sp3 && hyb[k] == Hybrid::Sp3 {
                    if order == 1.0 && group_16(zj) && group_16(zk) {
                        let barrier = |z: u8| -> f64 {
                            if z == 8 {
                                2.0
                            } else {
                                6.8
                            }
                        };
                        ((barrier(zj) * barrier(zk)).sqrt(), 2, -1.0)
                    } else {
                        ((p[j].v1 * p[k].v1).sqrt(), 3, -1.0)
                    }
                } else if hyb[j] == Hybrid::Sp2 && hyb[k] == Hybrid::Sp2 {
                    (equation_17(order, p[j], p[k]), 2, 1.0)
                } else if order == 1.0
                    && ((hyb[j] == Hybrid::Sp3 && group_16(zj) && !group_16(zk))
                        || (hyb[k] == Hybrid::Sp3 && group_16(zk) && !group_16(zj)))
                {
                    (equation_17(order, p[j], p[k]), 2, -1.0)
                } else if order == 1.0 && end_sp2 {
                    (2.0, 3, -1.0)
                } else {
                    (1.0, 6, 1.0)
                };
                terms.push(Term::Torsion {
                    i,
                    j,
                    k,
                    l,
                    amplitude: 0.5 * v / count,
                    n,
                    // cosine_term -1 is phase 0: A (1 + cos n phi).
                    sign: -cosine_term,
                });
            }
        }
        // Inversions.
        for (center, list) in adj.iter().enumerate() {
            if list.len() != 3 {
                continue;
            }
            let z = mol.atoms[center].z;
            if !matches!(z, 6 | 7 | 8 | 15 | 33 | 51 | 83) {
                continue;
            }
            if matches!(z, 6..=8) && hyb[center] != Hybrid::Sp2 {
                continue;
            }
            let carbonyl = z == 6
                && list
                    .iter()
                    .any(|&(o, _)| mol.atoms[o].z == 8 && hyb[o] == Hybrid::Sp2);
            let (force, c) = if matches!(z, 6..=8) {
                (if carbonyl { 50.0 } else { 6.0 } / 3.0, [1.0, -1.0, 0.0])
            } else {
                let w0: f64 = match z {
                    15 => 84.4339,
                    33 => 86.9735,
                    51 => 87.7047,
                    _ => 90.0,
                };
                let w0 = w0.to_radians();
                let c2 = 1.0;
                let c1 = -4.0 * geom::cos(w0);
                let c0 = -(c1 * geom::cos(w0) + c2 * geom::cos(2.0 * w0));
                (22.0 / (c0 + c1 + c2) / 3.0, [c0, c1, c2])
            };
            let nb = [list[0].0, list[1].0, list[2].0];
            for perm in [[0, 1, 2], [0, 2, 1], [1, 2, 0]] {
                terms.push(Term::Inversion {
                    center,
                    outer: [nb[perm[0]], nb[perm[1]], nb[perm[2]]],
                    force,
                    c,
                });
            }
        }
        // Van der Waals beyond 1-3 pairs.
        let mut near = vec![Vec::new(); n];
        for (i, list) in adj.iter().enumerate() {
            for &(j, _) in list {
                near[i].push(j);
                for &(k, _) in &adj[j] {
                    if k != i {
                        near[i].push(k);
                    }
                }
            }
        }
        for i in 0..n {
            for j in i + 1..n {
                if near[i].contains(&j) {
                    continue;
                }
                terms.push(Term::Vdw {
                    i,
                    j,
                    d: (p[i].d1 * p[j].d1).sqrt(),
                    x: (p[i].x1 * p[j].x1).sqrt(),
                });
            }
        }
        Ok(Self { types, terms, n })
    }

    /// The type labels.
    pub fn types(&self) -> &[String] {
        &self.types
    }

    /// The energy (kcal/mol) by component.
    pub fn components(&self, x: &[V3]) -> Components {
        let mut c = Components::default();
        for t in &self.terms {
            let e = term_energy(t, x, None);
            match t {
                Term::Bond { .. } => c.bond += e,
                Term::Angle { .. } => c.angle += e,
                Term::Torsion { .. } => c.torsion += e,
                Term::Inversion { .. } => c.inversion += e,
                Term::Vdw { .. } => c.vdw += e,
            }
        }
        c
    }

    /// The energy (kcal/mol).
    pub fn energy(&self, x: &[V3]) -> f64 {
        self.terms.iter().map(|t| term_energy(t, x, None)).sum()
    }

    /// The energy (kcal/mol) and its gradient (kcal/mol/Angstrom) into `g` (overwritten).
    pub fn energy_gradient(&self, x: &[V3], g: &mut [V3]) -> f64 {
        for v in g.iter_mut() {
            *v = [0.0; 3];
        }
        let mut e = 0.0;
        for t in &self.terms {
            e += term_energy(t, x, Some(&mut *g));
        }
        e
    }

    /// The number of atoms.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether there are no atoms.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

fn acc(g: &mut [V3], i: usize, v: V3, s: f64) {
    g[i] = geom::axpy(g[i], s, v);
}

/// `T_n(c)` and `U_{n-1}(c)` (Chebyshev polynomials of the first and second kinds).
fn chebyshev(c: f64, n: u32) -> (f64, f64) {
    // T_0 = 1, T_1 = c; U_0 = 1, U_1 = 2c.
    let (mut t0, mut t1) = (1.0, c);
    let (mut u0, mut u1) = (0.0, 1.0); // U_{-1} = 0, U_0 = 1
    if n == 0 {
        return (1.0, 0.0);
    }
    for _ in 1..n {
        let t2 = 2.0 * c * t1 - t0;
        let u2 = 2.0 * c * u1 - u0;
        t0 = t1;
        t1 = t2;
        u0 = u1;
        u1 = u2;
    }
    (t1, u1)
}

fn switch(r: f64) -> (f64, f64) {
    if r <= VDW_ON {
        return (1.0, 0.0);
    }
    if r >= VDW_CUT {
        return (0.0, 0.0);
    }
    let w = VDW_CUT - VDW_ON;
    let x = (r - VDW_ON) / w;
    let l = geom::exp(-1.0 / x);
    let rr = geom::exp(-1.0 / (1.0 - x));
    let s = rr / (l + rr);
    let dl = l / (x * x);
    let dr = -rr / ((1.0 - x) * (1.0 - x));
    let ds = (dr * l - rr * dl) / ((l + rr) * (l + rr));
    (s, ds / w)
}

/// The energy of one term, and its gradient added to `g` when given.
fn term_energy(t: &Term, x: &[V3], g: Option<&mut [V3]>) -> f64 {
    match *t {
        Term::Bond { i, j, k, r0 } => {
            let d = sub(x[i], x[j]);
            let r = norm(d).max(1e-12);
            let dr = r - r0;
            if let Some(g) = g {
                let f = k * dr / r;
                acc(g, i, d, f);
                acc(g, j, d, -f);
            }
            0.5 * k * dr * dr
        }
        Term::Angle {
            i,
            j,
            k,
            force,
            order,
            phase,
            c,
        } => {
            let u = sub(x[i], x[j]);
            let v = sub(x[k], x[j]);
            let (lu, lv) = (norm(u).max(1e-12), norm(v).max(1e-12));
            let cs = (dot(u, v) / (lu * lv)).clamp(-1.0, 1.0);
            let (e, de) = if order == 0 {
                (
                    force * (c[0] + c[1] * cs + c[2] * (2.0 * cs * cs - 1.0)),
                    force * (c[1] + 4.0 * c[2] * cs),
                )
            } else {
                let nn = f64::from(order);
                let (tn, un1) = chebyshev(cs, order);
                (
                    force / (nn * nn) * (1.0 - phase * tn),
                    -force / nn * phase * un1,
                )
            };
            if let Some(g) = g {
                let dci = sub(scale(v, 1.0 / (lu * lv)), scale(u, cs / (lu * lu)));
                let dck = sub(scale(u, 1.0 / (lu * lv)), scale(v, cs / (lv * lv)));
                acc(g, i, dci, de);
                acc(g, k, dck, de);
                acc(g, j, add(dci, dck), -de);
            }
            e
        }
        Term::Torsion {
            i,
            j,
            k,
            l,
            amplitude,
            n,
            sign,
        } => {
            let rij = sub(x[i], x[j]);
            let rkj = sub(x[k], x[j]);
            let rkl = sub(x[k], x[l]);
            let m = cross(rij, rkj);
            let nv = cross(rkj, rkl);
            let (m2, n2) = (dot(m, m), dot(nv, nv));
            let lkj = norm(rkj);
            if m2 < 1e-12 || n2 < 1e-12 || lkj < 1e-12 {
                return 0.0;
            }
            let phi = geom::atan2(lkj * dot(rij, nv), dot(m, nv));
            let nf = f64::from(n);
            let e = amplitude * (1.0 + sign * geom::cos(nf * phi));
            if let Some(g) = g {
                let dedphi = -amplitude * sign * nf * geom::sin(nf * phi);
                // Derivatives of phi (H. Bekker, thesis 1996; Blondel and Karplus 1996; the
                // sign of phi here is the opposite of Bekker's).
                let fi = scale(m, lkj / m2);
                let fl = scale(nv, -lkj / n2);
                let a = dot(rij, rkj) / (lkj * lkj);
                let b = dot(rkl, rkj) / (lkj * lkj);
                let fj = sub(scale(fi, a - 1.0), scale(fl, b));
                let fk = sub(scale(fl, b - 1.0), scale(fi, a));
                acc(g, i, fi, dedphi);
                acc(g, j, fj, dedphi);
                acc(g, k, fk, dedphi);
                acc(g, l, fl, dedphi);
            }
            e
        }
        Term::Inversion {
            center,
            outer,
            force,
            c,
        } => {
            let v0 = sub(x[outer[0]], x[center]);
            let v1 = sub(x[outer[1]], x[center]);
            let w = sub(x[outer[2]], x[center]);
            let nrm = cross(v0, v1);
            let (ln, lw) = (norm(nrm), norm(w));
            if ln < 1e-12 || lw < 1e-12 {
                return 0.0;
            }
            let f = (dot(nrm, w) / (ln * lw)).clamp(-1.0, 1.0);
            let cw = (1.0 - f * f).max(0.0).sqrt();
            let e = force * (c[0] + c[1] * cw + c[2] * (2.0 * cw * cw - 1.0));
            if let Some(g) = g {
                let de_dcw = force * (c[1] + 4.0 * c[2] * cw);
                let de_df = de_dcw * (-f / cw.max(1e-8));
                let df_dw = sub(scale(nrm, 1.0 / (ln * lw)), scale(w, f / (lw * lw)));
                let df_dn = sub(scale(w, 1.0 / (ln * lw)), scale(nrm, f / (ln * ln)));
                let d0 = cross(v1, df_dn);
                let d1 = cross(df_dn, v0);
                acc(g, outer[0], d0, de_df);
                acc(g, outer[1], d1, de_df);
                acc(g, outer[2], df_dw, de_df);
                acc(g, center, add(add(d0, d1), df_dw), -de_df);
            }
            e
        }
        Term::Vdw { i, j, d, x: xij } => {
            let dv = sub(x[i], x[j]);
            let r = norm(dv).max(1e-12);
            if r >= VDW_CUT {
                return 0.0;
            }
            let q = xij / r;
            let q6 = q.powi(6);
            let q12 = q6 * q6;
            let lj = d * (q12 - 2.0 * q6);
            let dlj = 12.0 * d * (q6 - q12) / r;
            let (s, ds) = switch(r);
            if let Some(g) = g {
                let de = (dlj * s + lj * ds) / r;
                acc(g, i, dv, de);
                acc(g, j, dv, -de);
            }
            lj * s
        }
    }
}

/// Options of [`relax`].
#[derive(Clone, Debug, PartialEq)]
pub struct RelaxOptions {
    /// The most steps.
    pub max_iterations: usize,
    /// Converged when the largest gradient component of the free atoms is below this
    /// (kcal/mol/Angstrom).
    pub gradient_tolerance: f64,
    /// Atoms that do not move.
    pub frozen: Vec<usize>,
    /// The longest step of one atom (Angstrom).
    pub max_step: f64,
}

impl Default for RelaxOptions {
    fn default() -> Self {
        Self {
            max_iterations: 2000,
            gradient_tolerance: 0.01,
            frozen: Vec::new(),
            max_step: 0.3,
        }
    }
}

/// The result of [`relax`].
#[derive(Clone, Debug, PartialEq)]
pub struct Relaxed {
    /// The relaxed coordinates (Angstrom).
    pub coords: Vec<V3>,
    /// The final energy (kcal/mol).
    pub energy: f64,
    /// The steps taken.
    pub iterations: usize,
    /// Whether the gradient tolerance was reached.
    pub converged: bool,
}

/// Relax `coords` of `mol` (hydrogens as atoms) with UFF: limited-memory BFGS (D. C. Liu,
/// J. Nocedal, Math. Program. 1989, 45, 503-528) with a backtracking line search, the frozen
/// atoms fixed.
pub fn relax(mol: &Molecule, coords: &[V3], options: &RelaxOptions) -> Result<Relaxed, ChemError> {
    let ff = Uff::new(mol)?;
    Ok(relax_with(&ff, coords, options))
}

/// [`relax`] with a force field already set up.
pub fn relax_with(ff: &Uff, coords: &[V3], options: &RelaxOptions) -> Relaxed {
    let n = coords.len().min(ff.len());
    let mut free = vec![true; n];
    for &i in &options.frozen {
        if i < n {
            free[i] = false;
        }
    }
    minimize(coords, &free, options, &mut |x: &[V3], g: &mut [V3]| {
        ff.energy_gradient(x, g)
    })
}

/// L-BFGS on a function of the coordinates of the `free` atoms.
pub(crate) fn minimize(
    coords: &[V3],
    free: &[bool],
    options: &RelaxOptions,
    f: &mut dyn FnMut(&[V3], &mut [V3]) -> f64,
) -> Relaxed {
    const M: usize = 8;
    let n = coords.len();
    let mut x = coords.to_vec();
    let mut g = vec![[0.0; 3]; n];
    let mask = |g: &mut [V3]| {
        for (v, &fr) in g.iter_mut().zip(free) {
            if !fr {
                *v = [0.0; 3];
            }
        }
    };
    let mut e = f(&x, &mut g);
    mask(&mut g);
    let gmax = |g: &[V3]| g.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut s_hist: Vec<Vec<V3>> = Vec::new();
    let mut y_hist: Vec<Vec<V3>> = Vec::new();
    let mut iterations = 0;
    let mut converged = gmax(&g) < options.gradient_tolerance;
    let vdot = |a: &[V3], b: &[V3]| a.iter().zip(b).map(|(p, q)| dot(*p, *q)).sum::<f64>();
    while !converged && iterations < options.max_iterations {
        iterations += 1;
        // Two-loop recursion.
        let mut q = g.clone();
        let mut alpha = vec![0.0; s_hist.len()];
        for k in (0..s_hist.len()).rev() {
            let rho = 1.0 / vdot(&y_hist[k], &s_hist[k]);
            alpha[k] = rho * vdot(&s_hist[k], &q);
            for (qi, yi) in q.iter_mut().zip(&y_hist[k]) {
                *qi = geom::axpy(*qi, -alpha[k], *yi);
            }
        }
        let gamma = match (s_hist.last(), y_hist.last()) {
            (Some(s), Some(y)) => vdot(s, y) / vdot(y, y).max(1e-30),
            _ => 0.01,
        };
        for qi in q.iter_mut() {
            *qi = scale(*qi, gamma);
        }
        for k in 0..s_hist.len() {
            let rho = 1.0 / vdot(&y_hist[k], &s_hist[k]);
            let beta = rho * vdot(&y_hist[k], &q);
            for (qi, si) in q.iter_mut().zip(&s_hist[k]) {
                *qi = geom::axpy(*qi, alpha[k] - beta, *si);
            }
        }
        let mut d: Vec<V3> = q.iter().map(|v| scale(*v, -1.0)).collect();
        mask(&mut d);
        let mut slope = vdot(&d, &g);
        if slope >= 0.0 || !slope.is_finite() {
            d = g.iter().map(|v| scale(*v, -0.01)).collect();
            s_hist.clear();
            y_hist.clear();
            slope = vdot(&d, &g);
        }
        // Limit the longest atom step.
        let longest = d.iter().map(|v| norm(*v)).fold(0.0, f64::max);
        let mut t = if longest > options.max_step {
            options.max_step / longest
        } else {
            1.0
        };
        let mut accepted = false;
        let mut xn = x.clone();
        let mut gn = vec![[0.0; 3]; n];
        let mut en = e;
        for _ in 0..30 {
            for ((p, q), dv) in xn.iter_mut().zip(&x).zip(&d) {
                *p = geom::axpy(*q, t, *dv);
            }
            en = f(&xn, &mut gn);
            mask(&mut gn);
            if en.is_finite() && en <= e + 1e-4 * t * slope {
                accepted = true;
                break;
            }
            t *= 0.5;
        }
        if !accepted {
            if s_hist.is_empty() {
                break;
            }
            s_hist.clear();
            y_hist.clear();
            continue;
        }
        let s: Vec<V3> = xn.iter().zip(&x).map(|(a, b)| sub(*a, *b)).collect();
        let y: Vec<V3> = gn.iter().zip(&g).map(|(a, b)| sub(*a, *b)).collect();
        if vdot(&s, &y) > 1e-12 {
            if s_hist.len() == M {
                s_hist.remove(0);
                y_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
        }
        let de = e - en;
        x = xn;
        g = gn;
        e = en;
        converged = gmax(&g) < options.gradient_tolerance;
        if !converged && de.abs() < 1e-12 && t < 1e-6 {
            break;
        }
    }
    Relaxed {
        coords: x,
        energy: e,
        iterations,
        converged,
    }
}

/// The UFF energy (kcal/mol) of `mol` (hydrogens as atoms) at `coords` (Angstrom).
pub fn energy(mol: &Molecule, coords: &[V3]) -> Result<f64, ChemError> {
    if coords.len() != mol.atoms.len() {
        return Err(ChemError::Input(format!(
            "{} positions for {} atoms",
            coords.len(),
            mol.atoms.len()
        )));
    }
    Ok(Uff::new(mol)?.energy(coords))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smiles::parse;

    #[test]
    fn table_is_complete() {
        assert_eq!(parameter_table().len(), 127);
        assert!(parameter_table()
            .iter()
            .all(|t| t.r1.is_finite() && t.x1 > 0.0));
    }

    #[test]
    fn typing_follows_bond_orders() {
        let m = parse("CC(=O)C#N").unwrap().with_explicit_hydrogens();
        let t = assign_types(&m).unwrap();
        assert_eq!(&t[..5], ["C_3", "C_2", "O_2", "C_1", "N_1"]);
        let m = parse("O=C=O").unwrap();
        assert_eq!(assign_types(&m).unwrap()[1], "C_1");
        let m = parse("c1ccccc1").unwrap();
        assert_eq!(assign_types(&m).unwrap()[0], "C_R");
    }

    /// Atoms on a lattice of 1.5 Angstrom, shifted by up to 0.3 Angstrom.
    fn random_geometry(n: usize, seed: u64) -> Vec<V3> {
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 0.6 - 0.3
        };
        (0..n)
            .map(|i| {
                let p = [(i % 3) as f64, ((i / 3) % 3) as f64, (i / 9) as f64];
                [
                    1.5 * p[0] + next(),
                    1.5 * p[1] + next(),
                    1.5 * p[2] + next(),
                ]
            })
            .collect()
    }

    #[test]
    fn gradient_matches_finite_differences() {
        for s in ["CC(=O)Nc1ccccc1", "C=CC=O", "CP(C)C", "CSSC", "C#CC(O)CN"] {
            let m = parse(s).unwrap().with_explicit_hydrogens();
            let ff = Uff::new(&m).unwrap();
            let x = random_geometry(m.atoms.len(), 7);
            let mut g = vec![[0.0; 3]; x.len()];
            ff.energy_gradient(&x, &mut g);
            let h = 1e-5;
            for i in 0..x.len() {
                for c in 0..3 {
                    let mut xp = x.clone();
                    let mut xm = x.clone();
                    xp[i][c] += h;
                    xm[i][c] -= h;
                    let fd = (ff.energy(&xp) - ff.energy(&xm)) / (2.0 * h);
                    let scale = 1.0 + fd.abs();
                    assert!(
                        (fd - g[i][c]).abs() < 1e-4 * scale,
                        "{s}: atom {i} {c}: {fd} vs {}",
                        g[i][c]
                    );
                }
            }
        }
    }
}
