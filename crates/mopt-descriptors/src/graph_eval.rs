//! The descriptors of the molecular graph by name ([`GraphCalculator`]): the constitutional
//! counts and sums ([`crate::constitutional`]), the topological indices
//! ([`crate::topological`]), the autocorrelations and BCUT of atomic properties
//! ([`crate::autocorrelation`], [`crate::properties`]), and the autocorrelations and BCUT of
//! per-atom values of a calculation (charges, Fukui functions; [`AtomicValues`]). What several
//! descriptors share (the hydrogen-filled and -depleted graphs, distances, paths, information
//! classes) is computed once per graph.
//!
//! Views: the counts and the autocorrelations take the hydrogen-filled graph; the topological
//! indices the largest connected part of the hydrogen-depleted graph (the information indices
//! the hydrogen-filled graph); BCUT the whole hydrogen-depleted graph. The autocorrelations and
//! BCUT of values of a calculation need every hydrogen as an atom of the graph (their values
//! belong to atoms).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::cell::OnceCell;

use crate::autocorrelation::{bcut, moran_geary, moreau_broto};
use crate::constitutional as con;
use crate::elements::ANGSTROM_TO_BOHR;
use crate::error::{DescriptorError, Result};
use crate::graph::{distances, HeavyGraph, MolGraph};
use crate::properties::{polarizability_au, Weight, HARTREE_PER_EV};
use crate::registry::{Class, Descriptor};
use crate::topological as top;

/// Values of a calculation for every atom of the graph.
#[derive(Debug, Clone, Copy, Default)]
pub struct AtomicValues<'a> {
    /// Mulliken charges.
    pub mulliken: Option<&'a [f64]>,
    /// Loewdin charges.
    pub loewdin: Option<&'a [f64]>,
    /// Condensed Fukui functions f+.
    pub fukui_plus: Option<&'a [f64]>,
    /// Condensed Fukui functions f-.
    pub fukui_minus: Option<&'a [f64]>,
}

/// The descriptors of one graph, with what they share computed once.
#[derive(Debug)]
pub struct GraphCalculator<'a> {
    graph: &'a MolGraph,
    full: OnceCell<MolGraph>,
    full_distances: OnceCell<Vec<Vec<u32>>>,
    heavy: OnceCell<HeavyGraph>,
    topology: OnceCell<top::Topology>,
    deltas_v: OnceCell<Result<Vec<f64>>>,
    paths: OnceCell<Result<top::PathStats>>,
    information: OnceCell<[[f64; 6]; 4]>,
}

impl<'a> GraphCalculator<'a> {
    /// The calculator of `graph` (checked).
    pub fn new(graph: &'a MolGraph) -> Result<Self> {
        graph.check()?;
        Ok(Self {
            graph,
            full: OnceCell::new(),
            full_distances: OnceCell::new(),
            heavy: OnceCell::new(),
            topology: OnceCell::new(),
            deltas_v: OnceCell::new(),
            paths: OnceCell::new(),
            information: OnceCell::new(),
        })
    }

    fn full(&self) -> &MolGraph {
        self.full
            .get_or_init(|| self.graph.with_explicit_hydrogens())
    }

    fn full_distances(&self) -> &Vec<Vec<u32>> {
        self.full_distances.get_or_init(|| {
            let adj: Vec<Vec<usize>> = self
                .full()
                .adjacency()
                .into_iter()
                .map(|l| l.into_iter().map(|(j, _)| j).collect())
                .collect();
            distances(&adj)
        })
    }

    fn heavy(&self) -> &HeavyGraph {
        self.heavy.get_or_init(|| self.graph.heavy())
    }

    fn topology(&self) -> Result<&top::Topology> {
        if self.heavy().is_empty() {
            return Err(DescriptorError::new(
                "the graph has no atoms other than hydrogen",
            ));
        }
        Ok(self
            .topology
            .get_or_init(|| top::Topology::new(self.heavy())))
    }

    fn deltas_v(&self) -> Result<&Vec<f64>> {
        let t = self.topology()?;
        self.deltas_v
            .get_or_init(|| top::valence_deltas(t))
            .as_ref()
            .map_err(Clone::clone)
    }

    fn paths(&self) -> Result<&top::PathStats> {
        let t = self.topology()?;
        let dv = self.deltas_v().ok().map(Vec::as_slice);
        self.paths
            .get_or_init(|| top::path_stats(t, dv))
            .as_ref()
            .map_err(Clone::clone)
    }

    fn information(&self) -> &[[f64; 6]; 4] {
        self.information
            .get_or_init(|| top::information_indices(self.full()))
    }

    /// The weights `w` of every atom of the hydrogen-filled graph.
    fn weights(&self, w: Weight) -> Result<Vec<f64>> {
        let z: Vec<u8> = self.full().atoms.iter().map(|a| a.z).collect();
        w.of_all(&z)
    }

    /// Values of a calculation for every atom (the graph must hold its hydrogens as atoms).
    fn values<'v>(&self, v: Option<&'v [f64]>, what: &str) -> Result<&'v [f64]> {
        let v = v.ok_or_else(|| DescriptorError::new(format!("the calculation gave no {what}")))?;
        if self.graph.atoms.iter().any(|a| a.hydrogens > 0) {
            return Err(DescriptorError::new(format!(
                "the {what} of a graph with implicit hydrogens"
            )));
        }
        if v.len() != self.graph.atoms.len() {
            return Err(DescriptorError::new(format!(
                "{} {what} for {} atoms",
                v.len(),
                self.graph.atoms.len()
            )));
        }
        Ok(v)
    }

    /// The per-atom values of BCUT: those of the heavy atoms with those of their hydrogens
    /// added.
    fn united(&self, v: &[f64]) -> Vec<f64> {
        let h = self.heavy();
        let adj = self.graph.adjacency();
        h.origin
            .iter()
            .map(|&i| {
                v[i] + adj[i]
                    .iter()
                    .filter(|&&(j, _)| self.graph.atoms[j].z == 1)
                    .map(|&(j, _)| v[j])
                    .sum::<f64>()
            })
            .collect()
    }

    /// The components of the descriptor `d` of the graph (in the unit of the registry), with
    /// the values `values` of a calculation for its electronic autocorrelations and BCUT.
    pub fn evaluate(&self, d: &Descriptor, values: &AtomicValues<'_>) -> Result<Vec<f64>> {
        let g = self.graph;
        let one = |x: f64| Ok(vec![x]);
        let count = |x: usize| Ok(vec![x as f64]);
        let sum = |w: Weight, mean: bool, factor: f64| -> Result<Vec<f64>> {
            let (s, n) = con::property_sum(g, w)?;
            let s = s * factor;
            Ok(vec![if mean { s / n as f64 } else { s }])
        };
        let volume = ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR;
        // Polarizabilities in atomic units directly (Weight::Polarizability is in Angstrom^3).
        let polarizability = |mean: bool| -> Result<Vec<f64>> {
            let mut s = 0.0;
            for a in &g.atoms {
                s += polarizability_au(a.z).ok_or_else(|| {
                    DescriptorError::new(format!(
                        "no polarizability for {}",
                        crate::elements::symbol(a.z)
                    ))
                })?;
                s += f64::from(a.hydrogens) * polarizability_au(1).unwrap_or(f64::NAN);
            }
            let n = con::atom_count(g) as f64;
            Ok(vec![if mean { s / n } else { s }])
        };
        let weight_of = |suffix: &str| -> Option<Weight> {
            Some(match suffix {
                "mass" => Weight::Mass,
                "volume" => Weight::Volume,
                "electronegativity" => Weight::Electronegativity,
                "polarizability" => Weight::Polarizability,
                _ => return None,
            })
        };
        let electronic = |suffix: &str| -> Result<Vec<f64>> {
            let v = match suffix {
                "mulliken" => self.values(values.mulliken, "Mulliken charges")?,
                "loewdin" => self.values(values.loewdin, "Loewdin charges")?,
                "fukui_plus" => self.values(values.fukui_plus, "Fukui functions f+")?,
                "fukui_minus" => self.values(values.fukui_minus, "Fukui functions f-")?,
                other => return Err(DescriptorError::new(format!("no values called {other}"))),
            };
            Ok(v.to_vec())
        };
        let autocorrelation = |kind: &str, w: Vec<f64>| -> Vec<f64> {
            let dist = self.full_distances();
            match kind {
                "ats" => moreau_broto(&w, dist),
                "moran" => moran_geary(&w, dist).0,
                _ => moran_geary(&w, dist).1,
            }
        };
        match d.class {
            Class::Autocorrelation | Class::ElectronicAutocorrelation => {
                let (kind, suffix) = d
                    .name
                    .split_once('_')
                    .ok_or_else(|| DescriptorError::new("no autocorrelation"))?;
                let w = match weight_of(suffix) {
                    Some(w) => self.weights(w)?,
                    None => electronic(suffix)?,
                };
                return Ok(autocorrelation(kind, w));
            }
            Class::Bcut | Class::ElectronicBcut => {
                let suffix = d.name.trim_start_matches("bcut_");
                let w = match weight_of(suffix) {
                    Some(w) => {
                        let z: Vec<u8> = self.heavy().atoms.iter().map(|a| a.z).collect();
                        w.of_all(&z)?
                    }
                    None => self.united(&electronic(suffix)?),
                };
                return Ok(bcut(self.heavy(), &w)?.to_vec());
            }
            _ => {}
        }
        match d.name {
            "atom_count" => count(con::atom_count(g)),
            "element_counts" => Ok(con::element_counts(g)),
            "heteroatom_count" => count(con::heteroatom_count(g)),
            "halogen_count" => count(con::halogen_count(g)),
            "bond_count" => count(con::bond_counts(g).0),
            "bond_order_counts" => Ok(con::bond_counts(g).1.to_vec()),
            "ring_size_counts" => Ok(con::ring_size_counts(g)),
            "heteroaromatic_ring_count" => count(con::heteroaromatic_ring_count(g)),
            "stereocentre_count" => count(con::stereocentre_count(g)),
            "monoisotopic_mass" => one(con::monoisotopic(g)?),
            "mean_atomic_mass" => sum(Weight::Mass, true, 1.0),
            "sum_vdw_volume" => sum(Weight::Volume, false, volume),
            "mean_vdw_volume" => sum(Weight::Volume, true, volume),
            "sum_electronegativity" => sum(Weight::Electronegativity, false, 1.0),
            "mean_electronegativity" => sum(Weight::Electronegativity, true, 1.0),
            "sum_polarizability" => polarizability(false),
            "mean_polarizability" => polarizability(true),
            "sum_ionization_energy" => sum(Weight::IonizationEnergy, false, HARTREE_PER_EV),
            "mean_ionization_energy" => sum(Weight::IonizationEnergy, true, HARTREE_PER_EV),
            "heavy_atom_count"
            | "molecular_weight"
            | "ring_count"
            | "aromatic_ring_count"
            | "fraction_sp3" => Err(DescriptorError::new(format!(
                "{} is computed by mopt-chem (mopt_chem::descriptors)",
                d.name
            ))),
            _ => self.topological(d),
        }
    }

    fn topological(&self, d: &Descriptor) -> Result<Vec<f64>> {
        let one = |x: f64| Ok(vec![x]);
        if d.name.ends_with("information") || d.name == "information_content" {
            let k = match d.name {
                "information_content" => 0,
                "structural_information" => 1,
                "complementary_information" => 2,
                _ => 3,
            };
            return Ok(self.information()[k].to_vec());
        }
        let t = self.topology()?;
        let degrees: Vec<f64> = t.degree.iter().map(|&x| x as f64).collect();
        match d.name {
            "wiener" => one(top::wiener(t)),
            "wiener_mean" => one(top::wiener_mean(t)),
            "balaban_j" => one(top::balaban_j(t)),
            "harary" => one(top::harary(t)),
            "zagreb_m1" => one(top::zagreb(t).0),
            "zagreb_m2" => one(top::zagreb(t).1),
            "chi" => Ok(top::connectivity(t, &degrees, self.paths()?.chi)),
            "chi_valence" => {
                let dv = self.deltas_v()?;
                Ok(top::connectivity(t, dv, self.paths()?.chi_v))
            }
            "kappa" | "kappa_alpha" | "kier_flexibility" => {
                let p = self.paths()?;
                let three = [p.counts[0], p.counts[1], p.counts[2]];
                if d.name == "kappa" {
                    return Ok(top::kappa(t.n(), three, 0.0).to_vec());
                }
                let k = top::kappa(t.n(), three, top::kier_alpha(t)?);
                if d.name == "kappa_alpha" {
                    Ok(k.to_vec())
                } else {
                    one(k[0] * k[1] / t.n() as f64)
                }
            }
            "topological_radius" => one(top::eccentricity_indices(t)[0]),
            "topological_diameter" => one(top::eccentricity_indices(t)[1]),
            "petitjean_index" => one(top::eccentricity_indices(t)[2]),
            "eccentric_connectivity" => one(top::eccentricity_indices(t)[3]),
            "schultz_mti" => one(top::schultz_mti(t)),
            "hosoya_z" => top::hosoya_z(t).map(|z| vec![z]).ok_or_else(|| {
                DescriptorError::new(format!(
                    "more than {} sets of atoms for Hosoya's Z",
                    top::HOSOYA_LIMIT
                ))
            }),
            "kirchhoff" => one(top::kirchhoff(t)?),
            "estrada_index" => one(top::estrada(t)?),
            "path_counts" => Ok(self.paths()?.counts.to_vec()),
            "total_path_count" => self.paths()?.total.map(|v| vec![v]).ok_or_else(|| {
                DescriptorError::new(format!("more than {} simple paths", top::PATH_LIMIT))
            }),
            "total_walk_count" => one(top::total_walk_count(t)),
            other => Err(DescriptorError::new(format!(
                "{other} is no descriptor of the graph"
            ))),
        }
    }
}

/// The components of the graph descriptor `d` of `graph` (one descriptor; for several use a
/// [`GraphCalculator`], which shares the work).
pub fn evaluate_graph(
    d: &Descriptor,
    graph: &MolGraph,
    values: &AtomicValues<'_>,
) -> Result<Vec<f64>> {
    GraphCalculator::new(graph)?.evaluate(d, values)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::graph::{BondKind, GraphAtom};
    use crate::registry::REGISTRY;

    /// Phenol with its hydrogens as atoms, numbered in two ways.
    fn phenol(order: &[usize]) -> MolGraph {
        let mut atoms = Vec::new();
        let mut bonds = Vec::new();
        for k in 0..6 {
            atoms.push(GraphAtom {
                aromatic: true,
                ..GraphAtom::new(6)
            });
            bonds.push((k, (k + 1) % 6, BondKind::Aromatic));
        }
        atoms.push(GraphAtom::new(8));
        bonds.push((0, 6, BondKind::Single));
        for k in 1..6 {
            atoms.push(GraphAtom::new(1));
            bonds.push((k, 6 + k, BondKind::Single));
        }
        atoms.push(GraphAtom::new(1));
        bonds.push((6, 12, BondKind::Single));
        // Renumber: new index of old atom i is order[i].
        let mut renumbered = vec![GraphAtom::new(0); atoms.len()];
        for (i, a) in atoms.iter().enumerate() {
            renumbered[order[i]] = *a;
        }
        MolGraph {
            atoms: renumbered,
            bonds: bonds
                .iter()
                .map(|&(a, b, k)| (order[a], order[b], k))
                .collect(),
            rings: vec![(0..6).map(|k| order[k]).collect()],
            aromatic_double_bonds: Some(3),
        }
    }

    /// Every descriptor of the graph computes on phenol, and none changes when the atoms are
    /// numbered otherwise (charges renumbered with them).
    #[test]
    fn every_graph_descriptor_is_invariant_under_renumbering() {
        let identity: Vec<usize> = (0..13).collect();
        let shuffled: Vec<usize> = vec![7, 3, 11, 0, 12, 5, 9, 1, 10, 2, 6, 4, 8];
        let charges: Vec<f64> = (0..13).map(|k| 0.1 * (k as f64 - 6.0)).collect();
        let mut moved = vec![0.0; 13];
        for (i, &q) in charges.iter().enumerate() {
            moved[shuffled[i]] = q;
        }
        let (a, b) = (phenol(&identity), phenol(&shuffled));
        let (ca, cb) = (
            GraphCalculator::new(&a).unwrap(),
            GraphCalculator::new(&b).unwrap(),
        );
        let va = AtomicValues {
            mulliken: Some(&charges),
            loewdin: Some(&charges),
            fukui_plus: Some(&charges),
            fukui_minus: Some(&charges),
        };
        let vb = AtomicValues {
            mulliken: Some(&moved),
            loewdin: Some(&moved),
            fukui_plus: Some(&moved),
            fukui_minus: Some(&moved),
        };
        let mut count = 0;
        for d in REGISTRY.iter().filter(|d| {
            d.class.graph()
                || matches!(
                    d.class,
                    Class::ElectronicAutocorrelation | Class::ElectronicBcut
                )
        }) {
            if d.source.contains("mopt-chem") || d.name == "fraction_sp3" {
                assert!(ca.evaluate(d, &va).is_err());
                continue;
            }
            let x = ca
                .evaluate(d, &va)
                .unwrap_or_else(|e| panic!("{}: {e}", d.name));
            let y = cb.evaluate(d, &vb).unwrap();
            assert_eq!(x.len(), d.components.len(), "{}", d.name);
            for (p, q) in x.iter().zip(&y) {
                assert!(
                    (p.is_nan() && q.is_nan()) || (p - q).abs() <= 1e-9 * (1.0 + p.abs()),
                    "{}: {p} {q}",
                    d.name
                );
            }
            count += x.len();
        }
        assert!(count >= 300, "{count}");
        // Phenol: 13 atoms, 13 bonds, one heteroatom, no stereocentre.
        let v = |name: &str| {
            ca.evaluate(crate::registry::find(name).unwrap(), &va)
                .unwrap()
        };
        assert_eq!(v("atom_count"), vec![13.0]);
        assert_eq!(v("bond_count"), vec![13.0]);
        assert_eq!(v("bond_order_counts"), vec![7.0, 0.0, 0.0, 6.0]);
        assert_eq!(v("heteroatom_count"), vec![1.0]);
        assert_eq!(v("stereocentre_count"), vec![0.0]);
        assert_eq!(v("heteroaromatic_ring_count"), vec![0.0]);
        // The heavy-atom graph of phenol: 7 atoms, Wiener 42 (the ring 27 plus O: 1+2+2+3+3+4).
        assert_eq!(v("wiener"), vec![42.0]);
        // Lag 0 of the autocorrelation of the charges is the sum of their squares.
        let squares: f64 = charges.iter().map(|q| q * q).sum();
        assert!((v("ats_mulliken")[0] - squares).abs() < 1e-12);
        // A graph with implicit hydrogens cannot take charges of a calculation.
        let mut implicit = a.clone();
        implicit.atoms[0].hydrogens = 1;
        let ci = GraphCalculator::new(&implicit).unwrap();
        assert!(ci
            .evaluate(crate::registry::find("ats_mulliken").unwrap(), &va)
            .is_err());
    }
}
