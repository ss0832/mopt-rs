//! The Gibbs free energies of the nodes of a network from the wavenumbers they keep: every
//! minimum and transition state of a structure whose vibrations are known (the check of a
//! minimum, the Hessian at the start of an IRC), and every dissociation channel whose fragments
//! all have theirs (the sum of the fragments), at the temperature and pressure of the run.
//!
//! The free energy is that of [`crate::kinetics::rate::tst::Tst::gibbs`], the same as the
//! kinetics of `rate_theory=tst` and `freqmain`: the ideal gas at the pressure of the run (or
//! a solution at a concentration), rigid rotors with the rotational symmetry number of the
//! point group, harmonic oscillators with Grimme's quasi-harmonic treatment below 100 cm^-1;
//! the imaginary mode of a saddle point does not enter. A node without wavenumbers keeps
//! `free_energy = None` and is counted by its electronic energy, which [`basis`] says.
//!
//! MultiOptPy: no counterpart (its mapper leaves the free energy of the nodes empty).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use super::network::{Network, Node, NodeKind};
use crate::domain::MolecularSystem;
use crate::error::MoptResult;
use crate::kinetics::conditions::Conditions;
use crate::kinetics::rate::tst::{QrrhoSettings, Tst};

/// The conditions of the free energies of a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeEnergyConditions {
    /// Temperature (K): `temperature_K` of the run.
    pub temperature: f64,
    /// Pressure of the standard state of the gas (Pa): `pressure_Pa`, 101325.
    pub pressure: f64,
    /// Concentration of the standard state of a solution (mol/L) instead of the gas:
    /// `concentration_molL`.
    pub concentration: Option<f64>,
}

impl FreeEnergyConditions {
    /// The standard state of the gas at 1 atm and `temperature`.
    pub fn at(temperature: f64) -> Self {
        Self {
            temperature,
            pressure: 101_325.0,
            concentration: None,
        }
    }

    fn conditions(&self) -> Conditions {
        Conditions {
            temperature: self.temperature,
            pressure: self.pressure,
            concentration: self.concentration,
            ..Conditions::default()
        }
    }
}

/// The free energy (Hartree) of `system` with the electronic energy `energy`, the
/// wavenumbers `frequencies` (cm^-1; imaginary ones negative) and the spin multiplicity.
pub fn gibbs(
    system: &MolecularSystem,
    frequencies: &[f64],
    energy: f64,
    multiplicity: u32,
    at: &FreeEnergyConditions,
) -> MoptResult<f64> {
    Tst::new(QrrhoSettings::default()).gibbs(
        system,
        frequencies,
        energy,
        multiplicity,
        None,
        &at.conditions(),
    )
}

/// The wavenumbers of a structure, where they are known: those kept, or none for a single
/// atom (which has no vibrations).
fn wavenumbers<'a>(system: &MolecularSystem, kept: &'a Option<Vec<f64>>) -> Option<&'a [f64]> {
    match kept {
        Some(w) => Some(w.as_slice()),
        None if system.n_atoms() == 1 => Some(&[]),
        None => None,
    }
}

/// The free energy of `node` of `network`, where its vibrations (or those of all its
/// fragments) are known; `None` otherwise.
pub fn node_gibbs(network: &Network, node: &Node, at: &FreeEnergyConditions) -> Option<f64> {
    match &node.kind {
        NodeKind::Minimum | NodeKind::TransitionState => {
            let sys = node.system.structure()?;
            let w = wavenumbers(sys, &node.frequencies)?;
            gibbs(sys, w, node.energy, node.state.multiplicity, at).ok()
        }
        NodeKind::Dissociated if !node.parts.is_empty() => {
            let mut sum = 0.0;
            for part in &node.parts {
                let f = network.fragments.get(part.fragment)?;
                let w = wavenumbers(&f.system, &f.frequencies)?;
                sum += gibbs(&f.system, w, f.energy, f.multiplicity, at).ok()?;
            }
            Some(sum)
        }
        _ => None,
    }
}

/// Fill the free energy of every node of `network` that has none and whose vibrations are
/// known; the number of nodes filled.
pub fn fill(network: &mut Network, at: &FreeEnergyConditions) -> usize {
    let found: Vec<(usize, f64)> = network
        .nodes
        .iter()
        .filter(|n| n.free_energy.is_none())
        .filter_map(|n| node_gibbs(network, n, at).map(|g| (n.id, g)))
        .collect();
    for &(id, g) in &found {
        if let Some(n) = network.nodes.get_mut(id) {
            n.free_energy = Some(g);
        }
    }
    found.len()
}

/// What a node is counted by: `free` (its Gibbs free energy) or `electronic` (its energy, where
/// no vibrations gave a free energy).
pub fn basis(node: &Node) -> &'static str {
    if node.free_energy.is_some() {
        "free"
    } else {
        "electronic"
    }
}

/// The minima and transition states of `network` that are counted by their electronic energy
/// (no vibrations), by label, for the warning of a run whose other nodes have free energies.
pub fn electronic_only(network: &Network) -> Vec<String> {
    let any_free = network.nodes.iter().any(|n| n.free_energy.is_some());
    if !any_free {
        return Vec::new();
    }
    network
        .nodes
        .iter()
        .filter(|n| {
            matches!(
                n.kind,
                NodeKind::Minimum | NodeKind::TransitionState | NodeKind::Dissociated
            ) && n.free_energy.is_none()
        })
        .map(Node::label)
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::{positions, Angstrom, Element, SpinCharge};

    fn water() -> MolecularSystem {
        MolecularSystem::new(
            vec![
                Element::parse_token("O").unwrap(),
                Element::parse_token("H").unwrap(),
                Element::parse_token("H").unwrap(),
            ],
            &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [0.957, 0.0, 0.0], [-0.240, 0.927, 0.0]]),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    }

    #[test]
    fn the_free_energy_depends_on_temperature_and_pressure() {
        let w = [1600.0, 3650.0, 3750.0];
        let room = FreeEnergyConditions::at(298.15);
        let g = gibbs(&water(), &w, -76.0, 1, &room).unwrap();
        // The zero-point energy (about 0.02 Hartree) less T S: G lies above E by about 0.004.
        assert!(g > -76.0 && g < -75.98, "{g}");
        let hot = gibbs(&water(), &w, -76.0, 1, &FreeEnergyConditions::at(500.0)).unwrap();
        assert!(hot < g, "{hot} {g}");
        // Ten times the pressure: the translational entropy falls by k ln 10, G rises by
        // k T ln 10.
        let dense = FreeEnergyConditions {
            pressure: 1_013_250.0,
            ..room
        };
        let g10 = gibbs(&water(), &w, -76.0, 1, &dense).unwrap();
        let expected = crate::domain::Units::BOLTZMANN_HARTREE_PER_K * 298.15 * 10f64.ln();
        assert!((g10 - g - expected).abs() < 1e-9, "{} {expected}", g10 - g);
        // An imaginary mode does not enter.
        let ts = gibbs(&water(), &[-900.0, 3650.0, 3750.0], -76.0, 1, &room).unwrap();
        let two = gibbs(&water(), &[3650.0, 3750.0], -76.0, 1, &room).unwrap();
        assert!((ts - two).abs() < 1e-12);
    }
}
