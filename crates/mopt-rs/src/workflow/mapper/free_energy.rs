//! The Gibbs free energies of the nodes of a network from the wavenumbers they keep: every
//! minimum and transition state of a structure whose vibrations are known (the check of a
//! minimum, the Hessian at the start of an IRC), every crossing point whose vibrations within
//! the seam are known (its check to second order, `crossing_free_energy`, 2.4.1), and every
//! dissociation channel whose fragments all have theirs (the sum of the fragments), at the
//! temperature and pressure of the run.
//!
//! The free energy is that of [`crate::kinetics::rate::tst::Tst::gibbs`], the same as the
//! kinetics of `rate_theory=tst` and `freqmain`: the ideal gas at the pressure of the run (or
//! a solution at a concentration), rigid rotors with the rotational symmetry number of the
//! point group, harmonic oscillators with Grimme's quasi-harmonic treatment below 100 cm^-1;
//! the imaginary mode of a saddle point does not enter. A node without wavenumbers keeps
//! `free_energy = None` and is counted by its electronic energy, which [`basis`] says.
//!
//! **Crossing points.** In non-adiabatic transition state theory the bottleneck of a step
//! through a minimum-energy crossing point is the seam: the rate is the flux through the
//! crossing point weighted by the probability of the hop, with the density of states of the
//! `3N - 7` degrees of freedom within the seam in the place of that of a transition state
//! (Lorquet, Leyh-Nihant, J. Phys. Chem. 1988, 92, 4778; Harvey, Aschi, Phys. Chem. Chem. Phys.
//! 1999, 1, 5555; Harvey, Phys. Chem. Chem. Phys. 2007, 9, 331; the frequencies of the crossing
//! point from the Hessian projected out of the difference gradient and the rigid motions as in
//! Lykhin, Varganov, Phys. Chem. Chem. Phys. 2020, 22, 5500, eq. 4). The free energy of a
//! crossing point is therefore that of a transition state: its energy (the mean of the two
//! states, which are equal there) with the thermal terms of its vibrations within the seam
//! ([`crate::vib::seam_analysis`], the hopping direction removed like the imaginary mode of a
//! transition state) and of its rotations and translations. The probability of the hop is not
//! part of it: it is a factor of the flux in the kinetics (1 by default, the adiabatic limit;
//! `landau_zener`, `zhu_nakamura`, [`crate::kinetics::rate`]).
//!
//! The electronic degeneracy of a crossing point is [`crossing_degeneracy`]: the number of
//! spin channels in which its two states are coupled, `min(2 S_1 + 1, 2 S_2 + 1)`. The
//! spin-orbit operator couples each of the `2 S + 1` components of the state of the lower spin
//! with one combination of the components of the other (a singlet with one combination of the
//! three components of a triplet); the other components of the higher spin cross the seam
//! without a coupling and carry no flux from one state to the other. It is the electronic
//! degeneracy factor of rate theory, the electronic states of the bottleneck that join the
//! reactant to the product over the electronic partition function of the reactant (Truhlar,
//! J. Chem. Phys. 1972, 56, 3189; Muckerman, Newton, J. Chem. Phys. 1972, 56, 3191). With the
//! minima at their own degeneracies `2 S + 1` both directions of a step keep detailed balance,
//! and the probability of a hop is that of one channel: the coupling of `landau_zener` is that
//! of the channel (for a singlet and a triplet the root of the sum of the squares of the
//! couplings to the three components), so that no spin factor is counted twice. A conical
//! intersection of two states of one spin has the degeneracy `2 S + 1` of that spin (every
//! component crosses on its own).
//!
//! **Conical intersections.** The curvature of the coupling within the seam is not known
//! ([`crate::vib::seam_analysis`]): the vibrations within the seam of a branching plane of two
//! directions, and the free energy from them, are an estimate. The node says so
//! (`frequencies_estimate`, [`is_estimate`]; `free_estimate` in [`basis`]).
//!
//! MultiOptPy: no counterpart (its mapper leaves the free energy of the nodes empty).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use super::network::{ElectronicState, Network, Node, NodeKind};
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
    /// Whether the crossing points get free energies from their vibrations within the seam
    /// (`crossing_free_energy`, on by default from 2.4.1).
    pub crossings: bool,
}

impl FreeEnergyConditions {
    /// The standard state of the gas at 1 atm and `temperature`, crossing points included.
    pub fn at(temperature: f64) -> Self {
        Self {
            temperature,
            pressure: 101_325.0,
            concentration: None,
            crossings: true,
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

/// The electronic degeneracy of a crossing point of `states`: the number of spin channels in
/// which the two states are coupled, the smaller of their multiplicities (the module header
/// gives the reasons). The kinetics takes the same for the bottleneck of the crossing edge.
pub fn crossing_degeneracy(states: &[ElectronicState; 2]) -> u32 {
    states[0].multiplicity.min(states[1].multiplicity).max(1)
}

/// The free energy of `node` of `network`, where its vibrations (or those of all its
/// fragments) are known; `None` otherwise. A crossing point has one from its vibrations
/// within the seam where `at` takes crossing points.
pub fn node_gibbs(network: &Network, node: &Node, at: &FreeEnergyConditions) -> Option<f64> {
    match &node.kind {
        NodeKind::Minimum | NodeKind::TransitionState => {
            let sys = node.system.structure()?;
            let w = wavenumbers(sys, &node.frequencies)?;
            gibbs(sys, w, node.energy, node.state.multiplicity, at).ok()
        }
        // The vibrations within the seam that its check found; none without the check.
        NodeKind::Crossing { states, .. } if at.crossings => {
            let sys = node.system.structure()?;
            let w = node.frequencies.as_deref()?;
            gibbs(sys, w, node.energy, crossing_degeneracy(states), at).ok()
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

/// The entropy (Hartree/K) of `node` in the free energy that [`node_gibbs`] gives it, at the
/// conditions `at`: with it the free energy at another temperature follows from
/// `G(T) = G(T0) - (T - T0) S`, the enthalpy `H = G(T0) + T0 S` and the entropy taken as they are
/// at `T0` (their heat capacity is left out). `None` where the free energy kept in the node is not
/// the one of these conditions.
pub fn node_entropy(network: &Network, node: &Node, at: &FreeEnergyConditions) -> Option<f64> {
    let tst = Tst::new(QrrhoSettings::default());
    let one = |system: &MolecularSystem, w: &[f64], energy: f64, multiplicity: u32| {
        let t = tst
            .thermochemistry(system, w, energy, multiplicity, None, &at.conditions())
            .ok()?;
        Some((t.gibbs.total, t.entropy.total))
    };
    let (gibbs, entropy) = match &node.kind {
        NodeKind::Minimum | NodeKind::TransitionState => {
            let sys = node.system.structure()?;
            let w = wavenumbers(sys, &node.frequencies)?;
            one(sys, w, node.energy, node.state.multiplicity)?
        }
        NodeKind::Crossing { states, .. } => {
            let w = node.frequencies.as_deref()?;
            one(
                node.system.structure()?,
                w,
                node.energy,
                crossing_degeneracy(states),
            )?
        }
        NodeKind::Dissociated if !node.parts.is_empty() => {
            let mut sum = (0.0, 0.0);
            for part in &node.parts {
                let f = network.fragments.get(part.fragment)?;
                let w = wavenumbers(&f.system, &f.frequencies)?;
                let (g, s) = one(&f.system, w, f.energy, f.multiplicity)?;
                sum = (sum.0 + g, sum.1 + s);
            }
            sum
        }
        _ => return None,
    };
    // The conditions of an older run may not be known: its free energies say whether they are
    // these.
    ((node.free_energy? - gibbs).abs() < 1e-7).then_some(entropy)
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

/// Whether the free energy of `node` is an estimate: that of a conical intersection from its
/// vibrations within the seam, whose coupling curvature is left out.
pub fn is_estimate(node: &Node) -> bool {
    node.free_energy.is_some() && node.frequencies_estimate
}

/// What a node is counted by: `free` (its Gibbs free energy), `free_estimate` (a free energy
/// that is an estimate, [`is_estimate`]) or `electronic` (its energy, where no vibrations gave
/// a free energy).
pub fn basis(node: &Node) -> &'static str {
    if is_estimate(node) {
        "free_estimate"
    } else if node.free_energy.is_some() {
        "free"
    } else {
        "electronic"
    }
}

/// The minima, transition states and dissociation channels of `network` that are counted by
/// their electronic energy (no vibrations), and with `crossings` (`crossing_free_energy`) the
/// crossing points as well, by label, for the warning of a run whose other nodes have free
/// energies.
pub fn electronic_only(network: &Network, crossings: bool) -> Vec<String> {
    let any_free = network.nodes.iter().any(|n| n.free_energy.is_some());
    if !any_free {
        return Vec::new();
    }
    network
        .nodes
        .iter()
        .filter(|n| {
            let counted = match n.kind {
                NodeKind::Minimum | NodeKind::TransitionState | NodeKind::Dissociated => true,
                NodeKind::Crossing { .. } => crossings,
                NodeKind::HigherSaddle { .. } => false,
            };
            counted && n.free_energy.is_none()
        })
        .map(Node::label)
        .collect()
}

/// The crossing points of `network` with free energies from their vibrations within the seam,
/// by label, and those of them whose free energy is an estimate (conical intersections), for
/// the log of a run.
pub fn crossing_free_energies(network: &Network) -> (Vec<String>, Vec<String>) {
    let with: Vec<&Node> = network
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::Crossing { .. }) && n.free_energy.is_some())
        .collect();
    (
        with.iter().map(|n| n.label()).collect(),
        with.iter()
            .filter(|n| is_estimate(n))
            .map(|n| n.label())
            .collect(),
    )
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
    fn the_entropy_carries_a_free_energy_to_another_temperature() {
        use super::super::network::{ElectronicState, Level, Origin};
        let w = vec![1600.0, 3650.0, 3750.0];
        let sys = water();
        let room = FreeEnergyConditions::at(298.15);
        let state = ElectronicState::of(&sys, 0);
        let mut node = Node::new(
            NodeKind::Minimum,
            Level::Exploration,
            sys.clone().into(),
            -76.0,
            state,
            Origin::default(),
        );
        node.frequencies = Some(w.clone());
        node.free_energy = gibbs(&sys, &w, -76.0, 1, &room).ok();
        let network = Network::new(sys.elements.to_vec());
        let s = node_entropy(&network, &node, &room).unwrap();
        // The entropy of steam at 298.15 K is 45.1 cal/(mol K).
        let cal = s * crate::domain::Units::HARTREE_TO_KCAL_MOL * 1000.0;
        assert!((cal - 45.1).abs() < 0.5, "{cal}");
        // Against the free energy computed at the other temperature: what is left out is
        // Cp (T - T0)^2 / 2 T0, about 0.03 kcal/mol for 50 K.
        let line = node.free_energy.unwrap() - 50.0 * s;
        let exact = gibbs(&sys, &w, -76.0, 1, &FreeEnergyConditions::at(348.15)).unwrap();
        let off = (line - exact) * crate::domain::Units::HARTREE_TO_KCAL_MOL;
        assert!(off > 0.0 && off < 0.05, "{off}");
        // A free energy of other conditions has no entropy here.
        assert!(node_entropy(&network, &node, &FreeEnergyConditions::at(300.0)).is_none());
        node.free_energy = None;
        assert!(node_entropy(&network, &node, &room).is_none());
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

    fn state(multiplicity: u32, excited_state: usize) -> ElectronicState {
        ElectronicState {
            charge: 0,
            multiplicity,
            excited_state,
        }
    }

    /// A network with one crossing point of the states `states` at the structure of water,
    /// with the vibrations within the seam `seam` (two: `3N - 7`).
    fn crossing(
        states: [ElectronicState; 2],
        seam: Option<Vec<f64>>,
        estimate: bool,
    ) -> (Network, usize) {
        let sys = water();
        let mut network = Network::new(sys.elements.clone());
        let kind = if states[0].multiplicity == states[1].multiplicity {
            super::super::network::CrossingKind::Meci
        } else {
            super::super::network::CrossingKind::Mecp
        };
        let mut node = Node::new(
            NodeKind::Crossing {
                kind,
                states,
                order: 0,
            },
            super::super::network::Level::Exploration,
            sys.into(),
            -76.0,
            states[0],
            super::super::network::Origin::default(),
        );
        node.frequencies = seam;
        node.frequencies_estimate = estimate;
        let id = network.add_node(node).unwrap();
        (network, id)
    }

    #[test]
    fn a_crossing_point_has_the_free_energy_of_its_vibrations_within_the_seam() {
        use crate::vib::{
            point_group, thermochemistry, NormalModes, QuasiHarmonic, ThermoSettings,
        };
        let room = FreeEnergyConditions::at(298.15);
        let kt = crate::domain::Units::BOLTZMANN_HARTREE_PER_K * 298.15;
        let seam = vec![1500.0, 3600.0];
        // A crossing of a singlet and a triplet: the free energy of its vibrations within the
        // seam with one spin channel, as freqmain computes the thermochemistry of those modes
        // (Grimme's quasi-RRHO, the symmetry number of the point group, multiplicity 1).
        let (mut net, id) = crossing([state(1, 0), state(3, 0)], Some(seam.clone()), false);
        let g = node_gibbs(&net, &net.nodes[id], &room).unwrap();
        let sys = water();
        let modes = NormalModes {
            wavenumbers: seam.clone(),
            curvatures: Vec::new(),
            displacements: Vec::new(),
            reduced_masses: Vec::new(),
            force_constants: Vec::new(),
            temperatures: Vec::new(),
        };
        let settings = ThermoSettings {
            temperature: 298.15,
            pressure: 101_325.0,
            quasi_harmonic: QuasiHarmonic::Grimme,
            cutoff: 100.0,
            symmetry_number: point_group(&sys, 1e-2).symmetry_number,
            multiplicity: 1,
            ..ThermoSettings::default()
        };
        let freq = thermochemistry(&sys, &modes, -76.0, &settings).unwrap();
        assert!(
            (g - freq.gibbs.total).abs() < 1e-12,
            "{g} {}",
            freq.gibbs.total
        );
        // The triplet minimum of the same modes lies k T ln 3 lower: its three components
        // against the one channel of the crossing.
        let triplet = gibbs(&sys, &seam, -76.0, 3, &room).unwrap();
        assert!((g - triplet - kt * 3f64.ln()).abs() < 1e-12);
        // The order of the states does not matter; a doublet and a quartet have two channels,
        // a conical intersection of two triplets three.
        for (states, degeneracy) in [
            ([state(3, 0), state(1, 0)], 1u32),
            ([state(2, 0), state(4, 0)], 2),
            ([state(4, 0), state(2, 0)], 2),
            ([state(3, 0), state(3, 1)], 3),
        ] {
            assert_eq!(crossing_degeneracy(&states), degeneracy);
            let (other, k) = crossing(states, Some(seam.clone()), false);
            let found = node_gibbs(&other, &other.nodes[k], &room).unwrap();
            assert!(
                (g - found - kt * f64::from(degeneracy).ln()).abs() < 1e-12,
                "{states:?}"
            );
        }
        // Filled into the node; the electronic energy where the check gave no vibrations, and
        // where crossing points are left out (crossing_free_energy=off).
        assert_eq!(fill(&mut net, &room), 1);
        assert_eq!(net.nodes[id].free_energy, Some(g));
        assert_eq!(basis(&net.nodes[id]), "free");
        assert!(!is_estimate(&net.nodes[id]));
        let off = FreeEnergyConditions {
            crossings: false,
            ..room
        };
        let (mut bare, k) = crossing([state(1, 0), state(3, 0)], Some(seam.clone()), false);
        assert_eq!(node_gibbs(&bare, &bare.nodes[k], &off), None);
        assert_eq!(fill(&mut bare, &off), 0);
        let (unchecked, k) = crossing([state(1, 0), state(3, 0)], None, false);
        assert_eq!(node_gibbs(&unchecked, &unchecked.nodes[k], &room), None);
        // A conical intersection: an estimate, which the node and nodes.csv say.
        let (mut cone, k) = crossing([state(1, 0), state(1, 1)], Some(seam.clone()), true);
        assert_eq!(fill(&mut cone, &room), 1);
        assert!(is_estimate(&cone.nodes[k]));
        assert_eq!(basis(&cone.nodes[k]), "free_estimate");
        let (labels, estimates) = crossing_free_energies(&cone);
        assert_eq!(
            (labels, estimates),
            (vec!["MECI0".to_string()], vec!["MECI0".to_string()])
        );
    }

    #[test]
    fn crossing_points_without_free_energies_are_listed_where_they_should_have_one() {
        let (mut net, _) = crossing([state(1, 0), state(3, 0)], None, false);
        // Nothing has a free energy: no list.
        assert!(electronic_only(&net, true).is_empty());
        let mut minimum = Node::new(
            NodeKind::Minimum,
            super::super::network::Level::Exploration,
            water().into(),
            -76.1,
            state(1, 0),
            super::super::network::Origin::default(),
        );
        minimum.frequencies = Some(vec![1600.0, 3650.0, 3750.0]);
        net.add_node(minimum).unwrap();
        assert_eq!(fill(&mut net, &FreeEnergyConditions::at(298.15)), 1);
        assert_eq!(electronic_only(&net, true), ["MECP0"]);
        assert!(electronic_only(&net, false).is_empty());
    }
}
