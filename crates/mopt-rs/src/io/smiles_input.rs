//! Structures from SMILES and from the graphs of the chemistry layer ([`crate::chem`]): the
//! string parsed, built in 3D and relaxed with UFF, as a [`MolecularSystem`] (charge from the
//! formal charges, multiplicity 1 or 2 from the number of electrons).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::chem::{build, smiles, Molecule};
use crate::domain::quantity::{positions, Angstrom};
use crate::domain::{Element, MolecularSystem, SpinCharge};
use crate::error::{MoptError, MoptResult};

/// The structure of a molecular graph (hydrogens as atoms) at `coords` (Angstrom), with the
/// total formal charge and the lowest multiplicity (1 for an even number of electrons, else 2).
pub fn system_from_graph(mol: &Molecule, coords: &[[f64; 3]]) -> MoptResult<MolecularSystem> {
    if mol.atoms.len() != coords.len() {
        return Err(MoptError::parse(format!(
            "{} atoms and {} positions",
            mol.atoms.len(),
            coords.len()
        )));
    }
    if let Some(a) = mol.atoms.iter().find(|a| a.z == 0 || a.hydrogens > 0) {
        return Err(MoptError::parse(format!(
            "atom {} is a wildcard or has hydrogens that are not atoms",
            a.symbol()
        )));
    }
    let elements = mol
        .atoms
        .iter()
        .map(|a| Element::from_atomic_number(a.z))
        .collect::<MoptResult<Vec<_>>>()?;
    let charge = i64::from(mol.total_charge());
    let electrons: i64 = mol.atoms.iter().map(|a| i64::from(a.z)).sum::<i64>() - charge;
    let multiplicity = if electrons.rem_euclid(2) == 0 { 1 } else { 2 };
    MolecularSystem::new(
        elements,
        &positions::<Angstrom>(coords),
        SpinCharge::checked(charge, multiplicity)?,
        None,
    )
}

/// The structure of a SMILES string: parsed, built from `seed` and relaxed with UFF.
pub fn system_from_smiles(text: &str, seed: u64) -> MoptResult<MolecularSystem> {
    let mol = smiles::parse(text).map_err(|e| MoptError::parse(e.to_string()))?;
    let (full, coords) = build::embed(&mol, seed).map_err(|e| MoptError::parse(e.to_string()))?;
    let mut system = system_from_graph(&full, &coords)?;
    system.comment = text.trim().to_string();
    Ok(system)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn ethanol_and_a_radical() {
        let s = system_from_smiles("CCO", 0).unwrap();
        assert_eq!(s.n_atoms(), 9);
        assert_eq!(s.spin_charge.multiplicity, 1);
        let r = system_from_smiles("[CH3]", 0).unwrap();
        assert_eq!(r.spin_charge.multiplicity, 2);
        let c = system_from_smiles("CC(=O)[O-]", 0).unwrap();
        assert_eq!(c.spin_charge.charge, -1);
        assert!(system_from_smiles("C1CC", 0).is_err());
    }
}
