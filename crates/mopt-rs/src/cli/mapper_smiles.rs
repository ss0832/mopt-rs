//! The input structures of a run of the mapper given as SMILES (`-smiles`, `smiles` of
//! `mapper_settings`): each string built in 3D and relaxed with UFF
//! ([`crate::io::smiles_input`]), its atoms put in the order of the elements of the first
//! input, and written as a structure file that the run reads as any other input (minimized on
//! the surface of the run before it is explored). The molecules of one structure stand in one
//! string, joined by `.`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::domain::{AtomId, Element, MolecularSystem};
use crate::error::{MoptError, MoptResult};

/// The name of the structure file of the `k`-th SMILES (from 1) in the run directory.
pub fn file_name(k: usize) -> String {
    format!("smiles_{k}.xyz")
}

/// One input given as SMILES.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmilesInput {
    /// The string as given (trimmed).
    pub text: String,
    /// The formula of the structure ([`formula`]).
    pub formula: String,
    /// The charge of its formal charges.
    pub charge: i32,
    /// Its multiplicity (1 or 2 by the number of electrons).
    pub multiplicity: u32,
    /// The structure file written for it: in a scratch directory of its own, copied to the run
    /// directory as [`file_name`] when the run starts.
    pub file: PathBuf,
}

/// The structures of `smiles`, the `k`-th (from 0) built from the seed `seed + k`, with the
/// atoms in the order of the elements `reference` (those of the first input file), or of the
/// first string where there is no input file. Each is written with its charge (the formal
/// charges) and multiplicity (1 or 2 by the number of electrons) as the line
/// `charge multiplicity` of the file.
pub fn build(
    smiles: &[String],
    seed: u64,
    reference: Option<&[Element]>,
) -> MoptResult<Vec<SmilesInput>> {
    if smiles.is_empty() {
        return Ok(Vec::new());
    }
    let dir = scratch_dir()?;
    let mut order: Option<Vec<Element>> = reference.map(<[Element]>::to_vec);
    let mut out = Vec::with_capacity(smiles.len());
    for (k, given) in smiles.iter().enumerate() {
        let text = given.trim();
        let what = || format!("run_mapper: the SMILES '{text}'");
        if text.is_empty() {
            return Err(MoptError::parse("run_mapper: an empty SMILES"));
        }
        let built = crate::io::smiles_input::system_from_smiles(text, seed.wrapping_add(k as u64))
            .map_err(|e| e.context(what()))?;
        let mut system = match &order {
            Some(elements) => in_order(&built, elements).map_err(|e| e.context(what()))?,
            None => built,
        };
        if order.is_none() {
            order = Some(system.elements.clone());
        }
        system.comment = format!(
            "{} {}",
            system.spin_charge.charge, system.spin_charge.multiplicity
        );
        let file = dir.join(file_name(k + 1));
        crate::io::xyz::write_xyz_file(&file, &system, None)?;
        out.push(SmilesInput {
            text: text.to_string(),
            formula: formula(&system.elements),
            charge: system.spin_charge.charge,
            multiplicity: system.spin_charge.multiplicity,
            file,
        });
    }
    Ok(out)
}

/// `system` with its atoms in the order of the elements `order`: the k-th atom of an element
/// goes to the place of the k-th atom of that element in `order`. An error where the atoms
/// differ.
pub fn in_order(system: &MolecularSystem, order: &[Element]) -> MoptResult<MolecularSystem> {
    if system.elements == order {
        return Ok(system.clone());
    }
    let n = system.n_atoms();
    let mut used = vec![false; n];
    let mut atoms = Vec::with_capacity(order.len());
    if n == order.len() {
        for element in order {
            match (0..n).find(|&i| !used[i] && system.elements[i] == *element) {
                Some(i) => {
                    used[i] = true;
                    atoms.push(AtomId::new(i));
                }
                None => break,
            }
        }
    }
    if atoms.len() != order.len() || n != order.len() {
        return Err(MoptError::parse(format!(
            "has the atoms {} and the first input {}; the inputs of one network need the same \
             atoms (the molecules of one structure stand in one SMILES, joined by '.')",
            formula(&system.elements),
            formula(order)
        )));
    }
    system.trajectory_atoms(&atoms)
}

/// The formula of `elements` in the order of Hill (C, H, then the others by symbol).
pub fn formula(elements: &[Element]) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for e in elements {
        *counts.entry(e.symbol()).or_default() += 1;
    }
    let mut out = String::new();
    let mut put = |symbol: &str, count: usize| {
        out.push_str(symbol);
        if count > 1 {
            out.push_str(&count.to_string());
        }
    };
    let carbon = counts.remove("C");
    if let Some(c) = carbon {
        put("C", c);
        if let Some(h) = counts.remove("H") {
            put("H", h);
        }
    }
    for (symbol, count) in counts {
        put(symbol, count);
    }
    out
}

/// The name of the input `path` for the log and the network: the file in the run directory
/// with its string, for an input of `inputs`.
pub fn label(inputs: &[SmilesInput], path: &Path) -> Option<String> {
    inputs
        .iter()
        .position(|s| s.file == path)
        .map(|k| format!("{} (SMILES {})", file_name(k + 1), inputs[k].text))
}

/// Copy the structure files of `inputs` to the run directory `dir`.
pub fn keep(inputs: &[SmilesInput], dir: &Path) -> MoptResult<()> {
    for (k, input) in inputs.iter().enumerate() {
        let target = dir.join(file_name(k + 1));
        std::fs::copy(&input.file, &target)
            .map_err(|e| MoptError::from(e).context(target.display()))?;
    }
    Ok(())
}

/// A new directory of its own under the scratch directory of the system.
fn scratch_dir() -> MoptResult<PathBuf> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "mopt-smiles-{}-{stamp}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).map_err(|e| MoptError::from(e).context(dir.display()))?;
    Ok(dir)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn isomers_get_the_order_of_the_first_and_other_atoms_are_refused() {
        let made = build(&["CC=O".to_string(), "C=CO".to_string()], 42, None).unwrap();
        assert_eq!(made.len(), 2);
        let read = |p: &Path| {
            crate::io::xyz::read_xyz_trajectory_file(p, crate::domain::SpinCharge::default(), None)
                .unwrap()
                .frames
                .remove(0)
                .system
        };
        let a = read(&made[0].file);
        let b = read(&made[1].file);
        assert_eq!(a.elements, b.elements);
        assert_eq!(formula(&a.elements), "C2H4O");
        assert_eq!(
            crate::io::xyz::state_of_xyz_file(&made[0].file).unwrap(),
            Some((0, 1))
        );
        assert_eq!(
            label(&made, &made[1].file).as_deref(),
            Some("smiles_2.xyz (SMILES C=CO)")
        );
        let refused = build(&["CCO".to_string(), "O".to_string()], 42, None).unwrap_err();
        assert!(refused.to_string().contains("C2H6O"), "{refused}");
        // The charge and the multiplicity of the formal charges and the electrons.
        let ion = build(&["[NH4+].[Cl-]".to_string(), "[CH3]".to_string()], 1, None);
        assert!(ion.is_err(), "other atoms are refused");
        let radical = build(&["[CH3]".to_string()], 1, None).unwrap();
        assert_eq!(
            crate::io::xyz::state_of_xyz_file(&radical[0].file).unwrap(),
            Some((0, 2))
        );
    }
}
