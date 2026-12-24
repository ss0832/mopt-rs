//! Fragments of a structure and the parts of the interaction energy between them
//! ([`crate::pes::calculator::Calculator::interaction_terms`], [`crate::workflow::fragment_analysis`]).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::domain::{AtomId, MolecularSystem, SpinCharge};
use crate::error::{MoptError, MoptResult};

/// A fragment of a structure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fragment {
    /// Its atoms (0-based).
    pub atoms: Vec<usize>,
    /// Its charge and multiplicity.
    pub spin_charge: SpinCharge,
    /// Whether its unpaired electrons are of beta spin.
    pub beta: bool,
}

impl Fragment {
    /// The unpaired electrons, negative for beta spin.
    pub fn signed_unpaired(&self) -> i64 {
        let n = i64::from(self.spin_charge.unpaired_electrons());
        if self.beta {
            -n
        } else {
            n
        }
    }

    /// The fragment at the geometry it has in `sys`.
    pub fn of(&self, sys: &MolecularSystem) -> MoptResult<MolecularSystem> {
        let atoms: Vec<AtomId> = self.atoms.iter().map(|&a| AtomId::new(a)).collect();
        sys.subsystem(&atoms, self.spin_charge)
    }
}

/// The parts of an interaction energy (Hartree).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct InteractionParts {
    /// Electrostatic interaction of the frozen fragments.
    pub electrostatic: f64,
    /// Exchange and repulsion.
    pub exchange_repulsion: f64,
    /// Orbital relaxation: polarization and charge transfer.
    pub orbital: f64,
    /// Dispersion.
    pub dispersion: f64,
}

impl InteractionParts {
    /// Their sum, the interaction energy.
    pub fn total(&self) -> f64 {
        self.electrostatic + self.exchange_repulsion + self.orbital + self.dispersion
    }
}

/// The terms of the energy of one state of a decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct StateTerms {
    /// The state (`fragment 1`, `frozen`, `orthogonal`, `relaxed`).
    pub state: String,
    /// The terms by name (Hartree); their sum is the energy of the state.
    pub terms: Vec<(&'static str, f64)>,
}

/// The interaction energy of fragments in the terms of a method.
#[derive(Debug, Clone, PartialEq)]
pub struct InteractionTerms {
    /// The energy of the whole structure (Hartree).
    pub energy: f64,
    /// The energies of the fragments at the geometry they have in it.
    pub fragments: Vec<f64>,
    /// The parts; their sum is `energy` less the fragments.
    pub parts: InteractionParts,
    /// The charge (e) the relaxation moved to each fragment: its charge in the whole structure
    /// less its own.
    pub charge_shift: Vec<f64>,
    /// Every term of every state.
    pub states: Vec<StateTerms>,
}

/// Check that `fragments` are the whole of `sys`, with its charge and spin.
pub fn check_fragments(sys: &MolecularSystem, fragments: &[Fragment]) -> MoptResult<()> {
    if fragments.len() < 2 {
        return Err(MoptError::config(
            "an energy decomposition needs at least two fragments",
        ));
    }
    let n = sys.n_atoms();
    let mut seen = vec![false; n];
    for (k, f) in fragments.iter().enumerate() {
        if f.atoms.is_empty() {
            return Err(MoptError::config(format!("fragment {} is empty", k + 1)));
        }
        for &a in &f.atoms {
            match seen.get_mut(a) {
                Some(s) if !*s => *s = true,
                Some(_) => {
                    return Err(MoptError::config(format!(
                        "atom {} is in two fragments",
                        a + 1
                    )))
                }
                None => {
                    return Err(MoptError::config(format!(
                        "fragment {} has atom {}, and there are {n} atoms",
                        k + 1,
                        a + 1
                    )))
                }
            }
        }
    }
    if let Some(a) = seen.iter().position(|s| !s) {
        return Err(MoptError::config(format!(
            "atom {} is in no fragment",
            a + 1
        )));
    }
    let charge: i32 = fragments.iter().map(|f| f.spin_charge.charge).sum();
    if charge != sys.spin_charge.charge {
        return Err(MoptError::config(format!(
            "the charges of the fragments add up to {charge}, and the structure has the charge {}",
            sys.spin_charge.charge
        )));
    }
    let unpaired: i64 = fragments.iter().map(Fragment::signed_unpaired).sum();
    if unpaired != i64::from(sys.spin_charge.unpaired_electrons()) {
        return Err(MoptError::config(format!(
            "the fragments have {unpaired} more alpha than beta electrons, and the structure of \
             multiplicity {} has {} (a negative multiplicity gives a fragment beta spin: 2 and -2 \
             for two radicals that pair)",
            sys.spin_charge.multiplicity,
            sys.spin_charge.unpaired_electrons()
        )));
    }
    Ok(())
}

/// The fragments with the `atoms` (0-based) of `sys`. Without `charges` they are neutral, and the
/// structure must be; without `multiplicities` (negative: beta spin) every fragment has its
/// lowest spin, the open shells alpha or beta so that they add up to the spin of `sys`.
pub fn fragments_of(
    sys: &MolecularSystem,
    atoms: &[Vec<usize>],
    charges: Option<&[i32]>,
    multiplicities: Option<&[i64]>,
) -> MoptResult<Vec<Fragment>> {
    let n = atoms.len();
    let count = |what: &str, given: usize| {
        if given == n {
            Ok(())
        } else {
            Err(MoptError::config(format!(
                "{given} {what} for {n} fragments; give one for each"
            )))
        }
    };
    let charges = match charges {
        Some(q) => {
            count("charges", q.len())?;
            q.to_vec()
        }
        None if sys.spin_charge.charge == 0 => vec![0; n],
        None => {
            return Err(MoptError::config(format!(
                "the structure has the charge {}: give the charges of its fragments",
                sys.spin_charge.charge
            )))
        }
    };
    let mut out = Vec::with_capacity(n);
    for (k, (list, &charge)) in atoms.iter().zip(&charges).enumerate() {
        let mut protons = 0;
        for &a in list {
            let e = sys.elements.get(a).ok_or_else(|| {
                MoptError::config(format!(
                    "fragment {} has atom {}, and there are {} atoms",
                    k + 1,
                    a + 1,
                    sys.n_atoms()
                ))
            })?;
            protons += i64::from(e.atomic_number());
        }
        let odd = (protons - i64::from(charge)).rem_euclid(2) == 1;
        out.push(Fragment {
            atoms: list.clone(),
            spin_charge: SpinCharge::new(charge, if odd { 2 } else { 1 }),
            beta: false,
        });
    }
    match multiplicities {
        Some(m) => {
            count("multiplicities", m.len())?;
            for (f, &m) in out.iter_mut().zip(m) {
                f.spin_charge.multiplicity = u32::try_from(m.unsigned_abs())
                    .ok()
                    .filter(|&m| m > 0)
                    .ok_or_else(|| MoptError::config(format!("{m} is no multiplicity")))?;
                f.beta = m < 0;
            }
        }
        None => {
            // Doublets: beta ones until the rest is the spin of the structure.
            let want = i64::from(sys.spin_charge.unpaired_electrons());
            let mut have: i64 = out.iter().map(Fragment::signed_unpaired).sum();
            for f in out.iter_mut().rev() {
                if have > want && f.signed_unpaired() == 1 {
                    f.beta = true;
                    have -= 2;
                }
            }
        }
    }
    check_fragments(sys, &out)?;
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::Element;

    fn ethane(charge: i32, multiplicity: u32) -> MolecularSystem {
        let symbols = ["C", "H", "H", "H", "C", "H", "H", "H"];
        let x = faer::Col::from_fn(24, |i| i as f64);
        MolecularSystem::from_flat_bohr(
            symbols
                .iter()
                .map(|s| Element::parse_token(s).unwrap())
                .collect(),
            &x,
            SpinCharge::new(charge, multiplicity),
            None,
        )
        .unwrap()
    }

    #[test]
    fn open_shells_are_paired_to_the_spin_of_the_structure() {
        let atoms = [vec![0, 1, 2, 3], vec![4, 5, 6, 7]];
        let f = fragments_of(&ethane(0, 1), &atoms, None, None).unwrap();
        assert_eq!((f[0].beta, f[1].beta), (false, true));
        assert!(f.iter().all(|f| f.spin_charge.multiplicity == 2));
        let f = fragments_of(&ethane(0, 3), &atoms, None, None).unwrap();
        assert_eq!((f[0].beta, f[1].beta), (false, false));
        // Methyl cation and anion.
        let f = fragments_of(&ethane(0, 1), &atoms, Some(&[1, -1]), None).unwrap();
        assert!(f.iter().all(|f| f.spin_charge.multiplicity == 1));
        let f = fragments_of(&ethane(0, 1), &atoms, None, Some(&[-2, 2])).unwrap();
        assert_eq!((f[0].beta, f[1].beta), (true, false));
    }

    #[test]
    fn fragments_that_are_not_the_structure_are_refused() {
        let whole = ethane(0, 1);
        let two = [vec![0, 1, 2, 3], vec![4, 5, 6, 7]];
        let fails =
            |sys: &MolecularSystem, a: &[Vec<usize>], q: Option<&[i32]>, m: Option<&[i64]>| {
                fragments_of(sys, a, q, m).unwrap_err().to_string()
            };
        assert!(fails(&whole, &two[..1], None, None).contains("at least two"));
        assert!(fails(&whole, &[vec![0, 1], vec![2, 3]], None, None).contains("in no fragment"));
        assert!(fails(&whole, &[vec![0, 1], vec![1, 3]], None, None).contains("two fragments"));
        assert!(fails(&whole, &[vec![0, 1], vec![2, 9]], None, None).contains("8 atoms"));
        assert!(fails(&whole, &two, Some(&[1, 0]), None).contains("add up"));
        assert!(fails(&whole, &two, Some(&[1]), None).contains("one for each"));
        assert!(fails(&whole, &two, None, Some(&[2, 2])).contains("negative multiplicity"));
        assert!(fails(&whole, &two, None, Some(&[0, 2])).contains("no multiplicity"));
        assert!(fails(&ethane(1, 2), &two, None, None).contains("give the charges"));
    }
}
