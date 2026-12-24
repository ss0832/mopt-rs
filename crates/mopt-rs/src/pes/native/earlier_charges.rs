//! The converged charges (GFN1-xTB) and multipoles (GFN2-xTB) that the next self-consistent
//! calculations start from, chosen as the SCF of g-xTB chooses its start: those of the last
//! evaluation, or of the nearest structure of the last batch of evaluations that ran at the same
//! time ([`crate::core_infra::batch`]), and none where another electronic state was in between.
//! Never those of the batch that runs now: which of its evaluations is ready first changes from
//! run to run, and the last digits of the results with it; for the same reason nothing of another
//! job that runs at the same time.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Mutex;

use crate::core_infra::batch::{self, Origin};
use crate::domain::MolecularSystem;

#[derive(Debug)]
struct Entry {
    atoms: Vec<u8>,
    state: (i32, u32),
    coords: Vec<f64>,
    /// The batch it comes from; a single evaluation is one of its own.
    batch: u64,
    origin: Origin,
    values: Vec<f64>,
}

/// What earlier evaluations converged to.
#[derive(Debug, Default)]
pub(crate) struct EarlierCharges(Mutex<Vec<Entry>>);

/// The batch of the last entry of this job that is not of the batch `now`.
fn before(entries: &[Entry], now: Option<u64>) -> Option<u64> {
    entries
        .iter()
        .rev()
        .filter(|e| e.origin.is_here())
        .map(|e| e.batch)
        .find(|b| Some(*b) != now)
}

fn state_of(sys: &MolecularSystem) -> (i32, u32) {
    (sys.spin_charge.charge, sys.spin_charge.multiplicity)
}

impl EarlierCharges {
    /// Keep the `values` of `sys` (atomic numbers `atoms`) and drop what no structure starts from
    /// any more.
    pub(crate) fn keep(&self, sys: &MolecularSystem, atoms: Vec<u8>, values: Vec<f64>) {
        let Ok(mut entries) = self.0.lock() else {
            return;
        };
        let now = batch::current();
        let last = now.and_then(|_| before(&entries, now));
        entries.retain(|e| {
            if e.origin.is_here() {
                now.is_some() && (Some(e.batch) == now || Some(e.batch) == last)
            } else {
                !e.origin.is_over()
            }
        });
        entries.push(Entry {
            atoms,
            state: state_of(sys),
            coords: sys.coords_flat_bohr().iter().copied().collect(),
            batch: now.unwrap_or_else(batch::next_number),
            origin: Origin::here(),
            values,
        });
    }

    /// The `len` values to start `sys` from, if there are any.
    pub(crate) fn nearest(
        &self,
        sys: &MolecularSystem,
        atoms: &[u8],
        len: usize,
    ) -> Option<Vec<f64>> {
        let entries = self.0.lock().ok()?;
        let last = before(&entries, batch::current())?;
        let x = sys.coords_flat_bohr();
        let mut best: Option<(f64, &Entry)> = None;
        for e in entries.iter().filter(|e| e.batch == last) {
            if e.state != state_of(sys) || e.atoms != atoms || e.values.len() != len {
                return None;
            }
            let d: f64 = e
                .coords
                .iter()
                .zip(x.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            // The order of the entries is that in which they were ready: two that are equally
            // far are told apart by their coordinates.
            let nearer = best.is_none_or(|(b, held)| {
                d.total_cmp(&b)
                    .then_with(|| {
                        let mut pairs = e.coords.iter().zip(&held.coords);
                        pairs
                            .find_map(|(p, q)| Some(p.total_cmp(q)).filter(|o| o.is_ne()))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .is_lt()
            });
            if nearer {
                best = Some((d, e));
            }
        }
        best.map(|(_, e)| e.values.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_infra::batch::Batch;
    use crate::domain::{Element, SpinCharge};

    fn hydrogen(at: f64, charge: i32, multiplicity: u32) -> MolecularSystem {
        let h = Element::parse_token("H").unwrap();
        MolecularSystem::new(
            vec![h, h],
            &crate::domain::positions::<crate::domain::Angstrom>(&[[0.0; 3], [0.0, 0.0, at]]),
            SpinCharge {
                charge,
                multiplicity,
            },
            None,
        )
        .unwrap()
    }

    /// The last evaluation; in a batch the nearest of the batch before, whatever the order in
    /// which it was ready; nothing of the batch that runs, or after another state.
    #[test]
    fn a_batch_starts_from_the_batch_before() {
        let kept = EarlierCharges::default();
        let keep = |at: f64, q: i32, m: u32, value: f64| {
            kept.keep(&hydrogen(at, q, m), vec![1, 1], vec![value]);
        };
        let start = |at: f64, q: i32, m: u32| kept.nearest(&hydrogen(at, q, m), &[1, 1], 1);
        assert_eq!(start(0.7, 0, 1), None);
        keep(0.7, 0, 1, 1.0);
        keep(0.9, 0, 1, 2.0);
        assert_eq!(start(0.7, 0, 1), Some(vec![2.0]));
        assert_eq!(start(0.7, 1, 2), None);
        assert_eq!(kept.nearest(&hydrogen(0.7, 0, 1), &[1, 1], 2), None);
        for order in [[0.7, 0.9, 1.1], [1.1, 0.7, 0.9]] {
            let first = Batch::new();
            for at in order {
                first.run(|| keep(at, 0, 1, at));
            }
            assert_eq!(start(0.8, 0, 1), Some(vec![0.7]), "a tie: {order:?}");
            Batch::new().run(|| {
                keep(0.75, 0, 1, 5.0);
                assert_eq!(start(0.75, 0, 1), Some(vec![0.7]));
                assert_eq!(start(1.2, 0, 1), Some(vec![1.1]));
            });
            assert_eq!(start(1.2, 0, 1), Some(vec![5.0]));
        }
        // A job starts from nothing, and leaves nothing.
        batch::apart(|| {
            assert_eq!(start(0.7, 0, 1), None);
            keep(0.7, 0, 1, 9.0);
            assert_eq!(start(0.7, 0, 1), Some(vec![9.0]));
        });
        assert_eq!(start(0.7, 0, 1), Some(vec![5.0]));
        let two = Batch::new();
        two.run(|| keep(0.7, 0, 1, 1.0));
        two.run(|| keep(0.7, 1, 2, 2.0));
        Batch::new().run(|| {
            assert_eq!(start(0.7, 0, 1), None);
            assert_eq!(start(0.7, 1, 2), None);
        });
    }
}
