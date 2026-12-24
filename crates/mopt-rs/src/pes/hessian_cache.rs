//! Hessians kept for reuse: an evaluation with a Hessian asked for again at the same structure
//! is answered from the cache instead of the calculator.
//!
//! The steps of a workflow evaluate the Hessian of one structure more than once: `optmain
//! -freq` at the final structure of a search that evaluated exact Hessians, the IRC of AutoTS
//! step 4 at the transition state that step 3 analysed, the IRC of a `run_mapper` job at the
//! transition state whose order the job has just checked. Every calculator that a registry with
//! a cache makes ([`crate::pes::registry::CalculatorRegistry::with_hessian_cache`]) keeps the
//! results of its evaluations with a Hessian (energy, gradient, Hessian) and answers a request
//! for a Hessian from them where
//!
//! - the calculator is the same: its name, all of its options, its description, and what of its
//!   setup depends on the structure it was made for
//!   ([`crate::pes::calculator::Calculator::setup_identity`]);
//! - the electronic state is the same: charge, multiplicity, root;
//! - every coordinate agrees within [`MATCH_TOLERANCE_BOHR`] (as the restart journal matches
//!   its records, [`crate::workflow::journal::MATCH_TOLERANCE_BOHR`]), and so does the cell.
//!
//! Among the matching entries one of the identical structure comes first, then the closest. An
//! answer from the cache is the stored result itself, so a step that asks again gets the numbers
//! of the first evaluation to the bit; it is not counted as an evaluation. Requests for a stress
//! are not answered from it. A registry whose calculators follow excited states or test their
//! SCF solutions every few evaluations (`-es_follow`, `-stability N`) keeps nothing: there the
//! history of the evaluations decides the result.
//!
//! The cache is in memory only and lives as long as the run: it keeps the Hessians up to
//! [`MEMORY_BUDGET`] bytes, and the oldest go first. A run made again from its directory finds its
//! evaluations in the journals of its steps ([`crate::workflow::journal`]), and the Hessians among
//! them go into the cache as they are read ([`crate::pes::calculator::Calculator::recall_evaluation`]). (2.4.0 and 2.5.0
//! also wrote `hessian_cache.bin` into the run directory: every Hessian of the run once more, for
//! a restart that the journals serve already. Such a file is not read and can be deleted.)
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.4.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use faer::{Col, Mat};

use crate::domain::{EvalOutput, MolecularSystem, Quantity};

/// Largest coordinate difference (Bohr) for an entry to answer a request.
pub const MATCH_TOLERANCE_BOHR: f64 = 1e-9;
/// Bytes of Hessians kept in memory (256 MiB).
pub const MEMORY_BUDGET: usize = 256 << 20;

/// What an entry answers for.
#[derive(Debug, Clone, PartialEq)]
struct Key {
    identity: String,
    charge: i32,
    multiplicity: u32,
    root: u64,
    positions: Vec<f64>,
    cell: Option<[f64; 9]>,
}

impl Key {
    fn of(identity: &str, sys: &MolecularSystem, root: usize) -> Self {
        let x = sys.coords_flat_bohr();
        Self {
            identity: identity.to_string(),
            charge: sys.spin_charge.charge,
            multiplicity: sys.spin_charge.multiplicity,
            root: root as u64,
            positions: (0..x.nrows()).map(|k| x[k]).collect(),
            cell: sys
                .cell
                .as_ref()
                .map(|c| std::array::from_fn(|k| c.h_bohr[k / 3][k % 3])),
        }
    }

    /// `None` where `self` cannot answer `other`; otherwise the largest coordinate difference.
    fn distance(&self, other: &Self) -> Option<f64> {
        let same = self.identity == other.identity
            && self.charge == other.charge
            && self.multiplicity == other.multiplicity
            && self.root == other.root
            && self.positions.len() == other.positions.len();
        if !same {
            return None;
        }
        let cells = match (&self.cell, &other.cell) {
            (None, None) => 0.0,
            (Some(a), Some(b)) => a
                .iter()
                .zip(b)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0, f64::max),
            _ => return None,
        };
        let d = self
            .positions
            .iter()
            .zip(&other.positions)
            .map(|(p, q)| (p - q).abs())
            .fold(cells, f64::max);
        (d <= MATCH_TOLERANCE_BOHR).then_some(d)
    }
}

/// The stored result.
#[derive(Debug, Clone)]
struct Value {
    energy: f64,
    gradient: Vec<f64>,
    hessian: Mat<f64>,
}

impl Value {
    fn bytes(&self) -> usize {
        8 * (self.gradient.len() + self.hessian.nrows() * self.hessian.ncols())
    }

    fn output(&self) -> EvalOutput {
        let mut out = EvalOutput::energy_gradient(
            Quantity::new(self.energy),
            Col::from_fn(self.gradient.len(), |k| self.gradient[k]),
        );
        out.hessian_bohr = Some(self.hessian.clone());
        out
    }
}

#[derive(Debug)]
struct Entry {
    key: Key,
    value: Value,
}

#[derive(Debug, Default)]
struct State {
    /// The oldest first.
    entries: Vec<Entry>,
    /// Bytes of the values.
    bytes: usize,
}

/// The cache (module documentation).
#[derive(Debug)]
pub struct HessianCache {
    state: Mutex<State>,
    budget: usize,
    hits: AtomicUsize,
    stored: AtomicUsize,
}

impl Default for HessianCache {
    fn default() -> Self {
        Self::in_memory()
    }
}

thread_local! {
    /// Whether the evaluation this thread made last was answered from a cache.
    static LAST_FROM_CACHE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Mark the evaluation this thread is making as answered from a cache (`true`) or computed
/// (`false`); the layers around the calculator (the restart journal) read it with
/// [`take_cached`], so that an answer of the cache, which is not counted as an evaluation, is
/// not recorded as one either.
pub fn mark_cached(cached: bool) {
    LAST_FROM_CACHE.with(|c| c.set(cached));
}

/// Whether the evaluation this thread made last was answered from a cache; the mark is
/// reset.
pub fn take_cached() -> bool {
    LAST_FROM_CACHE.with(|c| c.replace(false))
}

impl HessianCache {
    /// A cache in memory ([`MEMORY_BUDGET`]).
    pub fn in_memory() -> Self {
        Self::with_budget(MEMORY_BUDGET)
    }

    /// A cache in memory that keeps Hessians up to `bytes` (0: none, a cache that answers
    /// nothing).
    pub fn with_budget(bytes: usize) -> Self {
        Self {
            state: Mutex::new(State::default()),
            budget: bytes,
            hits: AtomicUsize::new(0),
            stored: AtomicUsize::new(0),
        }
    }

    /// The result kept for `identity` at `sys` in the root `root`, if any (module
    /// documentation).
    pub fn lookup(&self, identity: &str, sys: &MolecularSystem, root: usize) -> Option<EvalOutput> {
        if self.budget == 0 {
            return None;
        }
        let key = Key::of(identity, sys, root);
        let state = self.state.lock().ok()?;
        let best = state
            .entries
            .iter()
            .enumerate()
            .filter_map(|(k, e)| e.key.distance(&key).map(|d| (k, d)))
            .min_by(|a, b| a.1.total_cmp(&b.1))?
            .0;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(state.entries[best].value.output())
    }

    /// Keep `out` (with its Hessian) for `identity` at `sys` in the root `root`; nothing
    /// without a Hessian, or where an entry for the structure is kept already.
    pub fn store(&self, identity: &str, sys: &MolecularSystem, root: usize, out: &EvalOutput) {
        if self.budget == 0 {
            return;
        }
        let Some(hessian) = &out.hessian_bohr else {
            return;
        };
        let key = Key::of(identity, sys, root);
        let value = Value {
            energy: out.energy.value(),
            gradient: (0..out.gradient_bohr.nrows())
                .map(|k| out.gradient_bohr[k])
                .collect(),
            hessian: hessian.clone(),
        };
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        if state
            .entries
            .iter()
            .any(|e| e.key.distance(&key) == Some(0.0))
        {
            return;
        }
        // Room for it: the oldest go first.
        let bytes = value.bytes();
        if bytes > self.budget {
            return;
        }
        let mut gone = 0;
        while state.bytes + bytes > self.budget && gone < state.entries.len() {
            state.bytes -= state.entries[gone].value.bytes();
            gone += 1;
        }
        state.entries.drain(..gone);
        state.bytes += bytes;
        state.entries.push(Entry { key, value });
        self.stored.fetch_add(1, Ordering::Relaxed);
    }

    /// Requests answered from the cache so far.
    pub fn hits(&self) -> usize {
        self.hits.load(Ordering::Relaxed)
    }

    /// Results kept so far.
    pub fn stored(&self) -> usize {
        self.stored.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::{positions, Angstrom, Element, EvalRequest, SpinCharge};
    use crate::pes::registry::{CalculatorOptions, CalculatorRegistry};
    use std::sync::Arc;

    fn water(shift: f64) -> MolecularSystem {
        MolecularSystem::new(
            vec![Element::O, Element::H, Element::H],
            &positions::<Angstrom>(&[
                [0.0, 0.0, 0.117 + shift],
                [0.0, 0.757, -0.469],
                [0.0, -0.757, -0.469],
            ]),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    }

    fn same(a: &EvalOutput, b: &EvalOutput) -> bool {
        let (ha, hb) = (
            a.hessian_bohr.as_ref().unwrap(),
            b.hessian_bohr.as_ref().unwrap(),
        );
        a.energy.value().to_bits() == b.energy.value().to_bits()
            && (0..a.gradient_bohr.nrows())
                .all(|k| a.gradient_bohr[k].to_bits() == b.gradient_bohr[k].to_bits())
            && (0..ha.nrows())
                .all(|i| (0..ha.ncols()).all(|j| ha[(i, j)].to_bits() == hb[(i, j)].to_bits()))
    }

    /// A calculator of a registry with a cache: a Hessian asked for again at the structure
    /// (within 1e-9 Bohr) is not evaluated again and is the first one to the bit; another
    /// structure, charge or calculator is; the oldest entry goes where the memory is used up.
    #[test]
    fn a_hessian_asked_for_again_is_not_evaluated_again() {
        let cache = Arc::new(HessianCache::in_memory());
        let registry = CalculatorRegistry::native().with_hessian_cache(Arc::clone(&cache));
        let sys = water(0.0);
        let calc = registry
            .create("gfnff", &CalculatorOptions::default(), &sys)
            .unwrap();
        let first = calc.evaluate(&sys, &EvalRequest::ENERGY_GRAD_HESS).unwrap();
        assert_eq!(registry.counts().hessians, 1);
        let again = calc
            .evaluate(&sys, &EvalRequest::ENERGY_GRAD_HESS_CHECK)
            .unwrap();
        assert!(same(&first, &again));
        // 5e-10 Bohr away: still the same entry; 2e-9 away: evaluated.
        let near = water(5e-10 * crate::domain::Units::BOHR_TO_ANGSTROM);
        assert!(same(
            &first,
            &calc
                .evaluate(&near, &EvalRequest::ENERGY_GRAD_HESS)
                .unwrap()
        ));
        assert_eq!(registry.counts().hessians, 1);
        let far = water(2e-9 * crate::domain::Units::BOHR_TO_ANGSTROM);
        calc.evaluate(&far, &EvalRequest::ENERGY_GRAD_HESS).unwrap();
        assert_eq!(registry.counts().hessians, 2);
        // A gradient alone is evaluated as before.
        calc.evaluate(&sys, &EvalRequest::ENERGY_GRAD).unwrap();
        assert_eq!(registry.counts().gradients, 3);
        // Another charge, another calculator (other options): evaluated.
        let mut cation = sys.clone();
        cation.spin_charge = SpinCharge::new(1, 2);
        calc.evaluate(&cation, &EvalRequest::ENERGY_GRAD_HESS)
            .unwrap();
        // Other threads, memory or structures at the same time: the same calculator.
        let resources = CalculatorOptions {
            threads: Some(2),
            memory: Some("1GB".to_string()),
            parallel: 2,
            ..CalculatorOptions::default()
        };
        let same_one = registry.create("gfnff", &resources, &sys).unwrap();
        same_one
            .evaluate(&sys, &EvalRequest::ENERGY_GRAD_HESS)
            .unwrap();
        assert_eq!(registry.counts().hessians, 3);
        assert_eq!(cache.hits(), 3);
        let options = CalculatorOptions {
            grid_level: Some(3),
            ..CalculatorOptions::default()
        };
        let other = registry.create("gfnff", &options, &sys).unwrap();
        other
            .evaluate(&sys, &EvalRequest::ENERGY_GRAD_HESS)
            .unwrap();
        assert_eq!(registry.counts().hessians, 4);
        assert_eq!(cache.hits(), 3);
        // A budget of nothing keeps nothing; one that holds one Hessian keeps the last.
        let none = Arc::new(HessianCache::with_budget(0));
        let plain = CalculatorRegistry::native().with_hessian_cache(none);
        let calc3 = plain
            .create("gfnff", &CalculatorOptions::default(), &sys)
            .unwrap();
        calc3
            .evaluate(&sys, &EvalRequest::ENERGY_GRAD_HESS)
            .unwrap();
        calc3
            .evaluate(&sys, &EvalRequest::ENERGY_GRAD_HESS)
            .unwrap();
        assert_eq!(plain.counts().hessians, 2);
        let small = Arc::new(HessianCache::with_budget(8 * (81 + 9)));
        let one = CalculatorRegistry::native().with_hessian_cache(Arc::clone(&small));
        let calc4 = one
            .create("gfnff", &CalculatorOptions::default(), &sys)
            .unwrap();
        for s in [&sys, &sys, &far, &far, &sys] {
            calc4.evaluate(s, &EvalRequest::ENERGY_GRAD_HESS).unwrap();
        }
        assert_eq!((one.counts().hessians, small.hits()), (3, 2));
        assert_eq!(small.state.lock().unwrap().entries.len(), 1);
    }
}
