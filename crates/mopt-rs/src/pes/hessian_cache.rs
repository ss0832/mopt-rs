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
//! A cache in a run directory ([`HessianCache::persist_in`]) appends every entry to
//! [`CACHE_FILE`] (checksummed records, like the journal) and reads the entries there when it is
//! opened, so that a workflow made again from its directory finds them. In memory it keeps the
//! Hessians up to [`MEMORY_BUDGET`] bytes; older ones are read from the file again when they are
//! asked for (a cache without a file forgets them).
//!
//! Format of [`CACHE_FILE`]: the header `MOPTHES1`, then records `u32 length | payload | u32
//! CRC-32(payload)` (little endian); the payload: the identity (`u32` length and UTF-8), the
//! charge (`i32`), the multiplicity (`u32`), the root (`u64`), the number `n` of coordinates
//! (`u64`), the `n` coordinates (Bohr), a byte for the cell and its nine numbers, the energy, the
//! `n` components of the gradient and the `n x n` Hessian by columns (`f64`). A damaged tail is
//! ignored and written over.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.4.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use faer::{Col, Mat};

use crate::core_infra::viz::checksum::crc32;
use crate::domain::{EvalOutput, MolecularSystem, Quantity};
use crate::error::{MoptError, MoptResult};

/// File name of the cache in a run directory.
pub const CACHE_FILE: &str = "hessian_cache.bin";
/// Largest coordinate difference (Bohr) for an entry to answer a request.
pub const MATCH_TOLERANCE_BOHR: f64 = 1e-9;
/// Bytes of Hessians kept in memory (256 MiB).
pub const MEMORY_BUDGET: usize = 256 << 20;

const MAGIC: &[u8; 8] = b"MOPTHES1";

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
    /// In memory, or `None` where it was dropped for the budget.
    value: Option<Value>,
    /// Where its record starts in the file.
    offset: Option<u64>,
}

#[derive(Debug, Default)]
struct State {
    entries: Vec<Entry>,
    /// Bytes of the values in memory.
    bytes: usize,
    file: Option<PathBuf>,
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

fn encode(key: &Key, value: &Value) -> Vec<u8> {
    let mut b = Vec::with_capacity(
        64 + 8 * (2 * key.positions.len() + value.hessian.nrows() * value.hessian.nrows()),
    );
    b.extend_from_slice(&(key.identity.len() as u32).to_le_bytes());
    b.extend_from_slice(key.identity.as_bytes());
    b.extend_from_slice(&key.charge.to_le_bytes());
    b.extend_from_slice(&key.multiplicity.to_le_bytes());
    b.extend_from_slice(&key.root.to_le_bytes());
    b.extend_from_slice(&(key.positions.len() as u64).to_le_bytes());
    for x in &key.positions {
        b.extend_from_slice(&x.to_le_bytes());
    }
    match &key.cell {
        Some(c) => {
            b.push(1);
            for x in c {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        None => b.push(0),
    }
    b.extend_from_slice(&value.energy.to_le_bytes());
    for x in &value.gradient {
        b.extend_from_slice(&x.to_le_bytes());
    }
    let n = value.hessian.nrows();
    for j in 0..n {
        for i in 0..n {
            b.extend_from_slice(&value.hessian[(i, j)].to_le_bytes());
        }
    }
    b
}

/// A reader of the fields of a payload.
struct Fields<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Fields<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let out = self.bytes.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(out)
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn f64(&mut self) -> Option<f64> {
        Some(f64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

fn decode(payload: &[u8]) -> Option<(Key, Value)> {
    let mut f = Fields {
        bytes: payload,
        at: 0,
    };
    let len = f.u32()? as usize;
    let identity = String::from_utf8(f.take(len)?.to_vec()).ok()?;
    let charge = i32::from_le_bytes(f.take(4)?.try_into().ok()?);
    let multiplicity = f.u32()?;
    let root = f.u64()?;
    let n = usize::try_from(f.u64()?).ok()?;
    if n > payload.len() / 8 {
        return None;
    }
    let positions = (0..n).map(|_| f.f64()).collect::<Option<Vec<f64>>>()?;
    let cell = match f.take(1)?[0] {
        0 => None,
        _ => {
            let v = (0..9).map(|_| f.f64()).collect::<Option<Vec<f64>>>()?;
            Some(std::array::from_fn(|k| v[k]))
        }
    };
    let energy = f.f64()?;
    let gradient = (0..n).map(|_| f.f64()).collect::<Option<Vec<f64>>>()?;
    let values = (0..n * n).map(|_| f.f64()).collect::<Option<Vec<f64>>>()?;
    if f.at != payload.len() {
        return None;
    }
    let hessian = Mat::from_fn(n, n, |i, j| values[j * n + i]);
    Some((
        Key {
            identity,
            charge,
            multiplicity,
            root,
            positions,
            cell,
        },
        Value {
            energy,
            gradient,
            hessian,
        },
    ))
}

/// The records of the cache file `path` as their bytes (the identity, the state, the structure
/// and the result), in the order of the file up to its first damaged record. Jobs that run at
/// the same time append their records as they end, so two runs are compared by these as a set.
pub fn record_bytes(path: &Path) -> MoptResult<Vec<Vec<u8>>> {
    let bytes = std::fs::read(path).map_err(|e| MoptError::from(e).context(path.display()))?;
    let (found, _) = records(&bytes);
    Ok(found
        .iter()
        .map(|(_, key, value)| encode(key, value))
        .collect())
}

/// The records of `bytes` (after the header) with their offsets, and the length of the valid
/// part.
fn records(bytes: &[u8]) -> (Vec<(u64, Key, Value)>, usize) {
    let mut out = Vec::new();
    if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
        return (out, 0);
    }
    let mut at = MAGIC.len();
    while let Some(head) = bytes.get(at..at + 4) {
        let Ok(head) = <[u8; 4]>::try_from(head) else {
            break;
        };
        let len = u32::from_le_bytes(head) as usize;
        let Some(payload) = bytes.get(at + 4..at + 4 + len) else {
            break;
        };
        let Some(sum) = bytes
            .get(at + 4 + len..at + 8 + len)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
        else {
            break;
        };
        if u32::from_le_bytes(sum) != crc32(payload) {
            break;
        }
        let Some((key, value)) = decode(payload) else {
            break;
        };
        out.push((at as u64, key, value));
        at += 8 + len;
    }
    (out, at)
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

    /// Keep the entries in [`CACHE_FILE`] in `dir` from now on, and take those the file has
    /// already (a workflow made again from its directory). Returns how many were taken.
    pub fn persist_in(&self, dir: &Path) -> MoptResult<usize> {
        let path = dir.join(CACHE_FILE);
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(MoptError::from(e).context(path.display())),
        };
        let (found, valid) = records(&bytes);
        // A new file, or the valid part of the old one (a damaged tail is written over).
        {
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&path)
                .map_err(|e| MoptError::from(e).context(path.display()))?;
            if valid == 0 {
                file.set_len(0)?;
                file.write_all(MAGIC)?;
            } else {
                file.set_len(valid as u64)?;
            }
            file.flush()?;
        }
        let taken = found.len();
        let mut state = self
            .state
            .lock()
            .map_err(|_| MoptError::calc("the Hessian cache is not available"))?;
        for (offset, key, value) in found {
            let bytes = value.bytes();
            let keep = state.bytes + bytes <= self.budget;
            if keep {
                state.bytes += bytes;
            }
            state.entries.push(Entry {
                key,
                value: keep.then_some(value),
                offset: Some(offset),
            });
        }
        state.file = Some(path);
        Ok(taken)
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
        let value = match &state.entries[best].value {
            Some(v) => v.clone(),
            None => {
                let (path, offset) = (state.file.clone()?, state.entries[best].offset?);
                read_at(&path, offset)?
            }
        };
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(value.output())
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
        let offset = state
            .file
            .clone()
            .and_then(|path| append(&path, &encode(&key, &value)).ok());
        // Room for it: the oldest values in memory go first (a cache without a file forgets
        // them).
        let bytes = value.bytes();
        let mut k = 0;
        while state.bytes + bytes > self.budget && k < state.entries.len() {
            if let Some(v) = state.entries[k].value.take() {
                state.bytes -= v.bytes();
            }
            k += 1;
        }
        state
            .entries
            .retain(|e| e.value.is_some() || e.offset.is_some());
        let keep = state.bytes + bytes <= self.budget;
        if keep {
            state.bytes += bytes;
        }
        if keep || offset.is_some() {
            state.entries.push(Entry {
                key,
                value: keep.then_some(value),
                offset,
            });
        }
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

/// Append the record of `payload` to the file `path`; its offset.
fn append(path: &Path, payload: &[u8]) -> MoptResult<u64> {
    let mut file = std::fs::OpenOptions::new().append(true).open(path)?;
    let offset = file.seek(SeekFrom::End(0))?;
    let len = u32::try_from(payload.len())
        .map_err(|_| MoptError::calc("a Hessian too large for the cache file"))?;
    let mut record = Vec::with_capacity(payload.len() + 8);
    record.extend_from_slice(&len.to_le_bytes());
    record.extend_from_slice(payload);
    record.extend_from_slice(&crc32(payload).to_le_bytes());
    file.write_all(&record)?;
    file.flush()?;
    Ok(offset)
}

/// The value of the record at `offset` of the file `path`.
fn read_at(path: &Path, offset: u64) -> Option<Value> {
    let mut file = std::fs::File::open(path).ok()?;
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut head = [0u8; 4];
    file.read_exact(&mut head).ok()?;
    let len = u32::from_le_bytes(head) as usize;
    let mut payload = vec![0u8; len];
    file.read_exact(&mut payload).ok()?;
    let mut sum = [0u8; 4];
    file.read_exact(&mut sum).ok()?;
    if u32::from_le_bytes(sum) != crc32(&payload) {
        return None;
    }
    decode(&payload).map(|(_, v)| v)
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
    /// structure, charge or calculator is; a cache read again from its file answers too, and a
    /// damaged tail of the file is ignored.
    #[test]
    fn a_hessian_asked_for_again_is_not_evaluated_again() {
        let dir = std::env::temp_dir().join(format!("mopt_hessian_cache_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let _ = std::fs::remove_file(dir.join(CACHE_FILE));
        let cache = Arc::new(HessianCache::in_memory());
        assert_eq!(cache.persist_in(&dir).unwrap(), 0);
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
        // The file: a new cache takes the entries, a new registry does not evaluate.
        let reopened = Arc::new(HessianCache::in_memory());
        assert_eq!(reopened.persist_in(&dir).unwrap(), 4);
        let fresh = CalculatorRegistry::native().with_hessian_cache(Arc::clone(&reopened));
        let calc2 = fresh
            .create("gfnff", &CalculatorOptions::default(), &sys)
            .unwrap();
        assert!(same(
            &first,
            &calc2
                .evaluate(&sys, &EvalRequest::ENERGY_GRAD_HESS)
                .unwrap()
        ));
        assert_eq!(fresh.counts().hessians, 0);
        // A damaged tail: the records before it are kept.
        let path = dir.join(CACHE_FILE);
        let mut bytes = std::fs::read(&path).unwrap();
        let len = bytes.len();
        bytes.truncate(len - 5);
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(HessianCache::in_memory().persist_in(&dir).unwrap(), 3);
        // A budget of nothing keeps nothing; one that holds one Hessian reads older ones from
        // the file.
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
        let small = HessianCache::with_budget(8 * (81 + 9));
        assert_eq!(small.persist_in(&dir).unwrap(), 3);
        let identity = {
            let state = small.state.lock().unwrap();
            assert!(state.entries[0].value.is_some() && state.entries[1].value.is_none());
            state.entries[1].key.identity.clone()
        };
        assert!(small.lookup(&identity, &far, 0).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
