//! Interruption and restart for every command: a journal of evaluations.
//!
//! Every evaluation a run makes is appended to `evaluations.journal` in the run directory as a
//! checksummed record (structure, request, result) and written to the file before the run goes
//! on. A run restarted from the same settings rebuilds the same deterministic state machines,
//! and [`JournaledCalculator`] answers their evaluations from the journal instead of the program
//! as long as the requested structure matches a recorded one; from the first mismatch on (or
//! when the journal is used up) the program runs again and the journal grows. No algorithm
//! needs code of its own to be restartable, and a run killed at any moment loses at most the
//! evaluation in flight (a truncated last record is ignored).
//!
//! Records are matched by calculator label, electronic state, request, and positions (within
//! [`MATCH_TOLERANCE_BOHR`]), not by order, so evaluations made in parallel (path images) replay
//! correctly. Of the records that match, one of the identical structure comes first, and
//! among those the earliest, so that a run whose successive structures lie within the
//! tolerance of each other (an optimization near its convergence) replays exactly; a record of
//! the kind of the request (with or without a Hessian) comes before one of the other kind. The
//! records not taken yet are kept in a hash index by label, kind, and the cells of a grid of
//! the coordinates (a record near a line of the grid is filed on both sides of it), so that a
//! request looks at the few records of its cell and not at all of them.
//!
//! Format: a header of eight bytes, then records `u32 length | payload | u32 CRC-32(payload)`,
//! little endian. A record whose length, checksum, or contents do not read ends the journal:
//! it and everything after it are dropped when the journal is opened again.
//!
//! - Version 1 (`MOPTJRN1`, mopt-rs up to 2.1.1): every payload is one evaluation with all of
//!   its parts ([`EvalRecord`]'s order: the label, the state, the positions, the gradient, the
//!   energy, the whole Hessian, then a byte of flags and the parts that follow it). A journal
//!   of version 1 is read as before; a run that is continued on one converts it once, without
//!   losing a bit, to version 2 (written to a new file that replaces the old one when it is
//!   complete) and appends records of version 2.
//! - Version 2 (`MOPTJRN2`): every payload is one evaluation, in varints (LEB128) and `f64`s: a
//!   varint of flags; the texts (a length and UTF-8) and lists of numbers (a count and the
//!   numbers) that the journal does not have yet, which get the next numbers of their kind
//!   (from 0) and are named by them from then on; the number of the text of its label (and of
//!   its description); its charge and multiplicity (zigzag) and state; the positions; the
//!   energy; the length of the gradient, and the gradient when the request asked for one; the
//!   Hessian (its upper triangle, and where the matrix is not symmetric to the bit the
//!   exclusive or of the bits of every number below the diagonal with its mirror image as
//!   varints, or the whole matrix where those would take more room); the number of the list of
//!   its cell; the stress; the followed state; the
//!   number of the list of its relaxed environment; the strain Hessian; and a sequence number
//!   across the journals of a run (the mapper's). A description, a label, a cell, or an
//!   environment that comes again is written once.
//!
//! MultiOptPy: no counterpart (new in mopt-rs) (MultiOptPy cannot resume a run).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use faer::{Col, Mat};

use crate::core_infra::viz::checksum::crc32;
use crate::domain::{EvalOutput, EvalRequest, MolecularSystem, Orbitals, Quantity};
use crate::error::{MoptError, MoptResult};
use crate::pes::replay::{ReplaySource, Replayed};
use crate::pes::Calculator;

/// File name of the journal in a run directory.
pub const JOURNAL_FILE: &str = "evaluations.journal";
/// Largest coordinate difference (Bohr) for a recorded evaluation to answer a request.
pub const MATCH_TOLERANCE_BOHR: f64 = 1e-9;

/// The header of a journal of version 1 (mopt-rs up to 2.1.1).
const MAGIC_V1: &[u8; 8] = b"MOPTJRN1";
/// The header of a journal of version 2.
const MAGIC_V2: &[u8; 8] = b"MOPTJRN2";

/// The flags of an evaluation of version 2.
const F_GRADIENT: u64 = 1;
const F_HESSIAN: u64 = 1 << 1;
const F_TRIANGLE: u64 = 1 << 2;
const F_CELL: u64 = 1 << 3;
const F_STRESS: u64 = 1 << 4;
const F_STATE_ROOT: u64 = 1 << 5;
const F_ENVIRONMENT: u64 = 1 << 6;
const F_IDENTITY: u64 = 1 << 7;
const F_STRAIN: u64 = 1 << 8;
const F_SEQUENCE: u64 = 1 << 9;
/// A gradient kept although the request asked for none (a record converted from version 1,
/// which kept every gradient).
const F_KEPT_GRADIENT: u64 = 1 << 10;
/// The record defines texts and lists of numbers of the dictionary of the journal.
const F_DEFINES: u64 = 1 << 11;
/// The Hessian (with [`F_TRIANGLE`]) is not symmetric to the bit: after its upper triangle
/// come the bits in which every number below the diagonal differs from its mirror image
/// (exclusive or, as varints: a few bytes where the two differ in their last bits).
const F_MIRROR: u64 = 1 << 12;
const F_ALL: u64 = (1 << 13) - 1;

/// The lists of numbers of the latest records that a journal compares a new one with, so that
/// a cell or a relaxed environment that comes again is written once.
const RECENT_LISTS: usize = 16;

/// One recorded evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalRecord {
    /// Calculator label (for runs with several calculators).
    pub calculator: String,
    /// Total charge.
    pub charge: i64,
    /// Multiplicity.
    pub multiplicity: i64,
    /// Electronic state root.
    pub excited_state: u64,
    /// Whether the stored gradient is available for replay.
    pub has_gradient: bool,
    /// Whether the Hessian was computed.
    pub has_hessian: bool,
    /// Positions (Bohr, flat).
    pub positions_bohr: Vec<f64>,
    /// Energy (Hartree).
    pub energy: f64,
    /// Gradient (Hartree/Bohr). In a journal of version 2 the gradient of a request that asked
    /// for none is not kept: it reads as zeros of its length.
    pub gradient: Vec<f64>,
    /// Hessian (row-major), when computed.
    pub hessian: Option<Vec<f64>>,
    /// Lattice vectors (Bohr, row by row) of a structure in a cell.
    pub cell_bohr: Option<[f64; 9]>,
    /// Stress (Hartree/Bohr^3, row by row), when the calculator gave one.
    pub stress: Option<[f64; 9]>,
    /// Where states are followed between structures (`pes::followed`): the index (0: the
    /// lowest) of the state by energy that the evaluation was for.
    pub state_root: Option<u64>,
    /// Where the calculator relaxes a part of the structure (ONIOM microiterations): its
    /// relaxed coordinates (flat, Bohr).
    pub environment: Option<Vec<f64>>,
    /// The description of the calculator (method, basis, settings), so that the journals of a
    /// workflow, whose commands have calculators of other levels under the same label, answer
    /// a request only with an evaluation of the same calculator ([`ReplayPool`]).
    pub identity: Option<String>,
    /// The second derivatives along the strain of the cell, when the calculator gave them
    /// ([`crate::domain::StrainHessian`]): the 81 of the strain row by row, then the mixed
    /// block (`3N x 9`) row by row.
    pub strain_hessian: Option<Vec<f64>>,
}

/// The lattice vectors of `sys` as nine numbers.
fn cell_of(sys: &MolecularSystem) -> Option<[f64; 9]> {
    sys.cell.as_ref().map(|c| {
        let mut flat = [0.0; 9];
        for k in 0..3 {
            flat[3 * k..3 * k + 3].copy_from_slice(&c.lattice_vector(k).value());
        }
        flat
    })
}

impl EvalRecord {
    fn new(
        label: &str,
        sys: &MolecularSystem,
        req: &EvalRequest,
        out: &EvalOutput,
        state_root: Option<usize>,
        environment: Option<Vec<f64>>,
        identity: Option<String>,
    ) -> Self {
        let hessian = out.hessian_bohr.as_ref().map(|h| {
            let n = h.nrows();
            (0..n * n).map(|k| h[(k / n, k % n)]).collect()
        });
        Self {
            calculator: label.to_string(),
            charge: i64::from(sys.spin_charge.charge),
            multiplicity: i64::from(sys.spin_charge.multiplicity),
            excited_state: req.excited_state as u64,
            has_gradient: req.need_gradient || req.need_hessian,
            has_hessian: hessian.is_some(),
            positions_bohr: sys.coords_flat_bohr().iter().copied().collect(),
            energy: out.energy.value(),
            gradient: out.gradient_bohr.iter().copied().collect(),
            hessian,
            cell_bohr: cell_of(sys),
            stress: out.stress.map(|s| std::array::from_fn(|k| s[k / 3][k % 3])),
            state_root: state_root.map(|root| root as u64),
            environment,
            identity,
            strain_hessian: out.strain_hessian.as_ref().map(|h| {
                let mut flat: Vec<f64> = h.strain.iter().flatten().copied().collect();
                for i in 0..h.mixed.nrows() {
                    flat.extend((0..9).map(|k| h.mixed[(i, k)]));
                }
                flat
            }),
        }
    }

    /// Whether this record answers `req` at `sys` for calculator `label`.
    pub fn answers(&self, label: &str, sys: &MolecularSystem, req: &EvalRequest) -> bool {
        let x = sys.coords_flat_bohr();
        self.calculator == label
            && self.charge == i64::from(sys.spin_charge.charge)
            && self.multiplicity == i64::from(sys.spin_charge.multiplicity)
            && self.excited_state == req.excited_state as u64
            && (self.has_gradient || !req.need_gradient)
            && (self.has_hessian || !req.need_hessian)
            && match (&self.cell_bohr, cell_of(sys)) {
                (None, None) => true,
                (Some(a), Some(b)) => a
                    .iter()
                    .zip(&b)
                    .all(|(p, q)| (p - q).abs() <= MATCH_TOLERANCE_BOHR),
                _ => false,
            }
            && self.positions_bohr.len() == x.nrows()
            && self
                .positions_bohr
                .iter()
                .zip(x.iter())
                .all(|(a, b)| (a - b).abs() <= MATCH_TOLERANCE_BOHR)
    }

    fn output(&self, req: &EvalRequest) -> EvalOutput {
        let n = self.gradient.len();
        let mut out = EvalOutput::energy_gradient(
            Quantity::new(self.energy),
            Col::from_fn(n, |i| self.gradient[i]),
        );
        if req.need_hessian {
            out.hessian_bohr = self
                .hessian
                .as_ref()
                .map(|h| Mat::from_fn(n, n, |i, j| h[i * n + j]));
        }
        out.stress = self
            .stress
            .map(|s| std::array::from_fn(|a| std::array::from_fn(|b| s[3 * a + b])));
        if req.need_hessian && req.need_stress {
            out.strain_hessian = self.strain_hessian.as_ref().and_then(|flat| {
                (flat.len() == 81 + 9 * n).then(|| crate::domain::StrainHessian {
                    strain: std::array::from_fn(|x| std::array::from_fn(|y| flat[9 * x + y])),
                    mixed: Mat::from_fn(n, 9, |i, k| flat[81 + 9 * i + k]),
                })
            });
        }
        out
    }

    /// The payload of this record in a journal of version 1.
    fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(64 + 8 * (2 * self.gradient.len()));
        let s = self.calculator.as_bytes();
        b.extend_from_slice(&(s.len() as u32).to_le_bytes());
        b.extend_from_slice(s);
        b.extend_from_slice(&self.charge.to_le_bytes());
        b.extend_from_slice(&self.multiplicity.to_le_bytes());
        b.extend_from_slice(&self.excited_state.to_le_bytes());
        b.push(u8::from(self.has_hessian));
        for v in [&self.positions_bohr, &self.gradient] {
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            v.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        }
        b.extend_from_slice(&self.energy.to_le_bytes());
        if let Some(h) = &self.hessian {
            b.extend_from_slice(&(h.len() as u64).to_le_bytes());
            h.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        }
        // The cell, the stress, the followed state, the relaxed environment, the identity, and
        // the strain Hessian follow as an extension: a byte of flags, then nine numbers for
        // each of the first two, one whole number for the third, a counted list of numbers for
        // the fourth, a counted text for the fifth, and a counted list for the sixth.
        // Bit 7 distinguishes explicit gradient presence (bit 6) from older records.
        {
            b.push(
                u8::from(self.cell_bohr.is_some())
                    | (u8::from(self.stress.is_some()) << 1)
                    | (u8::from(self.state_root.is_some()) << 2)
                    | (u8::from(self.environment.is_some()) << 3)
                    | (u8::from(self.identity.is_some()) << 4)
                    | (u8::from(self.strain_hessian.is_some()) << 5)
                    | (u8::from(self.has_gradient) << 6)
                    | 128,
            );
            for nine in [&self.cell_bohr, &self.stress].into_iter().flatten() {
                nine.iter()
                    .for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
            }
            if let Some(root) = self.state_root {
                b.extend_from_slice(&root.to_le_bytes());
            }
            if let Some(env) = &self.environment {
                b.extend_from_slice(&(env.len() as u64).to_le_bytes());
                env.iter()
                    .for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
            }
            if let Some(identity) = &self.identity {
                let text = identity.as_bytes();
                b.extend_from_slice(&(text.len() as u32).to_le_bytes());
                b.extend_from_slice(text);
            }
            if let Some(strain) = &self.strain_hessian {
                b.extend_from_slice(&(strain.len() as u64).to_le_bytes());
                strain
                    .iter()
                    .for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
            }
        }
        b
    }

    /// A record from its payload in a journal of version 1.
    fn decode(b: &[u8]) -> Option<Self> {
        let mut r = Reader { b, at: 0 };
        let n = r.u32()? as usize;
        let calculator = String::from_utf8(r.bytes(n)?.to_vec()).ok()?;
        let charge = r.i64()?;
        let multiplicity = r.i64()?;
        let excited_state = r.u64()?;
        let has_hessian = r.bytes(1)?[0] != 0;
        let positions_bohr = r.f64s()?;
        let gradient = r.f64s()?;
        let energy = r.f64()?;
        let hessian = if has_hessian { Some(r.f64s()?) } else { None };
        let (mut cell_bohr, mut stress, mut state_root, mut environment, mut identity) =
            (None, None, None, None, None);
        // Older records did not distinguish a zero gradient from an energy-only
        // placeholder. Only reuse a gradient whose presence can be established.
        let mut has_gradient = has_hessian || gradient.iter().any(|&g| g != 0.0);
        let mut strain_hessian = None;
        if r.at < b.len() {
            let flags = r.bytes(1)?[0];
            if flags & 128 != 0 {
                has_gradient = flags & 64 != 0;
            }
            if flags & 1 != 0 {
                cell_bohr = Some(r.nine()?);
            }
            if flags & 2 != 0 {
                stress = Some(r.nine()?);
            }
            if flags & 4 != 0 {
                state_root = Some(r.u64()?);
            }
            if flags & 8 != 0 {
                environment = Some(r.f64s()?);
            }
            if flags & 16 != 0 {
                let n = r.u32()? as usize;
                identity = Some(String::from_utf8(r.bytes(n)?.to_vec()).ok()?);
            }
            if flags & 32 != 0 {
                strain_hessian = Some(r.f64s()?);
            }
        }
        (r.at == b.len()).then_some(Self {
            calculator,
            charge,
            multiplicity,
            excited_state,
            has_hessian,
            has_gradient,
            positions_bohr,
            energy,
            gradient,
            hessian,
            cell_bohr,
            stress,
            state_root,
            environment,
            identity,
            strain_hessian,
        })
    }
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn bytes(&mut self, n: usize) -> Option<&[u8]> {
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    fn arr<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.bytes(N)?.try_into().ok()
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.arr()?))
    }
    fn i64(&mut self) -> Option<i64> {
        Some(i64::from_le_bytes(self.arr()?))
    }
    fn f64(&mut self) -> Option<f64> {
        Some(f64::from_le_bytes(self.arr()?))
    }
    fn f64s(&mut self) -> Option<Vec<f64>> {
        let n = usize::try_from(self.u64()?).ok()?;
        self.f64n(n)
    }
    /// `n` numbers (no more than the payload can hold).
    fn f64n(&mut self, n: usize) -> Option<Vec<f64>> {
        if n > self.b.len().saturating_sub(self.at) / 8 {
            return None;
        }
        (0..n).map(|_| self.f64()).collect()
    }
    fn nine(&mut self) -> Option<[f64; 9]> {
        let mut out = [0.0; 9];
        for value in &mut out {
            *value = self.f64()?;
        }
        Some(out)
    }
    /// An unsigned LEB128 number.
    fn varint(&mut self) -> Option<u64> {
        let mut value = 0_u64;
        for shift in (0..64).step_by(7) {
            let byte = self.bytes(1)?[0];
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Some(value);
            }
        }
        None
    }
    fn count(&mut self) -> Option<usize> {
        usize::try_from(self.varint()?).ok()
    }
}

/// Append `value` as an unsigned LEB128 number.
fn put_varint(b: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        b.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    b.push(value as u8);
}

/// A signed number as an unsigned one, small for small magnitudes.
fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

fn unzigzag(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

fn put_f64s(b: &mut Vec<u8>, values: &[f64]) {
    values
        .iter()
        .for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
}

/// Whether `a` and `b` are the same numbers, bit for bit.
fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Append the record with `payload` to `out`: its length, the payload, its checksum.
fn frame(out: &mut Vec<u8>, payload: &[u8]) -> MoptResult<()> {
    let len = u32::try_from(payload.len())
        .map_err(|_| MoptError::calc("evaluation record too large for the journal"))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc32(payload).to_le_bytes());
    Ok(())
}

/// The order of a square matrix of `len` numbers, if it is one.
fn square_order(len: usize) -> Option<usize> {
    let n = (len as f64).sqrt().round() as usize;
    (n * n == len).then_some(n)
}

/// The texts and lists of numbers of a journal of version 2, by their numbers (as read).
#[derive(Debug, Default)]
struct Dictionary {
    texts: Vec<String>,
    lists: Vec<Vec<f64>>,
}

/// What the dictionary of a journal of version 2 has, for the records appended to it.
#[derive(Debug, Default)]
struct Written {
    texts: HashMap<String, u64>,
    text_count: u64,
    /// The latest lists written, with their numbers.
    recent: VecDeque<(u64, Vec<f64>)>,
    list_count: u64,
}

impl Written {
    fn of(dictionary: &Dictionary) -> Self {
        let skip = dictionary.lists.len().saturating_sub(RECENT_LISTS);
        Self {
            texts: dictionary
                .texts
                .iter()
                .enumerate()
                .map(|(k, t)| (t.clone(), k as u64))
                .collect(),
            text_count: dictionary.texts.len() as u64,
            recent: dictionary
                .lists
                .iter()
                .enumerate()
                .skip(skip)
                .map(|(k, l)| (k as u64, l.clone()))
                .collect(),
            list_count: dictionary.lists.len() as u64,
        }
    }

    fn commit(&mut self, staged: Staged) {
        for text in staged.texts {
            self.texts.insert(text, self.text_count);
            self.text_count += 1;
        }
        for list in staged.lists {
            if self.recent.len() >= RECENT_LISTS {
                self.recent.pop_front();
            }
            self.recent.push_back((self.list_count, list));
            self.list_count += 1;
        }
    }
}

/// One record appended to a journal of version 2: the texts and lists that are new to its
/// dictionary (taken into it once the record is in the file), and the bytes of the record.
#[derive(Default)]
struct Staged {
    texts: Vec<String>,
    lists: Vec<Vec<f64>>,
    bytes: Vec<u8>,
}

impl Staged {
    fn text(&mut self, written: &Written, text: &str) -> u64 {
        if let Some(&k) = written.texts.get(text) {
            return k;
        }
        if let Some(k) = self.texts.iter().position(|t| t == text) {
            return written.text_count + k as u64;
        }
        self.texts.push(text.to_string());
        written.text_count + self.texts.len() as u64 - 1
    }

    fn list(&mut self, written: &Written, values: &[f64]) -> u64 {
        if let Some((k, _)) = written
            .recent
            .iter()
            .rev()
            .find(|(_, l)| same_bits(l, values))
        {
            return *k;
        }
        if let Some(k) = self.lists.iter().position(|l| same_bits(l, values)) {
            return written.list_count + k as u64;
        }
        self.lists.push(values.to_vec());
        written.list_count + self.lists.len() as u64 - 1
    }

    /// Stage `rec` (with the sequence number `sequence`): the texts and lists it names that
    /// the journal does not have yet, then the evaluation. `keep_gradient`: keep a gradient
    /// that was not asked for (a conversion from version 1).
    fn evaluation(
        &mut self,
        written: &Written,
        rec: &EvalRecord,
        sequence: Option<u64>,
        keep_gradient: bool,
    ) -> MoptResult<()> {
        let label = self.text(written, &rec.calculator);
        let identity = rec.identity.as_deref().map(|t| self.text(written, t));
        let cell = rec.cell_bohr.map(|c| self.list(written, &c));
        let environment = rec.environment.as_deref().map(|e| self.list(written, e));
        let asked = rec.has_gradient || rec.has_hessian;
        let kept = !asked && keep_gradient && rec.gradient.iter().any(|g| g.to_bits() != 0);
        // The Hessian: its upper triangle, and where the matrix is not symmetric to the bit the
        // differences of the numbers below the diagonal from their mirror images (or the whole
        // matrix, where those take more room than the numbers).
        let hessian = rec.hessian.as_deref().map(|h| {
            let triangle = square_order(h.len()).and_then(|n| {
                let mut mirror = Vec::new();
                let mut symmetric = true;
                for i in 0..n {
                    for j in 0..i {
                        let x = h[i * n + j].to_bits() ^ h[j * n + i].to_bits();
                        symmetric &= x == 0;
                        put_varint(&mut mirror, x);
                    }
                }
                if symmetric {
                    Some((n, None))
                } else {
                    (mirror.len() < 4 * n * n.saturating_sub(1)).then_some((n, Some(mirror)))
                }
            });
            (h, triangle)
        });
        let mut flags = 0;
        for (on, flag) in [
            (asked, F_GRADIENT),
            (hessian.is_some(), F_HESSIAN),
            (
                hessian.as_ref().is_some_and(|(_, t)| t.is_some()),
                F_TRIANGLE,
            ),
            (
                hessian
                    .as_ref()
                    .is_some_and(|(_, t)| t.as_ref().is_some_and(|(_, m)| m.is_some())),
                F_MIRROR,
            ),
            (cell.is_some(), F_CELL),
            (rec.stress.is_some(), F_STRESS),
            (rec.state_root.is_some(), F_STATE_ROOT),
            (environment.is_some(), F_ENVIRONMENT),
            (identity.is_some(), F_IDENTITY),
            (rec.strain_hessian.is_some(), F_STRAIN),
            (sequence.is_some(), F_SEQUENCE),
            (kept, F_KEPT_GRADIENT),
            (!self.texts.is_empty() || !self.lists.is_empty(), F_DEFINES),
        ] {
            if on {
                flags |= flag;
            }
        }
        let mut p = Vec::with_capacity(
            32 + 8 * (rec.positions_bohr.len() + rec.gradient.len())
                + rec.hessian.as_ref().map_or(0, |h| 4 * h.len() + 32),
        );
        put_varint(&mut p, flags);
        if flags & F_DEFINES != 0 {
            put_varint(&mut p, self.texts.len() as u64);
            for text in &self.texts {
                put_varint(&mut p, text.len() as u64);
                p.extend_from_slice(text.as_bytes());
            }
            put_varint(&mut p, self.lists.len() as u64);
            for list in &self.lists {
                put_varint(&mut p, list.len() as u64);
                put_f64s(&mut p, list);
            }
        }
        put_varint(&mut p, label);
        if let Some(k) = identity {
            put_varint(&mut p, k);
        }
        put_varint(&mut p, zigzag(rec.charge));
        put_varint(&mut p, zigzag(rec.multiplicity));
        put_varint(&mut p, rec.excited_state);
        put_varint(&mut p, rec.positions_bohr.len() as u64);
        put_f64s(&mut p, &rec.positions_bohr);
        p.extend_from_slice(&rec.energy.to_le_bytes());
        put_varint(&mut p, rec.gradient.len() as u64);
        if asked || kept {
            put_f64s(&mut p, &rec.gradient);
        }
        match hessian {
            Some((h, Some((n, mirror)))) => {
                put_varint(&mut p, n as u64);
                for i in 0..n {
                    put_f64s(&mut p, &h[i * n + i..(i + 1) * n]);
                }
                if let Some(mirror) = mirror {
                    p.extend_from_slice(&mirror);
                }
            }
            Some((h, None)) => {
                put_varint(&mut p, h.len() as u64);
                put_f64s(&mut p, h);
            }
            None => {}
        }
        if let Some(k) = cell {
            put_varint(&mut p, k);
        }
        if let Some(stress) = &rec.stress {
            put_f64s(&mut p, stress);
        }
        if let Some(root) = rec.state_root {
            put_varint(&mut p, root);
        }
        if let Some(k) = environment {
            put_varint(&mut p, k);
        }
        if let Some(strain) = &rec.strain_hessian {
            put_varint(&mut p, strain.len() as u64);
            put_f64s(&mut p, strain);
        }
        if let Some(s) = sequence {
            put_varint(&mut p, s);
        }
        frame(&mut self.bytes, &p)
    }
}

/// An evaluation from its payload in a journal of version 2, with its sequence number, and the
/// texts and lists of numbers it adds to the dictionary `dict` (which the evaluation names
/// after those of `dict`).
#[allow(clippy::type_complexity)]
fn decode_v2(
    r: &mut Reader<'_>,
    dict: &Dictionary,
) -> Option<(EvalRecord, Option<u64>, Dictionary)> {
    let flags = r.varint()?;
    if flags & !F_ALL != 0 {
        return None;
    }
    let on = |flag: u64| flags & flag != 0;
    let mut new = Dictionary::default();
    if on(F_DEFINES) {
        for _ in 0..r.count()? {
            let n = r.count()?;
            new.texts
                .push(String::from_utf8(r.bytes(n)?.to_vec()).ok()?);
        }
        for _ in 0..r.count()? {
            let n = r.count()?;
            new.lists.push(r.f64n(n)?);
        }
    }
    let text = |k: u64| {
        let k = usize::try_from(k).ok()?;
        match k.checked_sub(dict.texts.len()) {
            None => dict.texts.get(k).cloned(),
            Some(j) => new.texts.get(j).cloned(),
        }
    };
    let list = |k: u64| {
        let k = usize::try_from(k).ok()?;
        match k.checked_sub(dict.lists.len()) {
            None => dict.lists.get(k).cloned(),
            Some(j) => new.lists.get(j).cloned(),
        }
    };
    let calculator = text(r.varint()?)?;
    let identity = if on(F_IDENTITY) {
        Some(text(r.varint()?)?)
    } else {
        None
    };
    let charge = unzigzag(r.varint()?);
    let multiplicity = unzigzag(r.varint()?);
    let excited_state = r.varint()?;
    let n = r.count()?;
    let positions_bohr = r.f64n(n)?;
    let energy = r.f64()?;
    let g = r.count()?;
    let has_gradient = on(F_GRADIENT);
    let gradient = if has_gradient || on(F_KEPT_GRADIENT) {
        r.f64n(g)?
    } else {
        vec![0.0; g]
    };
    if on(F_MIRROR) && !on(F_TRIANGLE) {
        return None;
    }
    let hessian = match (on(F_HESSIAN), on(F_TRIANGLE)) {
        (true, true) => {
            let m = r.count()?;
            if m.checked_mul(m.checked_add(1)?)? / 2 > r.b.len().saturating_sub(r.at) / 8 {
                return None;
            }
            let mut h = vec![0.0; m * m];
            for i in 0..m {
                for j in i..m {
                    let v = r.f64()?;
                    h[i * m + j] = v;
                    h[j * m + i] = v;
                }
            }
            if on(F_MIRROR) {
                for i in 0..m {
                    for j in 0..i {
                        let x = r.varint()?;
                        h[i * m + j] = f64::from_bits(h[j * m + i].to_bits() ^ x);
                    }
                }
            }
            Some(h)
        }
        (true, false) => {
            let c = r.count()?;
            Some(r.f64n(c)?)
        }
        (false, true) => return None,
        (false, false) => None,
    };
    let cell_bohr = if on(F_CELL) {
        Some(<[f64; 9]>::try_from(list(r.varint()?)?).ok()?)
    } else {
        None
    };
    let stress = if on(F_STRESS) { Some(r.nine()?) } else { None };
    let state_root = if on(F_STATE_ROOT) {
        Some(r.varint()?)
    } else {
        None
    };
    let environment = if on(F_ENVIRONMENT) {
        Some(list(r.varint()?)?)
    } else {
        None
    };
    let strain_hessian = if on(F_STRAIN) {
        let c = r.count()?;
        Some(r.f64n(c)?)
    } else {
        None
    };
    let sequence = if on(F_SEQUENCE) {
        Some(r.varint()?)
    } else {
        None
    };
    (r.at == r.b.len()).then_some((
        EvalRecord {
            calculator,
            charge,
            multiplicity,
            excited_state,
            has_gradient,
            has_hessian: hessian.is_some(),
            positions_bohr,
            energy,
            gradient,
            hessian,
            cell_bohr,
            stress,
            state_root,
            environment,
            identity,
            strain_hessian,
        },
        sequence,
        new,
    ))
}

/// What a journal file holds.
#[derive(Debug, Default)]
struct Contents {
    /// 0: no journal (a missing or empty file), else 1 or 2.
    version: u8,
    records: Vec<EvalRecord>,
    sequences: Vec<Option<u64>>,
    /// The length of the part that reads.
    valid: u64,
    dictionary: Dictionary,
}

/// Read the journal at `path`: a missing file is empty, a damaged tail is dropped.
fn read_contents(path: &Path) -> MoptResult<Contents> {
    let mut data = Vec::new();
    match File::open(path) {
        Ok(mut f) => {
            f.read_to_end(&mut data)?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Contents::default()),
        Err(e) => return Err(e.into()),
    }
    if data.is_empty() {
        return Ok(Contents::default());
    }
    let version = match data.get(..8) {
        Some(m) if m == MAGIC_V1 => 1,
        Some(m) if m == MAGIC_V2 => 2,
        _ => {
            return Err(MoptError::config(format!(
                "{} is not a mopt-rs evaluation journal",
                path.display()
            )))
        }
    };
    let mut out = Contents {
        version,
        ..Contents::default()
    };
    let mut at = MAGIC_V1.len();
    while let Some(len) = data
        .get(at..at + 4)
        .and_then(|b| b.try_into().ok())
        .map(|b: [u8; 4]| u32::from_le_bytes(b) as usize)
    {
        let (start, end) = (at + 4, at + 4 + len);
        let (Some(payload), Some(sum)) = (data.get(start..end), data.get(end..end + 4)) else {
            break;
        };
        let sum = u32::from_le_bytes([sum[0], sum[1], sum[2], sum[3]]);
        if crc32(payload) != sum || !take_payload(&mut out, payload) {
            break;
        }
        at = end + 4;
    }
    out.valid = at as u64;
    Ok(out)
}

/// Take the record of `payload` into `out`; false if it does not read.
fn take_payload(out: &mut Contents, payload: &[u8]) -> bool {
    if out.version == 1 {
        let Some(rec) = EvalRecord::decode(payload) else {
            return false;
        };
        out.records.push(rec);
        out.sequences.push(None);
        return true;
    }
    let mut r = Reader { b: payload, at: 0 };
    let Some((rec, sequence, new)) = decode_v2(&mut r, &out.dictionary) else {
        return false;
    };
    out.records.push(rec);
    out.sequences.push(sequence);
    out.dictionary.texts.extend(new.texts);
    out.dictionary.lists.extend(new.lists);
    true
}

/// The records of a journal file; a missing file is empty, a damaged tail is dropped.
/// Returns the records and the length of the valid part.
pub fn read_journal(path: &Path) -> MoptResult<(Vec<EvalRecord>, u64)> {
    let contents = read_contents(path)?;
    Ok((contents.records, contents.valid))
}

/// Write `records` to `path` as a journal of version 1, as mopt-rs up to 2.1.1 wrote its
/// journals (for the tests of the restart of the runs of those versions).
#[doc(hidden)]
pub fn write_version_1(path: &Path, records: &[EvalRecord]) -> MoptResult<()> {
    let mut bytes = MAGIC_V1.to_vec();
    for rec in records {
        frame(&mut bytes, &rec.encode())?;
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

/// The records of a journal file with their sequence numbers (those the mapper gives the
/// records of its journals; `None` where a record has none).
pub fn read_journal_sequenced(path: &Path) -> MoptResult<Vec<(EvalRecord, Option<u64>)>> {
    let contents = read_contents(path)?;
    Ok(contents
        .records
        .into_iter()
        .zip(contents.sequences)
        .collect())
}

/// The evaluations of an earlier run of a workflow, from every journal under its directory,
/// offered to the journals of the commands of its next run ([`RunJournal::open_with`]). A
/// workflow restarted from its directory runs its commands again; each asks for what it asked
/// before, and an evaluation of the same calculator (label and description), state, request,
/// and identical structure answers it. Records are kept by the exact coordinates, so a lookup
/// is a hash; each record answers once. Records written before the description was recorded
/// are not offered.
pub struct ReplayPool {
    records: Mutex<HashMap<u64, Vec<EvalRecord>>>,
    offered: usize,
    taken: AtomicUsize,
}

/// The key of a record: everything that must be identical for it to answer, but the Hessian.
fn replay_key(
    label: &str,
    identity: &str,
    charge: i64,
    multiplicity: i64,
    excited_state: u64,
    positions: &[f64],
    cell: Option<[f64; 9]>,
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (label, identity, charge, multiplicity, excited_state).hash(&mut h);
    positions.len().hash(&mut h);
    positions.iter().for_each(|x| x.to_bits().hash(&mut h));
    cell.map(|c| c.map(f64::to_bits)).hash(&mut h);
    h.finish()
}

/// The journal files under `dir`, all levels (symbolic links are not followed).
fn journal_files(dir: &Path, out: &mut Vec<PathBuf>) -> MoptResult<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            journal_files(&path, out)?;
        } else if kind.is_file() && entry.file_name() == JOURNAL_FILE {
            out.push(path);
        }
    }
    Ok(())
}

impl ReplayPool {
    /// The records of every journal under `dir`.
    pub fn from_directory(dir: &Path) -> MoptResult<Self> {
        let mut files = Vec::new();
        journal_files(dir, &mut files)?;
        files.sort();
        let mut records: HashMap<u64, Vec<EvalRecord>> = HashMap::new();
        let mut offered = 0;
        for file in &files {
            for rec in read_journal(file)?.0 {
                let Some(identity) = rec.identity.as_deref() else {
                    continue;
                };
                let key = replay_key(
                    &rec.calculator,
                    identity,
                    rec.charge,
                    rec.multiplicity,
                    rec.excited_state,
                    &rec.positions_bohr,
                    rec.cell_bohr,
                );
                records.entry(key).or_default().push(rec);
                offered += 1;
            }
        }
        Ok(Self {
            records: Mutex::new(records),
            offered,
            taken: AtomicUsize::new(0),
        })
    }
}

impl ReplaySource for ReplayPool {
    fn take(
        &self,
        label: &str,
        identity: &str,
        sys: &MolecularSystem,
        req: &EvalRequest,
    ) -> Option<Replayed> {
        let x: Vec<f64> = sys.coords_flat_bohr().iter().copied().collect();
        let key = replay_key(
            label,
            identity,
            i64::from(sys.spin_charge.charge),
            i64::from(sys.spin_charge.multiplicity),
            req.excited_state as u64,
            &x,
            cell_of(sys),
        );
        let mut map = self.records.lock().ok()?;
        let list = map.get_mut(&key)?;
        let fits = |r: &EvalRecord, kind: bool| {
            (!kind || r.has_hessian == req.need_hessian)
                && r.identity.as_deref() == Some(identity)
                && r.positions_bohr.iter().zip(&x).all(|(a, b)| a == b)
                && r.answers(label, sys, req)
        };
        let at = list
            .iter()
            .position(|r| fits(r, true))
            .or_else(|| list.iter().position(|r| fits(r, false)))?;
        let rec = list.remove(at);
        self.taken.fetch_add(1, Ordering::Relaxed);
        Some(Replayed {
            output: rec.output(req),
            state_root: rec.state_root.map(|root| root as usize),
            environment: rec.environment,
        })
    }

    fn counts(&self) -> (usize, usize) {
        (self.offered, self.taken.load(Ordering::Relaxed))
    }
}

/// When the records appended to a journal are forced to the disk (`sync_data`).
///
/// Every record is written to the file at once, so a run that is stopped or killed loses
/// none: the operating system has it. Forcing it to the disk protects against a crash of the
/// machine only, and costs milliseconds each time (about 4 ms on a local disk, more on a
/// network or a mounted one), which was more than the calculation itself with a fast
/// calculator (tblite on a small molecule: 1 ms): up to 2.1.1 every record was forced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JournalSync {
    /// After every record (mopt-rs up to 2.1.1).
    Always,
    /// When the last one was at least this long ago, and when the journal is closed: the
    /// default, with [`JournalSync::DEFAULT_INTERVAL`].
    Interval(std::time::Duration),
    /// When the journal is closed only.
    Off,
}

impl JournalSync {
    /// The longest a record waits to be forced to the disk by default.
    pub const DEFAULT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(500);

    /// From the environment variable `MOPT_JOURNAL_SYNC`: `always`, `off`, `interval` (the
    /// default), or a number of seconds; anything else is the default.
    pub fn from_environment() -> Self {
        match std::env::var("MOPT_JOURNAL_SYNC") {
            Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
                "always" => Self::Always,
                "off" | "never" => Self::Off,
                other => match other.parse::<f64>() {
                    Ok(seconds) if seconds > 0.0 && seconds.is_finite() => {
                        Self::Interval(std::time::Duration::from_secs_f64(seconds))
                    }
                    _ => Self::Interval(Self::DEFAULT_INTERVAL),
                },
            },
            Err(_) => Self::Interval(Self::DEFAULT_INTERVAL),
        }
    }
}

/// An append-only journal file (of version 2; one of version 1 is converted when it is opened).
#[derive(Debug)]
pub struct Journal {
    path: PathBuf,
    file: File,
    sync: JournalSync,
    /// When the file was forced to the disk last, and whether records were written since.
    synced: std::time::Instant,
    unsynced: bool,
    /// The length of the file.
    len: u64,
    /// What its dictionary has.
    written: Written,
}

impl Drop for Journal {
    fn drop(&mut self) {
        if self.unsynced {
            // Nothing can be done about a failure here; the records are in the file.
            let _ = self.file.sync_data();
        }
    }
}

/// The file a journal of version 1 is converted into before it replaces the journal.
fn conversion_file(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".v2-conversion");
    path.with_file_name(name)
}

/// Write the records of the journal of version 1 at `path` as a journal of version 2, which
/// then replaces it: every bit of every record is kept (a gradient that was not asked for as
/// well), and every record has its place in the old file as its sequence number. A kill during
/// the conversion leaves the old journal.
fn convert_version_1(path: &Path, contents: &Contents) -> MoptResult<()> {
    let mut written = Written::default();
    let mut bytes = MAGIC_V2.to_vec();
    for (k, rec) in contents.records.iter().enumerate() {
        let mut one = Staged::default();
        one.evaluation(&written, rec, Some(k as u64), true)?;
        bytes.append(&mut one.bytes);
        written.commit(one);
    }
    let temporary = conversion_file(path);
    {
        let mut file = File::create(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(&temporary, path)?;
    Ok(())
}

impl Journal {
    /// Open (or create) the journal at `path` for appending, dropping a damaged tail; returns
    /// it with the records already in it.
    pub fn open(path: impl Into<PathBuf>) -> MoptResult<(Self, Vec<EvalRecord>)> {
        let (journal, contents) = Self::open_contents(path.into())?;
        Ok((journal, contents.records))
    }

    fn open_contents(path: PathBuf) -> MoptResult<(Self, Contents)> {
        let temporary = conversion_file(&path);
        if temporary.exists() {
            // A conversion that a kill cut off: the journal itself is whole.
            std::fs::remove_file(&temporary)?;
        }
        let mut contents = read_contents(&path)?;
        if contents.version == 1 {
            convert_version_1(&path, &contents)?;
            contents = read_contents(&path)?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        let len = if contents.valid == 0 {
            file.set_len(0)?;
            file.write_all(MAGIC_V2)?;
            MAGIC_V2.len() as u64
        } else {
            file.set_len(contents.valid)?;
            contents.valid
        };
        file.seek(SeekFrom::End(0))?;
        file.sync_data()?;
        let written = Written::of(&contents.dictionary);
        Ok((
            Self {
                path,
                file,
                sync: JournalSync::from_environment(),
                synced: std::time::Instant::now(),
                unsynced: false,
                len,
                written,
            },
            contents,
        ))
    }

    /// Force the records to the disk as `sync` says from now on (the default is read from
    /// the environment when the journal is opened, [`JournalSync::from_environment`]).
    pub fn set_sync(&mut self, sync: JournalSync) {
        self.sync = sync;
    }

    /// Where the journal is.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append `record`: it is in the file when this returns, and forced to the disk as
    /// [`JournalSync`] says.
    pub fn append(&mut self, record: &EvalRecord) -> MoptResult<()> {
        self.append_sequenced(record, None)
    }

    /// [`Self::append`] with the sequence number `sequence` (`None`: none).
    pub fn append_sequenced(
        &mut self,
        record: &EvalRecord,
        sequence: Option<u64>,
    ) -> MoptResult<()> {
        let mut staged = Staged::default();
        staged.evaluation(&self.written, record, sequence, false)?;
        if let Err(e) = self.file.write_all(&staged.bytes) {
            // What was written of the records is cut off again, so that the next append
            // follows the last whole record.
            let _ = self.file.set_len(self.len);
            let _ = self.file.seek(SeekFrom::End(0));
            return Err(e.into());
        }
        self.len += staged.bytes.len() as u64;
        self.written.commit(staged);
        let due = match self.sync {
            JournalSync::Always => true,
            JournalSync::Interval(interval) => self.synced.elapsed() >= interval,
            JournalSync::Off => false,
        };
        if due {
            self.file.sync_data()?;
            self.synced = std::time::Instant::now();
            self.unsynced = false;
        } else {
            self.unsynced = true;
        }
        Ok(())
    }
}

/// The grid of the index of the records not taken yet: cells of 2^-10 Bohr, far above
/// [`MATCH_TOLERANCE_BOHR`].
const GRID_PER_BOHR: f64 = 1024.0;
/// A coordinate this close to a line of the grid (in cells; twice the tolerance) is filed in
/// the cells on both sides of it.
const GRID_MARGIN: f64 = 2.0 * MATCH_TOLERANCE_BOHR * GRID_PER_BOHR;
/// A record with more coordinates than this near lines of the grid is looked at by every
/// request (it would be filed in 2^N cells).
const MAX_NEAR_LINES: usize = 6;

/// The cells of the grid of the coordinates `x`, and the coordinates near a line of the grid
/// with the cell on the other side; `None` for coordinates that are not finite or too large.
fn grid_cells(x: impl Iterator<Item = f64>) -> Option<(Vec<i64>, Vec<(usize, i64)>)> {
    let mut cells = Vec::new();
    let mut near = Vec::new();
    for (i, v) in x.enumerate() {
        let y = v * GRID_PER_BOHR;
        if !y.is_finite() || y.abs() > 1e15 {
            return None;
        }
        let floor = y.floor();
        let fraction = y - floor;
        let c = floor as i64;
        if fraction <= GRID_MARGIN {
            near.push((i, c - 1));
        } else if 1.0 - fraction <= GRID_MARGIN {
            near.push((i, c + 1));
        }
        cells.push(c);
    }
    Some((cells, near))
}

/// The key of a cell of the index for records of `label` with (`hessian`) or without a
/// Hessian.
fn cell_key(label: &str, hessian: bool, cells: &[i64]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (label, hessian).hash(&mut h);
    cells.hash(&mut h);
    h.finish()
}

/// The keys of the cells `rec` is filed in, or `None` when every request looks at it.
fn record_keys(rec: &EvalRecord) -> Option<Vec<u64>> {
    let (cells, near) = grid_cells(rec.positions_bohr.iter().copied())?;
    if near.len() > MAX_NEAR_LINES {
        return None;
    }
    let mut keys = Vec::with_capacity(1 << near.len());
    for mask in 0_usize..1 << near.len() {
        let mut changed = cells.clone();
        for (bit, &(i, other)) in near.iter().enumerate() {
            if mask & (1 << bit) != 0 {
                changed[i] = other;
            }
        }
        keys.push(cell_key(&rec.calculator, rec.has_hessian, &changed));
    }
    Some(keys)
}

/// The records of a journal that a restarted run has not taken yet, in the order of the file,
/// with the index that finds those that may answer a request.
#[derive(Debug, Default)]
struct Pending {
    records: Vec<Option<EvalRecord>>,
    left: usize,
    cells: HashMap<u64, Vec<usize>>,
    /// The records that every request looks at.
    everywhere: Vec<usize>,
}

impl Pending {
    fn new(records: Vec<EvalRecord>) -> Self {
        let mut out = Self::default();
        for rec in records {
            let k = out.records.len();
            match record_keys(&rec) {
                Some(keys) => {
                    for key in keys {
                        out.cells.entry(key).or_default().push(k);
                    }
                }
                None => out.everywhere.push(k),
            }
            out.records.push(Some(rec));
            out.left += 1;
        }
        out
    }

    /// The records that may answer a request of `label` at `x`, in the order of the file.
    fn candidates(&self, label: &str, x: &Col<f64>) -> Vec<usize> {
        let mut found = self.everywhere.clone();
        match grid_cells(x.iter().copied()) {
            Some((cells, _)) => {
                for hessian in [true, false] {
                    if let Some(list) = self.cells.get(&cell_key(label, hessian, &cells)) {
                        found.extend_from_slice(list);
                    }
                }
            }
            // A request off the grid: every record.
            None => found.extend((0..self.records.len()).filter(|&k| self.records[k].is_some())),
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    /// The record that answers `req` at `sys` for `label`, taken out: of those that answer,
    /// one of the identical structure first, then any within the tolerance; among those one
    /// of the kind of the request (with or without a Hessian) first; and the earliest.
    fn take(
        &mut self,
        label: &str,
        sys: &MolecularSystem,
        req: &EvalRequest,
    ) -> Option<EvalRecord> {
        let x = sys.coords_flat_bohr();
        let candidates = self.candidates(label, &x);
        let identical = |r: &EvalRecord| {
            r.positions_bohr.len() == x.nrows()
                && r.positions_bohr.iter().zip(x.iter()).all(|(a, b)| a == b)
        };
        let pick = |exact: bool, kind: bool| {
            candidates.iter().copied().find(|&k| {
                self.records[k].as_ref().is_some_and(|r| {
                    (!kind || r.has_hessian == req.need_hessian)
                        && (!exact || identical(r))
                        && r.answers(label, sys, req)
                })
            })
        };
        let found = pick(true, true)
            .or_else(|| pick(true, false))
            .or_else(|| pick(false, true))
            .or_else(|| pick(false, false))?;
        self.remove(found)
    }

    fn remove(&mut self, k: usize) -> Option<EvalRecord> {
        let rec = self.records.get_mut(k)?.take()?;
        self.left -= 1;
        match record_keys(&rec) {
            Some(keys) => {
                for key in keys {
                    if let Some(list) = self.cells.get_mut(&key) {
                        list.retain(|&i| i != k);
                        if list.is_empty() {
                            self.cells.remove(&key);
                        }
                    }
                }
            }
            None => self.everywhere.retain(|&i| i != k),
        }
        Some(rec)
    }

    /// Every record of `label`, taken out, in their order.
    fn take_label(&mut self, label: &str) -> Vec<EvalRecord> {
        let of_label: Vec<usize> = (0..self.records.len())
            .filter(|&k| {
                self.records[k]
                    .as_ref()
                    .is_some_and(|r| r.calculator == label)
            })
            .collect();
        of_label
            .into_iter()
            .filter_map(|k| self.remove(k))
            .collect()
    }
}

struct JournalState {
    journal: Journal,
    pending: Pending,
    replayed: usize,
    /// The sequence numbers of the records of the journals of a run (the mapper's).
    sequence: Option<Arc<AtomicU64>>,
}

impl JournalState {
    /// Append `rec`, with the next sequence number if the journal gives them.
    fn append(&mut self, rec: &EvalRecord) -> MoptResult<()> {
        let sequence = self
            .sequence
            .as_ref()
            .map(|s| s.fetch_add(1, Ordering::Relaxed));
        self.journal.append_sequenced(rec, sequence)
    }
}

/// A calculator whose evaluations are recorded, and answered from earlier records on restart.
pub struct JournaledCalculator<'a> {
    inner: &'a dyn Calculator,
    label: String,
    state: &'a Mutex<JournalState>,
    replay: Option<&'a dyn ReplaySource>,
}

/// Journal shared by the calculators of one run.
pub struct RunJournal {
    state: Mutex<JournalState>,
    replay: Option<Arc<dyn ReplaySource>>,
}

impl RunJournal {
    /// The journal of run directory `dir` (records already there are replayed).
    pub fn open(dir: &Path) -> MoptResult<Self> {
        Self::open_with(dir, None)
    }

    /// [`Self::open`] with the evaluations of `replay` (those of an earlier run of a workflow,
    /// [`ReplayPool`]) taken where the journal has none for a request.
    pub fn open_with(dir: &Path, replay: Option<Arc<dyn ReplaySource>>) -> MoptResult<Self> {
        Self::open_file(&dir.join(JOURNAL_FILE), Vec::new(), replay)
    }

    /// The journal file `path`, whose records come after `earlier` (records of the same
    /// evaluations in another journal, which a restart takes first).
    pub fn open_file(
        path: &Path,
        earlier: Vec<EvalRecord>,
        replay: Option<Arc<dyn ReplaySource>>,
    ) -> MoptResult<Self> {
        let (journal, contents) = Journal::open_contents(path.to_path_buf())?;
        let mut records = earlier;
        records.extend(contents.records);
        Ok(Self {
            state: Mutex::new(JournalState {
                journal,
                pending: Pending::new(records),
                replayed: 0,
                sequence: None,
            }),
            replay,
        })
    }

    /// Give the records appended from now on the sequence numbers of `sequence`, which the
    /// journals of a run share (so that the records of all of them have one order).
    pub fn set_sequence(&self, sequence: Arc<AtomicU64>) {
        if let Ok(mut st) = self.state.lock() {
            st.sequence = Some(sequence);
        }
    }

    /// The records of `label` that were not taken, taken out of this journal (for a journal of
    /// their own, [`Self::open_file`]).
    pub fn take_label(&self, label: &str) -> Vec<EvalRecord> {
        self.state
            .lock()
            .map(|mut s| s.pending.take_label(label))
            .unwrap_or_default()
    }

    /// Where the journal is.
    pub fn path(&self) -> Option<PathBuf> {
        self.state
            .lock()
            .ok()
            .map(|s| s.journal.path().to_path_buf())
    }

    /// `calc` recording into (and replaying from) this journal under `label`.
    pub fn wrap<'a>(&'a self, label: &str, calc: &'a dyn Calculator) -> JournaledCalculator<'a> {
        JournaledCalculator {
            inner: calc,
            label: label.to_string(),
            state: &self.state,
            replay: self.replay.as_deref(),
        }
    }

    /// (records answered from the journal, records left unused).
    pub fn replay_counts(&self) -> (usize, usize) {
        self.state
            .lock()
            .map(|s| (s.replayed, s.pending.left))
            .unwrap_or((0, 0))
    }
}

impl Calculator for JournaledCalculator<'_> {
    fn analytic_hessian(&self) -> bool {
        self.inner.analytic_hessian()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn citations(&self) -> Vec<String> {
        self.inner.citations()
    }

    fn description(&self) -> String {
        self.inner.description()
    }

    fn evaluate(&self, sys: &MolecularSystem, req: &EvalRequest) -> MoptResult<EvalOutput> {
        {
            let mut st = self
                .state
                .lock()
                .map_err(|_| MoptError::calc("journal lock poisoned"))?;
            // A structure may have been evaluated twice, without and with a Hessian (a
            // point that is tested first and becomes a point with a Hessian later): the
            // record of the same kind as the request is taken, so that the one with the
            // Hessian is left for the request that needs it. Near convergence, successive
            // structures can lie within the tolerance of each other: the record of the
            // identical structure comes first, then the earliest one within the tolerance
            // (the records keep their order, so that a restarted run takes them in the
            // order the first run made them).
            if let Some(rec) = st.pending.take(&self.label, sys, req) {
                st.replayed += 1;
                if let Some(root) = rec.state_root {
                    // A calculator that follows its states goes on from the recorded one.
                    self.inner
                        .recall_state(sys, req.excited_state, root as usize);
                }
                if let Some(env) = &rec.environment {
                    // A calculator that relaxes an environment goes on from the recorded one.
                    self.inner.recall_environment(sys, env);
                }
                let out = rec.output(req);
                self.inner.recall_evaluation(sys, req, &out);
                return Ok(out);
            }
        }
        let identity = self.inner.description();
        if let Some(r) = self
            .replay
            .and_then(|source| source.take(&self.label, &identity, sys, req))
        {
            // An evaluation of the run before this one (a restarted workflow): recorded here
            // too, so that this run restarts from its own journal.
            if let Some(root) = r.state_root {
                self.inner.recall_state(sys, req.excited_state, root);
            }
            if let Some(env) = &r.environment {
                self.inner.recall_environment(sys, env);
            }
            let rec = EvalRecord::new(
                &self.label,
                sys,
                req,
                &r.output,
                r.state_root,
                r.environment,
                Some(identity),
            );
            let mut st = self
                .state
                .lock()
                .map_err(|_| MoptError::calc("journal lock poisoned"))?;
            st.append(&rec)?;
            st.replayed += 1;
            self.inner.recall_evaluation(sys, req, &r.output);
            return Ok(r.output);
        }
        crate::pes::hessian_cache::take_cached();
        let out = self.inner.evaluate(sys, req)?;
        // An answer of the cache of Hessians is not an evaluation: it is neither counted nor
        // recorded (a restart gets it from the cache, or evaluates it).
        if crate::pes::hessian_cache::take_cached() {
            return Ok(out);
        }
        let state_root = (req.excited_state > 0)
            .then(|| self.inner.followed_state(sys, req.excited_state))
            .flatten();
        let environment = self.inner.relaxed_environment(sys);
        let rec = EvalRecord::new(
            &self.label,
            sys,
            req,
            &out,
            state_root,
            environment,
            Some(identity),
        );
        self.state
            .lock()
            .map_err(|_| MoptError::calc("journal lock poisoned"))?
            .append(&rec)?;
        Ok(out)
    }

    fn supports_pbc(&self) -> bool {
        self.inner.supports_pbc()
    }

    fn is_rigid_body_invariant(&self) -> bool {
        self.inner.is_rigid_body_invariant()
    }

    fn evaluates_in_order(&self) -> bool {
        self.inner.evaluates_in_order()
    }

    fn supports_excited_states(&self) -> bool {
        self.inner.supports_excited_states()
    }

    fn excitation_energies(&self, sys: &MolecularSystem) -> MoptResult<Option<Vec<f64>>> {
        self.inner.excitation_energies(sys)
    }

    fn state_characters(
        &self,
        sys: &MolecularSystem,
        count: usize,
    ) -> MoptResult<Option<crate::pes::states::StateCharacters>> {
        self.inner.state_characters(sys, count)
    }

    fn transitions(
        &self,
        sys: &MolecularSystem,
        count: usize,
    ) -> MoptResult<Option<Vec<crate::pes::states::Transition>>> {
        self.inner.transitions(sys, count)
    }

    fn followed_state(&self, sys: &MolecularSystem, label: usize) -> Option<usize> {
        self.inner.followed_state(sys, label)
    }

    fn recall_evaluation(&self, sys: &MolecularSystem, req: &EvalRequest, out: &EvalOutput) {
        self.inner.recall_evaluation(sys, req, out);
    }

    fn recall_state(&self, sys: &MolecularSystem, label: usize, root: usize) {
        self.inner.recall_state(sys, label, root);
    }

    fn relaxed_environment(&self, sys: &MolecularSystem) -> Option<Vec<f64>> {
        self.inner.relaxed_environment(sys)
    }

    fn recall_environment(&self, sys: &MolecularSystem, environment: &[f64]) {
        self.inner.recall_environment(sys, environment);
    }

    fn orbitals(&self, sys: &MolecularSystem) -> MoptResult<Option<Orbitals>> {
        self.inner.orbitals(sys)
    }

    fn interaction_terms(
        &self,
        sys: &MolecularSystem,
        fragments: &[crate::pes::fragments::Fragment],
    ) -> MoptResult<Option<crate::pes::fragments::InteractionTerms>> {
        self.inner.interaction_terms(sys, fragments)
    }

    fn parameter_derivatives(
        &self,
        sys: &MolecularSystem,
    ) -> MoptResult<Vec<crate::pes::calculator::ParameterDerivative>> {
        self.inner.parameter_derivatives(sys)
    }

    fn orbital_basis(&self) -> bool {
        self.inner.orbital_basis()
    }

    fn uses_electrons(&self) -> bool {
        self.inner.uses_electrons()
    }

    fn take_warnings(&self) -> Vec<String> {
        self.inner.take_warnings()
    }

    fn take_notes(&self) -> Vec<String> {
        self.inner.take_notes()
    }

    fn cubic_contractions(
        &self,
        sys: &MolecularSystem,
        patterns: &[faer::Col<f64>],
        triples: &[[usize; 3]],
    ) -> MoptResult<Option<Vec<f64>>> {
        self.inner.cubic_contractions(sys, patterns, triples)
    }

    fn site_terms(
        &self,
        sys: &MolecularSystem,
    ) -> Option<MoptResult<crate::pes::calculator::SiteTerms>> {
        self.inner.site_terms(sys)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn rec(e: f64, hess: bool) -> EvalRecord {
        EvalRecord {
            calculator: "main".into(),
            charge: -1,
            multiplicity: 2,
            excited_state: 0,
            has_hessian: hess,
            has_gradient: true,
            positions_bohr: vec![0.0, 1.0, 2.0],
            energy: e,
            gradient: vec![0.1, 0.2, 0.3],
            hessian: hess.then(|| (0..9).map(f64::from).collect()),
            // The records with a Hessian stand for structures in a cell, with a stress.
            cell_bohr: hess.then(|| std::array::from_fn(|k| if k % 4 == 0 { 7.5 } else { 0.0 })),
            stress: (hess && e < -2.5).then(|| std::array::from_fn(|k| 1e-4 * k as f64)),
            state_root: None,
            // The records without a Hessian stand for cores with a relaxed environment.
            environment: (!hess).then(|| vec![1.5, -0.25, 3.0, 0.125]),
            identity: (e < -1.5).then(|| "GFN1-xTB, 300 K".to_string()),
            // The records in a cell with a stress have the strain Hessian too.
            strain_hessian: (hess && e < -2.5)
                .then(|| (0..81 + 9 * 3).map(|k| 0.5 * k as f64).collect()),
        }
    }

    #[test]
    fn an_energy_only_placeholder_and_a_stationary_gradient_are_distinct() {
        let mut record = rec(-1.0, false);
        record.environment = None;
        record.gradient.fill(0.0);
        record.has_gradient = false;
        assert!(!EvalRecord::decode(&record.encode()).unwrap().has_gradient);
        record.has_gradient = true;
        let mut bytes = record.encode();
        assert!(EvalRecord::decode(&bytes).unwrap().has_gradient);
        bytes.pop(); // Legacy records without extension flags.
        assert!(!EvalRecord::decode(&bytes).unwrap().has_gradient);
    }

    #[test]
    fn the_followed_state_is_recorded() {
        // Without and with the other parts of the extension.
        let mut record = rec(-1.0, false);
        record.excited_state = 1;
        record.state_root = Some(2);
        assert_eq!(EvalRecord::decode(&record.encode()).unwrap(), record);
        let mut in_a_cell = rec(-3.0, true);
        in_a_cell.state_root = Some(0);
        assert_eq!(EvalRecord::decode(&in_a_cell.encode()).unwrap(), in_a_cell);
        // A record without it reads as before.
        assert_eq!(
            EvalRecord::decode(&rec(-1.0, false).encode())
                .unwrap()
                .state_root,
            None
        );
    }

    #[test]
    fn the_cell_is_part_of_what_a_record_answers() {
        use crate::domain::{positions, Angstrom, Element, PeriodicCell, SpinCharge, Vector3};
        let at = |a: f64| {
            let cell = PeriodicCell::from_lattice_vectors(
                Vector3::<Angstrom>::new([a, 0.0, 0.0]),
                Vector3::<Angstrom>::new([0.0, a, 0.0]),
                Vector3::<Angstrom>::new([0.0, 0.0, a]),
                [true, true, true],
            )
            .unwrap();
            MolecularSystem::new(
                vec![Element::parse_token("Cu").unwrap()],
                &positions::<Angstrom>(&[[0.0, 0.0, 0.0]]),
                SpinCharge::default(),
                Some(cell),
            )
            .unwrap()
        };
        let mut out = EvalOutput::energy_gradient(Quantity::new(-1.0), Col::zeros(3));
        out.stress = Some([[1e-4, 0.0, 0.0], [0.0, 2e-4, 0.0], [0.0, 0.0, 3e-4]]);
        let request = EvalRequest::ENERGY_GRAD_STRESS;
        let record = EvalRecord::new("main", &at(7.0), &request, &out, None, None, None);
        // One atom at the origin: the positions do not tell the two cells apart.
        assert!(record.answers("main", &at(7.0), &request));
        assert!(!record.answers("main", &at(7.1), &request));
        let back = EvalRecord::decode(&record.encode()).unwrap();
        assert_eq!(back, record);
        assert_eq!(back.output(&request).stress, out.stress);
    }

    #[test]
    fn records_survive_and_damaged_tails_are_dropped() {
        let dir = std::env::temp_dir().join(format!("mopt_journal_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(JOURNAL_FILE);
        {
            let (mut j, old) = Journal::open(&path).unwrap();
            assert!(old.is_empty());
            j.append(&rec(-1.0, false)).unwrap();
            j.append(&rec(-2.0, true)).unwrap();
        }
        // A record cut in the middle (killed while writing).
        let full = std::fs::read(&path).unwrap();
        std::fs::write(&path, &full[..full.len() - 7]).unwrap();
        let (mut j, old) = Journal::open(&path).unwrap();
        assert_eq!(old, vec![rec(-1.0, false)]);
        j.append(&rec(-3.0, true)).unwrap();
        drop(j);
        let (all, _) = read_journal(&path).unwrap();
        assert_eq!(all, vec![rec(-1.0, false), rec(-3.0, true)]);
        std::fs::write(&path, b"garbage!").unwrap();
        assert!(read_journal(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// However the records are forced to the disk, each is in the file as soon as it is
    /// appended: another reader (a run that was killed and is restarted) sees it at once.
    #[test]
    fn records_are_in_the_file_at_once_whatever_the_sync() {
        let dir = std::env::temp_dir().join(format!("mopt_journal_sync_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, sync) in [
            ("always", JournalSync::Always),
            (
                "interval",
                JournalSync::Interval(std::time::Duration::from_secs(3600)),
            ),
            ("off", JournalSync::Off),
        ] {
            let path = dir.join(name);
            let (mut j, _) = Journal::open(&path).unwrap();
            j.set_sync(sync);
            for k in 0..5 {
                j.append(&rec(-1.0 - f64::from(k), k % 2 == 0)).unwrap();
                // Read while the journal is still open and nothing was forced.
                let (seen, _) = read_journal(&path).unwrap();
                assert_eq!(seen.len(), k as usize + 1, "{name}");
            }
            assert_eq!(j.unsynced, sync != JournalSync::Always, "{name}");
            drop(j);
            let (all, _) = read_journal(&path).unwrap();
            assert_eq!(all.len(), 5, "{name}");
        }
        assert_eq!(
            JournalSync::Interval(JournalSync::DEFAULT_INTERVAL),
            JournalSync::Interval(std::time::Duration::from_millis(500))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A calculator that must not be called: every request is answered from the journal.
    struct Unused;

    impl Calculator for Unused {
        fn name(&self) -> &str {
            "unused"
        }
        fn evaluate(&self, _: &MolecularSystem, _: &EvalRequest) -> MoptResult<EvalOutput> {
            Err(MoptError::calc("not answered from the journal"))
        }
    }

    #[test]
    fn a_replay_takes_the_identical_structure_and_keeps_the_order() {
        use crate::domain::{positions, Angstrom, Element, SpinCharge};
        let dir = std::env::temp_dir().join(format!("mopt_journal_order_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let x = MolecularSystem::new(
            vec![Element::parse_token("H").unwrap()],
            &positions::<Angstrom>(&[[0.1, 0.2, 0.3]]),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        let mut moved = x.coords_flat_bohr();
        moved[0] += 0.5 * MATCH_TOLERANCE_BOHR;
        let near = x.with_flat_coords_bohr(&moved).unwrap();
        let request = EvalRequest::ENERGY_GRAD;
        let out = |e: f64| EvalOutput::energy_gradient(Quantity::new(e), Col::zeros(3));
        {
            let (mut j, _) = Journal::open(dir.join(JOURNAL_FILE)).unwrap();
            // A structure within the tolerance of the next one, then the same structure
            // evaluated three times (with results told apart by their energies).
            j.append(&EvalRecord::new(
                "main",
                &near,
                &request,
                &out(-0.5),
                None,
                None,
                None,
            ))
            .unwrap();
            for e in [-1.0, -2.0, -3.0] {
                j.append(&EvalRecord::new(
                    "main",
                    &x,
                    &request,
                    &out(e),
                    None,
                    None,
                    None,
                ))
                .unwrap();
            }
        }
        let journal = RunJournal::open(&dir).unwrap();
        let calc = journal.wrap("main", &Unused);
        let energy = |s: &MolecularSystem| calc.evaluate(s, &request).unwrap().energy.value();
        // The identical structure is taken before the earlier one within the tolerance, and
        // the repeated evaluations come back in the order they were made.
        assert_eq!(energy(&x), -1.0);
        assert_eq!(energy(&x), -2.0);
        assert_eq!(energy(&x), -3.0);
        assert_eq!(energy(&near), -0.5);
        assert_eq!(journal.replay_counts(), (4, 0));
        assert!(calc.evaluate(&x, &request).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_pool_of_the_journals_under_a_directory_answers_its_own_calculator_once() {
        use crate::domain::{positions, Angstrom, Element, SpinCharge};
        let dir = std::env::temp_dir().join(format!("mopt_journal_pool_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let nested = dir.join("step2").join("run");
        std::fs::create_dir_all(&nested).unwrap();
        let x = MolecularSystem::new(
            vec![Element::parse_token("H").unwrap()],
            &positions::<Angstrom>(&[[0.1, 0.2, 0.3]]),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        let request = EvalRequest::ENERGY_GRAD;
        let out = |e: f64| EvalOutput::energy_gradient(Quantity::new(e), Col::zeros(3));
        let identity = Unused.description();
        {
            let (mut j, _) = Journal::open(nested.join(JOURNAL_FILE)).unwrap();
            let rec = |e: f64, environment: Option<Vec<f64>>, who: Option<String>| {
                EvalRecord::new("main", &x, &request, &out(e), None, environment, who)
            };
            j.append(&rec(
                -1.0,
                Some(vec![0.5, 0.25, 0.125]),
                Some(identity.clone()),
            ))
            .unwrap();
            // Another calculator under the same label, and a record without a description
            // (written before descriptions were recorded): neither answers.
            j.append(&rec(-2.0, None, Some("another level".to_string())))
                .unwrap();
            j.append(&rec(-3.0, None, None)).unwrap();
        }
        let pool = Arc::new(ReplayPool::from_directory(&dir).unwrap());
        assert_eq!(pool.counts(), (2, 0));
        let fresh = dir.join("again");
        std::fs::create_dir_all(&fresh).unwrap();
        let journal = RunJournal::open_with(&fresh, Some(pool.clone())).unwrap();
        // Another label does not take it.
        assert!(journal
            .wrap("second", &Unused)
            .evaluate(&x, &request)
            .is_err());
        let calc = journal.wrap("main", &Unused);
        assert_eq!(calc.evaluate(&x, &request).unwrap().energy.value(), -1.0);
        assert!(calc.evaluate(&x, &request).is_err());
        assert_eq!(pool.counts(), (2, 1));
        // The new run keeps what it took in its own journal, with the environment.
        let (kept, _) = read_journal(&fresh.join(JOURNAL_FILE)).unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].environment, Some(vec![0.5, 0.25, 0.125]));
        assert_eq!(kept[0].identity.as_deref(), Some(identity.as_str()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
#[path = "journal_tests.rs"]
mod format_tests;
