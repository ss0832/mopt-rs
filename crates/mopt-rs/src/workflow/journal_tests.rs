//! Tests of the formats of the journal of evaluations (version 1 read and converted to the same
//! bits, version 2 written and read back, records cut by a kill) and of the index that a replay
//! looks records up in (the record the search of mopt-rs 2.1.1 over all records took).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used)]

use super::*;
use crate::domain::{
    positions, Angstrom, Element, PeriodicCell, SpinCharge, StrainHessian, Vector3,
};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_journal_v2_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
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

/// A whole number in [0, 1) from the generator `state` (the same in every run of the tests).
fn next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// Three hydrogen atoms at the flat coordinates `x` (Bohr).
fn hydrogens(x: &[f64]) -> MolecularSystem {
    let base = MolecularSystem::new(
        vec![Element::parse_token("H").unwrap(); x.len() / 3],
        &positions::<Angstrom>(&vec![[0.0, 0.0, 0.0]; x.len() / 3]),
        SpinCharge::default(),
        None,
    )
    .unwrap();
    base.with_flat_coords_bohr(&Col::from_fn(x.len(), |i| x[i]))
        .unwrap()
}

/// One copper atom in a cubic cell of `a` Angstrom.
fn copper(a: f64) -> MolecularSystem {
    let cell = PeriodicCell::from_lattice_vectors(
        Vector3::<Angstrom>::new([a, 0.0, 0.0]),
        Vector3::<Angstrom>::new([0.0, a, 0.0]),
        Vector3::<Angstrom>::new([0.0, 0.0, a]),
        [true, true, true],
    )
    .unwrap();
    MolecularSystem::new(
        vec![Element::parse_token("Cu").unwrap()],
        &positions::<Angstrom>(&[[0.1, 0.2, 0.3]]),
        SpinCharge::default(),
        Some(cell),
    )
    .unwrap()
}

/// Whether two results are the same, bit for bit.
fn same_bits_out(a: &EvalOutput, b: &EvalOutput) -> bool {
    let col = |c: &Col<f64>| c.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mat = |m: &Option<Mat<f64>>| {
        m.as_ref().map(|m| {
            (0..m.nrows())
                .flat_map(|i| (0..m.ncols()).map(move |j| (i, j)))
                .map(|(i, j)| m[(i, j)].to_bits())
                .collect::<Vec<_>>()
        })
    };
    let strain = |s: &Option<StrainHessian>| {
        s.as_ref().map(|s| {
            let mut v: Vec<u64> = s.strain.iter().flatten().map(|x| x.to_bits()).collect();
            v.extend(mat(&Some(s.mixed.clone())).unwrap_or_default());
            v
        })
    };
    a.energy.value().to_bits() == b.energy.value().to_bits()
        && col(&a.gradient_bohr) == col(&b.gradient_bohr)
        && mat(&a.hessian_bohr) == mat(&b.hessian_bohr)
        && a.stress.map(|s| s.map(|r| r.map(f64::to_bits)))
            == b.stress.map(|s| s.map(|r| r.map(f64::to_bits)))
        && strain(&a.strain_hessian) == strain(&b.strain_hessian)
}

/// An evaluation of every kind: the structure, the request, the result, the followed state,
/// and the relaxed environment.
type Case = (
    MolecularSystem,
    EvalRequest,
    EvalOutput,
    Option<usize>,
    Option<Vec<f64>>,
);

/// Evaluations of every kind that a journal records, with numbers of all their bits.
fn cases() -> Vec<Case> {
    let mut state = 7_u64;
    let mut value = |scale: f64| scale * (next(&mut state) - 0.5);
    let mut out = Vec::new();
    for k in 0..8 {
        let x: Vec<f64> = (0..9).map(|i| f64::from(i) + 0.37 * f64::from(k)).collect();
        let sys = hydrogens(&x);
        let g: Vec<f64> = (0..9).map(|_| value(0.1)).collect();
        let mut o = EvalOutput::energy_gradient(
            Quantity::new(-1.1 + value(1e-3)),
            Col::from_fn(9, |i| g[i]),
        );
        let (mut req, mut root, mut environment) = (EvalRequest::ENERGY_GRAD, None, None);
        match k {
            // An exactly symmetric Hessian (and a zero of each sign).
            1 => {
                let mut h = Mat::from_fn(9, 9, |_, _| 0.0);
                for i in 0..9 {
                    for j in i..9 {
                        let v = value(2.0);
                        h[(i, j)] = v;
                        h[(j, i)] = v;
                    }
                }
                h[(0, 1)] = -0.0;
                h[(1, 0)] = -0.0;
                o.hessian_bohr = Some(h);
                req = EvalRequest::ENERGY_GRAD_HESS;
            }
            // A Hessian that is not symmetric to the bit (differences or a zero's sign).
            2 => {
                let v: Vec<f64> = (0..81).map(|_| value(2.0)).collect();
                let mut h = Mat::from_fn(9, 9, |i, j| v[9 * i + j]);
                h[(3, 4)] = 0.0;
                h[(4, 3)] = -0.0;
                o.hessian_bohr = Some(h);
                req = EvalRequest::ENERGY_GRAD_HESS;
            }
            // The energy alone, from a calculator that returned a gradient anyway.
            3 => req = EvalRequest::ENERGY_ONLY,
            // The energy alone, with a zero gradient.
            4 => {
                req = EvalRequest::ENERGY_ONLY;
                o.gradient_bohr = Col::zeros(9);
            }
            // A followed excited state.
            5 => {
                req.excited_state = 1;
                root = Some(2);
            }
            // A relaxed environment, the same as that of the next evaluation.
            6 | 7 => environment = Some((0..12).map(|i| 0.25 * f64::from(i) - 1.0).collect()),
            _ => {}
        }
        out.push((sys, req, o, root, environment));
    }
    // A structure in a cell, with the stress and the strain Hessian.
    let sys = copper(3.6);
    let g: Vec<f64> = (0..3).map(|_| value(0.1)).collect();
    let mut o = EvalOutput::energy_gradient(Quantity::new(-3.5), Col::from_fn(3, |i| g[i]));
    o.hessian_bohr = Some(Mat::from_fn(3, 3, |i, j| 0.5 + (i + j) as f64));
    o.stress = Some([[1e-4, 0.0, 2e-5], [0.0, 2e-4, 0.0], [2e-5, 0.0, 3e-4]]);
    let mut strain = StrainHessian::zeros(3);
    strain.strain[0][0] = 0.75;
    strain.strain[4][8] = value(1.0);
    strain.mixed[(1, 2)] = value(1.0);
    o.strain_hessian = Some(strain);
    let req = EvalRequest {
        need_stress: true,
        ..EvalRequest::ENERGY_GRAD_HESS
    };
    out.push((sys, req, o, None, None));
    out
}

fn records_of(cases: &[Case]) -> Vec<EvalRecord> {
    cases
        .iter()
        .map(|(sys, req, out, root, env)| {
            EvalRecord::new(
                "main",
                sys,
                req,
                out,
                *root,
                env.clone(),
                Some("GFN1-xTB (a description that every record of 2.1.1 repeats)".into()),
            )
        })
        .collect()
}

#[test]
fn a_journal_of_version_1_replays_to_the_same_bits() {
    let dir = scratch("v1");
    let path = dir.join(JOURNAL_FILE);
    let cases = cases();
    let records = records_of(&cases);
    write_version_1(&path, &records).unwrap();
    let v1_size = std::fs::metadata(&path).unwrap().len();
    // What 2.1.1 read back from its journal, and replayed.
    let as_read: Vec<EvalRecord> = records
        .iter()
        .map(|r| EvalRecord::decode(&r.encode()).unwrap())
        .collect();
    // Read as before, unchanged.
    assert_eq!(read_journal(&path).unwrap().0, as_read);
    assert_eq!(&std::fs::read(&path).unwrap()[..8], MAGIC_V1);
    // A run continued on it converts it to version 2 and replays every evaluation to the bit.
    let journal = RunJournal::open(&dir).unwrap();
    let calc = journal.wrap("main", &Unused);
    for ((sys, req, _, _, _), rec) in cases.iter().zip(&as_read) {
        let replayed = calc.evaluate(sys, req).unwrap();
        assert!(same_bits_out(&replayed, &rec.output(req)), "{req:?}");
    }
    assert_eq!(journal.replay_counts(), (cases.len(), 0));
    drop(calc);
    drop(journal);
    let converted = std::fs::read(&path).unwrap();
    assert_eq!(&converted[..8], MAGIC_V2);
    assert!((converted.len() as u64) < v1_size);
    assert!(!conversion_file(&path).exists());
    // Without a bit lost, and every record with its place in the old file.
    let sequenced = read_journal_sequenced(&path).unwrap();
    assert_eq!(
        sequenced.iter().map(|(r, _)| r.clone()).collect::<Vec<_>>(),
        as_read
    );
    assert!(sequenced
        .iter()
        .enumerate()
        .all(|(k, (_, s))| *s == Some(k as u64)));
    // The run goes on appending, and everything reads.
    {
        let (mut j, old) = Journal::open(&path).unwrap();
        assert_eq!(old, as_read);
        j.append(&records[0]).unwrap();
    }
    assert_eq!(read_journal(&path).unwrap().0.len(), records.len() + 1);
    // A conversion that a kill cut off leaves the journal of version 1 as it was.
    write_version_1(&path, &records).unwrap();
    std::fs::write(conversion_file(&path), &converted[..converted.len() / 2]).unwrap();
    let (_, old) = Journal::open(&path).unwrap();
    assert_eq!(old, as_read);
    assert!(!conversion_file(&path).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Records of every kind, as written by the code of a run.
fn every_kind() -> Vec<EvalRecord> {
    let cases = cases();
    let mut records = records_of(&cases);
    // A gradient that the request did not ask for is not kept: it reads as zeros.
    for r in &mut records {
        if !r.has_gradient {
            r.gradient.fill(0.0);
        }
    }
    // Without a description, under other labels, and a large symmetric Hessian.
    let mut other = records[0].clone();
    other.identity = None;
    other.calculator = "main:job7".into();
    other.charge = -2;
    other.multiplicity = 3;
    records.push(other);
    let n = 90;
    let mut big = records[1].clone();
    big.positions_bohr = (0..n).map(|i| 0.1 * f64::from(i)).collect();
    big.gradient = vec![1e-3; n as usize];
    let mut h = vec![0.0; (n * n) as usize];
    for i in 0..n as usize {
        for j in i..n as usize {
            let v = (i * 7 + j * 3) as f64 * 1e-3 - 0.2;
            h[i * n as usize + j] = v;
            h[j * n as usize + i] = v;
        }
    }
    big.hessian = Some(h);
    // A Hessian symmetric but for the last bits of some numbers and the sign of a zero: its
    // triangle and the differences of the mirror images.
    let mut near = records[1].clone();
    if let Some(h) = &mut near.hessian {
        h[9 * 5 + 2] = f64::from_bits(h[9 * 5 + 2].to_bits() ^ 3);
        h[9 * 8 + 7] = f64::from_bits(h[9 * 8 + 7].to_bits() ^ 1);
        h[9] = 0.0;
    }
    near.energy -= 1.0;
    records.push(near);
    records.push(big);
    records
}

#[test]
fn version_2_round_trips_every_kind_of_record() {
    let dir = scratch("v2");
    let path = dir.join(JOURNAL_FILE);
    let records = every_kind();
    {
        let (mut j, old) = Journal::open(&path).unwrap();
        assert!(old.is_empty());
        for (k, r) in records.iter().enumerate() {
            j.append_sequenced(r, (k % 2 == 0).then_some(1000 + k as u64))
                .unwrap();
        }
    }
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..8], MAGIC_V2);
    let back = read_journal_sequenced(&path).unwrap();
    assert_eq!(back.len(), records.len());
    for (k, ((r, s), want)) in back.iter().zip(&records).enumerate() {
        assert_eq!(r, want, "record {k}");
        assert_eq!(*s, (k % 2 == 0).then_some(1000 + k as u64));
        // Bit for bit (the zeros of both signs of the Hessians among them).
        let bits = |v: &Option<Vec<f64>>| {
            v.as_ref()
                .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        };
        assert_eq!(bits(&r.hessian), bits(&want.hessian), "record {k}");
    }
    // A gradient that was not asked for comes back as zeros of its length.
    let mut unasked = records[3].clone();
    unasked.gradient = vec![0.5; unasked.gradient.len()];
    let lone = dir.join("lone");
    {
        let (mut j, _) = Journal::open(&lone).unwrap();
        j.append(&unasked).unwrap();
    }
    let read = read_journal(&lone).unwrap().0;
    assert_eq!(read[0].gradient, vec![0.0; unasked.gradient.len()]);
    // The description and the environment are in the file once.
    let count = |needle: &[u8]| bytes.windows(needle.len()).filter(|w| *w == needle).count();
    assert_eq!(count(b"a description that every record"), 1);
    let environment: Vec<u8> = records[6]
        .environment
        .as_ref()
        .unwrap()
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    assert_eq!(count(&environment), 1);
    // Smaller than the same records in version 1.
    let v1: usize = records.iter().map(|r| r.encode().len() + 8).sum();
    assert!(bytes.len() * 10 < v1 * 6, "{} against {v1}", bytes.len());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_record_cut_anywhere_reads_up_to_the_one_before() {
    let dir = scratch("cut");
    let path = dir.join(JOURNAL_FILE);
    let records = every_kind();
    let (first, last) = records.split_at(records.len() - 1);
    let mut last = last[0].clone();
    // The last record brings a new text and a new list of its own.
    last.identity = Some("a level that no record before had".into());
    last.environment = Some(vec![9.0, 8.0, 7.0]);
    let start = {
        let (mut j, _) = Journal::open(&path).unwrap();
        for r in first {
            j.append(r).unwrap();
        }
        let start = std::fs::metadata(&path).unwrap().len() as usize;
        j.append(&last).unwrap();
        start
    };
    let full = std::fs::read(&path).unwrap();
    let extra = &records[0];
    for cut in start..full.len() {
        std::fs::write(&path, &full[..cut]).unwrap();
        assert_eq!(read_journal(&path).unwrap().0, first, "cut at {cut}");
        let (mut j, old) = Journal::open(&path).unwrap();
        assert_eq!(old, first, "cut at {cut}");
        j.append(&last).unwrap();
        j.append(extra).unwrap();
        drop(j);
        let all = read_journal(&path).unwrap().0;
        assert_eq!(all.len(), first.len() + 2, "cut at {cut}");
        assert_eq!(all[first.len()], last, "cut at {cut}");
        assert_eq!(&all[first.len() + 1], extra, "cut at {cut}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The search of mopt-rs 2.1.1: over all records not taken, in their order.
fn take_linear(
    pending: &mut Vec<EvalRecord>,
    label: &str,
    sys: &MolecularSystem,
    req: &EvalRequest,
) -> Option<EvalRecord> {
    let x = sys.coords_flat_bohr();
    let identical = |r: &EvalRecord| {
        r.positions_bohr.len() == x.nrows()
            && r.positions_bohr.iter().zip(x.iter()).all(|(a, b)| a == b)
    };
    let pick = |exact: bool, kind: bool| {
        pending.iter().position(|r| {
            (!kind || r.has_hessian == req.need_hessian)
                && (!exact || identical(r))
                && r.answers(label, sys, req)
        })
    };
    let found = pick(true, true)
        .or_else(|| pick(true, false))
        .or_else(|| pick(false, true))
        .or_else(|| pick(false, false))?;
    Some(pending.remove(found))
}

#[test]
fn the_index_takes_what_the_linear_search_takes() {
    let mut state = 20_261_201_u64;
    // Structures of two atoms, some with coordinates on or next to the lines of the grid of
    // the index (where a record is filed on both sides).
    let bases: Vec<Vec<f64>> = (0..12)
        .map(|b| {
            (0..6)
                .map(|i| {
                    let line = f64::from(b * 7 + i) / GRID_PER_BOHR;
                    if b % 3 == 0 {
                        line
                    } else {
                        line + 0.3 / GRID_PER_BOHR * f64::from(b)
                    }
                })
                .collect()
        })
        .collect();
    let offsets = [0.0, 0.4e-9, -0.4e-9, 0.9e-9, -1.0e-9, 1.6e-9, -3e-9, 5e-4];
    let near = |state: &mut u64, base: &[f64]| -> Vec<f64> {
        let shift = |s: &mut u64| offsets[(next(s) * offsets.len() as f64) as usize];
        let all = next(state) < 0.3;
        base.iter()
            .map(|v| {
                if all || next(state) < 0.3 {
                    v + shift(state)
                } else {
                    *v
                }
            })
            .collect()
    };
    let labels = ["main", "main:job1", "main:job2"];
    let mut records = Vec::new();
    for k in 0..1500 {
        let base = &bases[(next(&mut state) * bases.len() as f64) as usize];
        let x = near(&mut state, base);
        let label = labels[(next(&mut state) * 3.0) as usize];
        let roll = next(&mut state);
        let req = if roll < 0.3 {
            EvalRequest::ENERGY_GRAD_HESS
        } else if roll < 0.45 {
            EvalRequest::ENERGY_ONLY
        } else {
            EvalRequest::ENERGY_GRAD
        };
        let mut out =
            EvalOutput::energy_gradient(Quantity::new(-f64::from(k)), Col::zeros(x.len()));
        if req.need_hessian {
            out.hessian_bohr = Some(Mat::identity(x.len(), x.len()));
        }
        records.push(EvalRecord::new(
            label,
            &hydrogens(&x),
            &req,
            &out,
            None,
            None,
            None,
        ));
    }
    let mut linear = records.clone();
    let mut index = Pending::new(records);
    let (mut found, mut missed) = (0, 0);
    for _ in 0..4000 {
        let base = &bases[(next(&mut state) * bases.len() as f64) as usize];
        let sys = hydrogens(&near(&mut state, base));
        let label = labels[(next(&mut state) * 3.0) as usize];
        let roll = next(&mut state);
        let req = if roll < 0.3 {
            EvalRequest::ENERGY_GRAD_HESS
        } else if roll < 0.5 {
            EvalRequest::ENERGY_ONLY
        } else {
            EvalRequest::ENERGY_GRAD
        };
        let want = take_linear(&mut linear, label, &sys, &req);
        let got = index.take(label, &sys, &req);
        assert_eq!(got, want);
        if want.is_some() {
            found += 1;
        } else {
            missed += 1;
        }
        assert_eq!(index.left, linear.len());
    }
    // Both outcomes were tried often.
    assert!(
        found > 300 && missed > 300,
        "{found} found, {missed} missed"
    );
}

#[test]
fn a_journal_of_its_own_takes_the_records_of_its_label_first() {
    let dir = scratch("own");
    let cases = cases();
    let records = records_of(&cases);
    let (sys, req, ..) = &cases[0];
    let mut of_job = records[0].clone();
    of_job.calculator = "main:job3".into();
    of_job.energy = -10.0;
    {
        let (mut j, _) = Journal::open(dir.join(JOURNAL_FILE)).unwrap();
        j.append(&records[0]).unwrap();
        j.append(&of_job).unwrap();
    }
    let own = dir.join("job");
    std::fs::create_dir_all(&own).unwrap();
    let mut later = of_job.clone();
    later.energy = -20.0;
    {
        let (mut j, _) = Journal::open(own.join(JOURNAL_FILE)).unwrap();
        j.append(&later).unwrap();
    }
    let run = RunJournal::open(&dir).unwrap();
    let job =
        RunJournal::open_file(&own.join(JOURNAL_FILE), run.take_label("main:job3"), None).unwrap();
    assert_eq!(run.replay_counts(), (0, 1));
    assert_eq!(job.replay_counts(), (0, 2));
    let calc = job.wrap("main:job3", &Unused);
    assert_eq!(calc.evaluate(sys, req).unwrap().energy.value(), -10.0);
    assert_eq!(calc.evaluate(sys, req).unwrap().energy.value(), -20.0);
    // A shared sequence numbers the records of both journals in one order.
    let sequence = Arc::new(AtomicU64::new(40));
    run.set_sequence(Arc::clone(&sequence));
    job.set_sequence(Arc::clone(&sequence));
    struct Fixed;
    impl Calculator for Fixed {
        fn name(&self) -> &str {
            "fixed"
        }
        fn evaluate(&self, sys: &MolecularSystem, _: &EvalRequest) -> MoptResult<EvalOutput> {
            Ok(EvalOutput::energy_gradient(
                Quantity::new(-1.0),
                Col::zeros(sys.dof()),
            ))
        }
    }
    job.wrap("main:job3", &Fixed).evaluate(sys, req).unwrap();
    run.wrap("main", &Fixed).evaluate(&cases[6].0, req).unwrap();
    job.wrap("main:job3", &Fixed).evaluate(sys, req).unwrap();
    let seq = |p: &Path| -> Vec<Option<u64>> {
        read_journal_sequenced(p)
            .unwrap()
            .into_iter()
            .map(|(_, s)| s)
            .collect()
    };
    assert_eq!(seq(&own.join(JOURNAL_FILE)), vec![None, Some(40), Some(42)]);
    assert_eq!(seq(&dir.join(JOURNAL_FILE)), vec![None, None, Some(41)]);
    let _ = std::fs::remove_dir_all(&dir);
}
