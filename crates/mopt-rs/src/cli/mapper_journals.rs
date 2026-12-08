//! The journals of the evaluations of `run_mapper`: `evaluations.journal` of the run directory
//! for the calculations of the run itself (the optimizations of its inputs), and one journal per
//! job, `jobs/job_000003/evaluations.journal`, for the evaluations of that job. A job that is
//! kept in `reaction_network.json` never runs again, so its journal is removed then
//! (`-map_opt journal=keep` keeps it); a restart replays the jobs that were running from their
//! journals, and a run no longer carries every evaluation it ever made.
//!
//! Every record of the journals of a run has a sequence number in the order the records were
//! written (one counter for all of them), and the network file says how many records its
//! totals of evaluations count (`journal_records`): a restart after a kill counts the
//! evaluations of the records from that number on, those a session made after it last wrote
//! the network, once.
//!
//! A run of mopt-rs 2.1.1 has one journal for everything: it is read (and converted to the
//! format of version 2), and the records of a job that runs again are taken into the journal
//! of that job before its own.
//!
//! MultiOptPy: no counterpart (new in mopt-rs; MultiOptPy's mapper cannot continue a job).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use super::mapper_jobs::job_label;
use crate::error::{MoptError, MoptResult};
use crate::workflow::journal::{read_journal_sequenced, RunJournal, JOURNAL_FILE};
use crate::workflow::mapper::network::EvaluationTotals;
use crate::workflow::mapper::observers::{job_files_dir, ExplorationEnd, MapperObserver, JOBS_DIR};
use crate::workflow::mapper::Network;

/// The journal of job `id`, relative to the run directory.
pub fn job_journal_file(id: usize) -> String {
    format!("{}/{JOURNAL_FILE}", job_files_dir(id))
}

/// The journals of a run: that of the run, and those of its jobs.
pub struct JobJournals {
    dir: PathBuf,
    /// Whether the journals of the jobs that are kept stay (`journal=keep`).
    keep: bool,
    /// Whether the jobs have journals of their own (not the single points of a network, which
    /// are recorded in the journal of the run).
    per_job: bool,
    run: Arc<RunJournal>,
    sequence: Arc<AtomicU64>,
    open: Mutex<BTreeMap<usize, Arc<RunJournal>>>,
    /// (records taken, records left) of the journals of the jobs that were closed.
    closed: Mutex<(usize, usize)>,
}

impl JobJournals {
    /// The journals of the run in `dir` with the journal of the run `run`; the records written
    /// from now on are numbered from `next`.
    pub fn new(dir: &Path, run: Arc<RunJournal>, next: u64, keep: bool, per_job: bool) -> Self {
        let sequence = Arc::new(AtomicU64::new(next));
        run.set_sequence(Arc::clone(&sequence));
        Self {
            dir: dir.to_path_buf(),
            keep,
            per_job,
            run,
            sequence,
            open: Mutex::new(BTreeMap::new()),
            closed: Mutex::new((0, 0)),
        }
    }

    /// The journal of the run.
    pub fn run(&self) -> &RunJournal {
        &self.run
    }

    /// The journal of job `id`: opened (and made) when the job first asks for it, with the
    /// records of the job in the journal of the run first (a run of 2.1.1).
    pub fn of_job(&self, id: usize) -> MoptResult<Arc<RunJournal>> {
        if !self.per_job {
            return Ok(Arc::clone(&self.run));
        }
        let mut open = self
            .open
            .lock()
            .map_err(|_| MoptError::calc("journal lock poisoned"))?;
        if let Some(journal) = open.get(&id) {
            return Ok(Arc::clone(journal));
        }
        let path = self.dir.join(job_journal_file(id));
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| MoptError::from(e).context(parent.display()))?;
        }
        let earlier = self.run.take_label(&job_label(id));
        let journal = Arc::new(RunJournal::open_file(&path, earlier, None)?);
        journal.set_sequence(Arc::clone(&self.sequence));
        open.insert(id, Arc::clone(&journal));
        Ok(journal)
    }

    /// The jobs `ids` are kept in the network file: their journals are closed and, unless
    /// they are kept (`journal=keep`), removed. A journal that cannot be removed now is
    /// removed by the next restart.
    pub fn finished(&self, ids: &[usize]) -> MoptResult<()> {
        if !self.per_job {
            return Ok(());
        }
        for &id in ids {
            let journal = self
                .open
                .lock()
                .map_err(|_| MoptError::calc("journal lock poisoned"))?
                .remove(&id);
            if let Some(journal) = journal {
                let (taken, left) = journal.replay_counts();
                if let Ok(mut closed) = self.closed.lock() {
                    closed.0 += taken;
                    closed.1 += left;
                }
            }
            if !self.keep {
                let _ = std::fs::remove_file(self.dir.join(job_journal_file(id)));
                // The directory of the job, where nothing else is in it (`save_job_steps=false`).
                let _ = std::fs::remove_dir(self.dir.join(job_files_dir(id)));
            }
        }
        Ok(())
    }

    /// The run ends: the directory of the jobs goes where nothing is left in it.
    fn ended(&self) {
        if self.per_job && !self.keep {
            let _ = std::fs::remove_dir(self.dir.join(JOBS_DIR));
        }
    }

    /// (records answered from the journals, records left unused) of all journals of the run.
    pub fn replay_counts(&self) -> (usize, usize) {
        let (mut taken, mut left) = self.run.replay_counts();
        if let Ok(open) = self.open.lock() {
            for journal in open.values() {
                let (t, l) = journal.replay_counts();
                taken += t;
                left += l;
            }
        }
        if let Ok(closed) = self.closed.lock() {
            taken += closed.0;
            left += closed.1;
        }
        (taken, left)
    }
}

/// Closes (and removes) the journals of the jobs when the network file has them: an observer
/// of the exploration after the store of the network.
pub struct JournalCleanup<'a>(pub &'a JobJournals);

impl MapperObserver for JournalCleanup<'_> {
    fn after_batch(&mut self, network: &Network, jobs: &[usize]) -> MoptResult<()> {
        let kept: Vec<usize> = jobs
            .iter()
            .copied()
            .filter(|id| network.jobs.iter().any(|j| j.id == *id))
            .collect();
        self.0.finished(&kept)
    }

    fn on_finish(&mut self, network: &Network, end: &ExplorationEnd) -> MoptResult<()> {
        let _ = end;
        let kept: Vec<usize> = network.jobs.iter().map(|j| j.id).collect();
        self.0.finished(&kept)?;
        self.0.ended();
        Ok(())
    }
}

/// Remove the journals of the jobs that `network` has (they never run again); how many were
/// removed. What a session that was killed between writing the network and removing them left.
pub fn remove_kept(dir: &Path, network: &Network) -> usize {
    network
        .jobs
        .iter()
        .filter(|job| std::fs::remove_file(dir.join(job_journal_file(job.id))).is_ok())
        .count()
}

/// The journal files of the run in `dir`: that of the run and those of the jobs.
fn journal_files(dir: &Path) -> MoptResult<Vec<PathBuf>> {
    let mut files = vec![dir.join(JOURNAL_FILE)];
    if let Ok(entries) = std::fs::read_dir(dir.join(JOBS_DIR)) {
        let mut jobs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path().join(JOURNAL_FILE))
            .filter(|p| p.is_file())
            .collect();
        jobs.sort();
        files.extend(jobs);
    }
    Ok(files)
}

/// What the journals of the run in `dir` hold: the evaluations of the records from the
/// sequence number `counted` on (those a session made after it last wrote the network; none
/// without `counted`), and the sequence number of the next record.
pub fn scan(dir: &Path, counted: Option<usize>) -> MoptResult<(EvaluationTotals, u64)> {
    let mut totals = EvaluationTotals::default();
    let mut next = counted.unwrap_or(0) as u64;
    for file in journal_files(dir)? {
        for (k, (record, sequence)) in read_journal_sequenced(&file)?.into_iter().enumerate() {
            let at = sequence.unwrap_or(k as u64);
            next = next.max(at + 1);
            if counted.is_some_and(|c| at >= c as u64) {
                if record.has_gradient || record.has_hessian {
                    totals.gradients += 1;
                } else {
                    totals.energies += 1;
                }
                if record.has_hessian {
                    totals.hessians += 1;
                }
            }
        }
    }
    Ok((totals, next))
}
