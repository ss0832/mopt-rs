//! Live job reports and the queue snapshot of run_mapper.
//!
//! MultiOptPy: Wrapper/mapper.py, _write_priority_log.
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::mapper_job_files::{clean, kept_page_file, JobFiles};
use super::mapper_job_report::{IndexRow, JobState, PAGE_FILE};
use crate::core_infra::log::Logger;
use crate::core_infra::rng::Rng;
use crate::error::MoptResult;
use crate::workflow::mapper::network::{JobStatus, Network};
use crate::workflow::mapper::observers::{
    frame_stage, job_files_dir, ExplorationEnd, MapperObserver, Source,
};
use crate::workflow::mapper::priority::{Candidate, ExplorationPriority, PriorityPopulations};
use crate::workflow::mapper::store::write_whole;
use crate::workflow::mapper::{Configuration, Job, JobOutcome, Told};

/// Record exactly the candidate pool presented to the priority, including in parallel runs.
pub(super) struct PriorityLog {
    path: PathBuf,
    rule: Box<dyn ExplorationPriority>,
}

impl PriorityLog {
    pub(super) fn new(dir: &Path, rule: Box<dyn ExplorationPriority>) -> Self {
        Self {
            path: dir.join("queue_priority.log"),
            rule,
        }
    }

    /// The contraction and the populations of the kinetics of the rule, which the report shows.
    fn write_kinetics(&self) -> MoptResult<()> {
        if let Some(csv) = self.rule.contraction() {
            write_whole(
                &self.path.with_file_name("rcmc_K_contracted.csv"),
                csv.as_bytes(),
            )?;
        }
        if let Some(p) = self.rule.populations() {
            write_whole(
                &self
                    .path
                    .with_file_name(super::mapper_kinetics::QUEUE_POPULATIONS_FILE),
                super::mapper_kinetics::queue_populations_text(p).as_bytes(),
            )?;
        }
        Ok(())
    }
}

impl ExplorationPriority for PriorityLog {
    fn name(&self) -> &str {
        self.rule.name()
    }
    fn reason(&self) -> Option<String> {
        self.rule.reason()
    }

    fn select(
        &mut self,
        network: &Network,
        candidates: &[Candidate],
        job: usize,
        rng: &mut Rng,
    ) -> MoptResult<Option<usize>> {
        let pick = self.rule.select(network, candidates, job, rng)?;
        let scores = self.rule.last_scores();
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        if scores.len() == order.len() {
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        }
        let queued: usize = candidates.iter().map(|c| c.untried).sum();
        let reference = candidates
            .iter()
            .map(|c| c.energy)
            .fold(f64::INFINITY, f64::min);
        let mut log = format!("# Iter {job:06} | queued={queued} | finished_jobs={} | ref_energy={reference:.12} Ha | rule={}\n", network.jobs.len(), self.name());
        if let Some(reason) = self.reason() {
            let _ = writeln!(log, "# {reason}");
        }
        for i in order {
            let c = &candidates[i];
            let node = network.node(c.node)?;
            let value = scores
                .get(i)
                .map_or_else(|| "n/a".to_string(), |s| format!("{s:.12e}"));
            let _ = writeln!(log, "Node: {}{:06} | Priority: {value} | pending_pairs={} | visits={} | energy={:.12} Ha | selected={}",
                node.kind.tag(), node.number, c.untried, c.visits, c.energy, pick == Some(i));
        }
        self.write_kinetics()?;
        write_whole(&self.path, log.as_bytes())?;
        Ok(pick)
    }

    fn populations(&self) -> Option<&PriorityPopulations> {
        self.rule.populations()
    }

    fn finish(&mut self, network: &Network, rng: &mut Rng) -> MoptResult<()> {
        self.rule.finish(network, rng)?;
        self.write_kinetics()
    }
}

struct Running {
    task: String,
    csv: File,
    frames: usize,
    /// The stage of the last point.
    stage: String,
    started: Instant,
    next_report: Instant,
}

impl Running {
    fn report(
        &mut self,
        dir: &Path,
        id: usize,
        status: &str,
        variables: bool,
        network: Option<&Network>,
    ) -> MoptResult<()> {
        let start = Instant::now();
        super::mapper_job_report::write(dir, id, &self.task, status, variables, network)?;
        self.next_report = Instant::now() + Duration::from_secs(30).max(start.elapsed() * 20);
        Ok(())
    }

    /// What the job has done so far.
    fn so_far(&self) -> String {
        let stage = if self.stage.is_empty() {
            String::new()
        } else {
            format!("{} · ", self.stage)
        };
        format!(
            "{stage}{} point(s) · {:.1} min",
            self.frames,
            self.started.elapsed().as_secs_f64() / 60.0
        )
    }
}

/// The ordered frame table and the live report of each job, and the index of the jobs.
///
/// The network is seen only after a job was told, and a job starts and runs while others were
/// told before it: the rows of the index are kept here, so that the index can be written with
/// the state of every job at any time.
pub(super) struct JobProgress {
    dir: PathBuf,
    variables: bool,
    running: BTreeMap<usize, Running>,
    rows: BTreeMap<usize, IndexRow>,
    /// The labels of the nodes of the network, as it was last seen.
    labels: Vec<String>,
    /// What becomes of the directory of a job that is kept, and where a directory that has to
    /// stay is said.
    files: JobFiles,
    log: Logger,
}

impl JobProgress {
    pub(super) fn new(dir: &Path, variables: bool) -> Self {
        Self {
            dir: dir.to_path_buf(),
            variables,
            running: BTreeMap::new(),
            rows: BTreeMap::new(),
            labels: Vec::new(),
            files: JobFiles::Keep,
            log: Logger::silent(),
        }
    }

    /// Remove the directories of the jobs that are kept as `files` says; what stays against it
    /// is said in `log`.
    pub(super) fn with_job_files(mut self, files: JobFiles, log: Logger) -> Self {
        self.files = files;
        self.log = log;
        self
    }

    fn index(&self) -> MoptResult<()> {
        super::mapper_job_report::index(&self.dir, &self.rows)
    }

    /// The jobs that were not told when the run ends: their pages and the index say so.
    fn close(&mut self, why: &str) -> MoptResult<()> {
        for (id, mut run) in std::mem::take(&mut self.running) {
            if let Some(row) = self.rows.get_mut(&id) {
                row.state = JobState::Untold(why.to_string());
                row.found = run.so_far();
            }
            run.report(
                &self.dir.join(job_files_dir(id)),
                id,
                "Interrupted",
                self.variables,
                None,
            )?;
        }
        Ok(())
    }
}

/// A run that ends by an error does not finish: the jobs it leaves are not running any more.
impl Drop for JobProgress {
    fn drop(&mut self) {
        if !self.running.is_empty() && self.close("interrupted").is_ok() {
            let _ = self.index();
        }
    }
}

impl MapperObserver for JobProgress {
    fn after_inputs(&mut self, network: &Network) -> MoptResult<()> {
        self.labels = network.nodes.iter().map(|n| n.label()).collect();
        self.rows = network
            .jobs
            .iter()
            .map(|j| j.id)
            .filter(|&id| {
                self.dir.join(job_files_dir(id)).join(PAGE_FILE).is_file()
                    || self.dir.join(kept_page_file(id)).is_file()
            })
            .filter_map(|id| Some((id, IndexRow::told(network, id)?)))
            .collect();
        self.index()
    }

    fn on_start(&mut self, source: &Source<'_>) -> MoptResult<()> {
        let Source::Job(job) = source else {
            return Ok(());
        };
        let dir = self.dir.join(job_files_dir(job.id));
        std::fs::create_dir_all(&dir)?;
        // A job run again after a restart: the modes of its first run are not its own.
        let _ = std::fs::remove_file(dir.join(super::mapper_job_report::MODES_FILE));
        let mut csv = File::create(dir.join(super::mapper_job_report::STEPS_FILE))?;
        writeln!(csv, "{}", super::mapper_job_report::STEPS_HEADER)?;
        let now = Instant::now();
        let mut run = Running {
            task: job.task.description.clone(),
            csv,
            frames: 0,
            stage: String::new(),
            started: now,
            next_report: now,
        };
        run.report(&dir, job.id, "Started", self.variables, None)?;
        self.rows.insert(
            job.id,
            IndexRow {
                from: self
                    .labels
                    .get(job.node)
                    .cloned()
                    .unwrap_or_else(|| "—".to_string()),
                task: run.task.clone(),
                state: JobState::Running,
                found: run.so_far(),
            },
        );
        self.running.insert(job.id, run);
        self.index()
    }

    fn on_frame(
        &mut self,
        source: &Source<'_>,
        system: &Configuration,
        energy: f64,
        label: &str,
    ) -> MoptResult<()> {
        self.on_frame_energies(source, system, energy, None, label)
    }

    fn on_frame_energies(
        &mut self,
        source: &Source<'_>,
        _system: &Configuration,
        energy: f64,
        biased: Option<f64>,
        label: &str,
    ) -> MoptResult<()> {
        let Source::Job(job) = source else {
            return Ok(());
        };
        let Some(run) = self.running.get_mut(&job.id) else {
            return Ok(());
        };
        run.frames += 1;
        let stage = frame_stage(label);
        if run.stage != stage {
            run.stage = stage.to_string();
        }
        // The energy with the bias potentials where the search has them (empty otherwise).
        let biased = biased.map_or_else(String::new, |b| format!("{b:.12}"));
        writeln!(
            run.csv,
            "{},\"{}\",{energy:.12},{biased}",
            run.frames,
            label.replace('"', "\"\"")
        )?;
        if run.frames > 1 && Instant::now() < run.next_report {
            return Ok(());
        }
        run.report(
            &self.dir.join(job_files_dir(job.id)),
            job.id,
            "In progress",
            self.variables,
            None,
        )?;
        if let Some(row) = self.rows.get_mut(&job.id) {
            row.found = run.so_far();
        }
        self.index()
    }

    fn on_end(&mut self, source: &Source<'_>) -> MoptResult<()> {
        let Source::Job(job) = source else {
            return Ok(());
        };
        let Some(run) = self.running.get_mut(&job.id) else {
            return Ok(());
        };
        run.report(
            &self.dir.join(job_files_dir(job.id)),
            job.id,
            "Ended, not told yet (the jobs chosen together are told together)",
            self.variables,
            None,
        )?;
        if let Some(row) = self.rows.get_mut(&job.id) {
            row.state = JobState::Waiting;
            row.found = run.so_far();
        }
        self.index()
    }

    fn on_finish(&mut self, _network: &Network, _end: &ExplorationEnd) -> MoptResult<()> {
        self.close("interrupted")?;
        if self.rows.is_empty() {
            return Ok(());
        }
        self.index()
    }

    fn after_job(
        &mut self,
        network: &Network,
        job: &Job,
        outcome: &JobOutcome,
        told: &Told,
    ) -> MoptResult<()> {
        // The imaginary modes of the transition states the job added, for its page.
        super::mapper_job_report::write_modes(
            &self.dir.join(job_files_dir(job.id)),
            network,
            outcome,
            told,
        )
    }

    fn after_batch(&mut self, network: &Network, jobs: &[usize]) -> MoptResult<()> {
        self.labels = network.nodes.iter().map(|n| n.label()).collect();
        for &id in jobs {
            let Some(mut run) = self.running.remove(&id) else {
                continue;
            };
            let status = network
                .jobs
                .iter()
                .rev()
                .find(|j| j.id == id)
                .map(|j| &j.status);
            let message = match status {
                Some(JobStatus::Failed(reason)) => format!("Failed: {reason}"),
                _ => "Finished".to_string(),
            };
            run.report(
                &self.dir.join(job_files_dir(id)),
                id,
                &message,
                self.variables,
                Some(network),
            )?;
            if let Some(row) = IndexRow::told(network, id) {
                self.rows.insert(id, row);
            }
            // The frame table is closed before its directory goes.
            drop(run);
            if let Some(why) = clean(&self.dir, network, id, self.files)? {
                self.log.warn(&format!(
                    "The directory {} of job {id} stays: {why}",
                    job_files_dir(id)
                ));
            }
        }
        self.index()
    }
}

#[cfg(test)]
#[path = "mapper_progress_tests.rs"]
mod tests;
