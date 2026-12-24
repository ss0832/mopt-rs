//! What becomes of the directory of a job of `run_mapper` (`jobs/job_000003/`) when the job is
//! kept in the network (`-map_opt job_files=remove|keep_failed|keep`).
//!
//! A job leaves the trajectory of every stage, the bands of every NEB iteration, and the files
//! of its searches: far more than its results, so that long explorations fill the disk. With
//! `remove` (the default) the directory goes once the results of the job are in the files of
//! the run: the network file (written before), `structures/`, `paths/`, the lines of the job
//! in `mopt.log`. What only the directory had and is small stays:
//!
//! - the page of the job, as `jobs/job_000003.html` (its links to removed files are text);
//! - the imaginary modes, as `structures/TS000004_mode.molden`;
//! - the log of the job, `jobs/job_000003.log`, which was never in the directory.
//!
//! Only the directories of the jobs that the running session made are removed, and only after
//! the files of the nodes and edges the job added were read back; a directory whose results
//! cannot be read stays, and the log of the run says so. The directory of a job that did not
//! end stays for the restart.
//!
//! MultiOptPy: no counterpart (its mapper keeps every directory).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fs;
use std::path::{Path, PathBuf};

use super::mapper_job_report::{kept_page, publish, PAGE_FILE};
use crate::error::{MoptError, MoptResult};
use crate::workflow::journal::JOURNAL_FILE;
use crate::workflow::mapper::network::{JobRecord, JobStatus, Network};
use crate::workflow::mapper::observers::{job_files_dir, JOBS_DIR};
use crate::workflow::mapper::peak::peak_path_file;
use crate::workflow::mapper::store::structure_file;

/// The setting `job_files`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JobFiles {
    /// The directory of a job goes when the job is kept in the network.
    #[default]
    Remove,
    /// As [`JobFiles::Remove`], but the directories of the jobs that failed stay.
    KeepFailed,
    /// Every directory stays.
    Keep,
}

impl JobFiles {
    /// The setting of the text `word`.
    pub fn parse(word: &str) -> MoptResult<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "remove" => Ok(Self::Remove),
            "keep_failed" => Ok(Self::KeepFailed),
            "keep" => Ok(Self::Keep),
            other => Err(MoptError::parse(format!(
                "job_files is remove (the default: the directory of a job goes when its results \
                 are in the network), keep_failed (those of the jobs that failed stay) or keep, \
                 not '{other}'"
            ))),
        }
    }

    /// Whether the directory of `job` goes.
    fn removes(self, job: &JobRecord) -> bool {
        match self {
            Self::Remove => true,
            Self::KeepFailed => !matches!(job.status, JobStatus::Failed(_)),
            Self::Keep => false,
        }
    }
}

/// The page that stays of job `id`, relative to the run directory.
pub(super) fn kept_page_file(id: usize) -> String {
    format!("{JOBS_DIR}/job_{id:06}.html")
}

/// The Molden file in `structures/` of the mode file `name` of a job (`ts_mode_TS4.molden`),
/// relative to the run directory.
fn kept_mode_file(network: &Network, name: &str) -> Option<String> {
    let label = name.strip_prefix("ts_mode_")?.strip_suffix(".molden")?;
    let node = network.nodes.iter().rev().find(|n| n.label() == label)?;
    let file = structure_file(node);
    let stem = file.rsplit_once('.').map_or(file.as_str(), |(s, _)| s);
    Some(format!("{stem}_mode.molden"))
}

/// Why the results of `job` cannot be relied on, if a file of a node or edge it added is
/// missing or empty.
fn unread(root: &Path, network: &Network, job: &JobRecord) -> Option<String> {
    let nodes = job
        .new_nodes
        .iter()
        .filter_map(|&id| network.nodes.get(id))
        .map(structure_file);
    let paths = job
        .new_edges
        .iter()
        .filter_map(|&k| network.ts_edges.get(k)?.irc.file.clone());
    let of_job = |j: Option<usize>| j == Some(job.id);
    let open = network.open_ts_edges.iter().filter(|e| of_job(e.job));
    let crossings = network.crossing_edges.iter().filter(|e| of_job(e.job));
    let others = open
        .map(|e| &e.irc)
        .chain(crossings.map(|e| &e.irc))
        .filter_map(|irc| irc.file.clone());
    let peaks = network.path_peaks.iter().filter(|p| of_job(p.job));
    let peaks = peaks.map(|p| peak_path_file(p.id, network.variables.is_some()));
    let mut files = nodes.chain(paths).chain(others).chain(peaks);
    files.find_map(|file| {
        let text = fs::read_to_string(root.join(&file));
        match text {
            Ok(t) if !t.trim().is_empty() => None,
            Ok(_) => Some(format!("{file} is empty")),
            Err(e) => Some(format!("{file}: {e}")),
        }
    })
}

/// An error of the file or directory `path`.
fn at(path: &Path) -> impl Fn(std::io::Error) -> MoptError + '_ {
    move |e| MoptError::from(e).context(path.display())
}

/// Remove the directory of job `id` of the run directory `root` as `rule` says, its small
/// results put beside it first. Returns why the directory stays although it should go.
pub(super) fn clean(
    root: &Path,
    network: &Network,
    id: usize,
    rule: JobFiles,
) -> MoptResult<Option<String>> {
    let Some(job) = network.jobs.iter().rev().find(|j| j.id == id) else {
        return Ok(None);
    };
    let dir = root.join(job_files_dir(id));
    // A link in the place of the directory is not what the run made.
    let ours = fs::symlink_metadata(&dir).is_ok_and(|m| m.is_dir());
    if !rule.removes(job) || !ours {
        return Ok(None);
    }
    if let Some(why) = unread(root, network, job) {
        return Ok(Some(why));
    }
    let mut modes: Vec<(String, String)> = Vec::new();
    for entry in fs::read_dir(&dir).map_err(at(&dir))?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(file) = kept_mode_file(network, &name) {
            fs::copy(entry.path(), root.join(&file)).map_err(at(&root.join(&file)))?;
            modes.push((name, file));
        }
    }
    let page = dir.join(PAGE_FILE);
    if page.is_file() {
        let text = fs::read_to_string(&page).map_err(at(&page))?;
        publish(&root.join(kept_page_file(id)), &kept_page(&text, &modes))?;
    }
    Ok(remove(&dir).err().map(|e| e.to_string()))
}

/// Remove the directory `dir` of a job, all but its journal where that stays (`journal=keep`;
/// the journals that go are removed before).
fn remove(dir: &Path) -> std::io::Result<()> {
    if !dir.join(JOURNAL_FILE).is_file() {
        return fs::remove_dir_all(dir);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path: PathBuf = entry.path();
        if entry.file_type()?.is_dir() {
            fs::remove_dir_all(&path)?;
        } else if entry.file_name() != JOURNAL_FILE {
            fs::remove_file(&path)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_setting_has_three_words() {
        assert_eq!(JobFiles::parse("Remove").unwrap(), JobFiles::default());
        assert_eq!(
            JobFiles::parse("keep_failed").unwrap(),
            JobFiles::KeepFailed
        );
        assert_eq!(JobFiles::parse("keep").unwrap(), JobFiles::Keep);
        assert!(JobFiles::parse("yes").is_err());
    }

    #[test]
    fn a_kept_page_links_only_what_stays() {
        let page = concat!(
            "<a href=\"../index.html\">Jobs</a><a href=\"../../mapper_report.html\">N</a>",
            "<a href=\"#summary\">S</a><div class=\"toolrow\">",
            "<a href=\"steps.csv\">steps.csv</a> <a class=\"x\" href=\"neb_001/a.csv\">band</a>",
            "<a href=\"data:text/plain,a\" download=\"a\">d</a>",
            "<a href=\"ts_mode_TS4.molden\">mode</a>",
        );
        let modes = [(
            "ts_mode_TS4.molden".to_string(),
            "structures/TS000004_mode.molden".to_string(),
        )];
        let kept = kept_page(page, &modes);
        for link in [
            "<a href=\"index.html\">Jobs</a>",
            "<a href=\"../mapper_report.html\">N</a>",
            "<a href=\"#summary\">S</a>",
            "steps.csv band",
            "<a href=\"data:text/plain,a\" download=\"a\">d</a>",
            "<a href=\"../structures/TS000004_mode.molden\">mode</a>",
            "job_files=keep",
        ] {
            assert!(kept.contains(link), "{link}: {kept}");
        }
        assert!(!kept.contains("neb_001") && !kept.contains("\"steps.csv\""));
    }

    #[test]
    fn the_journal_of_a_job_stays_where_it_is_kept() {
        let root = std::env::temp_dir().join(format!("mopt_job_files_{}", std::process::id()));
        let dir = root.join("job");
        fs::create_dir_all(dir.join("neb_001")).unwrap();
        fs::write(dir.join("steps.csv"), "x").unwrap();
        fs::write(dir.join(JOURNAL_FILE), "x").unwrap();
        remove(&dir).unwrap();
        let left: Vec<_> = fs::read_dir(&dir).unwrap().flatten().collect();
        assert_eq!(left.len(), 1);
        fs::remove_file(dir.join(JOURNAL_FILE)).unwrap();
        remove(&dir).unwrap();
        assert!(!dir.exists());
        fs::remove_dir_all(&root).unwrap();
    }
}
