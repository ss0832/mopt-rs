//! The stop of the whole process by its user: Ctrl-C, and a stop file in the directory a
//! command was started in.
//!
//! A run of a command stops in three ways, from the gentlest:
//!
//! 1. A stop file in the **run directory** (`STOP`, `stop.txt`, `end.txt`, see
//!    [`STOP_FILE_NAMES`]): the observer of the run finds it between two iterations, the run
//!    ends in order (its files are written, the exit code says it was stopped), and the file is
//!    removed so that `--restart` goes on. That is `workflow::observers::StopFile`; this module
//!    only knows the names.
//! 2. The **request to stop the process** kept here: Ctrl-C ([`request`], called by the signal
//!    handler of the `mopt` binary and by the Python commands when Python sees
//!    `KeyboardInterrupt`), or a stop file written after the start of the command into the
//!    directory it was started in ([`watch_launch_directory`]; the run directory of a command
//!    gets its name when it starts, so that is where a user can put a file without looking the
//!    name up). Every run of the process sees the request: observers end their run in order at
//!    the next iteration, and loops of many evaluations inside one iteration (the displacements
//!    of a Hessian by differences, the images of a path, the steps of a workflow) end at the
//!    next evaluation with [`MoptError::Interrupted`] ([`check`]). What was evaluated is in the
//!    journal of the run, so `--restart` continues from there.
//! 3. A second Ctrl-C: the process exits at once (the binary and the Python commands do that;
//!    nothing here).
//!
//! The request is one flag of the process, because a signal is. Library code that runs
//! several commands in one process and wants to go on after a stop calls [`reset`].
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0; MultiOptPy looks for `end.txt` in
//! `confsearch` and `stop.txt` in its mapper, and Ctrl-C raises `KeyboardInterrupt` wherever
//! Python happens to be).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime};

use crate::error::{MoptError, MoptResult};

/// The names of the files that stop a run: `STOP` (mopt-rs), `stop.txt` (MultiOptPy's mapper),
/// and `end.txt` (MultiOptPy's `confsearch`). Each is found in lower case, in upper case, and
/// capitalized ([`spellings`]).
pub const STOP_FILE_NAMES: [&str; 3] = ["STOP", "stop.txt", "end.txt"];

static REQUESTED: AtomicBool = AtomicBool::new(false);
static WATCHING: AtomicBool = AtomicBool::new(false);
static REASON: Mutex<Option<String>> = Mutex::new(None);
static LAUNCH: Mutex<Option<Launch>> = Mutex::new(None);

/// The directory a command was started in, watched for stop files written after `since`.
#[derive(Debug)]
struct Launch {
    candidates: Vec<PathBuf>,
    since: SystemTime,
    looked: Option<Instant>,
}

/// The spellings a stop file `name` is found in: as given, lower case, upper case, the first
/// letter in upper case, and for a name with an extension the stem in upper case with the
/// extension in lower case (`STOP.txt`). Without duplicates, in that order.
pub fn spellings(name: &str) -> Vec<String> {
    let lower = name.to_lowercase();
    let upper = name.to_uppercase();
    let mut capitalized = lower.clone();
    if let Some(first) = capitalized.get(..1).map(str::to_uppercase) {
        capitalized.replace_range(..1, &first);
    }
    let mut out = vec![name.to_string(), lower.clone(), upper, capitalized];
    if let Some((stem, extension)) = lower.rsplit_once('.') {
        out.push(format!("{}.{extension}", stem.to_uppercase()));
    }
    let mut unique: Vec<String> = Vec::with_capacity(out.len());
    for s in out {
        if !unique.contains(&s) {
            unique.push(s);
        }
    }
    unique
}

/// Every path in `dir` that stops a run there ([`STOP_FILE_NAMES`] in their [`spellings`]).
pub fn stop_file_candidates(dir: &Path) -> Vec<PathBuf> {
    STOP_FILE_NAMES
        .iter()
        .flat_map(|name| spellings(name))
        .map(|name| dir.join(name))
        .collect()
}

/// Ask every run of the process to stop, with what asked (`"Ctrl-C"`, the path of a file).
/// Returns whether this was the first request (the second Ctrl-C is the one that exits).
pub fn request(reason: impl Into<String>) -> bool {
    let first = !REQUESTED.swap(true, Ordering::SeqCst);
    if first {
        if let Ok(mut kept) = REASON.lock() {
            *kept = Some(reason.into());
        }
    }
    first
}

/// Whether the process was asked to stop. Looks for a stop file in the watched directory at
/// most once per [`crate::core_infra::log::WRITE_PACE`]; without a watched directory this is
/// one load of a flag.
pub fn requested() -> bool {
    if REQUESTED.load(Ordering::SeqCst) {
        return true;
    }
    if WATCHING.load(Ordering::Relaxed) {
        look();
    }
    REQUESTED.load(Ordering::SeqCst)
}

/// What asked for the stop, if anything did.
pub fn reason() -> Option<String> {
    if !REQUESTED.load(Ordering::SeqCst) {
        return None;
    }
    REASON.lock().ok().and_then(|kept| kept.clone())
}

/// `Err(MoptError::Interrupted)` once the process was asked to stop: for the loops of many
/// evaluations that have no observer between them.
pub fn check() -> MoptResult<()> {
    if requested() {
        Err(interrupted())
    } else {
        Ok(())
    }
}

/// The error of a run that stops because the process was asked to.
pub fn interrupted() -> MoptError {
    MoptError::interrupted(format!(
        "the run was stopped by its user ({}); what was evaluated is kept, --restart RUN_DIR \
         continues",
        reason().unwrap_or_else(|| "a request to stop".to_string())
    ))
}

/// Forget the request and the watched directory (before the next command of a process that
/// runs several, and in tests).
pub fn reset() {
    WATCHING.store(false, Ordering::SeqCst);
    if let Ok(mut launch) = LAUNCH.lock() {
        *launch = None;
    }
    if let Ok(mut kept) = REASON.lock() {
        *kept = None;
    }
    REQUESTED.store(false, Ordering::SeqCst);
}

/// Watch `dir`, the directory a command was started in: a stop file ([`STOP_FILE_NAMES`])
/// written there from now on stops the process as Ctrl-C does. The file is left where it is
/// (several commands may run in the directory, and all of them are to see it); a command
/// started later does not look at it, because it is older than that command.
pub fn watch_launch_directory(dir: &Path) {
    if let Ok(mut launch) = LAUNCH.lock() {
        *launch = Some(Launch {
            candidates: stop_file_candidates(dir),
            since: SystemTime::now(),
            looked: None,
        });
        WATCHING.store(true, Ordering::SeqCst);
    }
}

/// Look for a stop file in the watched directory, unless that was done a moment ago.
fn look() {
    let Ok(mut launch) = LAUNCH.lock() else {
        return;
    };
    let Some(launch) = launch.as_mut() else {
        return;
    };
    if launch
        .looked
        .is_some_and(|at| at.elapsed() < crate::core_infra::log::WRITE_PACE)
    {
        return;
    }
    launch.looked = Some(Instant::now());
    let found = launch.candidates.iter().find(|path| {
        std::fs::metadata(path)
            .and_then(|m| m.modified())
            .is_ok_and(|written| written >= launch.since)
    });
    if let Some(path) = found {
        request(format!(
            "{} was written into the directory the command was started in",
            path.display()
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The request itself is one flag of the process, so it is tested in a test binary of its
    // own (`tests/interrupt_request.rs`); here only what has no effect on other tests.

    #[test]
    fn a_stop_file_is_found_in_the_usual_spellings() {
        assert_eq!(spellings("STOP"), ["STOP", "stop", "Stop"]);
        assert_eq!(
            spellings("stop.txt"),
            ["stop.txt", "STOP.TXT", "Stop.txt", "STOP.txt"]
        );
        assert_eq!(
            spellings("end.txt"),
            ["end.txt", "END.TXT", "End.txt", "END.txt"]
        );
        let all = stop_file_candidates(Path::new("run"));
        assert_eq!(all.len(), 11);
        assert!(all.contains(&Path::new("run").join("STOP")));
        assert!(all.contains(&Path::new("run").join("Stop.txt")));
    }
}
