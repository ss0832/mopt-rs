//! The blocks of the log of a run that a restart leaves out.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.3.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashSet;
use std::path::PathBuf;

use super::forget_blocks_except;

fn log_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mopt_blocks_{name}_{}", std::process::id()))
}

#[test]
fn blocks_of_jobs_the_network_does_not_have_go_and_the_lines_of_the_run_stay(
) -> Result<(), Box<dyn std::error::Error>> {
    let path = log_path("loose");
    let text = "Run line 0\n\
        Job 0 (from EQ0, AFIR; 0 job(s) from it before):\n\
        Job 0: a note\n\
        Job 0 done after 1.0 s: new EQ1; the network has 2 minima and 1 transition states.\n\
        Jobs 0 kept.\n\
        Job 1 (from EQ1, AFIR; 1 job(s) from it before):\n\
        Job 1: a note\n\
        Job 1 done after 2.0 s: new EQ2; the network has 3 minima and 1 transition states.\n\
        Restart: the network has 2 minima.\n";
    std::fs::write(&path, text)?;
    let kept: HashSet<usize> = [0].into_iter().collect();
    let removed = forget_blocks_except(&path, &kept)?;
    assert_eq!(removed, 1);
    let after = std::fs::read_to_string(&path)?;
    assert!(after.contains("Job 0 (from "));
    assert!(!after.contains("Job 1 (from "));
    assert!(after.contains("Jobs 0 kept."));
    assert!(after.contains("Restart: the network has 2 minima."));
    std::fs::remove_file(&path)?;
    Ok(())
}

#[test]
fn a_block_torn_by_a_kill_at_the_end_is_removed() -> Result<(), Box<dyn std::error::Error>> {
    let path = log_path("torn");
    let text = "Job 0 (from EQ0, AFIR; 0 job(s) from it before):\n\
        Job 0 done after 1.0 s: new EQ1; the network has 2 minima and 1 transition states.\n\
        Job 1 (from EQ1, AFIR; 1 job(s) from it before):\n\
        Job 1: a note that the kill cut";
    std::fs::write(&path, text)?;
    let kept: HashSet<usize> = [0].into_iter().collect();
    let removed = forget_blocks_except(&path, &kept)?;
    assert_eq!(removed, 1);
    let after = std::fs::read_to_string(&path)?;
    assert!(after.ends_with("transition states.\n"));
    std::fs::remove_file(&path)?;
    Ok(())
}
