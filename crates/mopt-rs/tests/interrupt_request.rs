//! The request to stop the process (`core_infra::interrupt`: Ctrl-C, a stop file written into
//! the directory a command was started in) and what it does to runs: an optimization ends in
//! order as stopped, a Hessian by differences ends between two of its columns with an error
//! that is an interruption and not a failed calculation, a command returns the exit code of a
//! stopped run, and the next command of the process starts without the request.
//!
//! The request is one flag of the process, so this file is a test binary of its own with one
//! test that does everything in order.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use faer::Col;
use mopt_rs::cli::{self, optmain};
use mopt_rs::core_infra::interrupt;
use mopt_rs::core_infra::log::WRITE_PACE;
use mopt_rs::error::MoptError;
use mopt_rs::pes::fd_hessian::central_difference_hessian;
use mopt_rs::pes::registry::CalculatorRegistry;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_interrupt_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `optmain` on four argon atoms with the built-in `lj`, run directories under `base`.
fn optimize(base: &std::path::Path) -> optmain::OptmainResult {
    let input = base.join("ar4.xyz");
    std::fs::write(
        &input,
        "4\n0 1\nAr 0.0 0.0 0.0\nAr 4.4 0.1 0.0\nAr 2.1 4.0 0.2\nAr 2.0 1.3 3.9\n",
    )
    .unwrap();
    let input = input.to_string_lossy().into_owned();
    let args = vec![input.as_str(), "-os", "lj", "-ns", "200"];
    let parsed = mopt_rs::cli::option::parser("optmain", mopt_rs::cli::spec::OPTMAIN)
        .parse(args)
        .unwrap();
    let config = optmain::OptmainConfig::from_args(&parsed).unwrap();
    let mut runs = optmain::run_with(&config, base, None, &CalculatorRegistry::native()).unwrap();
    runs.remove(0)
}

#[test]
fn a_request_stops_the_runs_of_the_process_and_is_forgotten_by_the_next_command() {
    // Nothing asked: runs go to their end.
    interrupt::reset();
    assert!(!interrupt::requested());
    assert!(interrupt::reason().is_none());
    assert!(interrupt::check().is_ok());
    let free = optimize(&scratch("free"));
    assert!(free.converged && !free.interrupted);

    // Ctrl-C: the first request says so, a second is the one that would exit.
    assert!(interrupt::request("Ctrl-C"));
    assert!(!interrupt::request("Ctrl-C"));
    assert!(interrupt::requested());
    assert_eq!(interrupt::reason().as_deref(), Some("Ctrl-C"));
    let e = interrupt::check().unwrap_err();
    assert!(e.is_interrupted(), "{e}");
    assert!(
        e.to_string().contains("Ctrl-C") && e.to_string().contains("--restart"),
        "{e}"
    );

    // An optimization ends in order, as stopped, before its first evaluation.
    let base = scratch("stopped");
    let stopped = optimize(&base);
    assert!(stopped.interrupted && !stopped.converged);
    let log = std::fs::read_to_string(stopped.directory.join("mopt.log")).unwrap();
    assert!(log.contains("The run is interrupted: Ctrl-C."), "{log}");

    // A Hessian by differences ends between two columns, with an interruption.
    let gradient = |x: &Col<f64>| -> Result<Col<f64>, MoptError> { Ok(x.clone()) };
    for parallel in [false, true] {
        let e = central_difference_hessian(&Col::zeros(6), 1e-3, parallel, gradient).unwrap_err();
        assert!(e.is_interrupted(), "{e}");
    }

    // A command starts without the request of the command before it, and returns the exit
    // code of a stopped run when it is stopped itself: here by a stop file written into the
    // directory it was started in, which a command started afterwards does not look at.
    let work = scratch("command");
    std::fs::write(
        work.join("ar2.xyz"),
        "2\n0 1\nAr 0.0 0.0 0.0\nAr 4.4 0.0 0.0\n",
    )
    .unwrap();
    std::env::set_current_dir(&work).unwrap();
    let args: Vec<String> = ["ar2.xyz", "-os", "lj", "-ns", "50"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(cli::run_command("optmain", &args), cli::EXIT_OK);
    assert!(!interrupt::requested());

    // Watching this directory: a file that was there before is not looked at.
    std::fs::write(work.join("stop.txt"), "").unwrap();
    std::thread::sleep(std::time::Duration::from_millis(1100));
    interrupt::reset();
    interrupt::watch_launch_directory(&work);
    std::thread::sleep(WRITE_PACE + WRITE_PACE / 4);
    assert!(!interrupt::requested());
    // Written after the start: the process is asked to stop, and the file is left.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    std::fs::write(work.join("End.txt"), "").unwrap();
    std::thread::sleep(WRITE_PACE + WRITE_PACE / 4);
    assert!(interrupt::requested());
    let why = interrupt::reason().unwrap();
    assert!(
        why.contains("End.txt") && why.contains("the directory the command was started in"),
        "{why}"
    );
    assert!(work.join("End.txt").is_file());

    // The next command of the process forgets it (both files are older than its start).
    std::thread::sleep(std::time::Duration::from_millis(1100));
    assert_eq!(cli::run_command("optmain", &args), cli::EXIT_OK);
    assert!(!interrupt::requested());
    interrupt::reset();
}
