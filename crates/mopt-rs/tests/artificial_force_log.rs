//! What a run with `-af` writes to its log: the warning that the option is experimental
//! (once in a process), one line on every term (its coordinate, span, and `alpha`), the
//! warning that a weighted mean is beyond its cutoff, and the warning that a dihedral has
//! reached the fold of its coordinate (each once). The messages of the terms go to the next
//! logger of the process that writes (`core_infra::log::notice`), so this is one test in a
//! program of its own, with its runs one after the other.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use mopt_rs::cli::optmain::{config_from_cli, run_with};
use mopt_rs::domain::{AtomId, Units};
use mopt_rs::pes::registry::CalculatorRegistry;

const ETHANE: &str = "8\nethane\nC 0.000 0.000 0.000\nC 1.550 0.020 -0.010\n\
H -0.380 1.040 0.020\nH -0.400 -0.500 0.880\nH -0.370 -0.520 -0.900\n\
H 1.930 -1.020 0.030\nH 1.910 0.500 0.900\nH 1.940 0.530 -0.870\n";

/// One run of `optmain`; its log and the distance of its first two atoms at the end
/// (Angstrom).
fn run(name: &str, text: &str, calc: &str, options: &[&str]) -> (String, f64) {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("mopt_af_log_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("start.xyz");
    std::fs::write(&file, text).unwrap();
    let mut args = vec![
        file.to_str().unwrap(),
        "-os",
        calc,
        "-opt",
        "rsirfo_bfgs",
        "-ns",
        "600",
    ];
    args.extend_from_slice(options);
    let config = config_from_cli(&args).unwrap();
    let out = run_with(&config, &dir, None, &CalculatorRegistry::native())
        .unwrap()
        .remove(0);
    let log = std::fs::read_to_string(out.directory.join("mopt.log")).unwrap();
    let end = &out.summary.as_ref().unwrap().system;
    let r = end.distance(AtomId::new(0), AtomId::new(1)).value() * Units::BOHR_TO_ANGSTROM;
    let _ = std::fs::remove_dir_all(&dir);
    (log, r)
}

#[test]
fn the_messages_of_the_artificial_forces_are_in_the_log_once() {
    // Two argon atoms beyond the cutoff of their weighted mean.
    let far = "2\nargon\nAr 0.0 0.0 0.0\nAr 9.0 0.0 0.0\n";
    let (log, r) = run(
        "cutoff",
        far,
        "lj",
        &["-af", "wmean", "1", "2", "gamma=5", "cut=4.0,6.0"],
    );
    let count = |log: &str, needle: &str| log.matches(needle).count();
    assert_eq!(count(&log, "are experimental"), 1, "{log}");
    assert_eq!(count(&log, "beyond its cutoff"), 1, "{log}");
    // The line on the term: its coordinate with the value at the start and its force.
    assert_eq!(
        count(&log, "artificial_force: wmean 1 2: 9.0000 Angstrom"),
        1,
        "{log}"
    );
    assert!(log.contains("gamma 5 kJ/mol (argon pair), alpha"), "{log}");
    // Beyond the cutoff the force is that on the nearest pair: the atoms came closer.
    assert!(r < 8.0, "{r}");

    // A dihedral pushed well above its barrier turns to the fold of its coordinate.
    let (log, _) = run(
        "fold",
        ETHANE,
        "gfnff",
        &["-af", "dihedral", "3", "1", "2", "6", "gamma=40"],
    );
    assert_eq!(count(&log, "bends back"), 1, "{log}");
    assert!(
        log.contains("artificial_force: dihedral 3 1 2 6: the turn from"),
        "{log}"
    );
    assert!(log.contains("for a 3-fold torsion, alpha"), "{log}");
    // The warning of the experimental options was written once, in the first run.
    assert_eq!(count(&log, "are experimental"), 0, "{log}");

    // An angle and an out-of-plane push say the span they took from the structure; -pull
    // is not experimental and has its line as well.
    let (log, _) = run(
        "spans",
        ETHANE,
        "gfnff",
        &[
            "-af", "angle", "3", "1", "4", "gamma=-5", "oop", "1", "2,3,4", "gamma=5", "-pull",
            "0.5", "1", "2",
        ],
    );
    assert!(log.contains("artificial_force: angle 3 1 4: "), "{log}");
    assert!(log.contains("over a span of"), "{log}");
    assert!(log.contains("artificial_force: oop 1 2 3 4: "), "{log}");
    assert!(log.contains("pulling_force: centroid 1 2: "), "{log}");
}
