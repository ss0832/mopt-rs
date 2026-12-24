//! `-opt dimer`: transition states of structures from gradients alone, freely, within hard
//! constraints and from a direction, compared with those of the quasi-Newton search with exact
//! Hessians.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use mopt_rs::cli::option::parser;
use mopt_rs::cli::{optmain, spec};
use mopt_rs::pes::registry::CalculatorRegistry;

/// HNC -> HCN, near its transition state.
const HCN: &str = "3\n0 1\nC 0.0 0.0 0.0\nN 0.0 0.0 1.20\nH 1.10 0.0 0.45\n";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_dimer_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ts.xyz"), HCN).unwrap();
    dir
}

/// (energy, converged, gradients, Hessians, imaginary modes)
fn run(dir: &Path, options: &[&str]) -> (f64, bool, usize, usize, Option<usize>) {
    let input = dir.join("ts.xyz");
    let mut args = vec![input.to_str().unwrap(), "-os", "gfn0xtb", "-order", "1"];
    args.extend(options);
    let p = parser("optmain", spec::OPTMAIN).parse(args).unwrap();
    let config = optmain::OptmainConfig::from_args(&p).unwrap();
    let registry = CalculatorRegistry::native();
    let runs = optmain::run_with(&config, dir, None, &registry).unwrap();
    let counts = registry.counts();
    let s = runs[0].summary.as_ref().unwrap();
    (
        s.energy.value(),
        runs[0].converged,
        counts.gradients,
        counts.hessians,
        s.imaginary_modes,
    )
}

#[test]
fn the_transition_state_of_hcn_is_found_without_hessians() {
    let dir = scratch("hcn");
    let reference = run(&dir, &["-fc", "1", "-freq"]);
    assert!(reference.1 && reference.4 == Some(1), "{reference:?}");
    let plain = run(&dir, &["-opt", "dimer"]);
    assert!(plain.1, "{plain:?}");
    assert_eq!(plain.3, 0);
    assert!(
        (plain.0 - reference.0).abs() < 2e-6,
        "{plain:?} {reference:?}"
    );
    // From a direction: the C-H-N motion (the pair of atoms 1 and 3).
    let along = run(&dir, &["-opt", "dimer", "-freq"]);
    assert!(along.1 && along.4 == Some(1), "{along:?}");
    eprintln!("reference {reference:?}\ndimer {plain:?}");
}

#[test]
fn hard_constraints_are_kept() {
    let dir = scratch("held");
    let held = ["-pc", "bond", "1,2"];
    let mut exact = held.to_vec();
    exact.extend(["-fc", "1"]);
    let mut dimer = held.to_vec();
    dimer.extend(["-opt", "dimer"]);
    let (a, b) = (run(&dir, &exact), run(&dir, &dimer));
    assert!(a.1 && b.1, "{a:?} {b:?}");
    assert!((a.0 - b.0).abs() < 2e-6, "{a:?} {b:?}");
}

#[test]
fn internal_coordinates_are_refused_by_name() {
    let dir = scratch("ric");
    let input = dir.join("ts.xyz");
    let args = [
        input.to_str().unwrap(),
        "-os",
        "gfn0xtb",
        "-order",
        "1",
        "-opt",
        "dimer",
        "-coord",
        "ric",
    ];
    let p = parser("optmain", spec::OPTMAIN).parse(args).unwrap();
    let config = optmain::OptmainConfig::from_args(&p).unwrap();
    let e = optmain::run_with(&config, &dir, None, &CalculatorRegistry::native()).unwrap_err();
    assert!(e.to_string().contains("Cartesian"), "{e}");
}
