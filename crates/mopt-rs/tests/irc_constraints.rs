//! The IRC within constraints: HCN <-> HNC with the built-in GFN0-xTB calculator (g-xTB for
//! one test of HPC), with the carbon atom fixed (`-fix`), with the C-N distance held (`-pc
//! bond`), and after a constrained transition-state optimization (`optmain -irc` keeps its
//! constraints).
//!
//! MultiOptPy: no counterpart (new in mopt-rs; MultiOptPy's IRC ignores constraints).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use mopt_rs::cli::ircmain::{self, IrcmainResult};
use mopt_rs::cli::optmain;
use mopt_rs::domain::{MolecularSystem, SpinCharge};
use mopt_rs::io::xyz::{read_xyz_file, read_xyz_trajectory_file};
use mopt_rs::irc::{BranchEnd, StartKind};
use mopt_rs::pes::registry::CalculatorRegistry;

/// A guess of the transition state: H bridging C and N.
const GUESS: &str = "3\n\nC 0.000 0.000 0.000\nN 1.190 0.000 0.000\nH 0.368 1.132 0.000\n";

fn scratch(name: &str) -> PathBuf {
    let base = std::env::temp_dir().join(format!("mopt_irc_kept_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    base
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The optimized transition state (one optimization for all tests).
fn transition_state() -> &'static PathBuf {
    static TS: OnceLock<PathBuf> = OnceLock::new();
    TS.get_or_init(|| {
        let base = scratch("ts");
        let guess = base.join("hcn.xyz");
        std::fs::write(&guess, GUESS).unwrap();
        let config = optmain::config_from_cli(&[
            guess.to_str().unwrap(),
            "-os",
            "gfn0xtb",
            "-opt",
            "rsirfo_bofill",
            "-order",
            "1",
            "-fc",
            "1",
            "-tcc",
        ])
        .unwrap();
        let out = optmain::run_with(&config, &base, None, &CalculatorRegistry::native()).unwrap();
        assert!(out[0].converged);
        out[0].optimized.clone()
    })
}

fn irc(base: &Path, arguments: &[&str]) -> IrcmainResult {
    let ts = base.join("ts.xyz");
    std::fs::copy(transition_state(), &ts).unwrap();
    let mut args = vec![ts.to_str().unwrap(), "-os", "gfn0xtb", "-irc_step", "0.1"];
    args.extend_from_slice(arguments);
    let config = ircmain::config_from_cli(&args).unwrap();
    ircmain::run_with(&config, base, None, &CalculatorRegistry::native())
        .unwrap()
        .remove(0)
}

fn distance(sys: &MolecularSystem, i: usize, j: usize) -> f64 {
    let x = sys.coords_flat_bohr();
    (0..3)
        .map(|k| (x[3 * i + k] - x[3 * j + k]).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// H-C and H-N distances (Bohr) of the end points, H on C first.
fn ends(run: &IrcmainResult) -> Vec<(f64, f64)> {
    let mut found: Vec<(f64, f64)> = run
        .irc
        .endpoints
        .iter()
        .map(|p| {
            let sys = read_xyz_file(p, SpinCharge::default(), None).unwrap();
            (distance(&sys, 2, 0), distance(&sys, 2, 1))
        })
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found
}

fn path(run: &IrcmainResult) -> Vec<MolecularSystem> {
    read_xyz_trajectory_file(
        run.irc.combined_path.as_ref().unwrap(),
        SpinCharge::default(),
        None,
    )
    .unwrap()
    .frames
    .into_iter()
    .map(|f| f.system)
    .collect()
}

/// The largest distance of an atom from the plane z = 0 of the transition state (Bohr).
fn off_the_plane(sys: &MolecularSystem) -> f64 {
    let x = sys.coords_flat_bohr();
    (0..sys.n_atoms()).fold(0.0_f64, |m, a| m.max(x[3 * a + 2].abs()))
}

#[test]
fn the_path_keeps_a_fixed_atom_and_a_held_bond_and_reaches_both_minima() {
    let ts = read_xyz_file(transition_state(), SpinCharge::default(), None).unwrap();
    assert!(off_the_plane(&ts) < 1e-9);
    // The nitrogen atom fixed: before 2.4.1 the stiffness across the constraints grew a
    // hundredfold with every update of the Hessian, the path left the plane of the molecule at
    // its eleventh point and the IRC stopped with an eigendecomposition that did not converge.
    // Both methods (the null space is the default from 2.5.0).
    for (name, arguments, method) in [
        ("fixed", vec!["-fix", "1"], "projection"),
        ("fixed_n", vec!["-fix", "2"], "projection"),
        ("bond", vec!["-pc", "bond", "1,2"], "projection"),
        ("fixed", vec!["-fix", "1"], "nullspace"),
        ("fixed_n", vec!["-fix", "2"], "nullspace"),
        ("bond", vec!["-pc", "bond", "1,2"], "nullspace"),
    ] {
        let base = scratch(&format!("{name}_{method}"));
        let mut arguments = arguments.clone();
        arguments.extend(["-constraint_method", method]);
        let run = irc(&base, &arguments);
        assert_eq!(run.irc.kind, Some(StartKind::TransitionState), "{name}");
        let end = run.irc.end.as_ref().unwrap();
        assert!(
            end.branches.iter().all(|b| b.end == BranchEnd::Converged),
            "{name}: {:?}",
            end.branches
        );
        let log = read(&run.irc.directory.join("mopt.log"));
        assert!(log.contains("constraint(s) kept along the path"), "{name}");
        let structures = path(&run);
        assert!(structures.len() > 20, "{name}: {}", structures.len());
        for sys in &structures {
            // Nothing pushes an atom out of the plane of the molecule (rounding leaves 2e-6 Bohr
            // with the carbon atom fixed; before 2.4.1 the nitrogen-fixed path left it by 0.5).
            assert!(off_the_plane(sys) < 1e-4, "{name}: {}", off_the_plane(sys));
            match name {
                // The carbon (nitrogen) atom does not move (the files have Angstrom with 12
                // digits).
                "fixed" | "fixed_n" => {
                    let atom = if name == "fixed" { 0 } else { 1 };
                    let (a, b) = (sys.coords_flat_bohr(), ts.coords_flat_bohr());
                    for k in 3 * atom..3 * atom + 3 {
                        assert!((a[k] - b[k]).abs() < 1e-8, "{name}: {} {}", a[k], b[k]);
                    }
                }
                // The C-N distance is that of the transition state.
                _ => assert!(
                    (distance(sys, 0, 1) - distance(&ts, 0, 1)).abs() < 1e-7,
                    "{name}: {} {}",
                    distance(sys, 0, 1),
                    distance(&ts, 0, 1)
                ),
            }
        }
        // H on C (HCN) at one end, on N (HNC) at the other.
        let found = ends(&run);
        assert!(found[0].0 < 2.4 && found[0].1 > 3.7, "{name}: {found:?}");
        assert!(found[1].1 < 2.3 && found[1].0 > 3.7, "{name}: {found:?}");
        let _ = std::fs::remove_dir_all(&base);
    }
}

/// A fixed atom with another hard constraint: before 2.4.1 the growing stiffness across the
/// constraints stopped both (`-fix 2 -pc bond 1,3`: "the next point of the path is not
/// finite"). Both sides now end at a minimum within the constraints.
#[test]
fn a_fixed_atom_and_a_held_bond_together() {
    let ts = read_xyz_file(transition_state(), SpinCharge::default(), None).unwrap();
    for (name, held) in [("fixed_ch", (0, 2)), ("fixed_cn", (0, 1))] {
        let base = scratch(name);
        let pair = format!("{},{}", held.0 + 1, held.1 + 1);
        let run = irc(
            &base,
            &[
                "-fix",
                "2",
                "-pc",
                "bond",
                &pair,
                "-constraint_method",
                "projection",
            ],
        );
        assert_eq!(run.irc.kind, Some(StartKind::TransitionState), "{name}");
        let end = run.irc.end.as_ref().unwrap();
        assert!(
            end.branches.iter().all(|b| b.end == BranchEnd::Converged),
            "{name}: {:?}",
            end.branches
        );
        for sys in &path(&run) {
            assert!(off_the_plane(sys) < 1e-4, "{name}: {}", off_the_plane(sys));
            let (a, b) = (sys.coords_flat_bohr(), ts.coords_flat_bohr());
            for k in 3..6 {
                assert!((a[k] - b[k]).abs() < 1e-8, "{name}: {} {}", a[k], b[k]);
            }
            let (d, d0) = (distance(sys, held.0, held.1), distance(&ts, held.0, held.1));
            assert!((d - d0).abs() < 1e-7, "{name}: {d} {d0}");
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}

/// `-constraint_method nullspace` (2.5.0): the steps of LQA within the null space of the
/// constraints, with the Hessian of the Lagrangian there, follow the same paths as the
/// projection (whose stiff curvature across the constraints leaves the steps within them in
/// exact arithmetic): the same ends, about the same number of points, and the constraints
/// held on every point. The minimizations on hyperspheres of GS2 (and of the correction of
/// the first step) take their steps in one basis of the complement of the radius and the
/// constraints; HPC takes the steps of the projection with both methods (the same path). The
/// same minima at the ends (to the thresholds of the arrival).
#[test]
fn the_null_space_method_follows_the_same_paths() {
    let ts = read_xyz_file(transition_state(), SpinCharge::default(), None).unwrap();
    for (name, method, arguments) in [
        ("ns_fixed_c", "lqa", vec!["-fix", "1"]),
        ("ns_fixed_n", "lqa", vec!["-fix", "2"]),
        ("ns_fixed_h", "lqa", vec!["-fix", "3"]),
        ("ns_bond", "lqa", vec!["-pc", "bond", "1,2"]),
        (
            "ns_fixed_n_bond_ch",
            "lqa",
            vec!["-fix", "2", "-pc", "bond", "1,3"],
        ),
        ("ns_gs2_fixed_n", "gs2", vec!["-fix", "2"]),
        ("ns_gs2_bond", "gs2", vec!["-pc", "bond", "1,2"]),
        ("ns_hpc_fixed_c", "hpc", vec!["-fix", "1"]),
        ("ns_hpc_fixed_n", "hpc", vec!["-fix", "2"]),
        ("ns_hpc_bond", "hpc", vec!["-pc", "bond", "1,2"]),
        (
            "ns_hpc_fixed_n_bond_ch",
            "hpc",
            vec!["-fix", "2", "-pc", "bond", "1,3"],
        ),
    ] {
        let arguments: Vec<&str> = arguments
            .into_iter()
            .chain(["-irc_method", method])
            .collect();
        let base = scratch(name);
        for sub in ["projection", "nullspace"] {
            std::fs::create_dir_all(base.join(sub)).unwrap();
        }
        let mut projection = arguments.clone();
        projection.extend(["-constraint_method", "projection"]);
        let projected = irc(&base.join("projection"), &projection);
        let mut within = arguments.clone();
        within.extend(["-constraint_method", "nullspace"]);
        let null_space = irc(&base.join("nullspace"), &within);
        let log = read(&null_space.irc.directory.join("mopt.log"));
        assert!(log.contains("IRC: null-space method"), "{name}");
        if method == "gs2" {
            assert!(log.contains("Hypersphere minimization:"), "{name}");
        }
        let end = null_space.irc.end.as_ref().unwrap();
        assert!(
            end.branches.iter().all(|b| b.end == BranchEnd::Converged),
            "{name}: {:?}",
            end.branches
        );
        if method == "hpc" {
            // HPC takes the steps of the projection with both methods: the same sides, point
            // for point. Up to 2.4.1 HPC with the C-N distance held (and with the nitrogen atom
            // fixed and the C-H distance held) ended both sides by an oscillation of the
            // energy after 226 (354) gradients: its interpolant had the stiffness across the
            // curved surface of the constraint in it.
            let reference = projected.irc.end.as_ref().unwrap();
            let kinds = |e: &mopt_rs::irc::IrcEnd| -> Vec<(BranchEnd, usize)> {
                e.branches.iter().map(|b| (b.end, b.points)).collect()
            };
            assert_eq!(kinds(end), kinds(reference), "{name}");
        }
        // LQA: the same steps up to rounding (over up to 200 points: 2.5e-5 Bohr with the
        // hydrogen atom fixed); GS2 and HPC: the same minima.
        let bound = if method == "lqa" { 1e-4 } else { 2e-2 };
        let (e0, e1) = (ends(&projected), ends(&null_space));
        assert_eq!(e0.len(), e1.len(), "{name}");
        for (a, b) in e0.iter().zip(e1.iter()) {
            assert!(
                (a.0 - b.0).abs() < bound && (a.1 - b.1).abs() < bound,
                "{name}: {a:?} {b:?}"
            );
        }
        let (n0, n1) = (path(&projected).len(), path(&null_space).len());
        if method == "lqa" {
            assert!(n0.abs_diff(n1) <= 2, "{name}: {n0} and {n1} points");
        }
        // Three atoms are always in a plane: leaving z = 0 is a rigid rotation about the fixed
        // atom, which the energy does not see. About the light hydrogen atom both methods turn
        // the molecule out of z = 0 along the path, by an amount that changes from run to run
        // (1e-4 to 1e-3 Bohr; g-xTB: the projection 1.4e-4 Angstrom, the null space 1.8e-4);
        // about carbon or nitrogen by 1e-8. The ends are compared by their distances above.
        let in_plane = !name.contains("fixed_h");
        for sys in &path(&null_space) {
            assert!(
                !in_plane || off_the_plane(sys) < 1e-4,
                "{name}: {}",
                off_the_plane(sys)
            );
            if arguments[0] == "-fix" {
                let atom: usize = arguments[1].parse::<usize>().unwrap() - 1;
                let (a, b) = (sys.coords_flat_bohr(), ts.coords_flat_bohr());
                for k in 3 * atom..3 * atom + 3 {
                    assert!((a[k] - b[k]).abs() < 1e-8, "{name}: {} {}", a[k], b[k]);
                }
            }
            if let Some(k) = arguments.iter().position(|a| *a == "bond") {
                let pair: Vec<usize> = arguments[k + 1]
                    .split(',')
                    .map(|s| s.parse::<usize>().unwrap() - 1)
                    .collect();
                let (d, d0) = (
                    distance(sys, pair[0], pair[1]),
                    distance(&ts, pair[0], pair[1]),
                );
                assert!((d - d0).abs() < 1e-7, "{name}: {d} {d0}");
            }
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}

#[test]
fn optmain_irc_keeps_the_constraints_of_the_optimization() {
    let base = scratch("optmain");
    let guess = base.join("hcn.xyz");
    std::fs::write(&guess, GUESS).unwrap();
    let config = optmain::config_from_cli(&[
        guess.to_str().unwrap(),
        "-os",
        "gfn0xtb",
        "-opt",
        "rsirfo_bofill",
        "-order",
        "1",
        "-fc",
        "1",
        "-fix",
        "1",
        "-irc",
        "0.1",
        "300",
        "lqa",
    ])
    .unwrap();
    let out = optmain::run_with(&config, &base, None, &CalculatorRegistry::native()).unwrap();
    assert!(out[0].converged);
    let log = read(&out[0].directory.join("mopt.log"));
    assert!(log.contains("constraint(s) kept along the path"));
    // The carbon atom of the guess stays where it was through the optimization and the
    // path.
    let guess = read_xyz_file(&guess, SpinCharge::default(), None).unwrap();
    let combined = out[0].directory.join("irc_combined_path.xyz");
    let frames = read_xyz_trajectory_file(&combined, SpinCharge::default(), None)
        .unwrap()
        .frames;
    assert!(frames.len() > 20);
    for sys in frames.into_iter().map(|f| f.system) {
        let (a, b) = (sys.coords_flat_bohr(), guess.coords_flat_bohr());
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-8, "{} {}", a[k], b[k]);
        }
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn a_projection_for_crossings_is_refused() {
    let ts = transition_state().to_str().unwrap().to_string();
    for name in ["opt_meci", "opt_mesx"] {
        assert!(ircmain::config_from_cli(&[&ts, "-os", "gfn0xtb", "-mf", name]).is_err());
    }
    assert!(ircmain::config_from_cli(&[&ts, "-os", "gfn0xtb", "-mf", "seam"]).is_ok());
}

/// HPC updates its Hessian with Bofill's formula (2.5.0): with the BFGS update of MultiOptPy
/// and of 2.4.1, which presumes a positive definite Hessian, HCN (g-xTB) with its carbon or
/// its nitrogen atom fixed "arrived" after 18 points at -93.389 and -93.394 Eh, halfway down,
/// and with its C-H distance held at the transition state after 11 points. Both sides now
/// reach the minima: H on C at one end, on N at the other; with C-H held, the side towards N
/// goes down to the minimum within it (LQA's, 43 points).
#[test]
fn hpc_reaches_the_minima_with_a_fixed_atom_and_a_held_distance() {
    let ts = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/quickstart/constraints_nullspace/hcn_ts.xyz");
    for (name, arguments) in [
        ("hpc_gxtb_fixed_c", vec!["-fix", "1"]),
        ("hpc_gxtb_fixed_n", vec!["-fix", "2"]),
        ("hpc_gxtb_bond_ch", vec!["-pc", "bond", "1,3"]),
    ] {
        let base = scratch(name);
        let input = base.join("ts.xyz");
        std::fs::copy(&ts, &input).unwrap();
        let mut args = vec![input.to_str().unwrap(), "-os", "gxtb", "-irc_method", "hpc"];
        args.extend_from_slice(&arguments);
        let config = ircmain::config_from_cli(&args).unwrap();
        let run = ircmain::run_with(&config, &base, None, &CalculatorRegistry::native())
            .unwrap()
            .remove(0);
        let end = run.irc.end.as_ref().unwrap();
        assert!(
            end.branches.iter().all(|b| b.end == BranchEnd::Converged),
            "{name}: {:?}",
            end.branches
        );
        let found = ends(&run);
        if name == "hpc_gxtb_bond_ch" {
            // The C-H distance of the transition state held: one side stays near it, the
            // other goes on (more than 30 points; 11 with BFGS).
            let longest = end.branches.iter().map(|b| b.points).max().unwrap();
            assert!(longest > 30, "{name}: {:?}", end.branches);
        } else {
            assert!(found[0].0 < 2.4 && found[0].1 > 3.7, "{name}: {found:?}");
            assert!(found[1].1 < 2.3 && found[1].0 > 3.7, "{name}: {found:?}");
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}
