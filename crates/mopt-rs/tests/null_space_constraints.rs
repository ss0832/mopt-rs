//! The null-space method of the hard constraints (`-constraint_method nullspace`, 2.5.0)
//! against the projection, with the built-in GFN-FF:
//!
//! - the kinds of constraints: a distance, an angle, a dihedral, an out-of-plane angle (the
//!   function of `-uc oop`), an improper angle, the distance of the centroids of two
//!   fragments; both methods reach the same constrained minimum and hold the constraint;
//! - the vibrations within fixed atoms against the partial Hessian of the other atoms in the
//!   frame of the fixed ones (`-partial_hessian frozen`), and the same nonzero wavenumbers as
//!   the projection with a held distance;
//! - a linear molecule (five rigid motions), a redundant set, a set that leaves nothing free;
//! - a bias potential with a constraint;
//! - what refuses the method: a method with a Hessian of its own across steps (`mnewton`), in
//!   a fixed and in a variable cell;
//! - the defects found in the debugging of 2.5.0: RS-P-RFO following its mode across a basis
//!   that turns from step to step, a frozen atom in a periodic cell, a term in the frame of the
//!   laboratory with a frozen atom, the HiSD that continues a mode kill, and vibrations without
//!   constraints.
//!
//! The IRC is in `irc_constraints.rs`, the crossing points in `crossing_searches.rs`, every
//! kind of run in `constraints_matrix_optmain.rs`.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use mopt_rs::cli::constraints::parse_projection_constraints;
use mopt_rs::cli::freqmain;
use mopt_rs::cli::optmain::{self, OptmainResult};
use mopt_rs::domain::{MolecularSystem, SpinCharge};
use mopt_rs::io::xyz::read_xyz_file;
use mopt_rs::pes::constraint::ConstraintSet;
use mopt_rs::pes::registry::CalculatorRegistry;

const ETHANOL: &str = "9\nethanol\nC 0.000 0.000 0.000\nC 1.520 0.020 0.000\n\
O 2.020 1.330 0.050\nH 2.990 1.330 0.000\nH -0.390 1.030 0.000\nH -0.390 -0.510 0.890\n\
H -0.390 -0.510 -0.890\nH 1.910 -0.510 0.890\nH 1.910 -0.510 -0.890\n";

const ACETYLENE: &str = "4\nacetylene\nC 0.000 0.000 0.000\nC 1.230 0.000 0.000\n\
H -1.050 0.000 0.000\nH 2.290 0.000 0.000\n";

const WATER: &str = "3\nwater\nO 0.000 0.000 0.000\nH 0.960 0.000 0.000\n\
H -0.240 0.930 0.000\n";

/// Ethane near its staggered minimum, a little distorted.
const STAGGERED: &str = "8\nethane\nC 0.000 0.000 0.000\nC 1.550 0.020 -0.010\n\
H -0.380 1.040 0.020\nH -0.400 -0.500 0.880\nH -0.370 -0.520 -0.900\n\
H 1.930 -1.020 0.030\nH 1.910 0.500 0.900\nH 1.940 0.530 -0.870\n";

/// Water bent through 180 degrees.
const LINEAR_WATER: &str = "3\nlinear water\nO 0.000 0.000 0.000\nH 0.960 0.000 0.000\n\
H -0.960 0.000 0.000\n";

/// HCN near the transition state of its isomerization to HNC.
const HCN_GUESS: &str = "3\nHCN guess\nC -0.543455335039 -0.385107032531 0.000000000000\n\
N 0.662523727336 -0.336547813926 0.000000000000\n\
H -0.119068392297 0.721654846458 0.000000000000\n";

/// A 2 x 2 x 2 fcc argon crystal (32 atoms), every atom shifted a little (that of
/// `constraints_matrix_optmain.rs`).
fn fcc() -> String {
    let a = 5.40;
    let mut rows = Vec::new();
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                for f in [
                    [0.0, 0.0, 0.0],
                    [0.5, 0.5, 0.0],
                    [0.5, 0.0, 0.5],
                    [0.0, 0.5, 0.5],
                ] {
                    let n = rows.len() as f64;
                    let shift = [
                        0.07 * (1.3 * n).sin(),
                        0.06 * (0.7 * n).cos(),
                        0.05 * (2.1 * n).sin(),
                    ];
                    let cell = [f64::from(i), f64::from(j), f64::from(k)];
                    rows.push(std::array::from_fn::<f64, 3, _>(|c| {
                        a * (cell[c] + f[c]) + shift[c]
                    }));
                }
            }
        }
    }
    let mut text = format!(
        "{}\nLattice=\"{l} 0.0 0.0 0.0 {l} 0.0 0.0 0.0 {l}\" pbc=\"T T T\"\n",
        rows.len(),
        l = 2.0 * a
    );
    for r in &rows {
        text.push_str(&format!("Ar {:.10} {:.10} {:.10}\n", r[0], r[1], r[2]));
    }
    text
}

fn scratch(name: &str) -> PathBuf {
    let base = std::env::temp_dir().join(format!("mopt_null_space_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    base
}

fn input(dir: &Path, text: &str) -> String {
    let file = dir.join("mol.xyz");
    std::fs::write(&file, text).unwrap();
    file.to_string_lossy().into_owned()
}

fn optimize(dir: &Path, args: &[&str]) -> mopt_rs::error::MoptResult<OptmainResult> {
    let config = optmain::config_from_cli(args)?;
    optmain::run_with(&config, dir, None, &CalculatorRegistry::native()).map(|mut r| r.remove(0))
}

fn log_of(out: &OptmainResult) -> String {
    std::fs::read_to_string(out.directory.join("mopt.log")).unwrap()
}

fn energy(out: &OptmainResult) -> f64 {
    out.summary.as_ref().unwrap().energy.value()
}

fn end(out: &OptmainResult) -> MolecularSystem {
    out.summary.as_ref().unwrap().system.clone()
}

/// Both methods from `text` with `args`: the results of the projection and of the null
/// space, each converged.
fn both(name: &str, text: &str, args: &[&str]) -> (OptmainResult, OptmainResult) {
    both_with(name, text, &["-opt", "rsirfo_bfgs", "-tcc"], args)
}

/// [`both`] with the options `optimizer` of the optimizer.
fn both_with(
    name: &str,
    text: &str,
    optimizer: &[&str],
    args: &[&str],
) -> (OptmainResult, OptmainResult) {
    let base = scratch(name);
    let mut out = Vec::new();
    for method in ["projection", "nullspace"] {
        let dir = base.join(method);
        std::fs::create_dir_all(&dir).unwrap();
        let file = input(&dir, text);
        let mut all = vec![file.as_str(), "-os", "gfnff"];
        all.extend_from_slice(optimizer);
        all.extend_from_slice(args);
        all.extend(["-constraint_method", method]);
        let result = optimize(&dir, &all).unwrap();
        assert!(result.converged, "{name} {method}");
        out.push(result);
    }
    let null_space = out.pop().unwrap();
    let projection = out.pop().unwrap();
    assert!(
        log_of(&null_space).contains("Null-space method:"),
        "{name}: the null space was not used"
    );
    assert!(
        !log_of(&projection).contains("Null-space method:"),
        "{name}"
    );
    (projection, null_space)
}

/// Every kind with both methods: the same constrained minimum (RS-I-RFO) and the same
/// constrained saddle point of first order (CCQN from the same start, uphill along the lowest
/// mode within the constraints, then RS-P-RFO).
#[test]
fn every_kind_of_constraint_reaches_the_same_stationary_points_with_both_methods() {
    let input_system = {
        let dir = scratch("kinds_input");
        let file = input(&dir, ETHANOL);
        read_xyz_file(Path::new(&file), SpinCharge::default(), None).unwrap()
    };
    for (kind, pc) in [
        ("distance", vec!["manual", "bond", "2,3", "1.55"]),
        ("angle", vec!["manual", "angle", "1,2,3", "115"]),
        ("dihedral", vec!["manual", "dihedral", "5,1,2,3", "90"]),
        ("oop", vec!["manual", "oop", "1,2,5,6", "30"]),
        ("improper", vec!["improper", "1,2,5,6"]),
        ("fbond", vec!["fbond", "1,5,6,7,2,3,4,8,9,4"]),
    ] {
        for (search, optimizer, bound) in [
            ("minimum", vec!["-opt", "rsirfo_bfgs", "-tcc"], 1e-7),
            ("ccqn", vec!["-opt", "ccqn", "-ns", "500"], 1e-6),
        ] {
            // CCQN holds the coordinate at its value in the input, and the dihedral is that of
            // the O-H bond, which leaves the methyl rotation (the lowest saddle point) free:
            // both methods then take the same 2 to 11 iterations to the same saddle point.
            // A target far from the input (the H-C-C-O dihedral driven by 90 degrees) or a held
            // H-C-C-O dihedral sends CCQN on a strained search of 100 to 500 iterations through
            // a flat region, where the two methods agree to rounding for about 30 iterations and
            // then part by 1e-8 a step until they end at different saddle points or none.
            let pc: Vec<&str> = match (search, kind) {
                ("ccqn", "dihedral") => vec!["dihedral", "4,3,2,1"],
                ("ccqn", _) if pc[0] == "manual" => vec![pc[1], pc[2]],
                _ => pc.clone(),
            };
            let mut args = vec!["-pc"];
            args.extend(pc.iter().copied());
            let name = format!("{kind}_{search}");
            let (projection, null_space) = both_with(&name, ETHANOL, &optimizer, &args);
            let (e0, e1) = (energy(&projection), energy(&null_space));
            assert!((e0 - e1).abs() < bound, "{name}: {e0} {e1}");
            // The constraint at the ends, resolved at the input.
            let tokens: Vec<String> = pc.iter().map(|s| s.to_string()).collect();
            let constraints = parse_projection_constraints(&tokens).unwrap();
            let set = ConstraintSet::new(&constraints, &input_system, None).unwrap();
            for out in [&projection, &null_space] {
                let r = set.residuals(&end(out)).unwrap();
                assert!(r.iter().all(|v| v.abs() < 1e-9), "{name}: {r:?}");
            }
            if search == "ccqn" {
                // Uphill along an axis taken into the null space, or (where the first Hessian
                // already has a negative curvature) the saddle phase from the start; the axis
                // itself is tested in `ccqn_takes_its_axis_into_the_null_space`.
                let log = log_of(&null_space);
                assert!(
                    log.contains("CCQN axis") || log.contains("CCQN: starts in the saddle phase"),
                    "{name}: {log}"
                );
            }
        }
    }
}

/// The wavenumbers of the analysis of `result` above 1 cm^-1 in magnitude, ascending.
fn listed(result: &freqmain::FreqmainResult) -> Vec<f64> {
    let mut w: Vec<f64> = result
        .analysis
        .as_ref()
        .unwrap()
        .modes
        .wavenumbers
        .iter()
        .copied()
        .filter(|w| w.abs() > 1.0)
        .collect();
    w.sort_by(f64::total_cmp);
    w
}

fn frequencies(dir: &Path, file: &str, args: &[&str]) -> freqmain::FreqmainResult {
    let mut all = vec![file, "-os", "gfnff", "-nosymm"];
    all.extend_from_slice(args);
    let config = freqmain::config_from_cli(&all).unwrap();
    freqmain::run_with(&config, dir, None, &CalculatorRegistry::native())
        .unwrap()
        .remove(0)
}

#[test]
fn vibrations_within_fixed_atoms_agree_with_the_partial_hessian() {
    let base = scratch("frequencies");
    let file = input(&base, ETHANOL);
    let out = optimize(
        &base,
        &[
            &file,
            "-os",
            "gfnff",
            "-opt",
            "rsirfo_bfgs",
            "-tcc",
            "-fix",
            "1,2",
        ],
    )
    .unwrap();
    assert!(out.converged);
    let at = out.optimized.to_string_lossy().into_owned();
    let mut runs = Vec::new();
    for (name, args) in [
        (
            "projection",
            vec!["-fix", "1,2", "-constraint_method", "projection"],
        ),
        (
            "nullspace",
            vec!["-fix", "1,2", "-constraint_method", "nullspace"],
        ),
        (
            "partial",
            vec!["-partial_atoms", "3-9", "-partial_hessian", "frozen"],
        ),
    ] {
        let dir = base.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        runs.push(frequencies(&dir, &at, &args));
    }
    let (projection, null_space) = (listed(&runs[0]), listed(&runs[1]));
    // 27 coordinates, 6 of the fixed atoms, the rotation about the line through them.
    assert_eq!(
        runs[1].analysis.as_ref().unwrap().modes.wavenumbers.len(),
        20,
        "only the vibrations within the constraints are listed"
    );
    assert_eq!(
        projection.len(),
        null_space.len(),
        "{projection:?} {null_space:?}"
    );
    for (a, b) in projection.iter().zip(&null_space) {
        assert!((a - b).abs() < 1e-4, "{a} {b}");
    }
    let log = std::fs::read_to_string(runs[1].directory.join("mopt.log")).unwrap();
    assert!(
        log.contains("Null-space method: the Hessian of the Lagrangian"),
        "{log}"
    );
    // The partial Hessian of the free atoms in the frame of the fixed ones has one mode more,
    // the rotation about the line of the fixed atoms (with the residual forces on them);
    // the others are the vibrations within the constraints.
    let (_, modes) = runs[2].partial.as_ref().unwrap();
    let mut partial: Vec<f64> = modes.wavenumbers.clone();
    partial.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let rotation = partial.remove(0);
    assert!(rotation.abs() < 60.0, "{rotation}");
    partial.sort_by(f64::total_cmp);
    assert_eq!(partial.len(), null_space.len());
    for (a, b) in partial.iter().zip(&null_space) {
        assert!((a - b).abs() < 0.5, "{partial:?} {null_space:?}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn a_held_distance_gives_the_same_vibrations_with_both_methods() {
    let base = scratch("frequencies_bond");
    let file = input(&base, ETHANOL);
    let pc = ["-pc", "manual", "bond", "2,3", "1.55"];
    let mut args = vec![file.as_str(), "-os", "gfnff", "-opt", "rsirfo_bfgs", "-tcc"];
    args.extend(pc);
    let out = optimize(&base, &args).unwrap();
    assert!(out.converged);
    let at = out.optimized.to_string_lossy().into_owned();
    let mut runs = Vec::new();
    for method in ["projection", "nullspace"] {
        let dir = base.join(method);
        std::fs::create_dir_all(&dir).unwrap();
        let mut args = pc.to_vec();
        args.extend(["-constraint_method", method]);
        runs.push(listed(&frequencies(&dir, &at, &args)));
    }
    // 27 - 6 - 1.
    assert_eq!(runs[1].len(), 20, "{:?}", runs[1]);
    assert_eq!(runs[0].len(), runs[1].len());
    for (a, b) in runs[0].iter().zip(&runs[1]) {
        assert!((a - b).abs() < 1e-4, "{a} {b}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn a_linear_molecule_keeps_five_rigid_motions_out() {
    let (projection, null_space) = both(
        "linear",
        ACETYLENE,
        &["-pc", "manual", "bond", "1,2", "1.25"],
    );
    assert!((energy(&projection) - energy(&null_space)).abs() < 1e-7);
    // 12 coordinates: the distance and the five rigid motions of a linear molecule.
    let log = log_of(&null_space);
    assert!(
        log.contains("Null-space method: 6 of 12 coordinates free"),
        "{log}"
    );
}

#[test]
fn a_redundant_set_is_reduced_to_its_rank() {
    let (_, alone) = both("fixed_alone", ETHANOL, &["-fix", "1,2"]);
    let (projection, redundant) =
        both("redundant", ETHANOL, &["-fix", "1,2", "-pc", "bond", "1,2"]);
    let log = log_of(&redundant);
    assert!(log.contains("1 redundant"), "{log}");
    for out in [&projection, &redundant] {
        assert!((energy(out) - energy(&alone)).abs() < 1e-7);
    }
}

#[test]
fn constraints_that_leave_nothing_free_take_no_step() {
    // The oxygen atom fixed (three coordinates; its rotations keep the constraints, three
    // more) and the three internal coordinates of water: nothing left to move. Both methods
    // take no step and end at once on the constraints, as the projection did before 2.5.0.
    let (projection, null_space) = both(
        "nothing_free",
        WATER,
        &[
            "-fix", "1", "-pc", "bond", "1,2", "bond", "1,3", "angle", "2,1,3",
        ],
    );
    let log = log_of(&null_space);
    assert!(
        log.contains("Null-space method: 0 of 9 coordinates free"),
        "{log}"
    );
    assert!((energy(&projection) - energy(&null_space)).abs() < 1e-10);
    let (a, b) = (end(&projection), end(&null_space));
    assert!(
        (0..9).all(|i| (a.coords_flat_bohr()[i] - b.coords_flat_bohr()[i]).abs() < 1e-10),
        "the structures differ"
    );
}

#[test]
fn a_bias_potential_with_a_constraint() {
    // A spring between the oxygen and a hydrogen of the methyl group (-kp) and the C-C
    // distance held.
    let (projection, null_space) = both(
        "bias",
        ETHANOL,
        &[
            "-kp", "0.2", "2.2", "3,6", "-pc", "manual", "bond", "1,2", "1.60",
        ],
    );
    let (e0, e1) = (
        projection.summary.as_ref().unwrap().biased_energy.value(),
        null_space.summary.as_ref().unwrap().biased_energy.value(),
    );
    assert!((e0 - e1).abs() < 1e-7, "{e0} {e1}");
}

/// The null space is the default from 2.5.0; where it does not apply and was not asked for,
/// the constraints are kept by projection, and the log says why.
#[test]
fn the_null_space_is_the_default_and_falls_back_where_it_does_not_apply() {
    let dir = scratch("default");
    let file = input(&dir, ETHANOL);
    let out = optimize(
        &dir,
        &[
            &file,
            "-os",
            "gfnff",
            "-opt",
            "rsirfo_bfgs",
            "-pc",
            "bond",
            "1,2",
        ],
    )
    .unwrap();
    assert!(out.converged);
    let log = log_of(&out);
    assert!(log.contains("Null-space method:"), "{log}");
    // A method with a Hessian of its own across steps: the projection, said once.
    let out = optimize(
        &dir,
        &[
            &file,
            "-os",
            "gfnff",
            "-opt",
            "mnewton_bfgs",
            "-pc",
            "bond",
            "1,2",
        ],
    )
    .unwrap();
    let log = log_of(&out);
    assert!(!log.contains("Null-space method:"), "{log}");
    assert_eq!(
        log.matches(
            "The constraints are kept by projection: the null-space method (the default) does \
             not apply here (the method 'mnewton_bfgs' cannot take it"
        )
        .count(),
        1,
        "{log}"
    );
    // The default with a variable cell is the projection.
    let cell = dir.join("cell.xyz");
    std::fs::write(
        &cell,
        "2\nLattice=\"4.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 4.0\" pbc=\"T T T\"\n\
         Ar 0.0 0.0 0.0\nAr 2.1 1.9 2.0\n",
    )
    .unwrap();
    optimize(
        &dir,
        &[cell.to_str().unwrap(), "-os", "lj", "-vc", "-fix", "1"],
    )
    .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn what_cannot_take_the_null_space_says_so() {
    let dir = scratch("refused");
    let file = input(&dir, ETHANOL);
    let err = optimize(
        &dir,
        &[
            &file,
            "-os",
            "gfnff",
            "-opt",
            "mnewton_bfgs",
            "-pc",
            "bond",
            "1,2",
            "-constraint_method",
            "nullspace",
        ],
    )
    .expect_err("refused")
    .to_string();
    assert!(
        err.contains("mnewton") && err.contains("cannot take it"),
        "{err}"
    );
    // The same in the variables of the atoms and the cell.
    let cell = dir.join("cell.xyz");
    std::fs::write(
        &cell,
        "2\nLattice=\"4.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 4.0\" pbc=\"T T T\"\n\
         Ar 0.0 0.0 0.0\nAr 2.1 1.9 2.0\n",
    )
    .unwrap();
    let err = optimize(
        &dir,
        &[
            cell.to_str().unwrap(),
            "-os",
            "lj",
            "-vc",
            "-fix",
            "1",
            "-opt",
            "mnewton_bfgs",
            "-constraint_method",
            "nullspace",
        ],
    )
    .expect_err("refused")
    .to_string();
    assert!(
        err.contains("mnewton") && err.contains("cannot take it"),
        "{err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ccqn_takes_its_axis_into_the_null_space() {
    // From staggered ethane with the C-C distance held, uphill along the lowest mode of the
    // model Hessian (within the null space: the axis is taken into its basis) and on to a
    // saddle point of first order.
    let base = scratch("ccqn");
    let mut ends = Vec::new();
    for method in ["projection", "nullspace"] {
        let dir = base.join(method);
        std::fs::create_dir_all(&dir).unwrap();
        let file = input(&dir, STAGGERED);
        let out = optimize(
            &dir,
            &[
                &file,
                "-os",
                "gfnff",
                "-opt",
                "ccqn",
                "-ns",
                "300",
                "-pc",
                "bond",
                "1,2",
                "-constraint_method",
                method,
            ],
        )
        .unwrap();
        assert!(out.converged, "{method}");
        if method == "nullspace" {
            let log = log_of(&out);
            assert!(
                log.contains("CCQN axis: the lowest mode of the Hessian within the null space"),
                "{log}"
            );
        }
        ends.push(energy(&out));
    }
    assert!((ends[0] - ends[1]).abs() < 1e-6, "{ends:?}");
    // An axis along the constraint itself has nothing within their null space.
    let dir = base.join("along");
    std::fs::create_dir_all(&dir).unwrap();
    let file = input(&dir, STAGGERED);
    let err = optimize(
        &dir,
        &[
            &file,
            "-os",
            "gfnff",
            "-opt",
            "ccqn",
            "-ccqn_bonds",
            "1,2",
            "-pc",
            "bond",
            "1,2",
            "-constraint_method",
            "nullspace",
        ],
    )
    .expect_err("refused")
    .to_string();
    assert!(err.contains("lies along the constraints"), "{err}");
    let _ = std::fs::remove_dir_all(&base);
}

/// RS-P-RFO follows its transition mode by the overlap with the mode of the step before. With
/// a frozen atom the rigid motions that keep it (the rotations about it) are a degenerate set,
/// so the null-space basis turns from one structure to the next; before the mode was compared
/// in the optimizer's coordinates, the search of HCN with its hydrogen atom frozen took 59
/// iterations with g-xTB, climbing for most of them (the projection: 3; now 2).
#[test]
fn rs_p_rfo_follows_its_mode_across_the_turning_basis() {
    let base = scratch("rsprfo_frozen");
    let mut runs = Vec::new();
    for method in ["projection", "nullspace"] {
        let dir = base.join(method);
        std::fs::create_dir_all(&dir).unwrap();
        let file = input(&dir, HCN_GUESS);
        let out = optimize(
            &dir,
            &[
                &file,
                "-os",
                "gxtb",
                "-opt",
                "rsprfo_bofill",
                "-order",
                "1",
                "-fc",
                "1",
                "-ns",
                "30",
                "-fix",
                "3",
                "-constraint_method",
                method,
            ],
        )
        .unwrap();
        assert!(out.converged, "{method}");
        let summary = out.summary.as_ref().unwrap();
        runs.push((summary.energy.value(), summary.iterations));
    }
    let [(e0, n0), (e1, n1)] = [runs[0], runs[1]];
    assert!((e0 - e1).abs() < 1e-7, "{e0} {e1}");
    assert!(n1 <= n0 + 2, "{n0} and {n1} iterations");
    let _ = std::fs::remove_dir_all(&base);
}

/// In a periodic cell a frozen atom pins the translations: those of the other atoms are
/// motions of the surface and stay in the null space (before, the three translations were
/// taken out as in a cell without frozen atoms, and the search stopped 5e-6 Hartree above the
/// minimum the projection found).
#[test]
fn a_frozen_atom_in_a_periodic_cell_leaves_the_translations_of_the_others() {
    let base = scratch("periodic_frozen");
    let mut ends = Vec::new();
    for method in ["projection", "nullspace"] {
        let dir = base.join(method);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("fcc.xyz");
        std::fs::write(&file, fcc()).unwrap();
        let out = optimize(
            &dir,
            &[
                file.to_str().unwrap(),
                "-os",
                "lj",
                "-opt",
                "rsirfo_bfgs",
                "-tcc",
                "-ns",
                "400",
                "-fix",
                "3",
                "-constraint_method",
                method,
            ],
        )
        .unwrap();
        assert!(out.converged, "{method}");
        if method == "nullspace" {
            // 96 coordinates, 3 of the frozen atom; no rigid motion keeps it.
            let log = log_of(&out);
            assert!(
                log.contains("Null-space method: 93 of 96 coordinates free"),
                "{log}"
            );
        }
        ends.push(energy(&out));
    }
    assert!((ends[0] - ends[1]).abs() < 1e-8, "{ends:?}");
    let _ = std::fs::remove_dir_all(&base);
}

/// A term that depends on where the structure is (of the distance from a point, `-vpp`), added to
/// an optimizer whose frame a frozen atom pins (as `Optimizer.add_term` of Python does): the
/// rotations about the frozen atom change the surface and stay in the null space. (Before,
/// the null space took them out as zero modes, as for a surface without such a term, and the
/// search could not turn the dimer towards the point.)
#[test]
fn a_term_in_the_lab_frame_keeps_the_rotations_about_a_frozen_atom() {
    use mopt_rs::domain::{positions, Angstrom, AtomId, Element};
    use mopt_rs::opt::convergence::ConvergenceCriteria;
    use mopt_rs::opt::state_machine::{GeometryOptimizer, OptimizerSettings, Termination};
    use mopt_rs::pes::bias::{AdBias, VoidPoint};
    use mopt_rs::pes::constraint::{Constraint, ConstraintKind, ConstraintMethod};
    use mopt_rs::pes::native::LennardJones;
    use mopt_rs::workflow::run_optimization;
    let start = MolecularSystem::new(
        vec![Element::parse_token("Ar").unwrap(); 2],
        &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]),
        SpinCharge::default(),
        None,
    )
    .unwrap();
    let mut ends = Vec::new();
    for method in [ConstraintMethod::Projection, ConstraintMethod::NullSpace] {
        let settings = OptimizerSettings {
            methods: vec!["rsirfo_bfgs".to_string()],
            criteria: ConvergenceCriteria::TIGHT,
            max_iterations: 200,
            constraints: vec![Constraint::at_start(ConstraintKind::Frozen(vec![
                AtomId::new(0),
            ]))],
            constraint_method: method,
            ..OptimizerSettings::default()
        };
        let mut opt = GeometryOptimizer::new(settings, start.clone()).unwrap();
        // The second atom drawn towards a point off the line of the dimer.
        opt.add_term(
            "vpp_0",
            Arc::new(AdBias::new(VoidPoint {
                atom: AtomId::new(1),
                point: [4.0, 5.0, 0.0],
                k: 1e-4,
                r0: 0.0,
                order: 2.0,
            })),
        )
        .unwrap();
        let out = run_optimization(&mut opt, &LennardJones, &mut []).unwrap();
        assert_eq!(
            out.termination,
            Some(Termination::Converged),
            "{}",
            method.name()
        );
        let x = out.system.coords_flat_bohr();
        ends.push([x[3], x[4], x[5]]);
    }
    // Turned off the x axis by the term of the point.
    assert!(ends[1][1].abs() > 0.5, "{:?}", ends[1]);
    for c in 0..3 {
        assert!((ends[0][c] - ends[1][c]).abs() < 1e-4, "{ends:?}");
    }
}

/// The HiSD that continues a mode kill (`-modekill_method hisd`) takes the full coordinates
/// with the null-space method as with the projection: the run goes on as the projection's
/// does. Linear water is a saddle point of second order (the two bends); the search for one
/// of first order with GFN-FF converges there, and the mode kill leaves it along one bend.
/// (Before, the null-space method refused HiSD at its first step: "the method 'hisd' cannot
/// take it", after the run had converged once.)
#[test]
fn the_hisd_of_a_mode_kill_goes_on_within_the_constraints() {
    let base = scratch("hisd_mode_kill");
    let mut outcomes = Vec::new();
    for method in ["projection", "nullspace"] {
        let dir = base.join(method);
        std::fs::create_dir_all(&dir).unwrap();
        let file = input(&dir, LINEAR_WATER);
        let result = optimize(
            &dir,
            &[
                &file,
                "-os",
                "gfnff",
                "-opt",
                "rsirfo_bofill",
                "-order",
                "1",
                "-fc",
                "1",
                "-pc",
                "bond",
                "1,2",
                "-modekill",
                "-modekill_method",
                "hisd",
                "-constraint_method",
                method,
            ],
        );
        let outcome = match result {
            Ok(out) => format!("converged {}", out.converged),
            Err(e) => {
                let e = e.to_string();
                assert!(!e.contains("cannot take it"), "{method}: {e}");
                // The number of the iteration aside.
                e.split(": ").last().unwrap_or_default().to_string()
            }
        };
        outcomes.push(outcome);
    }
    assert_eq!(outcomes[0], outcomes[1]);
    let _ = std::fs::remove_dir_all(&base);
}

/// Without constraints the method of keeping them changes nothing in a vibrational analysis:
/// the same modes, bit for bit (before, the null space diagonalized the Hessian in another
/// basis, which turned the signs of modes).
#[test]
fn vibrations_without_constraints_do_not_depend_on_the_method() {
    let base = scratch("frequencies_free");
    let mut runs = Vec::new();
    for method in ["projection", "nullspace"] {
        let dir = base.join(method);
        std::fs::create_dir_all(&dir).unwrap();
        let file = input(&dir, ETHANOL);
        runs.push(frequencies(&dir, &file, &["-constraint_method", method]));
    }
    let modes = |r: &freqmain::FreqmainResult| r.analysis.as_ref().unwrap().modes.clone();
    let (a, b) = (modes(&runs[0]), modes(&runs[1]));
    assert_eq!(a.wavenumbers.len(), 27);
    assert_eq!(a.wavenumbers, b.wavenumbers);
    assert_eq!(a.displacements.len(), b.displacements.len());
    for (k, (x, y)) in a.displacements.iter().zip(&b.displacements).enumerate() {
        assert!(
            x.iter()
                .zip(y.iter())
                .all(|(p, q)| p.to_bits() == q.to_bits()),
            "mode {k}"
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn an_unknown_method_is_a_usage_error() {
    let dir = scratch("unknown");
    let file = input(&dir, WATER);
    let err = optimize(
        &dir,
        &[&file, "-os", "gfnff", "-constraint_method", "lagrange"],
    )
    .expect_err("refused")
    .to_string();
    assert!(
        err.contains("projection") && err.contains("nullspace"),
        "{err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
