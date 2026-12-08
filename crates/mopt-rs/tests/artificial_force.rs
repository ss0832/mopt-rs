//! The artificial forces on coordinates (`-af`) and the pulling force (`-pull`) in whole runs
//! of `optmain`: what a `gamma` below and above the barrier of a real surface does to a
//! torsion (ethane), an inversion (ammonia), and a bend (water) with GFN-FF, where each
//! barrier is measured by the test itself; `-af wmean` against `-ma`; `-pull` against
//! `-lmefpv2`; and the keys in a step block of a settings file. (What the runs write to
//! their logs is in `artificial_force_log.rs`, a program of its own: the messages of the
//! terms go to whichever logger of the process writes next.)
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use mopt_rs::cli::autots::step_optmain_config;
use mopt_rs::cli::optmain::{config_from_cli, run_with, OptmainResult};
use mopt_rs::core_infra::json::JsonValue;
use mopt_rs::domain::{AtomId, MolecularSystem, SpinCharge, Units};
use mopt_rs::io::xyz::read_xyz_file;
use mopt_rs::pes::bias::artificial_force::Kind;
use mopt_rs::pes::bias::push::{Push, PushStrength};
use mopt_rs::pes::registry::CalculatorRegistry;

const ETHANE: &str = "8\nethane\nC 0.000 0.000 0.000\nC 1.550 0.020 -0.010\n\
H -0.380 1.040 0.020\nH -0.400 -0.500 0.880\nH -0.370 -0.520 -0.900\n\
H 1.930 -1.020 0.030\nH 1.910 0.500 0.900\nH 1.940 0.530 -0.870\n";

const AMMONIA: &str = "4\nammonia\nN 0.000 0.000 0.370\nH 0.940 0.010 0.000\n\
H -0.480 0.810 0.010\nH -0.460 -0.820 -0.010\n";

const WATER: &str = "3\nwater\nO 0.000 0.000 0.000\nH 0.960 0.010 0.000\nH -0.250 0.930 0.020\n";

const KJ: f64 = Units::KJ_MOL_TO_HARTREE;
const DEG: f64 = Units::DEG_TO_RAD;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_af_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// One run of `optmain` with GFN-FF from the structure `text` with `options`.
fn run(name: &str, text: &str, calc: &str, options: &[&str]) -> OptmainResult {
    let dir = scratch(name);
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
    run_with(&config, &dir, None, &CalculatorRegistry::native())
        .unwrap()
        .remove(0)
}

fn end(out: &OptmainResult) -> &MolecularSystem {
    &out.summary.as_ref().unwrap().system
}

/// The energy without the bias of the last structure of a run.
fn energy(out: &OptmainResult) -> f64 {
    out.summary.as_ref().unwrap().energy.value()
}

fn xyz(sys: &MolecularSystem) -> String {
    let mut text = format!("{}\n\n", sys.n_atoms());
    for a in sys.atoms() {
        let p = sys.position(a).value();
        text.push_str(&format!(
            "{} {:.12} {:.12} {:.12}\n",
            sys.element(a).symbol(),
            p[0] * Units::BOHR_TO_ANGSTROM,
            p[1] * Units::BOHR_TO_ANGSTROM,
            p[2] * Units::BOHR_TO_ANGSTROM
        ));
    }
    text
}

fn groups(v: &[&[usize]]) -> Vec<Vec<AtomId>> {
    v.iter()
        .map(|g| g.iter().map(|&i| AtomId::new(i)).collect())
        .collect()
}

/// The coordinate of `kind` on `atoms` (from 0) in `sys`, as the term built on `start` has
/// it (the turn of a dihedral from its value in `start`).
fn coordinate(
    kind: Kind,
    atoms: &[&[usize]],
    start: &MolecularSystem,
    sys: &MolecularSystem,
) -> f64 {
    Push::new(kind, groups(atoms), PushStrength::Alpha(1.0))
        .term(start)
        .unwrap()
        .coordinates(sys)
        .unwrap()[0]
}

#[test]
fn a_torsion_of_ethane_is_crossed_by_a_gamma_above_its_barrier() {
    let free = run("ethane_free", ETHANE, "gfnff", &[]);
    assert!(free.converged);
    let staggered = end(&free).clone();
    let start = xyz(&staggered);
    let four: &[&[usize]] = &[&[2], &[0], &[1], &[5]];
    let turn = |sys: &MolecularSystem| coordinate(Kind::Dihedral, four, &staggered, sys) / DEG;
    // The barrier of the engine: the methyl group held 60 degrees from the minimum.
    let held = run(
        "ethane_top",
        &start,
        "gfnff",
        &[
            "-af",
            "dihedral",
            "3",
            "1",
            "2",
            "6",
            "alpha=0.05",
            "target=-60",
            "width=0.5",
        ],
    );
    assert!(held.converged);
    assert!(
        (turn(end(&held)) + 60.0).abs() < 0.1,
        "{}",
        turn(end(&held))
    );
    let barrier = (energy(&held) - energy(&free)) / KJ;
    eprintln!("ethane, GFN-FF: torsional barrier {barrier:.2} kJ/mol");
    assert!((5.0..25.0).contains(&barrier), "{barrier}");
    let pushed = |name: &str, gamma: f64, extra: &[&str]| {
        let g = format!("gamma={gamma}");
        let mut options = vec!["-af", "dihedral", "3", "1", "2", "6", g.as_str()];
        options.extend_from_slice(extra);
        let out = run(name, &start, "gfnff", &options);
        let iterations = out.summary.as_ref().unwrap().iterations;
        (turn(end(&out)), energy(&out), out.converged, iterations)
    };
    // Half the barrier: the dihedral turns within its well (asin(1/2) / 3 = 10 degrees for
    // the cosine).
    let (low, _, converged, _) = pushed("ethane_half", 0.5 * barrier, &[]);
    eprintln!("ethane, gamma = B/2: turned by {low:.1} degrees");
    assert!(converged && (-25.0..-3.0).contains(&low), "{low}");
    // Twice the barrier: over it and on, to where the coordinate bends back.
    let (high, _, converged, iterations) = pushed("ethane_twice", 2.0 * barrier, &[]);
    eprintln!("ethane, gamma = 2 B: turned by {high:.1} degrees in {iterations} iterations");
    assert!(converged && (-167.0..-150.0).contains(&high), "{high}");
    // The other sense with the other sign.
    let (back, _, _, _) = pushed("ethane_back", -2.0 * barrier, &[]);
    assert!((150.0..167.0).contains(&back), "{back}");
    // With the next well as the target the run ends in it: the energy of the minimum again.
    let (aimed, e, converged, iterations) = pushed("ethane_aimed", 2.0 * barrier, &["target=-120"]);
    eprintln!("ethane, gamma = 2 B, target -120: {aimed:.1} degrees in {iterations} iterations");
    assert!(converged && (aimed + 120.0).abs() < 3.0, "{aimed}");
    assert!(
        (e - energy(&free)).abs() < 2e-5,
        "{}",
        (e - energy(&free)) / KJ
    );
}

#[test]
fn the_inversion_of_ammonia_is_crossed_by_a_gamma_above_its_barrier() {
    let free = run("ammonia_free", AMMONIA, "gfnff", &[]);
    assert!(free.converged);
    let pyramid = end(&free).clone();
    let start = xyz(&pyramid);
    let centre: &[&[usize]] = &[&[0], &[1, 2, 3]];
    let height = |sys: &MolecularSystem| {
        coordinate(Kind::OutOfPlane, centre, &pyramid, sys) * Units::BOHR_TO_ANGSTROM
    };
    let h0 = height(&pyramid);
    assert!(h0 > 0.2, "{h0}");
    // The barrier of the engine: the planar structure.
    let flat = run(
        "ammonia_flat",
        &start,
        "gfnff",
        &[
            "-af",
            "oop",
            "1",
            "2,3,4",
            "alpha=0.05",
            "target=0",
            "width=0.01",
        ],
    );
    assert!(flat.converged && height(end(&flat)).abs() < 1e-3);
    let barrier = (energy(&flat) - energy(&free)) / KJ;
    eprintln!("ammonia, GFN-FF: h0 {h0:.4} Angstrom, inversion barrier {barrier:.2} kJ/mol");
    assert!((2.0..80.0).contains(&barrier), "{barrier}");
    for kind in ["oop", "oop_angle"] {
        let pushed = |name: &str, gamma: f64| {
            let g = format!("gamma={gamma}");
            let out = run(
                name,
                &start,
                "gfnff",
                &["-af", kind, "1", "2,3,4", g.as_str()],
            );
            assert!(out.converged, "{name}");
            (
                height(end(&out)) / h0,
                out.summary.as_ref().unwrap().iterations,
            )
        };
        let (low, _) = pushed(&format!("ammonia_half_{kind}"), 0.5 * barrier);
        let (high, iterations) = pushed(&format!("ammonia_twice_{kind}"), 2.0 * barrier);
        let (up, _) = pushed(&format!("ammonia_up_{kind}"), -2.0 * barrier);
        eprintln!(
            "ammonia, {kind}: h/h0 = {low:.3} at gamma = B/2, {high:.3} at 2 B ({iterations} \
             iterations), {up:.3} at -2 B"
        );
        // Below the barrier the centre comes down a little and stays on its side; above it
        // goes through the plane into the other well; a negative gamma raises it.
        assert!((0.5..1.0).contains(&low), "{kind}: {low}");
        assert!((-1.6..-0.9).contains(&high), "{kind}: {high}");
        assert!(up > 1.0, "{kind}: {up}");
    }
}

#[test]
fn the_angle_of_water_is_opened_to_the_line_by_a_gamma_above_its_barrier() {
    let free = run("water_free", WATER, "gfnff", &[]);
    assert!(free.converged);
    let bent = end(&free).clone();
    let start = xyz(&bent);
    let three: &[&[usize]] = &[&[1], &[0], &[2]];
    let angle = |sys: &MolecularSystem| coordinate(Kind::Angle, three, &bent, sys) / DEG;
    let theta = angle(&bent);
    // A strong opening force takes the atoms to the line, where the coordinate is flat and
    // the bias has no gradient: the top of the barrier of the engine.
    let line = run(
        "water_line",
        &start,
        "gfnff",
        &["-af", "angle", "2", "1", "3", "alpha=-0.5"],
    );
    assert!(
        line.converged && angle(end(&line)) > 178.8,
        "{}",
        angle(end(&line))
    );
    let barrier = (energy(&line) - energy(&free)) / KJ;
    eprintln!("water, GFN-FF: angle {theta:.2} degrees, barrier to the line {barrier:.2} kJ/mol");
    assert!(barrier > 5.0, "{barrier}");
    let pushed = |name: &str, gamma: f64| {
        let g = format!("gamma={gamma}");
        let out = run(
            name,
            &start,
            "gfnff",
            &["-af", "angle", "2", "1", "3", g.as_str()],
        );
        assert!(out.converged, "{name}");
        angle(end(&out))
    };
    let low = pushed("water_half", -0.5 * barrier);
    let high = pushed("water_twice", -2.0 * barrier);
    let closed = pushed("water_closed", 0.5 * barrier);
    eprintln!("water: {low:.1} degrees at gamma = -B/2, {high:.1} at -2 B, {closed:.1} at +B/2");
    assert!(low > theta + 2.0 && low < 160.0, "{low}");
    assert!(high > 178.8, "{high}");
    assert!(closed < theta - 2.0, "{closed}");
}

#[test]
fn the_weighted_mean_of_af_runs_as_ma() {
    let ma = run("ethanol_ma", ETHANE, "gfnff", &["-ma", "60", "3,4", "6,7"]);
    let af = run(
        "ethanol_af",
        ETHANE,
        "gfnff",
        &["-af", "wmean", "3,4", "6,7", "gamma=60"],
    );
    assert!(ma.converged && af.converged);
    assert!((energy(&ma) - energy(&af)).abs() < 1e-8);
    let (a, b) = (end(&ma).coords_flat_bohr(), end(&af).coords_flat_bohr());
    let worst = a
        .iter()
        .zip(b.iter())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(worst < 1e-5, "{worst}");
}

#[test]
fn a_pull_stretches_a_bond_as_lmefp_does() {
    let free = run("pull_free", ETHANE, "gfnff", &[]);
    let pulled = run("pull_nn", ETHANE, "gfnff", &["-pull", "1.0", "1", "2"]);
    let old = run("pull_pn", ETHANE, "gfnff", &["-lmefpv2", "1000", "1,2"]);
    assert!(free.converged && pulled.converged && old.converged);
    let bond = |out: &OptmainResult| {
        end(out).distance(AtomId::new(0), AtomId::new(1)).value() * Units::BOHR_TO_ANGSTROM
    };
    eprintln!(
        "ethane, GFN-FF: C-C {:.4} Angstrom, {:.4} under 1 nN",
        bond(&free),
        bond(&pulled)
    );
    assert!(bond(&pulled) > bond(&free) + 0.01);
    assert!((bond(&pulled) - bond(&old)).abs() < 1e-4);
    // Pressed together with the other sign, and between the centroids of the hydrogens.
    let pressed = run("pull_press", ETHANE, "gfnff", &["-pull", "-1.0", "1", "2"]);
    assert!(pressed.converged && bond(&pressed) < bond(&free) - 0.01);
    let groups = run(
        "pull_groups",
        ETHANE,
        "gfnff",
        &["-pull", "1.0", "3-5", "6-8"],
    );
    assert!(groups.converged && bond(&groups) > bond(&free) + 0.005);
}

#[test]
fn the_keys_are_read_in_a_step_block_of_a_settings_file() {
    let dir = scratch("settings");
    let file = dir.join("start.xyz");
    std::fs::write(&file, ETHANE).unwrap();
    let words = |v: &[&str]| {
        JsonValue::Array(
            v.iter()
                .map(|w| JsonValue::String((*w).to_string()))
                .collect(),
        )
    };
    let mut step = BTreeMap::new();
    step.insert(
        "othersoft".to_string(),
        JsonValue::String("gfnff".to_string()),
    );
    step.insert(
        "artificial_force".to_string(),
        words(&[
            "dihedral", "3", "1", "2", "6", "gamma=15", "wmean", "3,4", "6,7", "gamma=40",
        ]),
    );
    step.insert("pulling_force".to_string(), words(&["1.0", "1", "2"]));
    step.insert(
        "orientation_bias".to_string(),
        words(&["cone", "0.5", "30", "3", "1", "2", "1"]),
    );
    let config = step_optmain_config(&step, &file).unwrap();
    let keys: Vec<&str> = config.biases.iter().map(|b| b.key.as_str()).collect();
    assert_eq!(
        keys,
        [
            "artificial_force",
            "artificial_force",
            "orientation_bias",
            "pulling_force"
        ]
    );
    // The same words on the command line give the same terms.
    let args = [
        file.to_str().unwrap(),
        "-os",
        "gfnff",
        "-af",
        "dihedral",
        "3",
        "1",
        "2",
        "6",
        "gamma=15",
        "wmean",
        "3,4",
        "6,7",
        "gamma=40",
        "-pull",
        "1.0",
        "1",
        "2",
        "-orient",
        "cone",
        "0.5",
        "30",
        "3",
        "1",
        "2",
        "1",
    ];
    let cli = config_from_cli(&args).unwrap();
    assert_eq!(format!("{:?}", cli.biases), format!("{:?}", config.biases));
    let start = read_xyz_file(&file, SpinCharge::default(), None).unwrap();
    for spec in &config.biases {
        spec.build(&start).unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);
}
