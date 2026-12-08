//! `run_biasopt`: the constants of a bias potential as parameters of a model, on two argon
//! atoms (the built-in `lj`) held by a spring `-kp {k} {r0} 1,2`. The stages run each on their
//! own: the parameters that give a distance (`optimize`, with and without the exact Hessian of
//! the objective), the parameters of species from their reference distances (`learn`), and the
//! species nearest to a set of parameters (`match`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use mopt_rs::cli::biasopt::{self, BiasoptConfig, BiasoptRun, Stage};
use mopt_rs::pes::registry::CalculatorRegistry;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_biasopt_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("ar2.xyz"),
        "2\n0 1\nAr 0.0 0.0 0.0\nAr 4.4 0.0 0.0\n",
    )
    .unwrap();
    dir
}

/// The common part of the settings: the pair, its spring, and its distance as a measure.
const MODEL: &str = r#"
  "optmain": ["-os", "lj", "-tcc", "-fc", "1", "-ns", "200"],
  "structures": {"pair": "ar2.xyz"},
  "bias": ["-kp", "{k}", "{r0}", "1,2"],
  "measures": {"r": {"structure": "pair", "expression": "dist(1,2)/ang"}}"#;

fn run(dir: &Path, name: &str, rest: &str, stage: Stage) -> BiasoptRun {
    let settings = dir.join(format!("{name}.json"));
    std::fs::write(&settings, format!("{{{MODEL},{rest}}}")).unwrap();
    let config = BiasoptConfig {
        settings,
        stage,
        output: dir.join(name),
    };
    biasopt::run_with(&config, None, &CalculatorRegistry::native())
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn value(run: &BiasoptRun, name: &str) -> f64 {
    run.quantities
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("no quantity {name}"))
        .1
}

fn parameter(run: &BiasoptRun, name: &str) -> f64 {
    run.parameters.iter().find(|(n, _)| n == name).unwrap().1
}

#[test]
fn the_distance_of_the_spring_that_gives_a_distance_of_the_pair_is_found() {
    let dir = scratch("distance");
    // The objective is a measure of the optimized structure: its gradient is exact, its
    // Hessian is built from the gradients.
    let out = run(
        &dir,
        "optimize",
        r#""parameters": {"k": {"value": 0.002, "fixed": true},
                          "r0": {"value": 4.6, "lower": 3.9, "upper": 5.0}},
           "objective": "(r - 4.2)^2""#,
        Stage::Optimize,
    );
    assert_eq!(out.converged, Some(true));
    assert!(
        (value(&out, "r") - 4.2).abs() < 1e-4,
        "{}",
        value(&out, "r")
    );
    assert!(out.objective.unwrap() < 1e-8);
    // The spring is stretched: the pair pulls inwards, so r0 lies beyond the distance.
    let r0 = parameter(&out, "r0");
    assert!(r0 > 4.2 && r0 < 4.4, "{r0}");
    assert!((parameter(&out, "k") - 0.002).abs() < 1e-15);
    for file in [
        biasopt::PARAMETERS_FILE,
        biasopt::HISTORY_FILE,
        biasopt::QUANTITIES_FILE,
        "optimized_pair.xyz",
        "mopt.log",
        // What shows the run while it goes on: every evaluation, the page, the path.
        biasopt::TRIALS_FILE,
        biasopt::REPORT_FILE,
        "path_pair.xyz",
    ] {
        assert!(out.directory.join(file).is_file(), "{file}");
    }
    let history = std::fs::read_to_string(out.directory.join(biasopt::HISTORY_FILE)).unwrap();
    assert!(history.lines().count() >= 3, "{history}");
    // The history has the quantities of every accepted point, the path a frame for each, the
    // trials at least as many lines, and the page a chart of the objective and of r0.
    let points = history.lines().count() - 1;
    assert!(history
        .lines()
        .next()
        .unwrap()
        .ends_with(",E_pair,E0_pair,r,k,r0"));
    let path = std::fs::read_to_string(out.directory.join("path_pair.xyz")).unwrap();
    assert_eq!(path.lines().filter(|l| l.trim() == "2").count(), points);
    let trials = std::fs::read_to_string(out.directory.join(biasopt::TRIALS_FILE)).unwrap();
    assert!(trials.lines().count() > points);
    let page = std::fs::read_to_string(out.directory.join(biasopt::REPORT_FILE)).unwrap();
    assert!(
        page.contains("Parameter r0") && page.contains("Measure r"),
        "page"
    );
    assert!(page.contains("converged after") && page.matches("<svg").count() >= 4);
}

#[test]
fn the_energy_with_the_bias_is_minimized_with_its_exact_hessian() {
    let dir = scratch("energy");
    // E_pair is lowest where the spring is relaxed: r0 at the minimum of the pair itself,
    // where the energies with and without the bias agree and the distance is r0.
    let out = run(
        &dir,
        "optimize",
        r#""parameters": {"k": {"value": 0.002, "fixed": true},
                          "r0": {"value": 4.6, "lower": 3.5, "upper": 5.0}},
           "objective": "E_pair",
           "optimizer": {"tolerance": 1e-9}"#,
        Stage::Optimize,
    );
    assert_eq!(out.converged, Some(true));
    let r0 = parameter(&out, "r0");
    assert!(
        (value(&out, "r") - r0).abs() < 2e-3,
        "{} and {r0}",
        value(&out, "r")
    );
    assert!((value(&out, "E_pair") - value(&out, "E0_pair")).abs() < 1e-9);
    let history = std::fs::read_to_string(out.directory.join(biasopt::HISTORY_FILE)).unwrap();
    // Every step used the exact Hessian of the objective.
    assert!(
        history.lines().skip(1).all(|l| l.contains(",true,")),
        "{history}"
    );
}

#[test]
fn species_are_learned_and_matched_in_stages_of_their_own() {
    let dir = scratch("species");
    let parameters = r#""parameters": {"k": {"value": 0.002, "fixed": true},
                                       "r0": {"value": 4.4, "lower": 3.9, "upper": 5.0}}"#;
    // The stage learn alone: two species with the distances they show.
    let learned = run(
        &dir,
        "learn",
        &format!(
            r#"{parameters},
               "training": {{
                 "short": {{"targets": [{{"expression": "r", "value": 4.1}}]}},
                 "long": {{"targets": [{{"expression": "r", "value": 4.35, "weight": 2.0}}],
                          "start": {{"r0": 4.5}}}}
               }}"#
        ),
        Stage::Learn,
    );
    let table = learned.species.unwrap();
    assert_eq!(table.parameters, ["k", "r0"]);
    assert_eq!(table.species.len(), 2);
    let of = |name: &str| table.species.iter().find(|(n, _)| n == name).unwrap().1[1];
    assert!(of("short") < of("long"), "{table:?}");
    let csv = learned.directory.join(biasopt::SPECIES_FILE);
    assert!(csv.is_file());
    let fit = std::fs::read_to_string(learned.directory.join(biasopt::FIT_FILE)).unwrap();
    assert_eq!(fit.lines().count(), 3, "{fit}");
    // The stage match alone: a table and a point by name, no model at all.
    let table_path = csv.to_string_lossy().replace('\\', "/");
    let matched = run(
        &dir,
        "match",
        &format!(
            r#"{parameters},
               "match": {{"table": "{table_path}", "point": {{"k": 0.002, "r0": {}}},
                          "distance": "manhattan", "scaling": "range"}}"#,
            of("long") - 0.01
        ),
        Stage::Match,
    );
    assert_eq!(matched.ranking[0].0, "long");
    assert_eq!(matched.ranking.len(), 2);
    assert!(matched.ranking[0].1 < matched.ranking[1].1);
    assert!(matched.directory.join(biasopt::RANKING_FILE).is_file());
}

/// Every `bias_free_energy.csv` below `dir`, read.
fn free_energy_files(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .file_name()
                .is_some_and(|n| n == "bias_free_energy.csv")
            {
                out.push(std::fs::read_to_string(&path).unwrap());
            }
        }
    }
    out
}

/// `free_energy_third_derivatives`: by default (`"auto"`) the third derivatives of the
/// surface are taken in where the calculator has them (`lj`) and left out with a note where it
/// has none (`lj` with a cutoff); `true` refuses the latter, `false` leaves them out anyway.
#[test]
fn the_third_derivatives_are_taken_in_where_the_calculator_has_them() {
    let dir = scratch("third");
    let settings = |optmain: &str, third: &str| {
        format!(
            r#"{{"optmain": [{optmain}, "-tcc", "-fc", "1", "-ns", "200"],
                "structures": {{"pair": "ar2.xyz"}},
                "bias": ["-kp", "{{k}}", "{{r0}}", "1,2"],
                "parameters": {{"k": 0.002, "r0": 4.6}},
                "free_energy": true{third}}}"#
        )
    };
    let evaluate = |name: &str, text: String| {
        let path = dir.join(format!("{name}.json"));
        std::fs::write(&path, text).unwrap();
        let config = BiasoptConfig {
            settings: path,
            stage: Stage::Evaluate,
            output: dir.join(name),
        };
        biasopt::run_with(&config, None, &CalculatorRegistry::native())
            .map(|_| free_energy_files(&dir.join(name)))
    };
    let (plain, truncated) = (r#""-os", "lj""#, r#""-os", "lj", "-calc_opt", "cutoff=20""#);
    // auto: in with lj, out with a note with the truncated potential.
    let with = evaluate("auto_lj", settings(plain, "")).unwrap();
    assert_eq!(with.len(), 1);
    assert!(with[0].contains("has the third derivatives"), "{}", with[0]);
    let without = evaluate("auto_cut", settings(truncated, "")).unwrap();
    assert!(
        without[0].contains("is without the third derivatives"),
        "{}",
        without[0]
    );
    assert!(
        without[0].contains("left out: the calculator")
            && without[0].contains("has no analytic third derivatives"),
        "{}",
        without[0]
    );
    let auto = evaluate(
        "auto_word",
        settings(plain, r#", "free_energy_third_derivatives": "auto""#),
    )
    .unwrap();
    assert!(auto[0].contains("has the third derivatives"));
    // true: the truncated potential is refused with the reason; false: never.
    let refused = evaluate(
        "on_cut",
        settings(truncated, r#", "free_energy_third_derivatives": true"#),
    )
    .unwrap_err()
    .to_string();
    assert!(
        refused.contains("no analytic third derivatives"),
        "{refused}"
    );
    let off = evaluate(
        "off_lj",
        settings(plain, r#", "free_energy_third_derivatives": false"#),
    )
    .unwrap();
    assert!(off[0].contains("is without the third derivatives") && !off[0].contains("left out"));
    // Anything else is refused.
    let wrong = evaluate(
        "wrong",
        settings(plain, r#", "free_energy_third_derivatives": "yes""#),
    )
    .unwrap_err()
    .to_string();
    assert!(wrong.contains("true, false, or \"auto\""), "{wrong}");
}

/// The free energy of every stationary point keeps the symmetry number, the rotor, and the
/// number of vibrations of its first evaluation. In the argon cluster of the quick start the
/// bias turns the bipyramid `eq0` from D5h (10) into C2v (2), and with `-freq_lowest 12.5` a
/// soft vibration of `ts13` falls below it; neither makes a free energy jump, the run goes on,
/// and each is noted once.
#[test]
fn the_free_energy_keeps_its_choices_of_the_start_and_says_where_they_differ() {
    let dir = scratch("kept");
    let example =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/quickstart/biasopt_lj7");
    let names = ["eq0", "eq1", "eq3", "ts01", "ts03", "ts13"];
    for name in names {
        std::fs::copy(
            example.join(format!("{name}.xyz")),
            dir.join(format!("{name}.xyz")),
        )
        .unwrap();
    }
    let settings = dir.join("kept.json");
    std::fs::write(
        &settings,
        r#"{"optmain": ["-os", "lj", "-tcc", "-fc", "1", "-ns", "300", "-temp", "30",
                        "-freq_lowest", "12.5"],
            "structures": {"eq0": "eq0.xyz", "eq1": "eq1.xyz", "eq3": "eq3.xyz",
                           "ts01": {"file": "ts01.xyz", "saddle_order": 1},
                           "ts03": {"file": "ts03.xyz", "saddle_order": 1},
                           "ts13": {"file": "ts13.xyz", "saddle_order": 1}},
            "bias": ["-rp", "{e13}", "3.8", "1", "3", "value", "{e25}", "3.8", "2", "5", "value"],
            "parameters": {"e13": {"value": 0.2, "lower": 0.01, "upper": 1.0},
                           "e25": {"value": 0.2, "lower": 0.01, "upper": 1.0}},
            "kinetics": {"temperature": 30.0, "time": 1e-9, "start": "eq0", "solver": "expm",
                         "steps": [{"ts": "ts01", "between": ["eq0", "eq1"]},
                                   {"ts": "ts03", "between": ["eq0", "eq3"]},
                                   {"ts": "ts13", "between": ["eq1", "eq3"]}]},
            "objective": "(ln(pop_eq3 / pop_eq1) - ln(3))^2",
            "free_energy": true,
            "free_energy_third_derivatives": false,
            "optimizer": {"max_evaluations": 6}}"#,
    )
    .unwrap();
    let config = BiasoptConfig {
        settings,
        stage: Stage::Optimize,
        output: dir.join("out"),
    };
    let out = biasopt::run_with(&config, None, &CalculatorRegistry::native()).unwrap();
    let trials = std::fs::read_to_string(out.directory.join(biasopt::TRIALS_FILE)).unwrap();
    assert!(!trials.contains("failed"), "{trials}");
    for (name, what) in [("eq0", "point group C2v"), ("ts13", "")] {
        let note = format!("structure '{name}': at evaluation");
        assert_eq!(trials.matches(&note).count(), 1, "{name}: {trials}");
        assert!(trials.contains(what), "{trials}");
    }
    assert!(trials.contains("keeps symmetry number 10, nonlinear rotor, 15 vibrations"));
    // G - E of every stationary point over the accepted points: no step (the point group of
    // eq0 would make one of k T ln 5 = 1.5e-4 Hartree at 30 K, the vibration of ts13 one of
    // about 2.6e-4; the smooth changes are below 2e-5 per accepted point).
    let history = std::fs::read_to_string(out.directory.join(biasopt::HISTORY_FILE)).unwrap();
    let mut lines = history.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let rows: Vec<Vec<f64>> = lines
        .map(|l| {
            l.split(',')
                .map(|v| v.parse().unwrap_or(f64::NAN))
                .collect()
        })
        .collect();
    assert!(rows.len() >= 4, "{history}");
    let column = |name: &str| header.iter().position(|h| *h == name).unwrap();
    for name in names {
        let (g, e) = (column(&format!("G_{name}")), column(&format!("E_{name}")));
        for pair in rows.windows(2) {
            let step = (pair[1][g] - pair[1][e]) - (pair[0][g] - pair[0][e]);
            assert!(step.abs() < 5e-5, "{name}: G - E moved by {step}");
        }
    }
    // Both changes happened within the run: e13 went past 0.55.
    assert!(rows.last().unwrap()[column("e13")] > 0.6, "{history}");
}

#[test]
fn what_cannot_be_done_is_refused_with_the_reason() {
    let dir = scratch("refused");
    let attempt = |name: &str, rest: &str, stage: Stage| {
        let settings = dir.join(format!("{name}.json"));
        std::fs::write(&settings, format!("{{{MODEL},{rest}}}")).unwrap();
        let config = BiasoptConfig {
            settings,
            stage,
            output: dir.join(name),
        };
        biasopt::run_with(&config, None, &CalculatorRegistry::native())
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    let parameters =
        r#""parameters": {"k": 0.002, "r0": {"value": 4.4, "lower": 3.9, "upper": 5.0}}"#;
    // No objective for the stage optimize, no training for learn, no table for match.
    assert!(attempt("a", parameters, Stage::Optimize).contains("objective"));
    assert!(attempt("b", parameters, Stage::Learn).contains("training"));
    assert!(attempt("c", parameters, Stage::Match).contains("table"));
    // An objective of a quantity the model does not have.
    let unknown = format!(r#"{parameters}, "objective": "E_other""#);
    assert!(attempt("d", &unknown, Stage::Optimize).contains("E_other"));
}
