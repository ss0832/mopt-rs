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
        .ends_with(",exact_hessian,r0,E_pair,E0_pair,r,k"));
    // Every row of both tables has a value for every column of its header, and no name twice.
    for file in [biasopt::HISTORY_FILE, biasopt::TRIALS_FILE] {
        let table = std::fs::read_to_string(out.directory.join(file)).unwrap();
        let header: Vec<&str> = table.lines().next().unwrap().split(',').collect();
        let names: std::collections::BTreeSet<&str> = header.iter().copied().collect();
        assert_eq!(names.len(), header.len(), "{file}: {header:?}");
        assert!(
            table
                .lines()
                .skip(1)
                .filter(|l| !l.contains("failed"))
                .all(|l| l.split(',').count() == header.len()),
            "{file}: {table}"
        );
    }
    let path = std::fs::read_to_string(out.directory.join("path_pair.xyz")).unwrap();
    assert_eq!(path.lines().filter(|l| l.trim() == "2").count(), points);
    let trials = std::fs::read_to_string(out.directory.join(biasopt::TRIALS_FILE)).unwrap();
    assert!(trials.lines().count() > points);
    let page = std::fs::read_to_string(out.directory.join(biasopt::REPORT_FILE)).unwrap();
    assert!(
        page.contains("Parameter r0")
            && page.contains("Measure r")
            && page.contains("What the names mean")
            && page.contains("<code>E0_pair</code>"),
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

/// An objective without a minimum takes the parameters as far as it can: without ranges they stop at
/// the edge of what the species of the table fill, and the log says so.
#[test]
fn the_domain_of_the_species_keeps_parameters_that_would_run_away() {
    let dir = scratch("domain");
    std::fs::write(
        dir.join("known.csv"),
        "species,k,r0\na,0.0010,3.9\nb,0.0020,4.1\nc,0.0030,4.4\nd,0.0036,4.5\n",
    )
    .unwrap();
    let out = run(
        &dir,
        "optimize",
        r#""parameters": {"k": 0.002, "r0": 4.1},
           "objective": "0.1*(k*1000 - 2)^2 - r0",
           "optimizer": {"domain": {"table": "known.csv", "margin": 0.05}}"#,
        Stage::Optimize,
    );
    let (k, r0) = (parameter(&out, "k"), parameter(&out, "r0"));
    assert!(r0 > 4.3 && r0 < 4.53, "{k} {r0}");
    // The two go together in the species, so they do here.
    assert!(k > 0.002 && k < 0.004, "{k} {r0}");
    let log = std::fs::read_to_string(out.directory.join("mopt.log")).unwrap();
    assert!(log.contains("held by the barriers"), "{log}");
    assert!(!log.contains("no barrier keeps"), "{log}");
    // The species nearest to the result are named without being asked for, as the table is there,
    // and the page says what holds the parameters.
    assert_eq!(out.ranking.len(), 4);
    assert!(
        ["c", "d"].contains(&out.ranking[0].0.as_str()),
        "{:?}",
        out.ranking
    );
    let page = std::fs::read_to_string(out.directory.join(biasopt::REPORT_FILE)).unwrap();
    assert!(
        page.contains("<p class=\"warn\">held by the barriers"),
        "{page}"
    );
    assert!(page.contains("known.csv"), "{page}");
}

/// A linear water molecule stays linear by symmetry, at a saddle point: the model goes on along the
/// negative curvature until it is bent. The strengths of its option are zero, and may not be
/// negative: they are constants all the same.
#[test]
fn a_minimum_that_became_a_saddle_point_is_left_and_a_strength_may_be_zero() {
    let dir = scratch("saddle");
    std::fs::write(
        dir.join("water.xyz"),
        "3\n0 1\nO 0.0 0.0 0.0\nH 0.93 0.0 0.0\nH -0.93 0.0 0.0\n",
    )
    .unwrap();
    let settings = dir.join("saddle.json");
    std::fs::write(
        &settings,
        r#"{"optmain": ["-os", "gxtb", "-ns", "100"],
            "structures": {"water": "water.xyz"},
            "bias": ["-softbody", "{q}", "{a}", "0", "0", "2.0", "1", "1", "1,2", "0", "0"],
            "measures": {"hh": {"structure": "water", "expression": "dist(2,3)/ang"}},
            "parameters": {"q": 0.0, "a": 0.0}}"#,
    )
    .unwrap();
    let config = BiasoptConfig {
        settings,
        stage: Stage::Evaluate,
        output: dir.join("saddle"),
    };
    let out = biasopt::run_with(&config, None, &CalculatorRegistry::native()).unwrap();
    let hh = value(&out, "hh");
    assert!(hh > 1.4 && hh < 1.6, "{hh}");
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
    // The ranking is on the page too, the first species first.
    let page = |run: &BiasoptRun| {
        let text = std::fs::read_to_string(run.directory.join(biasopt::REPORT_FILE)).unwrap();
        let from = text.find("<!--ranking-->").unwrap();
        let to = text.find("<!--/ranking-->").unwrap();
        assert!(text.trim_end().ends_with("</html>"));
        text[from..to].to_string()
    };
    let shown = page(&matched);
    assert!(
        shown.contains("<svg") && shown.contains("<table"),
        "{shown}"
    );
    assert!(shown.find("long").unwrap() < shown.find("short").unwrap());
    // By the objective of the model with their parameters: the one with the longer distance.
    let settings = |parameters: &str| {
        format!(
            r#"{parameters}, "objective": "(r - 9)^2",
               "match": {{"table": "{table_path}", "by": "objective"}}"#
        )
    };
    let matched = run(&dir, "objective", &settings(parameters), Stage::Match);
    assert_eq!(matched.ranking[0].0, "long");
    assert!((matched.ranking[0].1 - (4.35_f64 - 9.0).powi(2)).abs() < 1e-2);
    let csv = std::fs::read_to_string(matched.directory.join(biasopt::RANKING_FILE)).unwrap();
    assert!(csv.starts_with("rank,species,objective,E_pair,"), "{csv}");
    assert!(
        csv.lines()
            .next()
            .unwrap()
            .ends_with(",spread,expected_error,remark"),
        "{csv}"
    );
    assert!(matched.directory.join("match_long_pair.xyz").is_file());
    let shown = page(&matched);
    assert!(
        shown.contains("(r - 9)^2") && shown.contains("long"),
        "{shown}"
    );
    // With the parameters that other data would have given, the error to be expected: the spread is
    // |d objective / d r0| times the standard error of r0, larger for "long" here.
    let base = of("long");
    let short = of("short");
    std::fs::write(
        learned.directory.join(biasopt::LEFT_OUT_FILE),
        format!(
            "species,r0\nlong,{}\nlong,{}\nshort,{}\nshort,{}\n",
            base - 0.1,
            base + 0.1,
            short - 0.001,
            short + 0.001
        ),
    )
    .unwrap();
    // A column called like a function does not stand in the way of the expression.
    let own = learned.directory.join(biasopt::SPECIES_FILE);
    let wider: String = std::fs::read_to_string(&own)
        .unwrap()
        .lines()
        .enumerate()
        .map(|(i, l)| format!("{l},{}\n", if i == 0 { "dist" } else { "2.5" }))
        .collect();
    std::fs::write(&own, wider).unwrap();
    let table_file = &table_path;
    let trust = |more: &str| {
        format!(
            r#"{parameters}, "objective": "(r - 9)^2",
               "match": {{"table": "{table_file}", "by": "objective",
                          "expected_error": "0.01 + 2*spread", "max_error": 0.5{more}}}"#
        )
    };
    let marked = run(&dir, "marked", &trust(""), Stage::Match);
    assert_eq!(marked.ranking[0].0, "long");
    let csv = std::fs::read_to_string(marked.directory.join(biasopt::RANKING_FILE)).unwrap();
    let line = |name: &str| -> Vec<String> {
        csv.lines()
            .find(|l| l.split(',').nth(1) == Some(name))
            .unwrap()
            .split(',')
            .map(str::to_string)
            .collect()
    };
    let (long, small) = (line("long"), line("short"));
    let k = long.len() - 3;
    let of = |v: &[String], i: usize| v[i].parse::<f64>().unwrap();
    // dr/dr0 is nearly one here, d objective / dr = 2 (4.35 - 9), and the standard error 0.1.
    assert!((of(&long, k) - 0.93).abs() < 0.2, "{csv}");
    assert!((of(&long, k + 1) - 0.01 - 2.0 * of(&long, k)).abs() < 1e-6);
    assert!(long[k + 2].contains("above"), "{csv}");
    assert!(small[k + 2] == "\"\"" && of(&small, k) < 0.02, "{csv}");
    let dropped = run(
        &dir,
        "dropped",
        &trust(r#", "drop_uncertain": true"#),
        Stage::Match,
    );
    assert_eq!(dropped.ranking.len(), 1);
    assert_eq!(dropped.ranking[0].0, "short");
    let csv = std::fs::read_to_string(dropped.directory.join(biasopt::RANKING_FILE)).unwrap();
    assert!(csv.lines().nth(2).unwrap().starts_with(",long,"), "{csv}");
    // A species that was left out is on the page with the reason.
    let shown = page(&dropped);
    assert!(shown.contains("long") && shown.contains("above"), "{shown}");
}

/// The phosphines built into mopt-rs, by name: ranked by their distance from a point, without a
/// file of the user.
#[test]
fn a_built_in_table_is_ranked_by_its_name() {
    let dir = scratch("builtin");
    let settings = |table: &str| {
        format!(
            r#""title": "A <known> reaction", "parameters": {{"k": 0.002, "r0": 4.6, "level": {{"value": 0.17}},
                              "potential": {{"value": 0.02}}, "attraction": {{"value": 3.2}},
                              "repulsion": {{"value": 0.0}}}},
               "match": {{"table": "{table}",
                          "point": {{"level": 0.17, "potential": 0.02, "attraction": 3.2,
                                     "repulsion": 0.0, "agostic": 0.0, "crowding": 1.0,
                                     "dist": 2.5, "ratio": 1.0, "flat": 1.0}}}}"#
        )
    };
    let found = run(&dir, "known", &settings("builtin:phosphines"), Stage::Match);
    assert_eq!(found.ranking.len(), 24);
    let text = std::fs::read_to_string(found.directory.join(biasopt::REPORT_FILE)).unwrap();
    assert!(text.contains("built into mopt-rs (phosphines)"), "{text}");
    assert!(text.contains("<h1>A &lt;known&gt; reaction"), "{text}");
    assert!(found
        .ranking
        .iter()
        .all(|(name, _)| text.contains(name.as_str())));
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

/// The parameters of model substituents of g-xTB (`caps`) are parameters of the model like the
/// constants of the bias options: the derivatives of the energies and of a measure of the
/// optimized structures in them are those of the model computed again with them moved, together
/// with a bias and with two kinds whose atoms differ from structure to structure.
#[test]
fn the_parameters_of_model_substituents_have_their_derivatives() {
    let dir = scratch("caps");
    std::fs::write(
        dir.join("ph3.xyz"),
        "4\n0 1\nP 0.0 0.0 0.05\nH 1.19 0.0 -0.72\nH -0.6 1.04 -0.71\nH -0.59 -1.03 -0.73\n",
    )
    .unwrap();
    std::fs::copy(dir.join("ph3.xyz"), dir.join("a.xyz")).unwrap();
    std::fs::write(
        dir.join("b.xyz"),
        "3\n0 1\nO 0.0 0.0 0.0\nH 0.95 0.0 0.05\nH -0.25 0.93 0.0\n",
    )
    .unwrap();
    let names = ["level", "potential", "k"];
    let at = |label: &str, p: [f64; 3]| {
        let settings = dir.join(format!("{label}.json"));
        std::fs::write(
            &settings,
            format!(
                r#"{{"optmain": ["-os", "gxtb", "-tcc", "-fc", "1", "-ns", "100"],
                    "structures": {{"a": {{"file": "a.xyz", "caps": ["2-4", ""]}},
                                    "b": {{"file": "b.xyz", "caps": ["2", "3"]}},
                                    "c": {{"file": "ph3.xyz", "caps": ["2-4", ""],
                                          "fixed": true, "lone_pair": 1}}}},
                    "bias": ["-kp", "{{k}}", "1.2", "1,2"],
                    "caps": [{{"atoms": "2-4", "level": "{{level}}", "potential": "{{potential}}"}},
                             {{"level": "{{2*level}}", "sigma": 1.05}}],
                    "measures": {{"ra": {{"structure": "a", "expression": "dist(1,3)"}},
                                  "rb": {{"structure": "b", "expression": "dist(1,3)"}}}},
                    "parameters": {{"level": {{"value": {}, "lower": -1, "upper": 1}},
                                    "potential": {{"value": {}, "lower": -1, "upper": 1}},
                                    "k": {{"value": {}, "lower": 0, "upper": 1}}}}}}"#,
                p[0], p[1], p[2]
            ),
        )
        .unwrap();
        let config = BiasoptConfig {
            settings,
            stage: Stage::Evaluate,
            output: dir.join(label),
        };
        let run = biasopt::run_with(&config, None, &CalculatorRegistry::native())
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let csv = std::fs::read_to_string(run.directory.join(biasopt::QUANTITIES_FILE)).unwrap();
        (run.quantities, csv)
    };
    let start = [0.08, 0.05, 0.02];
    let (_, csv) = at("start", start);
    // The differences below start from the optimized structures: what an optimization from far
    // leaves unconverged is not in them then.
    for name in ["a", "b"] {
        std::fs::copy(
            dir.join(format!("start/optimized_{name}.xyz")),
            dir.join(format!("{name}.xyz")),
        )
        .unwrap();
    }
    let head: Vec<&str> = csv.lines().next().unwrap().split(',').collect();
    for (i, name) in names.iter().enumerate() {
        let column = head
            .iter()
            .position(|h| *h == format!("d/d {name}"))
            .unwrap_or_else(|| panic!("no derivative in {name}: {head:?}"));
        // The force constant, which moves the structures least, takes wide steps, and the error of
        // the square of the step is taken out with half of it.
        let steps: &[(f64, f64)] = if *name == "k" {
            &[(4e-3, 4.0 / 3.0), (8e-3, -1.0 / 3.0)]
        } else {
            &[(2e-3, 1.0)]
        };
        let moved = |sign: f64, h: f64| {
            let mut p = start;
            p[i] += sign * h;
            at(
                &format!("{name}_{}_{h}", if sign > 0.0 { "up" } else { "down" }),
                p,
            )
            .0
        };
        let sides: Vec<_> = steps
            .iter()
            .map(|&(h, weight)| (moved(1.0, h), moved(-1.0, h), weight / (2.0 * h)))
            .collect();
        for quantity in [
            "E_a", "E0_a", "E_b", "E0_b", "ra", "rb", "E_c", "E0_c", "LP_c",
        ] {
            let of = |q: &[(String, f64)]| q.iter().find(|(n, _)| n == quantity).unwrap().1;
            let want: f64 = sides
                .iter()
                .map(|(up, down, weight)| (of(up) - of(down)) * weight)
                .sum();
            let line = csv
                .lines()
                .find(|l| l.split(',').next().unwrap().trim_matches('"') == quantity)
                .unwrap();
            let found: f64 = line.split(',').nth(column).unwrap().parse().unwrap();
            assert!(
                (found - want).abs() <= 3e-3 * want.abs() + 2e-5,
                "d {quantity} / d {name}: {found} against {want}"
            );
        }
    }
}

/// The section `model_ligand` on a small ligand: its methyl group becomes a model atom whose fitted
/// parameters bring the model closer to the real ligand than hydrogen is, and the row of the
/// table has the steric constants behind them.
#[test]
fn a_model_atom_is_fitted_to_a_real_ligand() {
    let dir = scratch("model_ligand");
    std::fs::write(
        dir.join("ligand.xyz"),
        "7\n0 1\nP 0.0 0.0 0.0\nH -0.55 1.05 -0.80\nH -0.55 -1.05 -0.80\nC 1.75 0.0 -0.65\n\
         H 2.30 0.88 -0.33\nH 2.30 -0.88 -0.33\nH 1.72 0.0 -1.74\n",
    )
    .unwrap();
    let settings = dir.join("settings.json");
    std::fs::write(
        &settings,
        r#"{"optmain": ["-os", "gxtb", "-ns", "150"],
            "model_ligand": {"ligands": {"PMeH2": "ligand.xyz"}, "probes": ["BH3"],
                             "sterics": "spheroid", "directions": 40}}"#,
    )
    .unwrap();
    let config = BiasoptConfig {
        settings,
        stage: Stage::Learn,
        output: dir.join("out"),
    };
    let run = biasopt::run_with(&config, None, &CalculatorRegistry::native())
        .unwrap_or_else(|e| panic!("{e}"));
    let table = run.species.unwrap();
    assert_eq!(table.parameters.len(), 10);
    assert_eq!(table.species[0].0, "PMeH2");
    let own = run.directory.join("ligand_PMeH2");
    for file in [
        "fit.json",
        "PMeH2_cap.json",
        "PMeH2_model.xyz",
        "steric_map.csv",
        "steric_shapes.csv",
    ] {
        assert!(own.join(file).is_file(), "{file}");
    }
    let fit = std::fs::read_to_string(own.join(biasopt::FIT_FILE)).unwrap();
    println!("{fit}\n{:?}", table.species[0].1);
    // Two targets and two parameters: both are met.
    for line in fit.lines().skip(1) {
        let after = line.rsplit_once('"').unwrap().1;
        let v: Vec<f64> = after
            .split(',')
            .skip(1)
            .take(2)
            .map(|x| x.parse().unwrap())
            .collect();
        assert!((v[0] - v[1]).abs() < 0.05, "{line}");
    }
    let shapes = std::fs::read_to_string(own.join("steric_shapes.csv")).unwrap();
    println!("{shapes}");
    let error = |k: usize| -> f64 {
        let line = shapes.lines().nth(k).unwrap();
        line.rsplit(',').nth(1).unwrap().parse().unwrap()
    };
    assert!(error(2) < 0.7 * error(1), "{shapes}");
}

/// The same with soft bodies, the default: three strengths, none negative, that take away most of
/// what the model lacks in the complexes.
#[test]
fn a_soft_body_is_fitted_to_what_the_model_lacks() {
    let dir = scratch("soft_body");
    std::fs::write(
        dir.join("ligand.xyz"),
        "7\n0 1\nP 0.0 0.0 0.0\nH -0.55 1.05 -0.80\nH -0.55 -1.05 -0.80\nC 1.75 0.0 -0.65\n\
         H 2.30 0.88 -0.33\nH 2.30 -0.88 -0.33\nH 1.72 0.0 -1.74\n",
    )
    .unwrap();
    let settings = dir.join("settings.json");
    std::fs::write(
        &settings,
        r#"{"optmain": ["-os", "gxtb", "-ns", "150"],
            "model_ligand": {"ligands": {"PMeH2": "ligand.xyz"}, "probes": ["AuCl", "PdCl2L"]}}"#,
    )
    .unwrap();
    let config = BiasoptConfig {
        settings,
        stage: Stage::Learn,
        output: dir.join("out"),
    };
    let run = biasopt::run_with(&config, None, &CalculatorRegistry::native())
        .unwrap_or_else(|e| panic!("{e}"));
    let table = run.species.unwrap();
    assert_eq!(
        table.parameters,
        [
            "level",
            "potential",
            "attraction",
            "repulsion",
            "agostic",
            "crowding",
            "dist",
            "ratio",
            "flat"
        ]
    );
    let row = &table.species[0].1;
    assert!(row[2..6].iter().all(|v| *v >= 0.0), "{row:?}");
    let fit =
        std::fs::read_to_string(run.directory.join("ligand_PMeH2").join("steric_fit.csv")).unwrap();
    println!("{fit}{row:?}");
    let sum = |column: usize| -> f64 {
        fit.lines()
            .skip(1)
            .map(|l| {
                let v: Vec<f64> = l.split(',').skip(1).map(|x| x.parse().unwrap()).collect();
                if column == 0 {
                    v[0].powi(2)
                } else {
                    (v[0] - v[1]).powi(2)
                }
            })
            .sum()
    };
    assert_eq!(fit.lines().count(), 5, "{fit}");
    assert!(sum(1) < sum(0), "{fit}");
}
