//! `edamain` and `-eda` of `optmain` and `ircmain`: the parts add up, a calculator without terms
//! gives distortion and interaction, and a path is analysed from its reactants to its product.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use mopt_rs::cli::{edamain, ircmain, optmain};
use mopt_rs::pes::registry::CalculatorRegistry;

const WATER_DIMER: &str = "6\nwater dimer\n\
O  -1.551007 -0.114520  0.000000\nH  -1.934259  0.762503  0.000000\n\
H  -0.599677  0.040712  0.000000\nO   1.350625  0.111469  0.000000\n\
H   1.680398 -0.373741 -0.758561\nH   1.680398 -0.373741  0.758561\n";

fn directory(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mopt_eda_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn eda(dir: &Path, file: &str, options: &[&str]) -> edamain::EdamainResult {
    let path = dir.join(file).display().to_string();
    let mut args = vec![path.as_str()];
    args.extend(options);
    let config = edamain::config_from_cli(&args).unwrap();
    edamain::run_with(&config, dir, None, &CalculatorRegistry::native())
        .unwrap()
        .remove(0)
}

fn columns(dir: &Path) -> (Vec<String>, Vec<Vec<f64>>) {
    let text = std::fs::read_to_string(dir.join("eda.csv")).unwrap();
    let mut lines = text.lines();
    let names = lines.next().unwrap().split(',').map(String::from).collect();
    let rows = lines
        .map(|l| l.split(',').map(|x| x.parse().unwrap()).collect())
        .collect();
    (names, rows)
}

#[test]
fn the_water_dimer_is_bound_by_its_electrostatics() {
    let dir = directory("water");
    std::fs::write(dir.join("w2.xyz"), WATER_DIMER).unwrap();
    let r = eda(&dir, "w2.xyz", &["-os", "gxtb", "-eda_dist", "3,4"]);
    assert_eq!(r.fragments.len(), 2);
    let s = &r.analysis.structures[0];
    let parts = s.terms.as_ref().unwrap().parts;
    assert!((parts.total() - s.interaction()).abs() < 1e-10);
    let kcal = 627.5095;
    let interaction = s.interaction() * kcal;
    assert!((-6.5..-3.5).contains(&interaction), "{interaction}");
    assert!(parts.electrostatic < 0.0 && parts.orbital < 0.0 && parts.dispersion < 0.0);
    assert!(parts.exchange_repulsion > 0.0);
    // Each molecule relaxes a little.
    assert!(
        s.strain.iter().all(|&x| (0.0..1.0e-3).contains(&x)),
        "{:?}",
        s.strain
    );
    assert!((s.distances[0] * 0.529177 - 1.95).abs() < 0.03);
    let (names, rows) = columns(&r.directory);
    let at = |n: &str| rows[0][names.iter().position(|x| x == n).unwrap()];
    assert!(
        (at("strain_kcal_mol") + at("interaction_kcal_mol") - at("relative_energy_kcal_mol")).abs()
            < 1e-5
    );
    let shift = at("charge_shift_1_e") + at("charge_shift_2_e");
    assert!(shift.abs() < 1e-5);
    // Every state is the sum of its terms.
    let terms = std::fs::read_to_string(r.directory.join("eda_terms.csv")).unwrap();
    assert_eq!(terms.lines().count(), 1 + 5);
    let relaxed: f64 = terms
        .lines()
        .last()
        .unwrap()
        .split(',')
        .skip(2)
        .map(|x| x.parse::<f64>().unwrap())
        .sum();
    assert!((relaxed - s.energy).abs() < 1e-9);
    assert!(r.directory.join("fragment_2.xyz").is_file());
}

#[test]
fn a_force_field_gives_distortion_and_interaction_only() {
    let dir = directory("lj");
    // Two argon pairs.
    std::fs::write(
        dir.join("ar4.xyz"),
        "4\n\nAr 0 0 0\nAr 3.6 0 0\nAr 0 4.0 0\nAr 3.6 4.0 0\n",
    )
    .unwrap();
    let r = eda(&dir, "ar4.xyz", &["-os", "lj", "-eda", "1,2", "3,4"]);
    let s = &r.analysis.structures[0];
    assert!(s.terms.is_none());
    assert!(!r.directory.join("eda_terms.csv").exists());
    assert!(s.interaction() < 0.0);
    assert!(s.strain.iter().all(|&x| x > 0.0));
    let (names, _) = columns(&r.directory);
    assert!(!names.iter().any(|n| n.starts_with("electrostatic")));
}

#[test]
fn optmain_analyses_its_optimized_structure() {
    let dir = directory("optmain");
    std::fs::write(dir.join("w2.xyz"), WATER_DIMER).unwrap();
    let path = dir.join("w2.xyz").display().to_string();
    let run = |options: &[&str]| {
        let mut args = vec![path.as_str(), "-os", "gxtb"];
        args.extend(options);
        let config = optmain::config_from_cli(&args).unwrap();
        optmain::run_with(&config, &dir, None, &CalculatorRegistry::native())
            .unwrap()
            .remove(0)
    };
    let r = run(&["-eda", "auto"]);
    let summary = r.summary.unwrap();
    let eda = summary.eda.unwrap();
    assert_eq!(eda.directory, r.directory.join("eda"));
    let s = &eda.analysis.structures[0];
    assert!((s.energy - summary.energy.value()).abs() < 1e-7);
    // The minimum is below the two molecules.
    assert!(s.relative_energy().unwrap() < -0.005);
}

/// The exchange of the hydrogen atom, H + H2, a doublet: the atom and the molecule.
#[test]
fn a_path_is_analysed_from_reactants_to_products() {
    let dir = directory("ircmain");

    std::fs::write(
        dir.join("h3.xyz"),
        "3\n0 2\nH 0 0 -0.93\nH 0 0 0\nH 0 0 0.93\n",
    )
    .unwrap();
    let path = dir.join("h3.xyz").display().to_string();
    let config = optmain::config_from_cli(&[
        &path, "-os", "gxtb", "-order", "1", "-fc", "1", "-elec", "0", "-spin", "2",
    ])
    .unwrap();
    let ts = optmain::run_with(&config, &dir, None, &CalculatorRegistry::native())
        .unwrap()
        .remove(0);
    assert!(ts.converged);
    let start = ts.optimized.display().to_string();
    let config = ircmain::config_from_cli(&[
        &start,
        "-os",
        "gxtb",
        "-elec",
        "0",
        "-spin",
        "2",
        "-irc_max",
        "60",
        "-eda",
        "1",
        "2,3",
        "-eda_dist",
        "1,2",
        "2,3",
        "-eda_every",
        "4",
    ])
    .unwrap();
    let run = ircmain::run_with(&config, &dir, None, &CalculatorRegistry::native())
        .unwrap()
        .remove(0);
    let eda = run.eda.unwrap();
    let all = &eda.analysis.structures;
    assert!(all.len() > 4);
    // The atom is not distorted; the molecule is, most where it is taken apart.
    assert!(all.iter().all(|s| s.strain[0].abs() < 1e-12));
    let ends = [all.first().unwrap(), all.last().unwrap()];
    let (near, far) = if ends[0].distances[0] > ends[1].distances[0] {
        (ends[0], ends[1])
    } else {
        (ends[1], ends[0])
    };
    assert!(near.strain[1] < far.strain[1]);
    assert!(near.interaction().abs() < far.interaction().abs());
    // The arc length is counted from the transition state.
    assert!(eda.coordinate[0] < 0.0 && *eda.coordinate.last().unwrap() > 0.0);
    for s in all {
        let t = s.terms.as_ref().unwrap();
        assert!((t.parts.total() - s.interaction()).abs() < 1e-10);
    }
    assert!(eda.directory.join("eda.svg").is_file());
    assert!(eda.directory.join("eda_parts.svg").is_file());
}
