//! `optmain -bias_derivatives`: the derivatives in the constants of a bias option and the
//! response of the optimized structure agree with differences of whole optimizations at the
//! constants moved up and down (two argon atoms with the built-in `lj` and a `-kp` spring that
//! pulls them from the minimum of the pair).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use mopt_rs::cli::bias::parse_bias_option;
use mopt_rs::cli::bias_constants::CubicTerm;
use mopt_rs::cli::optmain;
use mopt_rs::domain::{AtomId, EvalRequest, MolecularSystem, Units};
use mopt_rs::pes::native::LennardJones;
use mopt_rs::pes::registry::CalculatorRegistry;
use mopt_rs::pes::term::TermContext;
use mopt_rs::pes::Calculator;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_biasder_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The optimized structure of the pair with the spring `-kp K R0 1,2`, and the run directory.
fn optimize(base: &Path, k: f64, r0: f64, derivatives: bool) -> (MolecularSystem, PathBuf) {
    let input = base.join("ar2.xyz");
    std::fs::write(&input, "2\n0 1\nAr 0.0 0.0 0.0\nAr 3.9 0.0 0.0\n").unwrap();
    let k = k.to_string();
    let r0 = r0.to_string();
    let input = input.to_string_lossy().into_owned();
    let mut args = vec![
        input.as_str(),
        "-os",
        "lj",
        "-kp",
        k.as_str(),
        r0.as_str(),
        "1,2",
        "-tcc",
        "-fc",
        "1",
        "-ns",
        "200",
    ];
    if derivatives {
        args.push("-bias_derivatives");
    }
    let parsed = mopt_rs::cli::option::parser("optmain", mopt_rs::cli::spec::OPTMAIN)
        .parse(args)
        .unwrap();
    let config = optmain::OptmainConfig::from_args(&parsed).unwrap();
    let out = optmain::run_with(&config, base, None, &CalculatorRegistry::native()).unwrap();
    assert!(out[0].converged);
    (
        out[0].summary.clone().unwrap().system,
        out[0].directory.clone(),
    )
}

fn energies(sys: &MolecularSystem, k: f64, r0: f64) -> (f64, f64) {
    let e0 = LennardJones
        .evaluate(sys, &EvalRequest::ENERGY_ONLY)
        .unwrap()
        .energy
        .value();
    let tokens = [k.to_string(), r0.to_string(), "1,2".to_string()];
    let spec = parse_bias_option("-kp", &tokens).unwrap();
    let ctx = TermContext::at_iteration(0, sys);
    let bias: f64 = spec
        .iter()
        .map(|s| {
            s.build(sys)
                .unwrap()
                .evaluate(sys, &ctx, false)
                .unwrap()
                .energy
                .value()
        })
        .sum();
    (e0, e0 + bias)
}

fn distance(sys: &MolecularSystem) -> f64 {
    sys.distance(AtomId::new(0), AtomId::new(1)).value() * Units::BOHR_TO_ANGSTROM
}

/// The rows of `bias_derivatives.csv` by their option argument.
fn rows(dir: &Path) -> Vec<Vec<String>> {
    let text = std::fs::read_to_string(dir.join("bias_derivatives.csv")).unwrap();
    text.lines()
        .skip(1)
        .map(|l| {
            // The first column is quoted and has no commas.
            l.split(',')
                .map(|s| s.trim_matches('"').to_string())
                .collect()
        })
        .collect()
}

#[test]
fn the_derivatives_agree_with_differences_of_optimizations() {
    let base = scratch("ar2");
    let (k, r0) = (0.002, 4.6);
    let (sys, dir) = optimize(&base, k, r0, true);
    let table = rows(&dir);
    // Two constants: the force constant and the distance; the atoms are none.
    assert_eq!(table.len(), 2, "{table:?}");
    assert_eq!(table[0][2], "1");
    assert_eq!(table[1][2], "2");
    let log = std::fs::read_to_string(dir.join("mopt.log")).unwrap();
    assert!(log.contains("Derivatives in the constants of the bias options"));
    // dE/dp of both constants at every iteration; the last row is that of the converged
    // structure.
    let per_iteration =
        std::fs::read_to_string(dir.join("bias_derivatives_iterations.csv")).unwrap();
    let lines: Vec<&str> = per_iteration.lines().collect();
    assert!(lines.len() >= 3, "{per_iteration}");
    assert_eq!(lines[0].matches("dE/dp").count(), 2);
    let last: Vec<f64> = lines[lines.len() - 1]
        .split(',')
        .skip(1)
        .map(|v| v.parse().unwrap())
        .collect();
    let reported: f64 = table[1][5].parse().unwrap();
    assert!(
        (last[1] - reported).abs() <= 1e-6 * reported.abs(),
        "{last:?}"
    );
    for (row, (step, moved)) in table.iter().zip([
        (2e-5, (|h: f64| (0.002 + h, 4.6)) as fn(f64) -> (f64, f64)),
        (2e-3, |h: f64| (0.002, 4.6 + h)),
    ]) {
        let (ku, ru) = moved(step);
        let (kd, rd) = moved(-step);
        let (up, _) = optimize(&base, ku, ru, false);
        let (down, _) = optimize(&base, kd, rd, false);
        let (e0_up, e_up) = energies(&up, ku, ru);
        let (e0_down, e_down) = energies(&down, kd, rd);
        let de = (e_up - e_down) / (2.0 * step);
        let de0 = (e0_up - e0_down) / (2.0 * step);
        let reported_de: f64 = row[5].parse().unwrap();
        let reported_de0: f64 = row[7].parse().unwrap();
        eprintln!(
            "{}: dE/dp {reported_de:.6e} against {de:.6e}; dE0/dp {reported_de0:.6e} against \
             {de0:.6e}; r* {:.5} A",
            row[0],
            distance(&sys)
        );
        assert!(
            (reported_de - de).abs() <= 1e-3 * de.abs() + 1e-9,
            "{}: dE/dp {reported_de} against {de}",
            row[0]
        );
        assert!(
            (reported_de0 - de0).abs() <= 2e-3 * de0.abs() + 1e-9,
            "{}: dE0/dp {reported_de0} against {de0}",
            row[0]
        );
        // The atoms move apart symmetrically: each by half the change of the distance.
        let shift: f64 = row[9].parse().unwrap();
        let dr = (distance(&up) - distance(&down)) / (2.0 * step);
        assert!(
            (shift - 0.5 * dr.abs()).abs() <= 2e-3 * dr.abs() + 1e-9,
            "{}: shift {shift} against {}",
            row[0],
            0.5 * dr.abs()
        );
    }
}

/// A molecule with a spring between its first two atoms: the optimized structure, its Gibbs free
/// energy and `dG/dp` of the two constants of the spring, with or without the third derivatives
/// of the surface.
fn free_energy_of(
    base: &Path,
    (xyz, os): (&str, &str),
    k: f64,
    r0: f64,
    third: bool,
    more: &[&str],
) -> (f64, Vec<f64>, bool) {
    let input = base.join("molecule.xyz");
    std::fs::write(&input, xyz).unwrap();
    let k = k.to_string();
    let r0 = r0.to_string();
    let input = input.to_string_lossy().into_owned();
    let mut args = vec![
        input.as_str(),
        "-os",
        os,
        "-kp",
        k.as_str(),
        r0.as_str(),
        "1,2",
        "-tcc",
        "-fc",
        "1",
        "-ns",
        "300",
        "-bias_derivatives",
    ];
    args.extend_from_slice(more);
    let parsed = mopt_rs::cli::option::parser("optmain", mopt_rs::cli::spec::OPTMAIN)
        .parse(args)
        .unwrap();
    let mut config = optmain::OptmainConfig::from_args(&parsed).unwrap();
    config.bias_free_energy = true;
    config.bias_free_energy_third = if third { CubicTerm::On } else { CubicTerm::Off };
    let out = optmain::run_with(&config, base, None, &CalculatorRegistry::native()).unwrap();
    assert!(out[0].converged);
    let found = out[0]
        .summary
        .clone()
        .unwrap()
        .bias_derivatives
        .unwrap()
        .free_energy
        .unwrap();
    (found.gibbs, found.d_gibbs, found.third_derivatives)
}

/// Four argon atoms with a spring between two of them ([`free_energy_of`]).
fn free_energy(base: &Path, k: f64, r0: f64, third: bool) -> (f64, Vec<f64>, bool) {
    let argon = "4\n0 1\nAr 0.0 0.0 0.0\nAr 3.9 0.1 0.0\nAr 1.9 3.4 0.2\nAr 1.9 1.2 3.2\n";
    free_energy_of(base, (argon, "lj"), k, r0, third, &["-temp", "60"])
}

#[test]
fn the_derivative_of_the_free_energy_with_the_third_derivatives_is_that_of_differences() {
    let base = scratch("ar4");
    let (k, r0) = (0.004, 4.5);
    let (_, exact, with) = free_energy(&base, k, r0, true);
    let (_, partial, without) = free_energy(&base, k, r0, false);
    assert!(with && !without);
    assert_eq!(exact.len(), 2);
    for (i, (step, moved)) in [
        (2e-5, (|h: f64| (0.004 + h, 4.5)) as fn(f64) -> (f64, f64)),
        (2e-3, |h: f64| (0.004, 4.5 + h)),
    ]
    .into_iter()
    .enumerate()
    {
        let (ku, ru) = moved(step);
        let (kd, rd) = moved(-step);
        let (up, _, _) = free_energy(&base, ku, ru, false);
        let (down, _, _) = free_energy(&base, kd, rd, false);
        let dg = (up - down) / (2.0 * step);
        eprintln!(
            "constant {}: dG/dp {:.6e} with the third derivatives, {:.6e} without, {dg:.6e} by differences",
            i + 1,
            exact[i],
            partial[i]
        );
        assert!(
            (exact[i] - dg).abs() <= 2e-3 * dg.abs() + 1e-9,
            "constant {}: {} against {dg}",
            i + 1,
            exact[i]
        );
        // Without them the derivative is another number (the structure moves).
        assert!((partial[i] - exact[i]).abs() > 1e-3 * exact[i].abs());
    }
}

/// `-freq_bav molecule`: the bound of the free rotor of Grimme's entropy is the mean moment of
/// inertia of the molecule, which moves with the structure. The difference of `dG/dp` with that
/// bound and with the global one is that of differences of whole optimizations; both bounds
/// have the same optimizations, so what their convergence leaves cancels in the difference.
#[test]
fn the_derivative_of_the_free_energy_follows_the_bound_of_the_free_rotor() {
    let base = scratch("ar4_bound");
    let argon = "4\n0 1\nAr 0.0 0.0 0.0\nAr 3.9 0.1 0.0\nAr 1.9 3.4 0.2\nAr 1.9 1.2 3.2\n";
    let run = |k: f64, r0: f64, molecule: bool| {
        let mut more = vec!["-temp", "60"];
        if molecule {
            more.extend(["-freq_bav", "molecule"]);
        }
        free_energy_of(&base, (argon, "lj"), k, r0, true, &more)
    };
    let (k, r0) = (0.004, 4.5);
    let (own_g, own, _) = run(k, r0, true);
    let (global_g, global, _) = run(k, r0, false);
    // The free rotor of a vibration of 30 cm^-1 has a moment of about 1e-47 kg m^2, far below
    // both bounds, so the bound moves G of argon by little; it does move it.
    eprintln!("G_molecule - G_global = {:.6e} Hartree", own_g - global_g);
    assert!(
        (own_g - global_g).abs() > 1e-9,
        "the bounds give other free energies"
    );
    for (i, (step, moved)) in [
        (2e-5, (|h: f64| (0.004 + h, 4.5)) as fn(f64) -> (f64, f64)),
        (2e-3, |h: f64| (0.004, 4.5 + h)),
    ]
    .into_iter()
    .enumerate()
    {
        let difference = |h: f64| {
            let (k, r0) = moved(h);
            run(k, r0, true).0 - run(k, r0, false).0
        };
        let want = (difference(step) - difference(-step)) / (2.0 * step);
        let got = own[i] - global[i];
        eprintln!(
            "constant {}: d(G_molecule - G_global)/dp {got:.6e}, by differences {want:.6e}",
            i + 1
        );
        // Measured: -4.05e-8 against -3.89e-8 in k, -5.562e-8 against -5.557e-8 in r0; the
        // derivative that held the bound fixed gave +1.90e-7 and -2.8e-10. In k, what the
        // convergence of -tcc leaves in each G (1.3e-5 of 3.4e-2 in dG/dk) cancels in the
        // difference only to about 2e-9.
        assert!(
            (got - want).abs() <= 0.1 * want.abs(),
            "constant {}: {got} against {want}",
            i + 1
        );
    }
}

/// The analytic third derivatives of the built-in g-xTB reach the derivative of a free energy:
/// the same in every reference as differences of whole optimizations.
#[test]
fn the_third_derivatives_of_g_xtb_are_those_of_differences_of_the_free_energy() {
    let water = "3\n0 1\nO 0.0 0.0 0.12\nH 0.0 0.76 -0.47\nH 0.0 -0.76 -0.47\n";
    let cation = "3\n1 2\nO 0.0 0.0 0.12\nH 0.0 0.76 -0.47\nH 0.0 -0.76 -0.47\n";
    for (os, xyz) in [
        ("rgxtb", water),
        ("ugxtb", cation),
        ("rogxtb", cation),
        ("ggxtb", cation),
    ] {
        let base = scratch(&format!("gxtb_{os}"));
        let (k, r0) = (0.3, 1.05);
        let (_, exact, with) = free_energy_of(&base, (xyz, os), k, r0, true, &[]);
        let (_, partial, without) = free_energy_of(&base, (xyz, os), k, r0, false, &[]);
        assert!(with && !without, "{os}");
        let step = 2e-3;
        let (up, _, _) = free_energy_of(&base, (xyz, os), k, r0 + step, false, &[]);
        let (down, _, _) = free_energy_of(&base, (xyz, os), k, r0 - step, false, &[]);
        let dg = (up - down) / (2.0 * step);
        eprintln!(
            "{os}: dG/dr0 {:.6e} with the third derivatives, {:.6e} without, {dg:.6e} by differences",
            exact[1], partial[1]
        );
        assert!(
            (exact[1] - dg).abs() <= 2e-3 * dg.abs(),
            "{os}: {} against {dg}",
            exact[1]
        );
        // Without them the derivative is another number (the structure moves).
        assert!(
            (partial[1] - exact[1]).abs() > 1e-2 * exact[1].abs(),
            "{os}"
        );
    }
}
