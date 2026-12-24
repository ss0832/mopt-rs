//! Options of the commands without and with their values: each one does what its help says, and an
//! impossible value is refused with the name of the option. The runs are those of the `mopt`
//! program, on small molecules with GFN-FF.
//!
//! MultiOptPy: `interface.py` (the options), whose help these texts follow.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const METHANOL: &str = "6\n0 1\nC -0.0466 0.6638 0.0000\nO -0.0466 -0.7550 0.0000\n\
H -1.0868 0.9759 0.0000\nH 0.4380 1.0713 0.8894\nH 0.4380 1.0713 -0.8894\nH 0.8649 -1.0555 0.0000\n";
const AMMONIA_FLAT: &str = "4\n0 1\nN 0.0 0.0 0.0\nH 1.0 0.0 0.0\nH -0.5 0.8660254 0.0\n\
H -0.5 -0.8660254 0.0\n";
const BENZENE: &str = "12\n0 1\nC 1.390 0.0 0.0\nC 0.695 1.20378 0.0\nC -0.695 1.20378 0.0\n\
C -1.390 0.0 0.0\nC -0.695 -1.20378 0.0\nC 0.695 -1.20378 0.0\nH 2.475 0.0 0.0\n\
H 1.2375 2.14341 0.0\nH -1.2375 2.14341 0.0\nH -2.475 0.0 0.0\nH -1.2375 -2.14341 0.0\n\
H 1.2375 -2.14341 0.0\n";
const WATER_DIMER: &str = "6\n0 1\nO -1.551007 -0.114520 0.0\nH -1.934259 0.762503 0.0\n\
H -0.599677 0.040712 0.0\nO 1.350625 0.111469 0.0\nH 1.680398 -0.373741 -0.758561\n\
H 1.680398 -0.373741 0.758561\n";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_effects_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `mopt ARGS` in `dir`: the exit code and what it printed.
fn mopt(dir: &Path, args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_mopt"))
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::null())
        .output()
        .expect("the program runs");
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

/// The output of a run that must succeed.
fn good(dir: &Path, args: &[&str]) -> String {
    let (code, text) = mopt(dir, args);
    assert_eq!(code, 0, "{args:?}\n{text}");
    text
}

/// A run that must be refused, with `why` in its message.
fn refused(dir: &Path, args: &[&str], why: &str) {
    let (code, text) = mopt(dir, args);
    assert_ne!(code, 0, "{args:?}");
    assert!(text.contains(why), "{args:?}: {why}\n{text}");
}

/// The last number of the last line with `label`.
fn number(text: &str, label: &str) -> f64 {
    let line = text
        .lines()
        .rfind(|l| l.contains(label))
        .unwrap_or_else(|| panic!("no '{label}' in\n{text}"));
    line.split_whitespace()
        .filter_map(|w| w.parse::<f64>().ok())
        .next_back()
        .unwrap_or_else(|| panic!("no number in '{line}'"))
}

/// The newest file `name` below `dir`.
fn newest(dir: &Path, name: &str) -> PathBuf {
    fn walk(dir: &Path, name: &str, found: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap().filter_map(Result::ok) {
            let p = e.path();
            if p.is_dir() {
                walk(&p, name, found);
            } else if p.file_name().is_some_and(|n| n == name) {
                found.push(p);
            }
        }
    }
    let mut found = Vec::new();
    walk(dir, name, &mut found);
    found
        .into_iter()
        .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
        .unwrap_or_else(|| panic!("no {name}"))
}

/// The structure `text` optimized with GFN-FF, as `name`.xyz in `dir`.
fn minimum(dir: &Path, name: &str, text: &str) -> String {
    let start = format!("{name}_start.xyz");
    std::fs::write(dir.join(&start), text).unwrap();
    good(dir, &["optmain", &start, "-os", "gfnff", "-tcc"]);
    let file = format!("{name}.xyz");
    let end = newest(dir, &format!("{name}_start_optimized.xyz"));
    std::fs::copy(end, dir.join(&file)).unwrap();
    file
}

#[test]
fn the_cutoffs_of_the_thermochemistry() {
    let dir = scratch("cutoffs");
    let xyz = minimum(&dir, "methanol", METHANOL);
    let g = |extra: &[&str]| {
        let args = [&["freqmain", &xyz, "-os", "gfnff"][..], extra].concat();
        number(&good(&dir, &args), "Total Gibbs free energy")
    };
    let usual = g(&[]);
    assert_eq!(usual, g(&["-freq_cutoff", "100"]));
    // Grimme's entropy: more of the lowest vibration (the torsion) is a rotation.
    assert!((usual - g(&["-freq_cutoff", "800"])).abs() > 1e-5);
    // The cutoff of the thermal energy alone.
    assert!((usual - g(&["-freq_cutoff_h", "800"])).abs() > 1e-5);
    for flag in ["-freq_cutoff", "-freq_cutoff_h", "-freq_invert"] {
        for value in ["-50", "nan"] {
            let args = ["freqmain", &xyz, "-os", "gfnff", flag, value];
            refused(&dir, &args, "must not be negative");
        }
    }
    // The umbrella motion of flat ammonia is imaginary: up to -freq_invert it counts as real.
    std::fs::write(dir.join("flat.xyz"), AMMONIA_FLAT).unwrap();
    let flat = |extra: &[&str]| {
        let args = [&["freqmain", "flat.xyz", "-os", "gfnff"][..], extra].concat();
        number(&good(&dir, &args), "Total Gibbs free energy")
    };
    let without = flat(&[]);
    assert_eq!(without, flat(&["-freq_invert", "1"]));
    let with = flat(&["-freq_invert", "3000"]);
    // Half a quantum of a few hundred to two thousand wavenumbers.
    assert!(
        with - without > 2e-4 && with - without < 6e-3,
        "{with} {without}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn what_ends_or_limits_an_optimization() {
    let dir = scratch("optmain");
    std::fs::write(dir.join("m.xyz"), METHANOL).unwrap();
    let run = |extra: &[&'static str]| [&["optmain", "m.xyz", "-os", "gfnff"][..], extra].concat();
    for (flag, value) in [
        ("-tr", "0"),
        ("-tr", "-1"),
        ("-tr", "nan"),
        ("-mintr", "0"),
        ("-mintr", "-0.1"),
    ] {
        refused(
            &dir,
            &run(&[flag, value]),
            &format!("{flag}: the trust radius"),
        );
    }
    refused(&dir, &run(&["-tr", "0.05", "-mintr", "0.2"]), "-mintr 0.2");
    let small = good(&dir, &run(&["-tr", "0.05"]));
    assert_eq!(number(&small, "trust radii"), 0.05, "{small}");
    // A condition on the shape: C-O is shorter than 5 Angstrom from the start.
    let stopped = "The optimization was stopped by a stop condition";
    assert!(good(&dir, &run(&["-sc", "5.0", "gt", "1,2"])).contains(stopped));
    let kept = good(&dir, &run(&["-sc", "5.0", "lt", "1,2"]));
    assert!(!kept.contains(stopped) && kept.contains("converged!!!"));
    // The vibrations of a run that ends before it converges.
    let short = |flag: &'static str| good(&dir, &run(&["-ns", "2", flag]));
    assert!(!short("-freq").contains("Freq [cm^-1]"));
    assert!(short("-force_freq").contains("Freq [cm^-1]"));
    refused(&dir, &run(&["-ccqn_solver", "other"]), "-ccqn_solver");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_saddle_point_along_a_given_displacement_and_with_both_solvers_of_ccqn() {
    let dir = scratch("saddle");
    std::fs::write(
        dir.join("low.xyz"),
        "4\n0 1\nN 0.0 0.0 0.05\nH 1.0 0.0 0.0\nH -0.5 0.866 0.0\nH -0.5 -0.866 0.0\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("umbrella.xyz"),
        "4\nthe umbrella motion\nN 0.0 0.0 1.0\nH 0.0 0.0 -0.3\nH 0.0 0.0 -0.3\nH 0.0 0.0 -0.3\n",
    )
    .unwrap();
    std::fs::write(dir.join("two.xyz"), "2\n\nN 0 0 1\nH 0 0 -1\n").unwrap();
    let base = [
        "optmain", "low.xyz", "-os", "gfnff", "-order", "1", "-fc", "3",
    ];
    let energy = |extra: &[&str]| {
        let text = good(&dir, &[&base[..], extra].concat());
        assert!(text.contains("converged!!!"), "{extra:?}\n{text}");
        let profile = std::fs::read_to_string(newest(&dir, "energy_profile.csv")).unwrap();
        let last = profile.lines().last().unwrap();
        last.split(',').next_back().unwrap().parse::<f64>().unwrap()
    };
    let plain = energy(&[]);
    for extra in [
        &["-follow", "umbrella.xyz"][..],
        &["-opt", "ccqn", "-ccqn_solver", "exact"],
        &["-opt", "ccqn", "-ccqn_solver", "alm"],
    ] {
        let e = energy(extra);
        assert!((e - plain).abs() < 1e-5, "{extra:?}: {e} {plain}");
    }
    refused(
        &dir,
        &[&base[..], &["-follow", "two.xyz"]].concat(),
        "-follow",
    );
    refused(
        &dir,
        &[&base[..], &["-follow", "none.xyz"]].concat(),
        "-follow",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_point_of_a_scan_from_the_input() {
    let dir = scratch("scan");
    let xyz = minimum(&dir, "methanol", METHANOL);
    let run = |extra: &[&str]| {
        let args = ["relaxedscan", &xyz, "-os", "gfnff", "-nsample", "3"];
        let scan = ["-scan", "bond", "1,2", "1.42,1.5"];
        good(&dir, &[&args[..], &scan, extra].concat())
    };
    let chain = run(&[]);
    assert!(chain.contains("(from point 2)"), "{chain}");
    let input = run(&["-fo"]);
    assert!(!input.contains("(from point"), "{input}");
    let last = |t: &str| {
        let line = t.lines().find(|l| l.starts_with("point    3/3")).unwrap();
        let e = line.split("E =").nth(1).unwrap();
        e.split_whitespace().next().unwrap().parse::<f64>().unwrap()
    };
    assert!((last(&chain) - last(&input)).abs() < 1e-5);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_thermostat_whose_temperature_changes() {
    let dir = scratch("heat");
    std::fs::write(dir.join("m.xyz"), METHANOL).unwrap();
    let args = [
        "mdmain", "m.xyz", "-os", "gfnff", "-time", "40", "-temp", "300",
    ];
    let run = |extra: &[&str]| good(&dir, &[&args[..], &["-mt", "nosehoover"], extra].concat());
    assert!(!run(&[]).contains("target 900"));
    let heated = run(&["-ct", "20", "900"]);
    let targets: Vec<&str> = heated.lines().filter(|l| l.contains("(target")).collect();
    assert!(targets[0].contains("target 300.0 K"), "{}", targets[0]);
    assert!(targets.last().unwrap().contains("target 900.0 K"));
    // Read as in MultiOptPy, where it changes nothing: the log says so.
    let warned = run(&["-addint", "1", "0", "1"]);
    assert!(warned.contains("-addint"), "{warned}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_first_chain_on_its_bezier_curve() {
    let dir = scratch("bezier");
    std::fs::write(
        dir.join("path.xyz"),
        "3\nHCN\nC 0.0 0.0 0.0\nN 1.156 0.0 0.0\nH -1.066 0.0 0.0\n\
         3\nbridged\nC 0.0 0.0 0.0\nN 1.190 0.0 0.0\nH 0.368 1.132 0.0\n\
         3\nHNC\nC 0.0 0.0 0.0\nN 1.170 0.0 0.0\nH 2.165 0.0 0.0\n",
    )
    .unwrap();
    let base = [
        "nebmain", "path.xyz", "-os", "gfnff", "-ns", "1", "-spng", "off",
    ];
    let images = |text: &str| -> usize {
        let line = text.lines().find(|l| l.starts_with("Chain: ")).unwrap();
        line.split_whitespace().nth(1).unwrap().parse().unwrap()
    };
    let run = |extra: &[&str]| good(&dir, &[&base[..], extra].concat());
    let (wide, narrow) = (run(&["-ndb", "0.4"]), run(&["-ndb", "0.2"]));
    assert!(wide.contains("Bezier curve"), "{wide}");
    let (a, b) = (images(&wide), images(&narrow));
    // Half the distance: about twice the segments.
    assert!(
        b > a && (b as f64 - 1.0) / (a as f64 - 1.0) > 1.6,
        "{a} {b}"
    );
    // Read as in MultiOptPy, where it changes nothing: the log says so.
    assert!(!wide.contains("-notsopt"));
    assert!(run(&["-notsopt"]).contains("-notsopt has no effect"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_editor_from_the_command_line() {
    let dir = scratch("moledit");
    std::fs::write(dir.join("m.xyz"), METHANOL).unwrap();
    std::fs::write(dir.join("w.xyz"), WATER_DIMER).unwrap();
    let atoms = |extra: &[&str]| -> usize {
        let args = [
            "moledit",
            "edit",
            "delete",
            "m.xyz",
            "--target",
            "2",
            "--no_relax",
        ];
        good(&dir, &[&args[..], &["-o", "e.xyz"], extra].concat());
        let text = std::fs::read_to_string(dir.join("e.xyz")).unwrap();
        text.lines().next().unwrap().trim().parse().unwrap()
    };
    // The cut bond gets a hydrogen, or stays open.
    assert_eq!(atoms(&[]), atoms(&["--no_caps"]) + 1);
    let page = |margin: &str| -> u64 {
        let args = ["moledit", "w.xyz", "--igm", "igm", "--igm_margin", margin];
        good(&dir, &[&args[..], &["-o", "p.html"]].concat());
        std::fs::metadata(dir.join("p.html")).unwrap().len()
    };
    assert!(page("3.0") > page("1.0") + 10_000);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_rings_of_the_aromaticity_indices_and_the_references_of_flu() {
    let dir = scratch("rings");
    std::fs::write(dir.join("b.xyz"), BENZENE).unwrap();
    let base = [
        "run_descriptors",
        "b.xyz",
        "-os",
        "gfn2xtb",
        "-desc",
        "aromaticity",
        "flu",
    ];
    let run = |extra: &[&str]| good(&dir, &[&base[..], extra].concat());
    let bla = |text: &str| -> Vec<String> {
        let line = text.lines().find(|l| l.contains("ring_bla")).unwrap();
        let words = line.split_whitespace().skip(1).take(6);
        words.map(str::to_string).collect()
    };
    let mut found = bla(&run(&[]));
    let given = run(&["-desc_rings", "3-6,1,2"]);
    assert_eq!(bla(&given), ["3", "4", "5", "6", "1", "2"]);
    found.sort();
    assert_eq!(found, ["1", "2", "3", "4", "5", "6"]);
    // FLU needs a reference for every kind of bond in the ring.
    let flu = |text: &str| text.lines().any(|l| l.trim_start().starts_with("flu "));
    assert!(!flu(&given), "{given}");
    assert!(!flu(&run(&["-flu_ref", "C-N=1.2"])));
    let with = run(&["-flu_ref", "C-C=1.4"]);
    assert!(flu(&with), "{with}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn resonances_and_free_directions_of_the_vibrations() {
    let dir = scratch("vibrations");
    let xyz = minimum(&dir, "methanol", METHANOL);
    let run = |extra: &[&str]| {
        let args = [&["freqmain", &xyz, "-os", "gfnff"][..], extra].concat();
        good(&dir, &args)
    };
    let resonances = |text: &str| text.matches("Fermi resonance: ").count();
    let usual = resonances(&run(&["-anharmonic"]));
    let all = resonances(&run(&["-anharmonic", "-fermi_threshold", "0.0001"]));
    let none = resonances(&run(&["-anharmonic", "-fermi_threshold", "1e9"]));
    assert!(none == 0 && usual <= all && all > 0, "{none} {usual} {all}");
    // The soft directions of the other atoms count as free from a larger fraction on.
    let partial = |extra: &[&str]| {
        let base = ["-partial_atoms", "1,2", "-partial_hessian", "effective"];
        run(&[&base[..], extra].concat());
        let file = newest(&dir, "hessian.txt");
        std::fs::read_to_string(file).unwrap()
    };
    let strict = partial(&[]);
    assert_eq!(strict, partial(&["-partial_free", "1e-10"]));
    assert_ne!(strict, partial(&["-partial_free", "0.2"]));
    let _ = std::fs::remove_dir_all(&dir);
}
