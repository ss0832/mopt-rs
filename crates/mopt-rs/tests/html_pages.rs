//! The HTML pages of mopt-rs run in a browser: the report of `run_mapper` (a surface of two
//! variables with the surface behind the map, the six-hump camel function, HNO in two spin states
//! with its species, crossing points and kinetics), those of `run_automecp`, that of `run_autots` (LEPS with an
//! oscillator), the editor of `moledit`, the pages of `run_bde`, `relaxedscan` and `run_biasopt`
//! (and the job pages of the runs), written from the files of `examples/quickstart/`, then
//! checked by `tools/html/check_pages.py` in a headless Chrome, Chromium or Edge: every control
//! of every page worked in turn, with no uncaught error, no drawing at a coordinate that is not
//! finite, and no NaN or undefined in an SVG figure or in the text of the page.
//!
//! Without a browser (none on the PATH or in `MOPT_BROWSER`) the pages are written and the check
//! is skipped with a note (an error with `MOPT_REQUIRE_BROWSER` set, as in the workflow
//! `html-pages`). `MOPT_HTML_PAGES_DIR=DIR` keeps the pages in `DIR`, for a check with
//! a browser of another machine (`python tools/html/check_pages.py DIR/*.html`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::Command;

use mopt_rs::cli::autots::{self, AutotsConfig};
use mopt_rs::cli::mapper::{self, MapperConfig};
use mopt_rs::cli::option::parser;
use mopt_rs::cli::relaxedscan;
use mopt_rs::cli::spec::{RUN_AUTOTS, RUN_MAPPER};
use mopt_rs::pes::registry::CalculatorRegistry;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn example(path: &str) -> String {
    repo()
        .join("examples/quickstart")
        .join(path)
        .display()
        .to_string()
}

fn fresh(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
}

fn map(dir: &Path, inputs: &[&str], settings: &str, job_files: &str) {
    fresh(dir);
    let mut args: Vec<String> = inputs.iter().map(|i| example(i)).collect();
    args.extend([
        "-cfg".to_string(),
        example(settings),
        "-map_opt".to_string(),
        format!("job_files={job_files}"),
    ]);
    let parsed = parser("run_mapper", RUN_MAPPER).parse(args).unwrap();
    let config = MapperConfig::from_args(&parsed, None).unwrap();
    mapper::run_with(&config, dir, None, &CalculatorRegistry::native()).unwrap();
}

/// The HTML files under `dir` (of the pages that stay of removed jobs of a mapper run: the
/// index and the first).
fn pages_in(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            pages_in(&p, out);
        } else if p.extension().is_some_and(|e| e == "html") {
            let in_jobs = p.parent().is_some_and(|d| d.ends_with("jobs"));
            if !in_jobs
                || p.file_name()
                    .is_some_and(|n| n == "index.html" || n == "job_000000.html")
            {
                out.push(p);
            }
        }
    }
}

fn python() -> Option<&'static str> {
    ["python3", "python"].into_iter().find(|p| {
        Command::new(p)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

#[test]
fn every_page_runs_in_a_browser_without_errors_or_nan() {
    let keep = std::env::var_os("MOPT_HTML_PAGES_DIR").map(PathBuf::from);
    let root = keep
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join(format!("mopt_html_{}", std::process::id())));
    fresh(&root);

    map(
        &root.join("mapper_mb2d"),
        &["model_surfaces/mb2d_start.txt"],
        "model_surfaces/config_mapper_mb2d.json",
        "keep",
    );
    map(
        &root.join("mapper_camel"),
        &["model_surfaces/six_hump_camel_start.txt"],
        "model_surfaces/config_mapper_six_hump_camel.json",
        "remove",
    );
    map(
        &root.join("mapper_hno_states"),
        &["mapper_states/hno.xyz"],
        "mapper_states/config_mapper_hno_states_gxtb.json",
        "keep",
    );
    let autots_dir = root.join("autots_leps_ho");
    fresh(&autots_dir);
    let args = [
        example("model_surfaces/leps_ho_ends.txt"),
        "-cfg".to_string(),
        example("model_surfaces/config_autots_leps_ho.json"),
        "--run_step4".to_string(),
    ];
    let parsed = parser("run_autots", RUN_AUTOTS).parse(&args).unwrap();
    let config = AutotsConfig::from_args(&parsed).unwrap();
    autots::run_with(&config, &autots_dir, None, &CalculatorRegistry::native()).unwrap();

    let other = root.join("molecules");
    fresh(&other);
    let water = other.join("water.xyz");
    std::fs::write(
        &water,
        "3\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n",
    )
    .unwrap();
    let run = |command: &str, args: &[&str]| {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        mopt_rs::cli::run_command(command, &args)
    };
    assert_eq!(run("moledit", &[&water.display().to_string()]), 0);
    let h2 = other.join("h2.xyz");
    std::fs::write(&h2, "2\n0 1\nH 0 0 0\nH 0 0 0.74\n").unwrap();
    let bde_dir = other.join("bde_h2");
    assert_eq!(
        run(
            "run_bde",
            &[
                &h2.display().to_string(),
                "-os",
                "gxtb",
                "--output_dir",
                &bde_dir.display().to_string()
            ]
        ),
        0
    );
    // Methanol: several bonds to click, with equivalent ones, and the heterolytic cleavages.
    let methanol = other.join("methanol.xyz");
    std::fs::write(
        &methanol,
        "6\n0 1\nC -0.047 0.664 0.000\nO -0.047 -0.758 0.000\nH -1.092 0.969 0.000\n\
         H 0.437 1.080 0.891\nH 0.437 1.080 -0.891\nH 0.878 -1.031 0.000\n",
    )
    .unwrap();
    assert_eq!(
        run(
            "run_bde",
            &[
                &methanol.display().to_string(),
                "-os",
                "gxtb",
                "--heterolytic",
                "--output_dir",
                &other.join("bde_methanol").display().to_string()
            ]
        ),
        0
    );
    // A relaxed scan of an O-H bond of water (GFN-FF) and the first stage of `run_biasopt` on
    // the seven-atom cluster of the quick start (pair potentials of `lj`).
    let mut scan = relaxedscan::config_from_cli(&[
        water.display().to_string().as_str(),
        "-os",
        "gfnff",
        "-scan",
        "bond",
        "1,2",
        "0.90,1.10",
        "-nsample",
        "4",
    ])
    .unwrap();
    scan.restart_dir = Some(other.join("scan_water"));
    relaxedscan::run_with(&scan, &other, None, &CalculatorRegistry::native()).unwrap();
    assert_eq!(
        run(
            "run_biasopt",
            &[
                &example("biasopt_lj7/settings.json"),
                "--stage",
                "learn",
                "--output_dir",
                &other.join("biasopt_lj7").display().to_string()
            ]
        ),
        0
    );

    // Crossing points between two spin states: minima without vibrations beside some that have
    // them, so that only a part of the network has free energies.
    let crossings = root.join("automecp_o2_ethylene");
    assert_eq!(
        run(
            "run_automecp",
            &[
                &example("automecp/o2_ethylene.xyz"),
                "-cfg",
                &example("automecp/config_automecp_o2_ethylene_gxtb.json"),
                "--output_dir",
                &crossings.display().to_string()
            ]
        ),
        0
    );

    let mut pages = Vec::new();
    pages_in(&root, &mut pages);
    let names: Vec<String> = pages
        .iter()
        .map(|p| p.strip_prefix(&root).unwrap_or(p).display().to_string())
        .collect();
    for want in ["mapper_report.html", "autots_report.html", "_editor.html"] {
        assert!(names.iter().any(|n| n.ends_with(want)), "{want}: {names:?}");
    }
    // No page may load anything from elsewhere or send anything out, whatever text of an input
    // file it holds.
    for page in &pages {
        let text = std::fs::read_to_string(page).unwrap();
        assert!(
            text.contains("Content-Security-Policy\" content=\"default-src 'none'; script-src"),
            "{}",
            page.display()
        );
    }

    let script = repo().join("tools/html/check_pages.py");
    let Some(py) = python() else {
        eprintln!(
            "no Python: the {} pages are written to {}, not checked",
            pages.len(),
            root.display()
        );
        return;
    };
    let out = Command::new(py).arg(&script).args(&pages).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    match out.status.code() {
        Some(0) => {}
        Some(2) => {
            assert!(
                std::env::var_os("MOPT_REQUIRE_BROWSER").is_none(),
                "MOPT_REQUIRE_BROWSER is set and no browser was found: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
            eprintln!(
                "no browser: the {} pages are written to {}, not checked ({})",
                pages.len(),
                root.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            );
            return;
        }
        _ => panic!("{text}\n{}", String::from_utf8_lossy(&out.stderr)),
    }
    // The same pages used (a path, a temperature, atoms chosen and moved, an archive), and what
    // they offer compared with the lists of `tools/html/baseline`.
    let used: Vec<&PathBuf> = pages
        .iter()
        .filter(|p| {
            p.file_name().is_some_and(|n| {
                let n = n.to_string_lossy();
                n == "mapper_report.html" || n.ends_with("_editor.html")
            })
        })
        .collect();
    assert!(used.len() >= 4, "{used:?}");
    let out = Command::new(py)
        .arg(repo().join("tools/html/check_facts.py"))
        .args(&used)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if keep.is_none() {
        let _ = std::fs::remove_dir_all(&root);
    }
}
