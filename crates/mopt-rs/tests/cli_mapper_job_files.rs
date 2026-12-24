//! What stays of the directories of the jobs of `run_mapper` (`-map_opt
//! job_files=remove|keep_failed|keep`): by default the directory of a job goes when its results
//! are in the network, its page, its log and its imaginary modes stay, and every link of the
//! pages leads to a file.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use mopt_rs::cli::mapper::{run_with, MapperConfig, MapperRun};
use mopt_rs::cli::option::parser;
use mopt_rs::cli::settings::read_settings;
use mopt_rs::cli::spec::RUN_MAPPER;
use mopt_rs::pes::registry::CalculatorRegistry;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_job_files_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// HCN with GFN0-xTB: the first pair gives the isomerization, with a mode and an IRC.
fn hcn(dir: &Path, out: &str, jobs: usize, extra: &[&str]) -> MapperRun {
    let input = dir.join("hcn.xyz");
    std::fs::write(&input, "3\n0 1\nH 0 0 -1.07\nC 0 0 0\nN 0 0 1.15\n").unwrap();
    let cfg = dir.join("hcn.json");
    // A key of MultiOptPy stands in the file of the settings.
    let limit = extra
        .iter()
        .find_map(|e| e.strip_prefix("worker_timeout_s="))
        .map_or(String::new(), |t| format!(", \"worker_timeout_s\": {t}"));
    std::fs::write(
        &cfg,
        r#"{
  "mapper_settings": {"method": "afir_ts", "rng_seed": 1LIMIT},
  "step1_settings": {"othersoft": "gfn0xtb", "NSTEP": 300},
  "step2_settings": {}, "step3_settings": {"calc_exact_hess": 1, "NSTEP": 150},
  "step4_settings": {"NSTEP": 300, "intrinsic_reaction_coordinates": ["0.1", "300", "lqa"]}
}"#
        .replace("LIMIT", &limit),
    )
    .unwrap();
    let mut args = vec![
        input.display().to_string(),
        "-cfg".to_string(),
        cfg.display().to_string(),
        "--output_dir".to_string(),
        out.to_string(),
        "--max_iter".to_string(),
        jobs.to_string(),
    ];
    args.extend(
        extra
            .iter()
            .filter(|e| !e.starts_with("worker_timeout_s="))
            .map(|s| (*s).to_string()),
    );
    let parsed = parser("run_mapper", RUN_MAPPER).parse(args).unwrap();
    let c = MapperConfig::from_args(&parsed, None).unwrap();
    run_with(&c, dir, None, &CalculatorRegistry::native()).unwrap()
}

fn directories(run_dir: &Path) -> Vec<String> {
    std::fs::read_dir(run_dir.join("jobs"))
        .unwrap()
        .flatten()
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect()
}

/// The links of the page `file` that lead to no file.
fn broken_links(file: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(file).unwrap();
    text.split("href=\"")
        .skip(1)
        .filter_map(|t| t.split('"').next())
        .filter(|t| !t.is_empty() && !t.starts_with('#') && !t.contains(':') && !t.contains('\''))
        .filter(|t| !file.parent().unwrap().join(t).exists())
        .map(str::to_string)
        .collect()
}

#[test]
fn the_directory_of_a_kept_job_goes_and_its_results_stay() {
    let dir = scratch("remove");
    let kept = hcn(&dir, "kept", 2, &["-map_opt", "job_files=keep"]);
    let run = hcn(&dir, "removed", 2, &[]);
    let (out, net) = (&run.directory, &run.network);
    assert_eq!(directories(&kept.directory).len(), 2);
    assert_eq!(directories(out), Vec::<String>::new());
    // The network is the same; only its jobs name no trajectory.
    assert_eq!(net.nodes.len(), kept.network.nodes.len());
    assert_eq!(net.ts_edges.len(), kept.network.ts_edges.len());
    assert!(!net.ts_edges.is_empty());
    assert!(net.jobs.iter().all(|j| j.trajectory.is_none()));
    assert!(kept.network.jobs.iter().all(|j| j.trajectory.is_some()));
    // Its page, its log, and its mode.
    assert!(out.join("jobs/job_000000.html").is_file());
    assert!(out.join("jobs/job_000000.log").is_file());
    let mode = std::fs::read_to_string(out.join("structures/TS000000_mode.molden")).unwrap();
    assert!(mode.contains("[FR-NORM-COORD]"), "{mode}");
    assert!(out.join("paths/TS000000_irc.xyz").is_file());
    let pages = |out: &Path| {
        for page in [
            "jobs/index.html",
            "jobs/job_000000.html",
            "jobs/job_000001.html",
            "mapper_report.html",
        ] {
            let broken = broken_links(&out.join(page));
            assert!(broken.is_empty(), "{page}: {broken:?}");
        }
        let index = std::fs::read_to_string(out.join("jobs/index.html")).unwrap();
        assert!(index.contains("href=\"job_000000.html\""), "{index}");
    };
    pages(out);
    // The pages written again, and the run continued: the pages of the first jobs stay.
    let report = ["--report".to_string(), out.display().to_string()];
    assert_eq!(mopt_rs::cli::run_command("run_mapper", &report), 0);
    pages(out);
    let parsed = read_settings(&out.join("settings.json"), RUN_MAPPER).unwrap();
    let mut c = MapperConfig::from_args(&parsed, Some(out)).unwrap();
    c.settings.max_jobs = 3;
    let more = run_with(&c, &dir, None, &CalculatorRegistry::native()).unwrap();
    assert!(more.network.jobs.len() >= 2);
    assert_eq!(directories(out), Vec::<String>::new());
    pages(out);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_directory_of_a_failed_job_stays_where_that_is_asked() {
    let dir = scratch("failed");
    // A limit of time that no job meets: every job fails.
    let limit = ["worker_timeout_s=1e-6"];
    let gone = hcn(&dir, "gone", 1, &limit);
    let failed = |r: &MapperRun| {
        r.network
            .jobs
            .iter()
            .filter(|j| {
                matches!(
                    j.status,
                    mopt_rs::workflow::mapper::network::JobStatus::Failed(_)
                )
            })
            .count()
    };
    assert_eq!(failed(&gone), 1, "{:?}", gone.network.jobs);
    assert!(directories(&gone.directory).is_empty());
    assert!(gone.directory.join("jobs/job_000000.log").is_file());
    let mut keep = limit.to_vec();
    keep.extend(["-map_opt", "job_files=keep_failed"]);
    let stays = hcn(&dir, "stays", 1, &keep);
    assert_eq!(failed(&stays), 1);
    assert_eq!(directories(&stays.directory), ["job_000000"]);
    let _ = std::fs::remove_dir_all(&dir);
}
