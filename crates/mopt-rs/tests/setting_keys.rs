//! Every key of `-ieip_opt`, `-cs_opt`, `-neb_opt`, and of the settings of `run_mapper` that no
//! other test gives: a value changes the settings of the run, a word that is no value is refused,
//! and a length, a time, or a temperature must be above zero.
//!
//! MultiOptPy: no counterpart (settings of mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::panic)]

use std::path::{Path, PathBuf};

use mopt_rs::cli::mapper_settings::MapperConfig;
use mopt_rs::cli::option::parser;
use mopt_rs::cli::spec::RUN_MAPPER;
use mopt_rs::cli::{confsearch, ieipmain, nebmain};

const HCN: &str = "3\n0 1\nC 0.0 0.0 0.0\nN 1.156 0.0 0.0\nH -1.066 0.0 0.0\n";
const HNC: &str = "3\n0 1\nC 0.0 0.0 0.0\nN 1.170 0.0 0.0\nH 2.165 0.0 0.0\n";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_keys_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn file(dir: &Path, name: &str, text: &str) -> String {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path.to_string_lossy().into_owned()
}

/// Every `KEY=VALUE` of `keys` changes what `settings` returns, a word is refused, and so are
/// zero and a negative number for the keys of `positive`.
fn check(keys: &[&str], positive: &[&str], settings: impl Fn(&str) -> Result<String, String>) {
    let default = settings("").unwrap();
    // All keys that fail in one message.
    let mut wrong = Vec::new();
    for token in keys {
        match settings(token) {
            Ok(found) if found == default => wrong.push(format!("{token} changes nothing")),
            Ok(_) => {}
            Err(e) => wrong.push(format!("{token}: {e}")),
        }
        let key = token.split_once('=').unwrap().0;
        if settings(&format!("{key}=word")).is_ok() {
            wrong.push(format!("{key}=word is taken"));
        }
    }
    for key in positive {
        for value in ["0", "-1", "nan"] {
            if settings(&format!("{key}={value}")).is_ok() {
                wrong.push(format!("{key}={value} is taken"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(settings("no_such_key=1").is_err());
}

#[test]
fn the_keys_of_ieipmain() {
    let dir = scratch("ieip");
    let (a, b) = (file(&dir, "x_A.xyz", HCN), file(&dir, "x_B.xyz", HNC));
    check(
        &[
            "addf_angle=0.02",
            "addf_gradient=1e-4",
            "addf_initial=0.05",
            "dimer_rate_across=0.7",
            "dimer_rate_along=0.7",
            "dimer_translation=optimistic",
            "gnt_stop=1.5",
            "gnt_tolerance=1e-3",
            "rotation_angle=2",
            "sphere_iterations=50",
            "spm_climb=4",
            "spm_drift=0.4",
            "spm_drift_steps=100",
            "spm_length=0.2",
            "spm_offset=0.2",
            "spm_spring=2",
            "spm_tolerance=1e-3",
            "symmetry_noise=0.1",
        ],
        &[
            "addf_angle",
            "addf_gradient",
            "addf_initial",
            "gnt_stop",
            "gnt_tolerance",
            "micro_tolerance",
            "rotation_angle",
            "sphere_gradient",
            "spm_length",
            "spm_tolerance",
            "step",
        ],
        |token| {
            let mut args = vec![a.as_str(), b.as_str(), "-os", "lj"];
            if !token.is_empty() {
                args.extend(["-ieip_opt", token]);
            }
            ieipmain::config_from_cli(&args)
                .map(|c| format!("{:?}", c.extra))
                .map_err(|e| e.to_string())
        },
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_keys_of_confsearch() {
    let keys = [
        "bias_atoms=1-3",
        "bthr=0.02",
        "compare_atoms=1-3",
        "crossover=off",
        "crossover_max=7",
        "crossover_window=3",
        "finish_conformers=2",
        "finish_temperatures=350,450",
        "finish_time=4",
        "hmass=3",
        "known_references=5",
        "loose_window=8",
        "mtd_temperature=350",
        "rthr=0.2",
        "skip_known=off",
        "ts_bonds=off",
        "ts_hold=modes",
        "ts_irc=off",
        "ts_max=3",
        "ts_share=0.3",
        "ts_update=4",
        "vbias=500",
    ];
    let positive = [
        "bond_scale",
        "bthr",
        "dump",
        "ethr",
        "finish_temperatures",
        "finish_time",
        "mtd_temperature",
        "mtd_time",
        "rthr",
        "time_step",
        "vbias",
    ];
    check(&keys, &positive, |token| {
        let mut args = vec!["x.xyz", "-cs_opt", "seed=1", "method=imtd"];
        if !token.is_empty() {
            args.push(token);
        }
        // The settings of transition-state conformers.
        args.push("-tsconf");
        confsearch::config_from_cli(&args)
            .map(|c| format!("{:?} {:?} {:?}", c.common, c.imtd, c.ts))
            .map_err(|e| e.to_string())
    });
    // The other words of a setting.
    for token in ["graph=isomorphic", "mtd_runs=crest", "method=crest"] {
        let args = ["x.xyz", "-cs_opt", "method=imtd", token];
        assert!(confsearch::config_from_cli(&args).is_ok(), "{token}");
    }
}

#[test]
fn the_keys_of_bitss() {
    let settings = |token: &str| {
        let tokens: Vec<String> = [token]
            .iter()
            .filter(|t| !t.is_empty())
            .map(|t| t.to_string())
            .collect();
        mopt_rs::cli::bitss::parse_settings(&tokens)
            .map(|s| format!("{s:?}"))
            .map_err(|e| e.to_string())
    };
    check(
        &[
            "f=0.4",
            "alpha=12",
            "beta=0.2",
            "interval=7",
            "points=9",
            "min_separation=0.05",
            "stages=11",
            "step_share=0.33",
            "midpoint_shift=0.07",
            "midpoint_gradient=false",
        ],
        &[],
        settings,
    );
    assert!(settings("step_share=none").is_ok() && settings("midpoint_shift=none").is_ok());
}

#[test]
fn the_keys_of_nebmain() {
    let dir = scratch("neb");
    let path = file(&dir, "path.xyz", &format!("{HCN}{HNC}"));
    let of = |options: &[&str], token: &str| -> Result<String, String> {
        let mut args = [&[path.as_str(), "-os", "lj"][..], options].concat();
        if !token.is_empty() {
            args.push(token);
        }
        nebmain::config_from_cli(&args)
            .map(|c| format!("{c:?}"))
            .map_err(|e| e.to_string())
    };
    check(&["gather_width=0.3"], &["gather_width"], |t| {
        of(&["-neb_opt", "failed=retry"], t)
    });
    check(
        &["gp_between=3", "gp_reach=0.7", "gp_features=points"],
        &["gp_reach"],
        |t| of(&["-neb_opt", "gp=on"], t),
    );
    check(&["quadratic_trust=0.2"], &["quadratic_trust"], |t| {
        of(&["-neb_opt", "quadratic=on"], t)
    });
    check(
        &["dmf_segments=7", "dmf_step=0.05", "dmf_tolerance=0.005"],
        &["dmf_step", "dmf_tolerance"],
        |t| of(&["-dmf", "-neb_opt", "dmf_segments=11"], t),
    );
    for word in ["retry", "drop", "stop"] {
        assert!(of(&["-neb_opt"], &format!("failed={word}")).is_ok());
    }
    assert!(of(&["-neb_opt"], "failed=wait").is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_keys_of_the_settings_of_run_mapper() {
    let dir = scratch("mapper");
    let input = file(&dir, "a.xyz", HCN);
    let of = |settings: &str| -> Result<String, String> {
        let json = format!(
            r#"{{"mapper_settings": {{"method": "afir_ts", "rng_seed": 1{settings}}}, "step1_settings": {{"othersoft": "lj"}}, "step3_settings": {{}}, "step4_settings": {{}}}}"#
        );
        let cfg = file(&dir, "config.json", &json);
        let args = [input.as_str(), "-cfg", cfg.as_str()];
        let parsed = parser("run_mapper", RUN_MAPPER).parse(args).unwrap();
        MapperConfig::from_args(&parsed, None)
            .map(|c| format!("{:?}", c.settings))
            .map_err(|e| e.to_string())
    };
    let mut wrong = Vec::new();
    // (settings that the key needs, the key, a value, a value that is refused)
    for (with, key, good, bad) in [
        ("", "afir_fragments", "\"molecules\"", "\"words\""),
        ("", "bifurcation_threshold_cm1", "30", "0"),
        ("", "channel_margin", "0.7", "-1"),
        ("", "concentration_molL", "0.5", "0"),
        ("", "energy_tolerance_kcalmol", "0.08", "0"),
        ("", "entrance_contact", "0.8", "0"),
        ("", "excluded_node_ids", "[2, 4]", "\"two\""),
        ("", "extended_angle_max_deg", "110", "\"wide\""),
        ("", "extended_gamma_kJmol", "50", "\"strong\""),
        ("", "extended_multiplicity", "2", "\"three\""),
        ("", "extended_oop_min_deg", "12", "\"flat\""),
        ("", "variable_tolerance", "0.02", "0"),
        ("\"states\": \"0,1;0,3\"", "crossing_step", "0.05", "0"),
        (
            "\"states\": \"0,1;0,3\"",
            "crossing_null_space",
            "NOT_THE_DEFAULT",
            "\"word\"",
        ),
        (
            "\"states\": \"0,1;0,3\"",
            "crossing_mode_kill",
            "true",
            "\"word\"",
        ),
        ("\"higher_saddles\": true", "max_saddle_order", "4", "1"),
        ("\"upward\": true", "upward_modes", "5", "0"),
        (
            "\"confirm_dissociations\": true",
            "dissociation_scan_step",
            "0.25",
            "0",
        ),
        (
            "\"confirm_dissociations\": true",
            "dissociation_scan_tolerance",
            "0.2",
            "-1",
        ),
        (
            "\"ts_searches\": \"unless_fast\"",
            "fast_margin_kJmol",
            "8",
            "-1",
        ),
    ] {
        let with = if with.is_empty() {
            String::new()
        } else {
            format!(", {with}")
        };
        let default = of(&with).unwrap_or_else(|e| panic!("{key}: {with}: {e}"));
        let good = match good {
            // A switch: the value that is not the default.
            "NOT_THE_DEFAULT" => ["true", "false"]
                .into_iter()
                .find(|v| of(&format!("{with}, \"{key}\": {v}")).as_ref() != Ok(&default))
                .unwrap_or("neither"),
            other => other,
        };
        match of(&format!("{with}, \"{key}\": {good}")) {
            Ok(changed) if changed == default => wrong.push(format!("{key} changes nothing")),
            Ok(_) => {}
            Err(e) => wrong.push(format!("{key}: {e}")),
        }
        if of(&format!("{with}, \"{key}\": {bad}")).is_ok() {
            wrong.push(format!("{key}: {bad} is taken"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(of(", \"no_such_key\": 1").is_err());
    // A setting of crossing points without states says what is missing, whatever its type.
    for setting in ["\"crossing_step\": 0.05", "\"crossing_null_space\": false"] {
        let e = of(&format!(", {setting}")).unwrap_err();
        assert!(e.contains("needs the states"), "{e}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
