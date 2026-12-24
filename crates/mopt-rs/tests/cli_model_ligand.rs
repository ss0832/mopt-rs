//! `-mlig NAME ATOMS` in whole calculations: the numbers of the two options it stands for, and the
//! model ligand in the network of `run_mapper`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use mopt_rs::cli::option::parser;
use mopt_rs::cli::{mapper, model_ligand, optmain, spec};
use mopt_rs::pes::registry::CalculatorRegistry;

/// The adduct of a phosphine and borane; the hydrogen atoms 3 to 5 are on phosphorus.
const ADDUCT: &str =
    "8\n0 1\nB 0.0 0.0 0.0\nP 0.0 0.0 1.94\nH 1.23 0.0 2.60\nH -0.615 1.065 2.60\n\
H -0.615 -1.065 2.60\nH -1.17 0.0 -0.25\nH 0.585 1.013 -0.25\nH 0.585 -1.013 -0.25\n";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_mlig_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The energies of the minimum without and with the soft bodies, with `extra` options.
fn minimum(base: &Path, extra: &[&str]) -> [f64; 2] {
    let file = base.join("adduct.xyz");
    std::fs::write(&file, ADDUCT).unwrap();
    let mut args = vec![file.to_str().unwrap(), "-os", "gxtb", "-ns", "200"];
    args.extend_from_slice(extra);
    let config = optmain::config_from_cli(&args).unwrap();
    let out = optmain::run_with(&config, base, None, &CalculatorRegistry::native()).unwrap();
    assert!(out[0].converged, "{extra:?}");
    let s = out[0].summary.as_ref().unwrap();
    [s.energy.value(), s.biased_energy.value()]
}

#[test]
fn a_model_ligand_is_what_its_two_options_say() {
    let base = scratch("options");
    let hydrogen = minimum(&base, &[]);
    let name = ["-mlig", "PMe3", "2,3-5"];
    let ligand = minimum(&base, &name);
    // The same with the options written out.
    let mut args = vec!["adduct.xyz", "-os", "gxtb"];
    args.extend(name);
    let p = parser("optmain", spec::OPTMAIN).parse(args).unwrap();
    let caps = model_ligand::with_model_atoms(&p, "gxtb", Vec::new()).unwrap();
    let caps = format!("caps={}", caps[0].1);
    let bodies = model_ligand::soft_bodies(&p).unwrap();
    let mut long = vec!["-calc_opt", caps.as_str(), "-softbody"];
    long.extend(bodies.iter().map(String::as_str));
    assert_eq!(ligand, minimum(&base, &long));
    // It is neither the hydrogen atoms nor another ligand, in the model atoms and in the bodies.
    let other = minimum(&base, &["-mlig", "PPh3", "2,3-5"]);
    for (what, e) in [("hydrogen", hydrogen), ("PPh3", other)] {
        assert!((ligand[0] - e[0]).abs() > 1e-4, "{what}: {ligand:?} {e:?}");
    }
    assert_eq!(hydrogen[0], hydrogen[1]);
    assert!((ligand[0] - ligand[1]).abs() > 1e-5, "{ligand:?}");
    let _ = std::fs::remove_dir_all(&base);
}

/// The thermochemistry of a structure with model atoms is not that of the ligand: it warns.
#[test]
fn the_thermochemistry_with_model_atoms_warns() {
    let parse = |extra: &[&str]| {
        let args = [&["adduct.xyz", "-os", "gxtb"][..], extra].concat();
        let p = parser("optmain", spec::OPTMAIN).parse(args).unwrap();
        optmain::frequency_settings(&p).unwrap().model_atoms
    };
    assert!(!parse(&[]));
    assert!(!parse(&["-calc_opt", "hessian_memory=1.0"]));
    assert!(parse(&["-mlig", "PMe3", "2,3-5"]));
    assert!(parse(&["-calc_opt", "caps=3-5@level=0.1"]));
    assert!(parse(&["-calc_opt", "caps = 3-5@level=0.1"]));
    // The warning stands in the log, with the vibrations as before.
    let base = scratch("thermochemistry");
    let start = base.join("water.xyz");
    std::fs::write(
        &start,
        "3\n\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n",
    )
    .unwrap();
    let start = start.to_string_lossy().into_owned();
    let run = |extra: &[&str]| {
        let args = [&[start.as_str(), "-os", "gxtb", "-freq"][..], extra].concat();
        let cfg = optmain::config_from_cli(&args).unwrap();
        let out = optmain::run(&cfg, &base, None).unwrap();
        std::fs::read_to_string(out[0].directory.join("mopt.log")).unwrap()
    };
    assert!(!run(&[]).contains("model atoms in place of substituents"));
    let log = run(&["-calc_opt", "caps=3@level=0.01"]);
    assert!(
        log.contains("model atoms in place of substituents"),
        "{log}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

/// The minimum of the network is that of `optmain -mlig`, and the settings of the run keep the name
/// for a restart.
#[test]
fn the_mapper_explores_with_the_model_ligand() {
    let base = scratch("mapper");
    let [_, expected] = minimum(&base, &["-mlig", "PMe3", "2,3-5"]);
    let settings = base.join("config.json");
    std::fs::write(
        &settings,
        r#"{"shared_settings": {"model_ligand": ["PMe3", "2,3-5"]},
            "step1_settings": {"othersoft": "gxtb", "NSTEP": 200}, "step2_settings": {}, "step3_settings": {},
            "step4_settings": {},
            "mapper_settings": {"method": "afir_ts", "max_pairs": 1, "ts_searches": "none"}}"#,
    )
    .unwrap();
    let (file, out) = (base.join("adduct.xyz"), base.join("map"));
    let args = [
        file.to_str().unwrap(),
        "-cfg",
        settings.to_str().unwrap(),
        "--max_iter",
        "1",
        "--output_dir",
        out.to_str().unwrap(),
    ];
    let parsed = parser("run_mapper", spec::RUN_MAPPER).parse(args).unwrap();
    let config = mapper::MapperConfig::from_args(&parsed, None).unwrap();
    let run = mapper::run_with(&config, &base, None, &CalculatorRegistry::native()).unwrap();
    let energies: Vec<f64> = run.network.minima().map(|n| n.energy).collect();
    println!("{expected} {energies:?}");
    assert!(
        energies.iter().any(|e| (e - expected).abs() < 2e-5),
        "{expected} is not among {energies:?}"
    );
    let kept = std::fs::read_to_string(run.directory.join("config_snapshot.json")).unwrap();
    assert!(kept.contains("PMe3"), "{kept}");
    let _ = std::fs::remove_dir_all(&base);
}
