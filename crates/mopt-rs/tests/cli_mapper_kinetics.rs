//! The kinetics at the end of a run of `run_mapper` (`-map_opt kinetics=on`) on the
//! Lennard-Jones cluster of seven argon atoms with the built-in `lj` calculator: its barriers
//! of about one epsilon (0.24 kcal/mol) are crossed in picoseconds at 300 K, so after the time
//! of interest (1 s) the populations of the minima joined to the start are their Boltzmann
//! weights `exp(-E_i / k_B T)` (Eyring rates of the electronic energies: the prefactors cancel
//! in the equilibrium constants).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use mopt_rs::cli::mapper::{run_with, MapperConfig};
use mopt_rs::cli::mapper_kinetics::{KINETICS_DIR, SUMMARY_FILE};
use mopt_rs::cli::option::parser;
use mopt_rs::cli::settings::read_settings;
use mopt_rs::cli::spec::RUN_MAPPER;
use mopt_rs::core_infra::json::JsonValue;
use mopt_rs::domain::{EvalOutput, EvalRequest, MolecularSystem, Units};
use mopt_rs::error::MoptResult;
use mopt_rs::pes::native::LennardJones;
use mopt_rs::pes::registry::CalculatorRegistry;
use mopt_rs::pes::Calculator;
use mopt_rs::workflow::mapper::Network;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mopt_mapper_kinetics_{name}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// LJ7 near its lowest minimum (Bohr).
const AR7: [[f64; 3]; 7] = [
    [6.023853759546511, 0.0, -0.15549746403767273],
    [1.962006769746685, 5.809518090796886, -0.061011157764781325],
    [-4.854674003698997, 3.590479638369873, 0.03347514850811009],
    [-4.999838497421851, -3.5904796383698727, 0.12796145478100152],
    [1.6599768546465556, -5.809518090796886, 0.2224477610538929],
    [-0.08463505395523435, 0.0, 3.794030138169188],
    [0.2933101711363313, 0.0, -3.961405880709738],
];

const CONFIG: &str = r#"{
  "mapper_settings": {"method": "afir_ts", 
    "afir_gamma_kJmol": 2.0,
    "dist_upper_ang": 7.0,
    "max_iterations": 3,
    "rng_seed": 42,
    "channels": false
  },
  "top_n_candidates": 2,
  "step1_settings": {"othersoft": "lj", "NSTEP": 300},
  "step2_settings": {}, "step3_settings": {"tight_convergence_criteria": true, "calc_exact_hess": 1, "NSTEP": 200},
  "step4_settings": {
    "tight_convergence_criteria": true,
    "calc_exact_hess": 1,
    "NSTEP": 400,
    "intrinsic_reaction_coordinates": ["0.5", "200", "lqa"]
  }
}"#;

fn input(dir: &Path) -> PathBuf {
    let mut text = String::from("7\n0 1\n");
    for p in AR7 {
        text.push_str(&format!(
            "Ar {:.10} {:.10} {:.10}\n",
            p[0] * Units::BOHR_TO_ANGSTROM,
            p[1] * Units::BOHR_TO_ANGSTROM,
            p[2] * Units::BOHR_TO_ANGSTROM
        ));
    }
    let path = dir.join("ar7.xyz");
    std::fs::write(&path, text).unwrap();
    path
}

fn config(dir: &Path, extra: &[&str]) -> MoptResult<MapperConfig> {
    let cfg = dir.join("config.json");
    std::fs::write(&cfg, CONFIG).unwrap();
    let mut args = vec![
        input(dir).display().to_string(),
        "-cfg".to_string(),
        cfg.display().to_string(),
    ];
    args.extend(extra.iter().map(|s| s.to_string()));
    let parsed = parser("run_mapper", RUN_MAPPER).parse(args)?;
    MapperConfig::from_args(&parsed, None)
}

fn summary(run_dir: &Path) -> JsonValue {
    let path = run_dir.join(KINETICS_DIR).join(SUMMARY_FILE);
    JsonValue::parse(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

/// The populations at the time of interest by node.
fn last_populations(s: &JsonValue) -> BTreeMap<usize, f64> {
    s.get("states")
        .and_then(JsonValue::as_array)
        .unwrap()
        .iter()
        .map(|st| {
            let node = st.get("node").and_then(JsonValue::as_usize).unwrap();
            let p = st.get("populations").and_then(JsonValue::as_array).unwrap();
            (node, p.last().and_then(JsonValue::as_f64).unwrap())
        })
        .collect()
}

/// The minima joined to `start` by transition-state edges.
fn component(net: &Network, start: usize) -> BTreeSet<usize> {
    let mut seen = BTreeSet::from([start]);
    loop {
        let before = seen.len();
        for e in &net.ts_edges {
            if seen.contains(&e.ends[0]) || seen.contains(&e.ends[1]) {
                seen.extend(e.ends);
            }
        }
        if seen.len() == before {
            return seen;
        }
    }
}

#[test]
fn the_kinetics_at_the_end_reaches_the_boltzmann_weights_of_lj7() {
    let dir = scratch("boltzmann");
    let c = config(&dir, &["--output_dir", "run", "-map_opt", "kinetics=on"]).unwrap();
    let run = run_with(&c, &dir, None, &CalculatorRegistry::native()).unwrap();
    assert!(!run.interrupted);
    let net = &run.network;
    assert!(
        !net.ts_edges.is_empty(),
        "the test needs a transition state"
    );
    let s = summary(&run.directory);
    assert_eq!(s.get("computed").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(
        s.get("jobs").and_then(JsonValue::as_usize),
        Some(net.jobs.len())
    );
    let times = s.get("times_s").and_then(JsonValue::as_array).unwrap();
    assert_eq!(times.len(), 13);
    assert_eq!(times.last().and_then(JsonValue::as_f64), Some(1.0));
    // Every output time keeps the whole population.
    let states = s.get("states").and_then(JsonValue::as_array).unwrap();
    for k in 0..times.len() {
        let total: f64 = states
            .iter()
            .map(|st| {
                st.get("populations").and_then(JsonValue::as_array).unwrap()[k]
                    .as_f64()
                    .unwrap()
            })
            .sum();
        assert!((total - 1.0).abs() < 1e-8, "time {k}: {total}");
    }
    // At 1 s: the Boltzmann weights of the minima joined to the start, nothing elsewhere. The
    // rate theory is auto: the free energies of the minima, all of whose vibrations are known.
    let start = net.inputs[0].node.unwrap();
    let joined = component(net, start);
    let kt = Units::BOLTZMANN_HARTREE_PER_K * 300.0;
    let g = |id: usize| {
        net.nodes[id]
            .free_energy
            .unwrap_or_else(|| panic!("node {id} has no free energy"))
    };
    let g0 = joined.iter().map(|&id| g(id)).fold(f64::INFINITY, f64::min);
    let z: f64 = joined.iter().map(|&id| (-(g(id) - g0) / kt).exp()).sum();
    let last = last_populations(&s);
    for (&id, &p) in &last {
        let want = if joined.contains(&id) {
            (-(g(id) - g0) / kt).exp() / z
        } else {
            0.0
        };
        assert!(
            (p - want).abs() < 1e-6,
            "node {id}: {p} against the Boltzmann weight {want}"
        );
    }
    // The files of run_kinetics and the section of the report.
    for f in ["populations.csv", "rates.csv", "priority.csv"] {
        assert!(run.directory.join(KINETICS_DIR).join(f).is_file(), "{f}");
    }
    let page = std::fs::read_to_string(run.directory.join("mapper_report.html")).unwrap();
    assert!(
        page.contains("id=\"kinetics\""),
        "the report shows the kinetics"
    );
    assert!(page.contains("Populations against time"));
    let log = std::fs::read_to_string(run.directory.join("mopt.log")).unwrap();
    assert!(log.contains("Kinetics at the end"), "{log}");
}

/// The data of the script of the report of `run_dir`.
fn page_data(run_dir: &Path) -> JsonValue {
    let page = std::fs::read_to_string(run_dir.join("mapper_report.html")).unwrap();
    let start = page
        .find("<script type=\"application/json\" id=\"network-data\">")
        .unwrap();
    let rest = &page[start..];
    let open = rest.find('>').unwrap() + 1;
    let close = rest.find("</script>").unwrap();
    JsonValue::parse(&rest[open..close]).unwrap()
}

/// The populations of the minima shown on the page by node: those shown and the Boltzmann
/// ones beside them (`None` without them).
fn page_populations(data: &JsonValue) -> BTreeMap<usize, (f64, Option<f64>)> {
    let m = data.get("minima").and_then(JsonValue::as_usize).unwrap();
    let ids = data.get("id").and_then(JsonValue::as_array).unwrap();
    let pop = data.get("pop").and_then(JsonValue::as_array).unwrap();
    let boltz = data.get("boltz").and_then(JsonValue::as_array);
    (0..m)
        .map(|i| {
            (
                ids[i].as_usize().unwrap(),
                (
                    pop[i].as_f64().unwrap(),
                    boltz.map(|b| b[i].as_f64().unwrap()),
                ),
            )
        })
        .collect()
}

/// The page shows the populations `want` (by node, 0 for a minimum without one) and they are
/// not the Boltzmann ones beside them.
fn shows_kinetic_populations(run_dir: &Path, want: &BTreeMap<usize, f64>, label: &str) {
    let data = page_data(run_dir);
    let shown = page_populations(&data);
    assert!(shown.len() >= 2, "the test needs two minima: {shown:?}");
    let source = data.get("pop_label").and_then(JsonValue::as_str).unwrap();
    assert!(source.starts_with(label), "{source}");
    let mut apart: f64 = 0.0;
    for (id, (p, b)) in &shown {
        let w = want.get(id).copied().unwrap_or(0.0);
        assert!(
            (p - w).abs() < 2e-6,
            "node {id}: the page {p}, the kinetics {w}"
        );
        apart = apart.max((p - b.unwrap()).abs());
    }
    assert!(
        apart > 0.05,
        "the kinetics after so short a time is far from Boltzmann: {shown:?}"
    );
    let page = std::fs::read_to_string(run_dir.join("mapper_report.html")).unwrap();
    assert!(
        page.contains(&format!("<th>population ({source})</th>")),
        "{source}"
    );
    // The network has free energies, so the page takes their temperature, `temperature_K` of
    // the run (300 K by default; 2.4.0 took the 298.15 K of -report_opt temperature).
    assert!(page.contains("population (Boltzmann, T = 300 K)"));
}

#[test]
fn the_report_shows_the_populations_of_the_kinetics_at_the_end() {
    let dir = scratch("end_populations");
    let c = config(
        &dir,
        &[
            "--output_dir",
            "run",
            "-map_opt",
            "kinetics=on",
            "kinetics_time=1e-14",
        ],
    )
    .unwrap();
    let run = run_with(&c, &dir, None, &CalculatorRegistry::native()).unwrap();
    assert!(!run.network.ts_edges.is_empty());
    let want = last_populations(&summary(&run.directory));
    shows_kinetic_populations(&run.directory, &want, "kinetics (propagate), t = 1e-14 s");
    // Written again from the files alone: the same populations.
    std::fs::remove_file(run.directory.join("mapper_report.html")).unwrap();
    mopt_rs::cli::mapper_report::rewrite(&run.directory, &[]).unwrap();
    shows_kinetic_populations(&run.directory, &want, "kinetics (propagate), t = 1e-14 s");
    // And Boltzmann when asked for.
    mopt_rs::cli::mapper_report::rewrite(&run.directory, &["populations=boltzmann".to_string()])
        .unwrap();
    let data = page_data(&run.directory);
    assert!(data.get("boltz").is_none());
    assert!(data
        .get("pop_label")
        .and_then(JsonValue::as_str)
        .unwrap()
        .starts_with("Boltzmann"));
}

#[test]
fn the_report_shows_the_populations_of_the_rcmc_queue() {
    let dir = scratch("rcmc_populations");
    let c = config(
        &dir,
        &[
            "--output_dir",
            "run",
            "--use_rcmc",
            "-map_opt",
            "kinetics_time=1e-14",
        ],
    )
    .unwrap();
    let run = run_with(&c, &dir, None, &CalculatorRegistry::native()).unwrap();
    assert!(!run.network.ts_edges.is_empty());
    let file = run
        .directory
        .join(mopt_rs::cli::mapper_kinetics::QUEUE_POPULATIONS_FILE);
    let doc = JsonValue::parse(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(doc.get("solver").and_then(JsonValue::as_str), Some("rcmc"));
    let want: BTreeMap<usize, f64> = doc
        .get("states")
        .and_then(JsonValue::as_array)
        .unwrap()
        .iter()
        .map(|s| {
            (
                s.get("node").and_then(JsonValue::as_usize).unwrap(),
                s.get("population").and_then(JsonValue::as_f64).unwrap(),
            )
        })
        .collect();
    shows_kinetic_populations(&run.directory, &want, "RCMC, t = 1e-14 s");
    // The last page has the kinetics of the network it shows, not of the last choice.
    assert_eq!(
        doc.get("jobs").and_then(JsonValue::as_usize),
        Some(run.network.jobs.len())
    );
    assert_eq!(doc.get("at_end").and_then(JsonValue::as_bool), Some(true));
    let page = std::fs::read_to_string(run.directory.join("mapper_report.html")).unwrap();
    assert!(!page.contains("data-stale-kinetics"));
    assert!(page.contains("at the end of the exploration"));
    std::fs::remove_file(run.directory.join("mapper_report.html")).unwrap();
    mopt_rs::cli::mapper_report::rewrite(&run.directory, &[]).unwrap();
    shows_kinetic_populations(&run.directory, &want, "RCMC, t = 1e-14 s");
}

#[test]
fn kinetic_settings_without_a_use_are_refused() {
    let dir = scratch("refused");
    let c = config(&dir, &["-map_opt", "kinetics_time=1e-3"]).unwrap();
    let e = run_with(&c, &dir, None, &CalculatorRegistry::native())
        .err()
        .unwrap();
    assert!(e.to_string().contains("kinetics=on"), "{e}");
    // An unknown solver is refused before anything runs.
    let c = config(&dir, &["-map_opt", "kinetics=on", "kinetics_solver=nope"]).unwrap();
    assert!(run_with(&c, &dir, None, &CalculatorRegistry::native()).is_err());
    assert!(!dir
        .join("mapper_output")
        .join("reaction_network.json")
        .exists());
}

/// The populations at the last time of the summary `s`, and that they add up to 1 at every
/// time.
fn checked_last_populations(s: &JsonValue) -> BTreeMap<usize, f64> {
    let times = s.get("times_s").and_then(JsonValue::as_array).unwrap();
    let states = s.get("states").and_then(JsonValue::as_array).unwrap();
    for k in 0..times.len() {
        let total: f64 = states
            .iter()
            .map(|st| {
                st.get("populations").and_then(JsonValue::as_array).unwrap()[k]
                    .as_f64()
                    .unwrap()
            })
            .sum();
        assert!((total - 1.0).abs() < 1e-8, "time {k}: {total}");
    }
    last_populations(s)
}

/// `kinetics_model` (2.4.0). `egme`, the energy-grained master equation with collisions at the
/// pressure of the run, solved on its grains by RCMC, reaches the equilibrium of the canonical
/// model whose states are counted the same way (`rrkm`); the populations of the grains are
/// those of their minima. `two_grain` with fast cooling is the canonical model.
#[test]
fn the_grained_models_reach_the_equilibrium_of_the_network() {
    let dir = scratch("models");
    let registry = CalculatorRegistry::native();
    let c = config(
        &dir,
        &[
            "--output_dir",
            "egme",
            "-map_opt",
            "kinetics=on",
            "kinetics_model=egme",
            "kinetics_solver=rcmc",
            "kinetics_rate_theory=rrkm",
            "kinetics_collision_model=exponential_down",
            "kinetics_energy_transfer=100",
            "kinetics_bath=3.47:114:39.95",
            "kinetics_lennard_jones=3.40:120",
            "kinetics_egme_grain=25",
            "pressure_Pa=1e5",
        ],
    )
    .unwrap();
    let run = run_with(&c, &dir, None, &registry).unwrap();
    assert!(
        !run.network.ts_edges.is_empty(),
        "the test needs a transition state"
    );
    let s = summary(&run.directory);
    assert_eq!(
        s.get("computed").and_then(JsonValue::as_bool),
        Some(true),
        "{:?}",
        s.get("reason")
    );
    let settings = s.get("settings").unwrap();
    assert_eq!(
        settings.get("model").and_then(JsonValue::as_str),
        Some("egme")
    );
    assert_eq!(
        settings.get("pressure_Pa").and_then(JsonValue::as_f64),
        Some(1e5)
    );
    let grained = checked_last_populations(&s);
    // The canonical model with rrkm on the same network.
    let canonical: BTreeMap<String, String> = [
        ("rate_theory", "rrkm"),
        ("solver", "propagate"),
        ("pressure", "1e5"),
    ]
    .iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect();
    let end = mopt_rs::cli::mapper_kinetics::EndKinetics::new(&canonical, 300.0).unwrap();
    let thermal = last_populations(&end.run(&run.directory, &run.network).unwrap());
    assert_eq!(
        grained.keys().collect::<Vec<_>>(),
        thermal.keys().collect::<Vec<_>>()
    );
    // The grains add up to the canonical sums of rrkm; on this network the populations at 1 s
    // agree to 5e-5 (2.4.0).
    for (id, p) in &grained {
        assert!(
            (p - thermal[id]).abs() < 2e-4,
            "node {id}: {p} on the grains, {} canonical",
            thermal[id]
        );
    }
    // two_grain with a cooling much faster than the reactions: the canonical model of auto.
    let c = config(
        &dir,
        &[
            "--output_dir",
            "hot",
            "-map_opt",
            "kinetics=on",
            "kinetics_model=two_grain",
            "kinetics_cooling_rate=1e15",
        ],
    )
    .unwrap();
    let run = run_with(&c, &dir, None, &registry).unwrap();
    let s = summary(&run.directory);
    assert_eq!(
        s.get("settings")
            .and_then(|x| x.get("model"))
            .and_then(JsonValue::as_str),
        Some("two_grain")
    );
    let hot = checked_last_populations(&s);
    let plain: BTreeMap<String, String> = BTreeMap::new();
    let end = mopt_rs::cli::mapper_kinetics::EndKinetics::new(&plain, 300.0).unwrap();
    let thermal = last_populations(&end.run(&run.directory, &run.network).unwrap());
    for (id, p) in &hot {
        assert!(
            (p - thermal[id]).abs() < 1e-6,
            "node {id}: {p} against {}",
            thermal[id]
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// What `kinetics_model` needs is refused before anything runs, with the setting to add.
#[test]
fn the_grained_models_say_what_they_need() {
    let dir = scratch("models_refused");
    let registry = CalculatorRegistry::native();
    for (extra, says) in [
        (
            vec!["kinetics_model=mass_action"],
            "canonical, egme, two_grain",
        ),
        (vec!["kinetics_model=egme"], "kinetics_energy_transfer"),
        (
            vec!["kinetics_model=egme", "kinetics_collision_model=strong"],
            "kinetics_collision_frequency",
        ),
        (
            vec![
                "kinetics_model=egme",
                "kinetics_collision_model=strong",
                "kinetics_bath=3.47:114:39.95",
            ],
            "kinetics_lennard_jones",
        ),
        (vec!["kinetics_model=two_grain"], "kinetics_cooling_rate"),
        (
            vec!["kinetics_cooling_rate=1e12"],
            "kinetics_model=two_grain",
        ),
        (vec!["kinetics_energy_transfer=200"], "kinetics_model=egme"),
        (
            vec![
                "kinetics_model=two_grain",
                "kinetics_cooling_rate=1e12",
                "kinetics_solver=legacy_rcmc",
            ],
            "legacy_rcmc",
        ),
    ] {
        let mut args = vec!["-map_opt", "kinetics=on"];
        args.extend(extra.iter().copied());
        let c = config(&dir, &args).unwrap();
        let e = run_with(&c, &dir, None, &registry)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains(says), "{extra:?}: {e}");
    }
    assert!(!dir
        .join("mapper_output")
        .join("reaction_network.json")
        .exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// `lj` that writes the file `stop` at its evaluation `at` (counted from 0).
struct StopAt {
    count: Arc<AtomicUsize>,
    at: usize,
    stop: PathBuf,
}

impl Calculator for StopAt {
    fn name(&self) -> &str {
        "lj"
    }

    fn evaluate(&self, sys: &MolecularSystem, req: &EvalRequest) -> MoptResult<EvalOutput> {
        if self.count.fetch_add(1, Ordering::SeqCst) == self.at {
            std::fs::write(&self.stop, "").unwrap();
        }
        LennardJones.evaluate(sys, req)
    }
}

#[test]
fn an_interrupted_run_has_its_kinetics_after_the_restart() {
    let dir = scratch("restart");
    let native = CalculatorRegistry::native();
    let whole = run_with(
        &config(&dir, &["--output_dir", "whole", "-map_opt", "kinetics=on"]).unwrap(),
        &dir,
        None,
        &native,
    )
    .unwrap();
    let reference = last_populations(&summary(&whole.directory));
    // Stopped at several points of the run: no kinetics then, the same kinetics after the
    // restart.
    for at in [40, 260, 700] {
        let name = format!("stopped_{at}");
        let run_dir = dir.join(&name);
        let mut stopping = CalculatorRegistry::native();
        let count = Arc::new(AtomicUsize::new(0));
        let (c, stop) = (Arc::clone(&count), run_dir.join("STOP"));
        stopping.register("lj", move |_| {
            Ok(Box::new(StopAt {
                count: Arc::clone(&c),
                at,
                stop: stop.clone(),
            }) as Box<dyn Calculator>)
        });
        let stopped = run_with(
            &config(&dir, &["--output_dir", &name, "-map_opt", "kinetics=on"]).unwrap(),
            &dir,
            None,
            &stopping,
        )
        .unwrap();
        assert!(stopped.interrupted, "{at}: {:?}", stopped.reason);
        assert!(
            !run_dir.join(KINETICS_DIR).join(SUMMARY_FILE).exists(),
            "{at}: an interrupted run has no kinetics"
        );
        let settings = read_settings(&run_dir.join("settings.json"), RUN_MAPPER).unwrap();
        let again = MapperConfig::from_args(&settings, Some(&run_dir)).unwrap();
        let done = run_with(&again, &dir, None, &native).unwrap();
        assert!(!done.interrupted);
        let got = last_populations(&summary(&run_dir));
        assert_eq!(
            got.keys().collect::<Vec<_>>(),
            reference.keys().collect::<Vec<_>>(),
            "{at}"
        );
        for (id, p) in &got {
            assert!((p - reference[id]).abs() < 1e-9, "{at}: node {id}");
        }
    }
}

/// Several combinations of conditions (the lists of the kinetics, rotated over the jobs): the
/// kinetics at the end is computed for every one, the first in kinetics/, the second in
/// kinetics/condition_2/, and the report has the yields of both side by side and a choice.
#[test]
fn the_kinetics_at_the_end_has_every_combination_of_conditions() {
    let dir = scratch("end_conditions");
    let c = config(
        &dir,
        &[
            "--output_dir",
            "run",
            "-map_opt",
            "kinetics=on",
            "kinetics_temperature=20;40",
            "kinetics_time=1e-12;1e-10",
        ],
    )
    .unwrap();
    let run = run_with(&c, &dir, None, &CalculatorRegistry::native()).unwrap();
    let s = summary(&run.directory);
    let conditions = s.get("conditions").and_then(JsonValue::as_array).unwrap();
    assert_eq!(conditions.len(), 2);
    let temperature = |c: &JsonValue| {
        c.get("settings")
            .and_then(|s| s.get("temperature_K"))
            .and_then(JsonValue::as_f64)
    };
    assert_eq!(
        (temperature(&conditions[0]), temperature(&conditions[1])),
        (Some(20.0), Some(40.0))
    );
    // The first combination is the summary itself, as with one.
    assert_eq!(temperature(&s), Some(20.0));
    let second = run.directory.join("kinetics").join("condition_2");
    for f in ["kinetics_summary.json", "populations.csv"] {
        assert!(second.join(f).is_file(), "{f}");
    }
    let page = std::fs::read_to_string(run.directory.join("mapper_report.html")).unwrap();
    assert!(page.contains("<h3>Yields by conditions</h3>"));
    assert_eq!(page.matches("data-kin-condition=").count(), 2);
    assert!(
        page.contains("<option value=\"1\">2 · 40 K, 1e-10 s,"),
        "the choice of the second"
    );
}
