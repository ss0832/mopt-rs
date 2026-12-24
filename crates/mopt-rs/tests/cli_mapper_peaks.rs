//! How far `run_mapper` searches transition states (`-map_opt ts_searches=all|none|unless_fast`):
//! - `none`: the exploration goes on from the minima its paths lead to, and the maxima of the
//!   paths stand for the transition states (path peaks with an upper bound of the energy); a
//!   later `-remap` of the network searches the transition states from them;
//! - `unless_fast`: the transition state of a step whose barriers, by the highest point of its
//!   path, are low enough for a given rate constant is not searched.
//!
//! The Muller-Brown surface (`mb2d`) between its two lowest minima A (-0.558, 1.442) and B
//! (0.623, 0.028): one path over two saddle points with the minimum C between them, the first
//! step slow and the second fast at 1000 K; and HCN with GFN0-xTB for a molecule.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use mopt_rs::cli::mapper::{run_with, MapperConfig, MapperRun};
use mopt_rs::cli::option::parser;
use mopt_rs::cli::spec::RUN_MAPPER;
use mopt_rs::domain::Units;
use mopt_rs::error::MoptResult;
use mopt_rs::pes::native::muller_brown::{MB_MINIMA, MB_SADDLES};
use mopt_rs::pes::registry::CalculatorRegistry;
use mopt_rs::workflow::mapper::store::read_network;
use mopt_rs::workflow::mapper::{Network, Node, NodeKind, StandsFor};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_mapper_peaks_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn configure(dir: &Path, given: &[String], cfg: &str, out: &str, extra: &[&str]) -> MapperConfig {
    try_configure(dir, given, cfg, out, extra).unwrap()
}

fn try_configure(
    dir: &Path,
    given: &[String],
    cfg: &str,
    out: &str,
    extra: &[&str],
) -> MoptResult<MapperConfig> {
    let file = dir.join("config.json");
    // The temperature is a key of MultiOptPy and stands in the file of the settings.
    let (temperature, extra): (Vec<&str>, Vec<&str>) =
        extra.iter().partition(|e| e.starts_with("temperature_K="));
    let cfg = match temperature.first().and_then(|t| t.split_once('=')) {
        Some((key, value)) => cfg.replace(
            "\"mapper_settings\": {",
            &format!("\"mapper_settings\": {{\"{key}\": {value}, "),
        ),
        None => cfg.to_string(),
    };
    std::fs::write(&file, cfg).unwrap();
    let mut args = given.to_vec();
    args.extend(["-cfg", &file.display().to_string(), "--output_dir", out].map(str::to_string));
    if !extra.is_empty() {
        args.push("-map_opt".to_string());
    }
    args.extend(extra.iter().map(|s| (*s).to_string()));
    let parsed = parser("run_mapper", RUN_MAPPER).parse(args)?;
    MapperConfig::from_args(&parsed, None)
}

fn run(dir: &Path, c: &MapperConfig) -> MapperRun {
    run_with(c, dir, None, &CalculatorRegistry::native()).unwrap()
}

const MB: &str = r#"{
  "mapper_settings": {"method": "gsm", "rng_seed": 1, "max_iterations": 6},
  "step1_settings": {"othersoft": "mb2d", "NSTEP": 300},
  "step2_settings": {}, "step3_settings": {"tight_convergence_criteria": true, "calc_exact_hess": 1, "NSTEP": 300},
  "step4_settings": {
    "tight_convergence_criteria": true,
    "NSTEP": 300,
    "intrinsic_reaction_coordinates": ["0.05", "400", "lqa"]
  }
}"#;

/// The two lowest minima of the surface as inputs.
fn mb_inputs(dir: &Path) -> Vec<String> {
    [("a", MB_MINIMA[0]), ("b", MB_MINIMA[1])]
        .iter()
        .map(|(name, [x, y])| {
            let file = dir.join(format!("{name}.txt"));
            std::fs::write(&file, format!("x {x}\ny {y}\n")).unwrap();
            file.display().to_string()
        })
        .collect()
}

fn near(node: &Node, p: [f64; 2]) -> bool {
    let x = node.system.flat();
    (x[0] - p[0]).hypot(x[1] - p[1]) < 1e-2
}

fn story(net: &Network) -> String {
    let nodes = net
        .nodes
        .iter()
        .map(|n| format!("{} {:.6}", n.label(), n.energy));
    let peaks = net.path_peaks.iter().map(|p| {
        format!(
            "PP{} {:.6} ends {:?} bound {:?}",
            p.id,
            p.energy,
            p.ends,
            p.bound.as_ref().map(|b| (b.reason, b.energy))
        )
    });
    let warnings = net
        .warnings
        .iter()
        .map(|w| format!("warning: {}", w.message));
    nodes
        .chain(peaks)
        .chain(warnings)
        .chain([format!("{:?}", net.evaluations)])
        .collect::<Vec<_>>()
        .join("\n")
}

/// The energy of the saddle point of the surface that the job of `net` has at `p`.
fn saddle_energy(net: &Network, p: [f64; 2]) -> f64 {
    net.of_kind(&NodeKind::TransitionState)
        .find(|n| near(n, p))
        .unwrap_or_else(|| panic!("no saddle point at {p:?}\n{}", story(net)))
        .energy
}

/// Whether the path peaks that stand for transition states join all minima, with the edges.
fn joined(net: &Network) -> bool {
    let whole = net.with_bounds().unwrap();
    let mut reached = vec![0];
    let mut k = 0;
    while k < reached.len() {
        for e in &whole.ts_edges {
            for (a, b) in [(e.ends[0], e.ends[1]), (e.ends[1], e.ends[0])] {
                if a == reached[k] && !reached.contains(&b) {
                    reached.push(b);
                }
            }
        }
        k += 1;
    }
    net.minima().all(|n| reached.contains(&n.id))
}

#[test]
fn the_exploration_stops_at_the_paths_and_a_remap_finds_the_transition_states() {
    let dir = scratch("none");
    let inputs = mb_inputs(&dir);
    let all = run(
        &dir,
        &configure(&dir, &inputs, MB, "all", &["ts_searches=all"]),
    );
    let none = run(
        &dir,
        &configure(&dir, &inputs, MB, "none", &["ts_searches=none"]),
    );
    let (a, n) = (&all.network, &none.network);
    eprintln!("all\n{}\nnone\n{}", story(a), story(n));
    // The same minima, without a search of a transition state.
    for p in MB_MINIMA {
        assert!(a.minima().any(|m| near(m, p)), "{p:?}\n{}", story(a));
        assert!(n.minima().any(|m| near(m, p)), "{p:?}\n{}", story(n));
    }
    assert_eq!(n.of_kind(&NodeKind::TransitionState).count(), 0);
    assert!(n.ts_edges.is_empty());
    assert!(n.evaluations.gradients < a.evaluations.gradients);
    // A path peak per saddle point, its energy an upper bound of that of the saddle point.
    let bounds: Vec<f64> = n
        .path_peaks
        .iter()
        .filter_map(|p| p.bound.as_ref())
        .map(|b| {
            assert_eq!(b.reason, StandsFor::NotSearched);
            b.energy
        })
        .collect();
    for p in MB_SADDLES {
        let e = saddle_energy(a, p);
        assert!(
            bounds.iter().any(|b| *b > e - 1e-6 && b - e < 5e-3),
            "{e} {bounds:?}\n{}",
            story(n)
        );
    }
    assert!(joined(n), "{}", story(n));
    // The network file has them, and the page and the table name them.
    let (back, _) = read_network(&none.directory).unwrap().unwrap();
    assert_eq!(back.path_peaks.len(), n.path_peaks.len());
    for (x, y) in back.path_peaks.iter().zip(&n.path_peaks) {
        let (x, y) = (x.bound.as_ref().unwrap(), y.bound.as_ref().unwrap());
        assert_eq!(x.reason, y.reason);
        assert!((x.energy - y.energy).abs() < 1e-12);
        for (s, t) in x.sides.iter().zip(&y.sides) {
            assert_eq!(s.energies.len(), t.energies.len());
        }
    }
    let table = std::fs::read_to_string(none.directory.join("path_peaks.csv")).unwrap();
    assert!(table.contains("stands_for_ts,upper_energy_hartree"));
    let page = std::fs::read_to_string(none.directory.join("mapper_report.html")).unwrap();
    assert!(page.contains("not searched"));
    // (Its script as well: their own names, not those of transition states.)
    assert!(page.contains("\"pp\":["));

    // Again from the first network: the transition states from the saved paths, by the chain
    // from the path (the default) and by the peak alone.
    for (out, how) in [("again", None), ("peak", Some("method_path=none"))] {
        let first = ["-remap".to_string(), none.directory.display().to_string()];
        let mut extra = vec!["ts_searches=all"];
        extra.extend(how);
        let again = run(&dir, &configure(&dir, &first, MB, out, &extra));
        let net = &again.network;
        eprintln!("{out}\n{}", story(net));
        for p in MB_SADDLES {
            let e = saddle_energy(net, p);
            assert!((e - saddle_energy(a, p)).abs() < 1e-8);
        }
        assert_eq!(net.minima().count(), 3, "{}", story(net));
        assert!(net.path_peaks.iter().all(|p| p.bound.is_none()));
        let rows = std::fs::read_to_string(again.directory.join("remap.csv")).unwrap();
        assert!(rows.contains("path peak"), "{rows}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_step_shown_to_be_fast_is_not_searched_and_the_slow_one_is() {
    let dir = scratch("fast");
    let inputs = mb_inputs(&dir);
    let at = "temperature_K=1000";
    let all = run(&dir, &configure(&dir, &inputs, MB, "all", &[]));
    let fast = run(
        &dir,
        &configure(&dir, &inputs, MB, "fast", &["ts_searches=unless_fast", at]),
    );
    let (a, f) = (&all.network, &fast.network);
    eprintln!("all\n{}\nunless_fast\n{}", story(a), story(f));
    // A to C is slow: its saddle point is the same as without the setting. C to B is fast: it
    // is not searched, and its path peak joins the two minima.
    assert!((saddle_energy(f, MB_SADDLES[0]) - saddle_energy(a, MB_SADDLES[0])).abs() < 1e-8);
    assert!(!f
        .of_kind(&NodeKind::TransitionState)
        .any(|n| near(n, MB_SADDLES[1])));
    let standing: Vec<_> = f
        .path_peaks
        .iter()
        .filter_map(|p| Some((p, p.bound.as_ref()?)))
        .collect();
    assert!(!standing.is_empty(), "{}", story(f));
    let e = saddle_energy(a, MB_SADDLES[1]);
    for (_, b) in &standing {
        assert_eq!(b.reason, StandsFor::FastStep);
        assert!(b.energy > e - 1e-6 && b.energy - e < 5e-3, "{}", b.energy);
    }
    assert!(joined(f), "{}", story(f));
    assert!(f.evaluations.gradients < a.evaluations.gradients);
    // At 298 K no step of this surface is as fast: the network is that without the setting.
    let cold = run(
        &dir,
        &configure(
            &dir,
            &inputs,
            MB,
            "cold",
            &["ts_searches=unless_fast", "temperature_K=100"],
        ),
    );
    assert!(cold.network.path_peaks.iter().all(|p| p.bound.is_none()));
    assert_eq!(cold.network.ts_edges.len(), a.ts_edges.len());
    let _ = std::fs::remove_dir_all(&dir);
}

const HCN: &str = r#"{
  "mapper_settings": {"method": "gsm", "rng_seed": 1, "max_iterations": 1},
  "step1_settings": {"othersoft": "gfn0xtb", "NSTEP": 300},
  "step2_settings": {}, "step3_settings": {"calc_exact_hess": 1, "NSTEP": 150},
  "step4_settings": {"NSTEP": 300, "intrinsic_reaction_coordinates": ["0.1", "300", "lqa"]}
}"#;

#[test]
fn a_molecule_is_explored_by_its_paths_with_kinetics_and_a_page() {
    let dir = scratch("hcn");
    let given = [
        ("hcn", "H 0 0 -1.07\nC 0 0 0\nN 0 0 1.15"),
        ("hnc", "H 0 0.1 2.15\nC 0 0 0\nN 0 0 1.15"),
    ]
    .map(|(name, atoms)| {
        let file = dir.join(format!("{name}.xyz"));
        std::fs::write(&file, format!("3\n0 1\n{atoms}\n")).unwrap();
        file.display().to_string()
    });
    let all = run(&dir, &configure(&dir, &given, HCN, "all", &["kinetics=on"]));
    let none = run(
        &dir,
        &configure(
            &dir,
            &given,
            HCN,
            "none",
            &["ts_searches=none", "kinetics=on"],
        ),
    );
    let (a, n) = (&all.network, &none.network);
    eprintln!("all\n{}\nnone\n{}", story(a), story(n));
    assert_eq!(a.minima().count(), 2, "{}", story(a));
    assert_eq!(n.minima().count(), 2, "{}", story(n));
    let ts = a.of_kind(&NodeKind::TransitionState).next().unwrap().energy;
    let bound = n.path_peaks[0].bound.as_ref().unwrap();
    let above = (bound.energy - ts) * Units::HARTREE_TO_KJ_MOL;
    assert!((-0.1..60.0).contains(&above), "{above} kJ/mol");
    // The kinetics take the bound for the barrier, and say so.
    let log = std::fs::read_to_string(none.directory.join("mopt.log")).unwrap();
    assert!(log.contains("upper bound"), "{log}");
    // Hot, both barriers of about 200 kJ/mol are fast.
    let hot = run(
        &dir,
        &configure(
            &dir,
            &given,
            HCN,
            "hot",
            &["ts_searches=unless_fast", "temperature_K=2500"],
        ),
    );
    eprintln!("hot\n{}", story(&hot.network));
    assert_eq!(hot.network.path_peaks.len(), 1);
    assert!(hot.network.ts_edges.is_empty());
    let first = ["-remap".to_string(), none.directory.display().to_string()];
    let again = run(
        &dir,
        &configure(&dir, &first, HCN, "again", &["ts_searches=all"]),
    );
    eprintln!("again\n{}", story(&again.network));
    let found = again
        .network
        .of_kind(&NodeKind::TransitionState)
        .next()
        .unwrap()
        .energy;
    assert!((found - ts).abs() < 1e-6, "{found} {ts}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_settings_are_checked() {
    let dir = scratch("settings");
    let inputs = mb_inputs(&dir);
    for (extra, why) in [
        (&["ts_searches=some"][..], "ts_searches=some"),
        (&["fast_rate=1e8"], "ts_searches=unless_fast"),
        (&["ts_searches=unless_fast", "fast_rate=-1"], "above 0"),
        (
            &[
                "ts_searches=unless_fast",
                "temperature_K=50",
                "fast_rate=1e12",
            ],
            "largest barrier",
        ),
        (&["ts_searches=none", "method=addf"], "addf"),
        (&["ts_searches=none", "upward=on"], "upward"),
    ] {
        let e = match try_configure(&dir, &inputs, MB, "x", extra)
            .and_then(|c| run_with(&c, &dir, None, &CalculatorRegistry::native()))
        {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{extra:?} ran"),
        };
        assert!(e.contains(why), "{extra:?}: {e}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
