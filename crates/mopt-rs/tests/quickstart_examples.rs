//! The examples of `docs/source/quickstart.md` that run in seconds, run from the files of
//! `examples/quickstart/` as the page gives them: the surfaces of two variables (`run_mapper`
//! with ADDF on the Muller-Brown surface and the six-hump camel function, `run_autots` on LEPS
//! with a harmonic oscillator), the singlet and triplet network of HNO (built-in g-xTB), the bond
//! dissociation energies of ethanol and O2, a structure from SMILES edited by `moledit`, and the
//! extended pushes of `run_mapper` on ammonia and ethane (experimental), and `run_biasopt`
//! with differentiable descriptors (the cyclohexane chair and benzene, g-xTB).
//! The numbers checked are those the page states, with room for the differences between builds.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use mopt_rs::cli::autots::{self, AutotsConfig};
use mopt_rs::cli::bde::{self, BdeConfig};
use mopt_rs::cli::mapper::{self, MapperConfig};
use mopt_rs::cli::option::parser;
use mopt_rs::cli::spec::{RUN_AUTOTS, RUN_BDE, RUN_MAPPER};
use mopt_rs::domain::Units;
use mopt_rs::pes::registry::CalculatorRegistry;
use mopt_rs::workflow::mapper::{Network, NodeKind};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_quickstart_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A file of `examples/quickstart/`.
fn example(path: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/quickstart")
        .join(path)
        .display()
        .to_string()
}

fn map(dir: &Path, inputs: &[&str], settings: &str) -> Network {
    let mut args: Vec<String> = inputs.iter().map(|i| example(i)).collect();
    args.extend(["-cfg".to_string(), example(settings)]);
    let parsed = parser("run_mapper", RUN_MAPPER).parse(args).unwrap();
    let config = MapperConfig::from_args(&parsed, None).unwrap();
    mapper::run_with(&config, dir, None, &CalculatorRegistry::native())
        .unwrap()
        .network
}

fn energies(net: &Network, kind: NodeKind) -> Vec<f64> {
    let mut e: Vec<f64> = net
        .nodes
        .iter()
        .filter(|n| n.kind == kind)
        .map(|n| n.energy)
        .collect();
    e.sort_by(f64::total_cmp);
    e
}

/// Whether every value of `want` is in `found` within `tolerance`.
fn all_found(found: &[f64], want: &[f64], tolerance: f64) -> bool {
    want.iter()
        .all(|w| found.iter().any(|f| (f - w).abs() < tolerance))
}

/// `run_mapper` with ADDF on the Muller-Brown surface: its three minima and two saddle points
/// (values of `mb2d`, energy scale 1e-3).
#[test]
fn the_muller_brown_network_has_every_minimum_and_saddle_point() {
    let dir = scratch("mb2d");
    let net = map(
        &dir,
        &["model_surfaces/mb2d_start.txt"],
        "model_surfaces/config_mapper_mb2d.json",
    );
    let minima = energies(&net, NodeKind::Minimum);
    let saddles = energies(&net, NodeKind::TransitionState);
    assert_eq!(minima.len(), 3, "{minima:?}");
    assert!(
        all_found(&minima, &[-0.146700, -0.108167, -0.080768], 1e-5),
        "{minima:?}"
    );
    assert_eq!(saddles.len(), 2, "{saddles:?}");
    assert!(
        all_found(&saddles, &[-0.072249, -0.040665], 1e-5),
        "{saddles:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `run_mapper` with ADDF on the six-hump camel function: its six minima and seven saddle
/// points.
#[test]
fn the_six_hump_camel_network_has_six_minima_and_seven_saddle_points() {
    let dir = scratch("camel");
    let net = map(
        &dir,
        &["model_surfaces/six_hump_camel_start.txt"],
        "model_surfaces/config_mapper_six_hump_camel.json",
    );
    let minima = energies(&net, NodeKind::Minimum);
    assert_eq!(minima.len(), 6, "{minima:?}");
    assert!(
        all_found(&minima, &[-1.031628, -0.215464, 2.104250], 1e-5),
        "{minima:?}"
    );
    assert_eq!(energies(&net, NodeKind::TransitionState).len(), 7);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `run_autots` between the two minima of `leps_ho`: the saddle point (-0.875225) and its IRC
/// to both minima.
#[test]
fn autots_on_leps_with_an_oscillator_finds_its_saddle_point() {
    let dir = scratch("leps_ho");
    let args = [
        example("model_surfaces/leps_ho_ends.txt"),
        "-cfg".to_string(),
        example("model_surfaces/config_autots_leps_ho.json"),
        "--run_step4".to_string(),
    ];
    let parsed = parser("run_autots", RUN_AUTOTS).parse(&args).unwrap();
    let config = AutotsConfig::from_args(&parsed).unwrap();
    let result = autots::run_with(&config, &dir, None, &CalculatorRegistry::native()).unwrap();
    let ts: Vec<_> = result
        .transition_states
        .iter()
        .filter(|t| t.converged && t.imaginary_modes == Some(1))
        .collect();
    assert!(
        ts.iter()
            .any(|t| (t.energy + 0.875_225).abs() < 1e-5 && t.ends.len() == 2),
        "{:?}",
        result
            .transition_states
            .iter()
            .map(|t| (t.energy, t.converged, t.ends.len()))
            .collect::<Vec<_>>()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// HNO in its singlet and triplet (built-in g-xTB): HNO and NOH in both states, transition
/// states, and the two crossing points, near the energies of the page (kcal/mol above singlet
/// HNO: triplet HNO 19.3, triplet NOH 28.9, singlet NOH 39.9; crossing points 25.6 and 48.2).
#[test]
fn the_hno_network_has_both_states_and_their_crossing_points() {
    let dir = scratch("hno");
    let net = map(
        &dir,
        &["mapper_states/hno.xyz"],
        "mapper_states/config_mapper_hno_states_gxtb.json",
    );
    let minima: Vec<_> = net
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Minimum)
        .collect();
    let lowest = minima
        .iter()
        .map(|n| n.energy)
        .fold(f64::INFINITY, f64::min);
    let above = |e: f64| (e - lowest) * Units::HARTREE_TO_KCAL_MOL;
    let minima_kcal: Vec<(u32, f64)> = minima
        .iter()
        .map(|n| (n.state.multiplicity, above(n.energy)))
        .collect();
    for (m, e) in [(3, 19.3), (3, 28.9), (1, 39.9)] {
        assert!(
            minima_kcal
                .iter()
                .any(|&(mm, ee)| mm == m && (ee - e).abs() < 1.0),
            "multiplicity {m} at {e}: {minima_kcal:?}"
        );
    }
    let crossings: Vec<f64> = net
        .crossing_edges
        .iter()
        .map(|c| above(net.nodes[c.crossing].energy))
        .collect();
    assert!(all_found(&crossings, &[25.6, 48.2], 1.0), "{crossings:?}");
    assert!(energies(&net, NodeKind::TransitionState).len() >= 2);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `run_mapper` with `extended_pushes` alone (no pair of atoms in the window of the pairs, built-in
/// g-xTB): one transition state that leads back to the minimum, at the energy and the imaginary
/// wavenumber of the page.
fn extended_push(name: &str, input: &str, pushes: &str, kj_mol: f64, wavenumber: f64) {
    let dir = scratch(name);
    let args = [
        example(input),
        "-cfg".to_string(),
        example("extended_afir/config_mapper_extended_gxtb.json"),
        "-map_opt".to_string(),
        format!("extended_pushes={pushes}"),
    ];
    let parsed = parser("run_mapper", RUN_MAPPER).parse(args).unwrap();
    let config = MapperConfig::from_args(&parsed, None).unwrap();
    let net = mapper::run_with(&config, &dir, None, &CalculatorRegistry::native())
        .unwrap()
        .network;
    let minima = energies(&net, NodeKind::Minimum);
    let saddles = energies(&net, NodeKind::TransitionState);
    assert_eq!(minima.len(), 1, "{minima:?}");
    assert_eq!(saddles.len(), 1, "{saddles:?}");
    let barrier = (saddles[0] - minima[0]) * Units::HARTREE_TO_KJ_MOL;
    assert!((barrier - kj_mol).abs() < 0.5, "{barrier} kJ/mol");
    let edge = &net.ts_edges[0];
    assert_eq!(edge.ends[0], edge.ends[1]);
    let imaginary = edge.imaginary_wavenumber.unwrap();
    assert!((imaginary - wavenumber).abs() < 10.0, "{imaginary} cm-1");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The inversion of ammonia: planar, 26.2 kJ/mol, -998.8 cm-1.
#[test]
fn the_push_of_ammonia_through_its_plane_finds_the_inversion() {
    extended_push(
        "eafir_nh3",
        "extended_afir/ammonia.xyz",
        "oop",
        26.24,
        -998.8,
    );
}

/// The torsion of ethane: eclipsed, 14.6 kJ/mol, -338.1 cm-1.
#[test]
fn the_turn_of_ethane_finds_its_eclipsed_transition_state() {
    extended_push(
        "eafir_c2h6",
        "extended_afir/ethane.xyz",
        "dihedral",
        14.63,
        -338.1,
    );
}

fn bde_run(dir: &Path, input: &Path, extra: &[&str]) -> bde::BdeResult {
    let mut args = vec![input.display().to_string()];
    args.extend(extra.iter().map(|s| s.to_string()));
    let parsed = parser("run_bde", RUN_BDE).parse(args).unwrap();
    let config = BdeConfig::from_args(&parsed).unwrap();
    bde::run_with(&config, dir, None, &CalculatorRegistry::native()).unwrap()
}

/// `run_bde` of ethanol (built-in g-xTB): the eight bonds as five lines, the O-H bond near the
/// page's 105.5 kcal/mol (dH, 298.15 K), and every species a minimum.
#[test]
fn run_bde_gives_the_bonds_of_ethanol() {
    let dir = scratch("bde_ethanol");
    let input = dir.join("ethanol.xyz");
    std::fs::write(
        &input,
        "9\n0 1\nC -1.168 -0.400 0.000\nC 0.214 0.230 0.000\nO 1.204 -0.795 0.000\n\
         H -1.938 0.375 0.000\nH -1.300 -1.032 0.882\nH -1.300 -1.032 -0.882\n\
         H 0.346 0.865 0.880\nH 0.346 0.865 -0.880\nH 2.069 -0.373 0.000\n",
    )
    .unwrap();
    let r = bde_run(&dir, &input, &["-os", "gxtb"]);
    assert_eq!(r.bonds.len(), 5, "{:?}", r.notes);
    assert_eq!(r.bonds.iter().map(|l| l.bonds.len()).sum::<usize>(), 8);
    let oh = r.bonds.iter().find(|l| l.bonds[0] == [2, 8]).unwrap();
    let dh = oh.values[2] * Units::HARTREE_TO_KCAL_MOL;
    assert!((dh - 105.5).abs() < 1.5, "O-H {dh}");
    assert!(r.species.iter().all(|s| s.imaginary == 0), "{:?}", r.notes);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `run_bde -fragment_spin ground` of triplet O2: two triplet O atoms, dH near 116.3 kcal/mol
/// (the lowest spin gives singlet atoms and about 235).
#[test]
fn run_bde_takes_the_triplet_oxygen_atoms_of_o2() {
    let dir = scratch("bde_o2");
    let input = dir.join("o2.xyz");
    std::fs::write(&input, "2\n0 3\nO 0 0 0\nO 0 0 1.21\n").unwrap();
    let r = bde_run(&dir, &input, &["-os", "gxtb", "-fragment_spin", "ground"]);
    let line = &r.bonds[0];
    let atom = &r.species[line.fragments[0]];
    assert_eq!(atom.multiplicity, 3);
    let dh = line.values[2] * Units::HARTREE_TO_KCAL_MOL;
    assert!((dh - 116.3).abs() < 1.5, "{dh}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `moledit smiles` and `moledit edit replace`: ethanol from its SMILES, and its hydroxyl
/// hydrogen (atom 9) replaced by a methyl group, methoxyethane: 12 atoms, the oxygen bonded to
/// two carbons.
#[test]
fn moledit_builds_ethanol_and_makes_methoxyethane_of_it() {
    let dir = scratch("moledit");
    let ethanol = dir.join("ethanol.xyz");
    let ether = dir.join("methoxyethane.xyz");
    let run = |args: &[&str]| {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        mopt_rs::cli::run_command("moledit", &args)
    };
    assert_eq!(
        run(&["smiles", "CCO", "-o", &ethanol.display().to_string()]),
        0
    );
    assert_eq!(
        run(&[
            "edit",
            "replace",
            &ethanol.display().to_string(),
            "--target",
            "9",
            "--fragment",
            "methyl",
            "-o",
            &ether.display().to_string(),
        ]),
        0
    );
    let text = std::fs::read_to_string(&ether).unwrap();
    let atoms: Vec<(String, [f64; 3])> = text
        .lines()
        .skip(2)
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (
                f[0].to_string(),
                [f[1], f[2], f[3]].map(|v| v.parse::<f64>().unwrap()),
            )
        })
        .collect();
    assert_eq!(atoms.len(), 12);
    let (_, o) = atoms.iter().find(|(e, _)| e == "O").unwrap();
    let carbons = atoms
        .iter()
        .filter(|(e, p)| {
            e == "C"
                && ((p[0] - o[0]).powi(2) + (p[1] - o[1]).powi(2) + (p[2] - o[2]).powi(2)).sqrt()
                    < 1.6
        })
        .count();
    assert_eq!(carbons, 2);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The quantities of `biasopt_quantities.csv` in `dir`: name to (value, first derivative).
fn biasopt_quantities(dir: &Path) -> std::collections::BTreeMap<String, (f64, f64)> {
    let text = std::fs::read_to_string(dir.join("biasopt_quantities.csv")).unwrap();
    text.lines()
        .skip(1)
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            (
                f[0].to_string(),
                (f[1].parse().unwrap(), f[2].parse().unwrap()),
            )
        })
        .collect()
}

/// `run_biasopt` with differentiable descriptors (`biasopt_descriptors/`, built-in g-xTB): the
/// stage `evaluate` of both models gives the numbers of the page: the chair at k = 0.002 with
/// theta 175.70 degrees and d theta / dk -2071 degrees, benzene at a = 0.001 with HOMA 0.99697
/// and d HOMA / da -2.29.
#[test]
fn run_biasopt_evaluates_the_descriptor_models() {
    let dir = scratch("biasopt_descriptors");
    let run = |settings: &str, out: &str| {
        let args: Vec<String> = [
            example(&format!("biasopt_descriptors/{settings}")),
            "--stage".to_string(),
            "evaluate".to_string(),
            "-o".to_string(),
            dir.join(out).display().to_string(),
        ]
        .to_vec();
        assert_eq!(
            mopt_rs::cli::run_command("run_biasopt", &args),
            0,
            "{settings}"
        );
        biasopt_quantities(&dir.join(out))
    };
    let chair = run("settings_chair.json", "chair");
    let (theta, d_theta) = chair["theta"];
    assert!((theta - 175.70).abs() < 0.05, "{theta}");
    assert!((d_theta + 2071.0).abs() < 20.0, "{d_theta}");
    assert!((chair["Q"].0 - 0.5738).abs() < 1e-3, "{:?}", chair["Q"]);
    let benzene = run("settings_benzene.json", "benzene");
    let (homa, d_homa) = benzene["aromaticity"];
    assert!((homa - 0.99697).abs() < 1e-4, "{homa}");
    assert!((d_homa + 2.29).abs() < 0.05, "{d_homa}");
    let _ = std::fs::remove_dir_all(&dir);
}
