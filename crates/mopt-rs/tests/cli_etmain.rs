//! `etmain` on a molecule: the radical anion of 1,4-pentadiene, a donor (one vinyl group), a
//! bridge (the CH2), and an acceptor (the other vinyl group), with the built-in GFN1-xTB. The
//! molecule is symmetric, so the final state at its equilibrium has the energy of the initial
//! one, and the barrier of a self-exchange is a quarter of the reorganization energy. And
//! `-et_method hopping` on the ethylene dimer of HAB11: a hole between two equal molecules.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;

use mopt_rs::cli::etmain::{config_from_cli, run_with};
use mopt_rs::domain::Units;
use mopt_rs::pes::registry::CalculatorRegistry;
use mopt_rs::workflow::electron_transfer::apparent_barrier;

fn scratch(name: &str) -> PathBuf {
    let base = std::env::temp_dir().join(format!("mopt_etmain_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    base
}

/// 1,4-Pentadiene (Angstrom), optimized with GFN1-xTB as the neutral molecule: C1=C2-C3-C4=C5,
/// then the hydrogens of C1, C2, C3, C4, C5.
const PENTADIENE: &str = "13
1,4-pentadiene radical anion
C  -2.475780   0.086490   0.007191
C  -1.260558  -0.437376  -0.005142
C   0.000000   0.388339   0.000000
C   1.260558  -0.437376   0.005142
C   2.475780   0.086490  -0.007191
H  -2.646139   1.155744   0.020778
H  -3.363258  -0.531520   0.002753
H  -1.130623  -1.516274  -0.018504
H  -0.005094   1.048767   0.876439
H   0.005094   1.048767  -0.876439
H   1.130623  -1.516274   0.018504
H   2.646139   1.155744  -0.020778
H   3.363258  -0.531520  -0.002753
";

fn input(base: &std::path::Path) -> String {
    let path = base.join("pentadiene.xyz");
    std::fs::write(&path, PENTADIENE).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn a_bridged_self_exchange_in_the_gas_phase() {
    let base = scratch("gas");
    let file = input(&base);
    let config = config_from_cli(&[
        &file,
        "-os",
        "gfn1xtb",
        "-elec",
        "-1",
        "-spin",
        "2",
        "-et_donor",
        "1,2,6-8",
        "-et_acceptor",
        "4,5,11-13",
    ])
    .unwrap();
    let registry = CalculatorRegistry::native();
    let out = run_with(&config, &base, None, &registry).unwrap();
    assert_eq!(out.len(), 1);
    let r = out[0].transfer.as_ref().expect("an EDEEL run");
    // Symmetric: the two states at their equilibria have the same energy.
    let de0 = r.final_state.1 - r.initial.1;
    assert!(de0.abs() < 2e-4, "dE0 = {de0} Hartree");
    // One crossing without a solvent: the inner sphere of a self-exchange.
    assert_eq!(r.crossings.len(), 1);
    let c = &r.crossings[0];
    assert!(c.converged);
    // Converged: the gap force 2 (V11 - V22) is below the force threshold (3e-4).
    assert!((c.v11 - c.v22).abs() < 1.5e-4, "{} {}", c.v11, c.v22);
    assert!(c.barrier > 1e-3 && c.barrier < 0.1, "barrier {}", c.barrier);
    let inner = c.inner.expect("inner sphere");
    assert!(
        (inner.reorganization / (4.0 * c.barrier) - 1.0).abs() < 0.2,
        "lambda {} against 4 dE {}",
        inner.reorganization,
        4.0 * c.barrier
    );
    let v = c.coupling.expect("coupling");
    assert!(v > 0.0 && v < 0.1, "coupling {v}");
    let marcus = c.marcus.expect("Marcus rate");
    let zn = c.zhu_nakamura.expect("Zhu-Nakamura rate");
    assert!(marcus.is_finite() && zn.rate.is_finite() && marcus > 0.0 && zn.rate > 0.0);
    // The free energy of activation is near the electronic one.
    let g = c.free_energy_barrier.expect("free energy barrier");
    assert!(
        (g - c.barrier).abs() < 0.02,
        "dG {g} against dE {}",
        c.barrier
    );
    assert!(c.marcus_free.is_some() && c.zhu_nakamura_free.is_some());
    // The apparent barrier of a rate is the Eyring inverse.
    let back = apparent_barrier(marcus, 298.15);
    let eyring = Units::BOLTZMANN_J_PER_K * 298.15 / Units::PLANCK_J_S
        * (-back / (Units::BOLTZMANN_HARTREE_PER_K * 298.15)).exp();
    assert!((eyring / marcus - 1.0).abs() < 1e-10);
    // The files.
    let dir = &out[0].directory;
    for f in [
        "et_scan.csv",
        "et_summary.json",
        "eq_initial.xyz",
        "eq_final.xyz",
        "crossings.xyz",
    ] {
        assert!(dir.join(f).is_file(), "{f}");
    }
    let summary = std::fs::read_to_string(dir.join("et_summary.json")).unwrap();
    assert!(summary.contains("apparent_barrier_kcal_mol"), "{summary}");
    assert!(summary.contains("initial_free_energy_hartree"));
    let csv = std::fs::read_to_string(dir.join("et_scan.csv")).unwrap();
    assert!(csv.lines().next().unwrap().contains("free_barrier_eV"));
    assert_eq!(csv.lines().count(), 2);
}

#[test]
fn the_solvent_scan_shares_the_activation() {
    let base = scratch("solvent");
    let file = input(&base);
    let config = config_from_cli(&[
        &file,
        "-os",
        "gfn1xtb",
        "-elec",
        "-1",
        "-spin",
        "2",
        "-et_donor",
        "1,2,6-8",
        "-et_acceptor",
        "4,5,11-13",
        "-et_lambda_s",
        "0.6",
        "0.6",
        "-et_alpha",
        "1,0,0.5",
        "-et_coupling",
        "edeel",
        "-et_free_energy",
        "off",
    ])
    .unwrap();
    let registry = CalculatorRegistry::native();
    let out = run_with(&config, &base, None, &registry).unwrap();
    let r = out[0].transfer.as_ref().expect("an EDEEL run");
    let alphas: Vec<f64> = r.crossings.iter().map(|c| c.alpha.unwrap()).collect();
    assert_eq!(alphas, vec![1.0, 0.5, 0.0]);
    // At alpha_SA = 1 the solvent carries the whole activation: the crossing is the initial
    // equilibrium and the barrier is the solvent shift there, above the lambda_s / 4 of a
    // solvent alone (the vertical gap of the inner sphere has to be closed as well).
    let first = &r.crossings[0];
    let lambda_s = 0.6 * Units::EV_TO_HARTREE;
    assert!(first.inner_barrier.abs() < 1e-4, "{}", first.inner_barrier);
    assert!(
        (first.barrier - first.shifts[0]).abs() < 1e-4,
        "{}",
        first.barrier
    );
    assert!(first.barrier > lambda_s / 4.0);
    assert!(first.inner.is_none() && first.free_energy_barrier.is_none());
    // Every crossing is one of the shifted states (to the force threshold, as above).
    for c in &r.crossings {
        let gap = (c.v11 + c.shifts[0]) - (c.v22 + c.shifts[1]);
        assert!(c.converged, "alpha {:?}", c.alpha);
        assert!(gap.abs() < 1.5e-4, "alpha {:?}: gap {gap}", c.alpha);
    }
    // Less solvent activation, more of the inner sphere.
    for w in r.crossings.windows(2) {
        assert!(w[1].inner_barrier > w[0].inner_barrier - 1e-6);
        assert!(w[1].shifts[0] < w[0].shifts[0] + 1e-12);
    }
    assert!(r.crossings.iter().all(|c| c.marcus.is_some()));
    assert!(r.best_marcus.is_some());
}

/// The ethylene dimer of HAB11 at 4.0 Angstrom as an xyz file, with the atoms (1-based) of its
/// two molecules.
fn ethylene_dimer(base: &std::path::Path) -> (String, [String; 2]) {
    use mopt_rs::core_infra::json::JsonValue;
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/hab11.json");
    let doc = JsonValue::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
    let dimer = doc
        .get("dimers")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .find(|d| {
            d.get("name").unwrap().as_str() == Some("ethylene")
                && d.get("distance_angstrom").unwrap().as_f64() == Some(4.0)
        })
        .unwrap();
    let symbols = dimer.get("symbols").unwrap().as_string_vec().unwrap();
    let mut xyz = format!("{}\nethylene dimer, HAB11, 4.0 Angstrom\n", symbols.len());
    for (s, p) in symbols
        .iter()
        .zip(dimer.get("positions_angstrom").unwrap().as_array().unwrap())
    {
        let r: Vec<f64> = p
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        xyz.push_str(&format!("{s} {:.8} {:.8} {:.8}\n", r[0], r[1], r[2]));
    }
    let file = base.join("ethylene_dimer.xyz");
    std::fs::write(&file, xyz).unwrap();
    let molecule = |k: usize| -> String {
        dimer.get("molecules").unwrap().as_array().unwrap()[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| (x.as_f64().unwrap() as usize + 1).to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    (
        file.to_string_lossy().into_owned(),
        [molecule(0), molecule(1)],
    )
}

#[test]
fn a_hole_hops_between_two_ethylenes() {
    let base = scratch("hopping");
    let (file, [a, b]) = ethylene_dimer(&base);
    let config = config_from_cli(&[
        &file,
        "-os",
        "gfn1xtb",
        "-et_method",
        "hopping",
        "-et_carrier",
        "hole",
        "-et_donor",
        &a,
        "-et_acceptor",
        &b,
    ])
    .unwrap();
    let registry = CalculatorRegistry::native();
    let out = run_with(&config, &base, None, &registry).unwrap();
    assert!(out[0].transfer.is_none());
    let h = out[0].hopping.as_ref().expect("a hop");
    // The coupling of tests/hab11_couplings.rs at this structure (GFN1-xTB, 35.2 meV).
    let j = h.coupling.effective.abs() * Units::HARTREE_TO_EV * 1000.0;
    assert!((j - 35.2).abs() < 0.1, "J_eff {j} meV");
    // Two equal molecules: the hop is a self-exchange, the same both ways.
    assert!(h.molecules.iter().all(|m| m.converged == [true, true]));
    assert!(h.reaction_energy.abs() < 1e-5, "dE {}", h.reaction_energy);
    let lambda = h.mean_reorganization();
    assert!(
        lambda > 0.05 * Units::EV_TO_HARTREE && lambda < 2.0 * Units::EV_TO_HARTREE,
        "lambda {} eV",
        lambda * Units::HARTREE_TO_EV
    );
    assert!((h.reorganization[0] - h.reorganization[1]).abs() < 1e-5);
    assert!(
        (h.rates[0] / h.rates[1] - 1.0).abs() < 1e-2,
        "{:?}",
        h.rates
    );
    // The Marcus rate of a self-exchange: the barrier is a quarter of lambda.
    let kt = Units::BOLTZMANN_HARTREE_PER_K * 298.15;
    let direct = mopt_rs::kinetics::rate::inner_sphere::marcus_with_tunnelling(
        0.0,
        h.coupling.effective,
        lambda,
        (lambda + h.reaction_energy).powi(2) / (4.0 * lambda),
        kt,
    )
    .unwrap();
    assert!((h.rates[0] / direct - 1.0).abs() < 1e-12);
    assert!((apparent_barrier(h.rates[0], 298.15) - h.apparent_barriers[0]).abs() < 1e-12);
    let dir = &out[0].directory;
    for name in [
        "hop_summary.json",
        "molecule_a_without.xyz",
        "molecule_a_with.xyz",
        "molecule_b_without.xyz",
        "molecule_b_with.xyz",
        "mopt.log",
    ] {
        assert!(dir.join(name).is_file(), "{name}");
    }
    let summary = std::fs::read_to_string(dir.join("hop_summary.json")).unwrap();
    let parsed = mopt_rs::core_infra::json::JsonValue::parse(&summary).unwrap();
    assert_eq!(parsed.get("carrier").unwrap().as_str(), Some("hole"));
    // The two charges are two values of the option (2.2.0; up to 2.1.1 the option took one
    // value and "-et_charges A B" was refused, so that only the default could be used).
    let mut charged = vec![file.as_str(), "-et_method", "hopping", "-et_donor", &a];
    charged.extend(["-et_acceptor", &b, "-et_charges", "1", "1"]);
    assert!(config_from_cli(&charged).is_ok());
    let mut one = vec![file.as_str(), "-et_method", "hopping", "-et_donor", &a];
    one.extend(["-et_acceptor", &b, "-et_charges", "1"]);
    assert!(config_from_cli(&one).is_err());
    // Four multiplicities, not five, and a method by name.
    let five = ["-et_mult", "1", "2", "1", "2", "1"];
    let mut args = vec![file.as_str(), "-et_method", "hopping", "-et_donor", &a];
    args.extend(["-et_acceptor", &b]);
    args.extend(five);
    assert!(config_from_cli(&args).is_err());
    assert!(config_from_cli(&[
        &file,
        "-et_method",
        "tunnel",
        "-et_donor",
        &a,
        "-et_acceptor",
        &b
    ])
    .is_err());
}

/// The electron exchange of ethylene with its radical cation, two molecules that no bond joins:
/// by symmetry no reaction energy and a quarter of the reorganization energy as the barrier of the
/// two molecules; the continuum adds the work and the outer sphere; the crossing of the whole pair
/// holds the distance.
/// The options that choose the state, the crossing, and the geometry of the spheres.
#[test]
fn the_settings_of_an_electron_transfer() {
    use mopt_rs::workflow::electron_transfer::CrossingSearch;
    let base = scratch("settings");
    let (file, [a, b]) = ethylene_dimer(&base);
    let of = |extra: &[&str]| {
        let pair = [
            "-elec",
            "1",
            "-et_donor",
            a.as_str(),
            "-et_acceptor",
            b.as_str(),
        ];
        config_from_cli(&[&[file.as_str(), "-os", "gfn1xtb"][..], &pair, extra].concat())
    };
    let c = of(&[]).unwrap();
    assert!((c.temperature - 298.15).abs() < 1e-12 && c.states == 10);
    assert!(c.bridge.is_none() && c.final_start.is_none());
    assert!(matches!(c.crossing_search, CrossingSearch::Projection));
    assert!(c.pair.centres.is_none() && c.pair.radii.is_none());
    let c = of(&[
        "-et_temperature",
        "350",
        "-et_states",
        "4",
        "-et_bridge",
        "none",
        "-et_final",
        "end.xyz",
        "-et_crossing",
        "penalty",
        "-et_mult_crossing",
        "3",
        "2",
        "1",
        "2",
        "1",
        "-et_centers",
        "1",
        "2,3",
        "-et_medium",
        "water",
        "-et_ionic",
        "0.5",
        "-et_radii",
        "2.0",
        "2.5",
    ])
    .unwrap();
    assert_eq!((c.temperature, c.states), (350.0, 4));
    assert_eq!(c.bridge.as_deref(), Some(&[][..]));
    assert_eq!(
        c.final_start.as_deref(),
        Some(std::path::Path::new("end.xyz"))
    );
    assert!(matches!(
        c.crossing_search,
        CrossingSearch::PenaltyThenProjection { .. }
    ));
    assert_eq!(c.pair.crossing_multiplicities, Some([3, 2, 1, 2, 1]));
    let centres = c.pair.centres.as_ref().unwrap();
    assert_eq!((centres[0].len(), centres[1].len()), (1, 2));
    let radii = c.pair.radii.unwrap();
    assert!(
        (radii[1] / Units::ANGSTROM_TO_BOHR - 2.5).abs() < 1e-9,
        "{radii:?}"
    );
    assert!(c.pair.medium.is_some());
    assert_eq!(of(&["-et_bridge", "3,4"]).unwrap().bridge.unwrap().len(), 2);
    for wrong in [
        &["-et_temperature", "-3"][..],
        &["-et_crossing", "other"],
        &["-et_mult_crossing", "3", "2"],
        &["-et_mult_crossing", "0", "2", "1", "2", "1"],
        &["-et_centers", "1"],
        &["-et_radii", "2.0"],
    ] {
        assert!(of(wrong).is_err(), "{wrong:?}");
    }
}

#[test]
fn two_molecules_exchange_an_electron_at_a_distance() {
    let base = scratch("pair");
    let (file, [a, b]) = ethylene_dimer(&base);
    let registry = CalculatorRegistry::native();
    let run = |extra: &[&str]| {
        let mut args = vec![
            file.as_str(),
            "-os",
            "gfn1xtb",
            "-elec",
            "1",
            "-spin",
            "2",
            "-et_donor",
            &a,
            "-et_acceptor",
            &b,
            "-et_charges",
            "1",
            "1",
        ];
        args.extend_from_slice(extra);
        let config = config_from_cli(&args).unwrap();
        let mut out = run_with(&config, &base, None, &registry).unwrap();
        out.remove(0)
    };
    let ev = Units::HARTREE_TO_EV;
    let out = run(&[
        "-et_rate",
        "encounter",
        "-et_contact",
        "off",
        "-et_medium",
        "water",
        "-et_distance",
        "4",
        "4.5",
        "5",
    ]);
    let r = out.pair.as_ref().expect("two molecules");
    assert!(r.reaction_energy.abs() < 1e-5);
    assert_eq!(r.crossings.len(), 3);
    for c in &r.crossings {
        let inside = c.distortion[0] + c.distortion[1];
        assert!(c.converged && (c.energies[0] - c.energies[1]).abs() < 1e-4);
        assert!(
            (4.0 * inside * ev - r.four_point[0] * ev).abs() < 0.03,
            "{} against {} eV",
            4.0 * inside * ev,
            r.four_point[0] * ev
        );
        // A neutral molecule and an ion: no work; the solvent a quarter of its reorganization.
        assert!(c.work.abs() < 1e-12 && (c.solvent - 0.25 * c.outer).abs() < 1e-6);
        assert!((c.barrier - inside - c.solvent).abs() < 1e-12);
        assert!(c.rate.unwrap() > 0.0, "{:?}", c.coupling);
    }
    let v: Vec<f64> = r
        .crossings
        .iter()
        .map(|c| *c.coupling.as_ref().unwrap())
        .collect();
    assert!(v[0] > v[1] && v[1] > v[2] && v[0] * ev < 0.2, "{v:?}");
    let (d, k) = r.best.unwrap();
    println!(
        "log10 k = {k:.2} at {:.2} Angstrom; coupling {:.4} eV",
        d / Units::ANGSTROM_TO_BOHR,
        v[0] * ev
    );
    assert!(r.with_diffusion.unwrap() < 10.5 && r.with_diffusion.unwrap() <= k);
    for name in [
        "et_pair.csv",
        "et_pair.json",
        "crossings.xyz",
        "donor_with.xyz",
    ] {
        assert!(out.directory.join(name).is_file(), "{name}");
    }

    // The procedure of the paper, the default, at one distance.
    // The two cations of V11 with their unpaired electrons parallel, so that they do not bind.
    let parallel = ["-et_mult", "3", "2", "1", "2", "1"];
    let out = run(&[
        &["-et_distance", "4.2", "-et_coupling", "0.03"][..],
        &parallel,
    ]
    .concat());
    let r = out.pair.as_ref().unwrap();
    let c = &r.crossings[0];
    let e = c.edeel.as_ref().expect("-et_rate edeel is the default");
    // An exchange between two equal molecules: lambda is four times the barrier.
    let lambda = e.reorganization.unwrap();
    assert!((lambda - 4.0 * e.nonadiabatic).abs() * ev < 1e-3, "{e:?}");
    let v = *c.coupling.as_ref().unwrap();
    assert!((v * ev - 0.03).abs() < 1e-9);
    assert!((e.nonadiabatic - v - e.adiabatic.unwrap()).abs() < 1e-12);
    // The crossing lies above the relaxed pair at its distance.
    assert!(e.from_pair.is_some_and(|(v, ok)| ok && v > 0.0), "{e:?}");
    // log10 k = log10(kappa (R T / p) (k_B T / h)) - dG / (k_B T ln 10), with 24.465 L/mol and
    // 6.2124e12 / s at 298.15 K.
    let kt = Units::BOLTZMANN_HARTREE_PER_K * 298.15;
    let expected = (c.transmission.unwrap() * 24.465 * 6.2124e12).log10()
        - e.adiabatic.unwrap() / kt / 10.0_f64.ln();
    assert!(
        (c.rate.unwrap().log10() - expected).abs() < 1e-3,
        "{expected}"
    );
    let gap = (c.energies[0] - c.energies[1]).abs();
    assert!(c.converged && gap < 1e-4, "{gap}");
    let centre = |atoms: &str| -> [f64; 3] {
        let x = c.system.coords_flat_bohr();
        let atoms: Vec<usize> = atoms
            .split(',')
            .map(|i| i.parse::<usize>().unwrap() - 1)
            .collect();
        std::array::from_fn(|q| {
            atoms.iter().map(|i| x[3 * i + q]).sum::<f64>() / atoms.len() as f64
        })
    };
    let (p, q) = (centre(&a), centre(&b));
    let d = (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>().sqrt();
    assert!((d / Units::ANGSTROM_TO_BOHR - 4.2).abs() < 1e-6, "{d}");
    // From the relaxed pair, with electronic energies, and the first-order constant.
    let pair = [
        "-et_rate",
        "pair",
        "-et_distance",
        "4.2",
        "-et_coupling",
        "0.03",
        "-et_free_energy",
        "off",
    ];
    let out = run(&[&pair[..], &parallel].concat());
    let c = &out.pair.as_ref().unwrap().crossings[0];
    let e = c.edeel.as_ref().unwrap();
    assert!(
        (e.nonadiabatic - e.from_pair.unwrap().0).abs() * ev < 1e-4,
        "{e:?}"
    );
    assert!(
        (e.reorganization.unwrap() - 4.0 * e.nonadiabatic).abs() * ev < 5e-3,
        "{e:?}"
    );
    assert!(c.first_order.unwrap() > c.rate.unwrap(), "{c:?}");
    // What belongs to the other rate constant is refused, not left out in silence.
    let refused: [(&[&str], &str); 4] = [
        (&["-et_medium", "water"], "-et_rate"),
        (&["-et_contact", "off"], "-et_rate"),
        // The solvent of the calculator with another model of it, or with a term in vacuum.
        (&["-cpcm", "water", "-et_medium", "water"], "twice"),
        (&["-cpcm", "water", "-et_rate", "pair"], "in vacuum"),
    ];
    for (extra, said) in refused {
        let mut args = vec![
            file.as_str(),
            "-os",
            "gfn1xtb",
            "-elec",
            "1",
            "-spin",
            "2",
            "-et_donor",
            &a,
            "-et_acceptor",
            &b,
            "-et_charges",
            "1",
            "1",
        ];
        args.extend(extra);
        let e = match config_from_cli(&args) {
            Ok(config) => run_with(&config, &base, None, &registry).unwrap_err(),
            Err(e) => e,
        };
        assert!(e.to_string().contains(said), "{extra:?}: {e}");
    }
    let _ = std::fs::remove_dir_all(&base);
}
