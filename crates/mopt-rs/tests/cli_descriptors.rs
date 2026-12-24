//! `run_descriptors -desc ...`: the geometric and steric descriptors of the bond graph and on
//! given atoms with their exact gradients, and the further electronic ones from the orbitals of
//! the built-in g-xTB with central-difference gradients, in `descriptors_extended.csv`, `.json`
//! and `descriptors_gradients.csv`; without `-desc` none of these files.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use mopt_rs::cli::descriptors::{config_from_cli, run_with};
use mopt_rs::core_infra::json::JsonValue;
use mopt_rs::pes::registry::CalculatorRegistry;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_cli_desc_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Toluene, slightly out of its symmetric shape.
const TOLUENE: &str = "15\n0 1\n\
C 1.3900 0.0000 0.0200\nC 0.6950 1.2038 -0.0100\nC -0.6950 1.2038 0.0150\n\
C -1.3900 0.0000 -0.0200\nC -0.6950 -1.2038 0.0100\nC 0.6950 -1.2038 -0.0150\n\
H 1.2350 2.1391 0.0000\nH -1.2350 2.1391 0.0000\nH -2.4700 0.0000 0.0000\n\
H -1.2350 -2.1391 0.0000\nH 1.2350 -2.1391 0.0000\nC 2.9000 0.0000 0.0000\n\
H 3.2600 1.0200 0.0000\nH 3.2600 -0.5100 0.8833\nH 3.2600 -0.5100 -0.8833\n";

fn rows(dir: &std::path::Path) -> Vec<Vec<String>> {
    std::fs::read_to_string(dir.join("descriptors_extended.csv"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| l.split(',').map(String::from).collect())
        .collect()
}

#[test]
fn geometric_and_steric_descriptors_with_their_gradients() {
    let base = scratch("geometry");
    let input = base.join("toluene.xyz");
    std::fs::write(&input, TOLUENE).unwrap();
    let input = input.to_string_lossy().into_owned();
    let registry = CalculatorRegistry::native();
    // Without -desc: the files as before.
    let plain = config_from_cli(&[&input, "-os", "gfnff"]).unwrap();
    let out = run_with(&plain, &base, None, &registry).unwrap();
    assert!(out[0].extended.is_none());
    assert!(!out[0].directory.join("descriptors_extended.csv").exists());
    let config = config_from_cli(&[
        &input,
        "-os",
        "gfnff",
        "-desc",
        "geometry",
        "sterimol_l",
        "sterimol_b5",
        "-desc_sterimol",
        "1-12",
        "-desc_on",
        "bla:12,1,2,3",
        "cone_angle:9;4;1-6",
        "-desc_param",
        "beta=1000",
        "-desc_gradients",
    ])
    .unwrap();
    let out = run_with(&config, &base, None, &registry).unwrap();
    let dir = &out[0].directory;
    let r = rows(dir);
    let find = |name: &str| {
        r.iter()
            .find(|x| x[0] == name)
            .unwrap_or_else(|| panic!("{name}"))
    };
    // Benzene ring of 1.39 Angstrom: HOMA near 1; a near-planar ring; the methyl substituent.
    let homa: f64 = find("homa")[3].parse().unwrap();
    assert!(homa > 0.9 && homa <= 1.0, "{homa}");
    let mut ring: Vec<usize> = find("homa")[1]
        .split(' ')
        .map(|a| a.parse().unwrap())
        .collect();
    ring.sort_unstable();
    assert_eq!(ring, vec![1, 2, 3, 4, 5, 6]);
    assert!(find("substituent_torsion")[1].contains(";12;"));
    let theta: f64 = find("cp_theta")[3].parse().unwrap();
    assert!((0.0..=180.0).contains(&theta));
    let l: f64 = find("sterimol_l")[3].parse().unwrap();
    assert!(l > 2.5 && l < 4.5, "{l} Angstrom");
    assert_eq!(find("sterimol_l")[1], "1;12;12 13 14 15");
    assert_eq!(find("bla")[4], "angstrom");
    assert_eq!(find("cone_angle")[4], "deg");
    // Gradients: AD, three components per atom of the task, a translation leaves the value.
    let grad = std::fs::read_to_string(dir.join("descriptors_gradients.csv")).unwrap();
    assert!(grad.starts_with("name,atoms,component,atom,dx,dy,dz,method\n"));
    let homa_rows: Vec<Vec<f64>> = grad
        .lines()
        .filter(|l| l.starts_with("homa,"))
        .map(|l| {
            l.split(',')
                .skip(4)
                .take(3)
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(homa_rows.len(), 6);
    for c in 0..3 {
        let sum: f64 = homa_rows.iter().map(|g| g[c]).sum();
        assert!(sum.abs() < 1e-10, "{sum}");
    }
    let json =
        JsonValue::parse(&std::fs::read_to_string(dir.join("descriptors_extended.json")).unwrap())
            .unwrap();
    assert_eq!(
        json.get("values").unwrap().as_array().unwrap().len(),
        r.len()
    );
    assert_eq!(
        json.get("parameters")
            .unwrap()
            .get("beta")
            .unwrap()
            .as_f64(),
        Some(1000.0)
    );
    // Wrong words are refused with the reason.
    let e = config_from_cli(&[&input, "-desc", "homa_x"])
        .unwrap_err()
        .to_string();
    assert!(e.contains("homa_x"), "{e}");
    let e = config_from_cli(&[&input, "-os", "gfnff", "-desc_on", "homa:1-2"]).unwrap();
    let e = run_with(&e, &base, None, &registry);
    assert!(
        e.is_ok(),
        "an input error of one descriptor is a note, not a failure"
    );
    let _ = std::fs::remove_dir_all(&base);
}

/// Water with g-xTB: the dipole and quadrupole from the density and the integrals over its
/// basis, the potential at the nuclei, delocalization indices; their gradients by central
/// differences sum to zero over the atoms (the values do not change under translations).
#[test]
fn electronic_descriptors_and_their_differences() {
    let base = scratch("electronic");
    let input = base.join("water.xyz");
    std::fs::write(
        &input,
        "3\n0 1\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
    )
    .unwrap();
    let input = input.to_string_lossy().into_owned();
    let registry = CalculatorRegistry::native();
    let config = config_from_cli(&[
        &input,
        "-os",
        "gxtb",
        "-desc",
        "dipole",
        "quadrupole",
        "esp_nucleus",
        "delocalization_index",
        "-desc_gradients",
    ])
    .unwrap();
    let out = run_with(&config, &base, None, &registry).unwrap();
    let dir = &out[0].directory;
    let r = rows(dir);
    let dipole: Vec<&Vec<String>> = r.iter().filter(|x| x[0] == "dipole").collect();
    assert_eq!(dipole.len(), 4);
    assert!(dipole.iter().all(|x| x[7] == "density"), "{dipole:?}");
    let total: f64 = dipole[3][3].parse().unwrap();
    // Water: about 1.8-2.3 Debye with g-xTB; along z only.
    assert!(total > 1.5 && total < 2.8, "{total} Debye");
    let mu_x: f64 = dipole[0][3].parse().unwrap();
    assert!(mu_x.abs() < 1e-6);
    assert_eq!(r.iter().filter(|x| x[0] == "esp_nucleus").count(), 3);
    assert_eq!(r.iter().filter(|x| x[0] == "quadrupole").count(), 6);
    let oh: f64 = r
        .iter()
        .find(|x| x[0] == "delocalization_index" && x[1] == "1 2")
        .unwrap()[3]
        .parse()
        .unwrap();
    assert!(oh > 0.5 && oh < 1.3, "{oh}");
    let grad = std::fs::read_to_string(dir.join("descriptors_gradients.csv")).unwrap();
    let total_rows: Vec<Vec<f64>> = grad
        .lines()
        .filter(|l| l.starts_with("dipole,,total,"))
        .map(|l| {
            l.split(',')
                .skip(4)
                .take(3)
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(total_rows.len(), 3);
    assert!(grad.contains(",finite differences\n"));
    for c in 0..3 {
        let sum: f64 = total_rows.iter().map(|g| g[c]).sum();
        let size: f64 = total_rows.iter().map(|g| g[c].abs()).sum();
        assert!(sum.abs() < 1e-4 * (1.0 + size), "{c}: {sum} of {size}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// The value of the row `name` (`component`, scalar: empty) of the rows `r`.
fn value(r: &[Vec<String>], name: &str, component: &str) -> f64 {
    r.iter()
        .find(|x| x[0] == name && x[2] == component)
        .unwrap_or_else(|| panic!("{name} {component}"))[3]
        .parse()
        .unwrap()
}

/// An xyz file of the SMILES `smiles` built in 3D by mopt-chem.
fn built(smiles: &str) -> String {
    let mol = mopt_chem::smiles::parse(smiles).unwrap();
    let (mol, coords) = mopt_chem::build::embed(&mol, 7).unwrap();
    let mut text = format!("{}\n0 1\n", mol.atoms.len());
    for (a, c) in mol.atoms.iter().zip(&coords) {
        text.push_str(&format!(
            "{} {:.6} {:.6} {:.6}\n",
            a.symbol(),
            c[0],
            c[1],
            c[2]
        ));
    }
    text
}

/// The descriptors of the molecule as a whole from the structure alone (constitutional,
/// topological, autocorrelation, bcut, shape, morse, rdf) on toluene and on 2-butanol built from
/// its SMILES: values the graph fixes, the rows of every class, and exact gradients of the shape
/// descriptors that sum to zero over the atoms.
#[test]
fn molecular_descriptors_of_the_structure() {
    let base = scratch("molecular");
    let registry = CalculatorRegistry::native();
    let classes = [
        "constitutional",
        "topological",
        "autocorrelation",
        "bcut",
        "shape",
        "morse",
        "rdf",
    ];
    let mut results = Vec::new();
    for (name, text) in [
        ("toluene", TOLUENE.to_string()),
        ("butanol", built("CC(O)CC")),
    ] {
        let input = base.join(format!("{name}.xyz"));
        std::fs::write(&input, text).unwrap();
        let input = input.to_string_lossy().into_owned();
        let mut args = vec![input.as_str(), "-os", "gfnff", "-desc"];
        args.extend(classes);
        args.push("-desc_gradients");
        let config = config_from_cli(&args).unwrap();
        let out = run_with(&config, &base, None, &registry).unwrap();
        let dir = out[0].directory.clone();
        let r = rows(&dir);
        // Every class gives rows.
        for class in classes {
            let n = r
                .iter()
                .filter(|x| {
                    mopt_rs::descriptor_formulas::find(&x[0])
                        .is_some_and(|d| d.class.label() == class)
                })
                .count();
            assert!(n > 0, "{name}: no rows of {class}");
        }
        assert_eq!(r.iter().filter(|x| x[0] == "morse").count(), 32);
        assert_eq!(r.iter().filter(|x| x[0] == "rdf").count(), 30);
        let (n1, n2) = (value(&r, "npr1", ""), value(&r, "npr2", ""));
        assert!(n1 + n2 >= 1.0 - 1e-9 && n1 <= n2 && n2 <= 1.0, "{n1} {n2}");
        // Shape gradients: exact, a translation leaves the value.
        let grad = std::fs::read_to_string(dir.join("descriptors_gradients.csv")).unwrap();
        let rg: Vec<Vec<f64>> = grad
            .lines()
            .filter(|l| l.starts_with("radius_of_gyration,"))
            .map(|l| {
                l.split(',')
                    .skip(4)
                    .take(3)
                    .map(|v| v.parse().unwrap())
                    .collect()
            })
            .collect();
        assert!(!rg.is_empty());
        for c in 0..3 {
            let sum: f64 = rg.iter().map(|g| g[c]).sum();
            assert!(sum.abs() < 1e-10, "{sum}");
        }
        assert!(!grad.contains("\nwiener,"), "no gradients of the graph");
        results.push(r);
    }
    let (toluene, butanol) = (&results[0], &results[1]);
    // Toluene: C7H8, the heavy-atom graph of a ring with one substituent: Wiener 27 + 15.
    assert_eq!(value(toluene, "element_counts", "C"), 7.0);
    assert_eq!(value(toluene, "element_counts", "H"), 8.0);
    assert_eq!(value(toluene, "wiener", ""), 42.0);
    assert_eq!(value(toluene, "heavy_atom_count", ""), 7.0);
    assert_eq!(value(toluene, "aromatic_ring_count", ""), 1.0);
    assert_eq!(value(toluene, "ring_size_counts", "6"), 1.0);
    assert!((value(toluene, "molecular_weight", "") - 92.14).abs() < 0.01);
    assert!((value(toluene, "fraction_sp3", "") - 1.0 / 7.0).abs() < 1e-9);
    assert_eq!(value(toluene, "stereocentre_count", ""), 0.0);
    assert_eq!(value(toluene, "bond_order_counts", "aromatic"), 6.0);
    // 2-butanol: one stereocentre; a chain of four carbons with an O on the second.
    assert_eq!(value(butanol, "stereocentre_count", ""), 1.0);
    assert_eq!(value(butanol, "heteroatom_count", ""), 1.0);
    assert_eq!(value(butanol, "path_counts", "1"), 4.0);
    // Lag 0 of the Moreau-Broto autocorrelation of the masses: the sum of their squares.
    let squares = 4.0 * 12.011f64.powi(2) + 10.0 * 1.008f64.powi(2) + 15.999f64.powi(2);
    assert!((value(butanol, "ats_mass", "0") - squares).abs() < 1e-6);
    // -desc_on refuses a descriptor of the graph.
    let input = base.join("toluene.xyz").to_string_lossy().into_owned();
    let e = config_from_cli(&[&input, "-desc_on", "wiener:1-7"])
        .unwrap_err()
        .to_string();
    assert!(e.contains("bond graph"), "{e}");
    let _ = std::fs::remove_dir_all(&base);
}

/// The electronic descriptors of the molecule as a whole with g-xTB on formaldehyde: the
/// autocorrelation of the Loewdin charges at lag 0 is the sum of their squares, the charge
/// statistics sum to the total charge, Koopmans' ionization potential is minus the HOMO, the
/// vertical softness is 1/(IP - EA) of the ions; the descriptors of the charges have gradients
/// by differences, those of the ions and the surfaces none.
#[test]
fn molecular_electronic_descriptors() {
    let base = scratch("molecular_electronic");
    let input = base.join("formaldehyde.xyz");
    std::fs::write(
        &input,
        "4\n0 1\nC 0.0 0.0 -0.5280\nO 0.0 0.0 0.6770\nH 0.0 0.9370 -1.1150\n\
         H 0.0 -0.9370 -1.1150\n",
    )
    .unwrap();
    let input = input.to_string_lossy().into_owned();
    let registry = CalculatorRegistry::native();
    let config = config_from_cli(&[
        &input,
        "-os",
        "gxtb",
        "-desc",
        "electronic-autocorrelation",
        "electronic-bcut",
        "electronic-morse",
        "cpsa",
        "charge-statistics",
        "reactivity",
        "-desc_gradients",
    ])
    .unwrap();
    let out = run_with(&config, &base, None, &registry).unwrap();
    let d = &out[0].descriptors;
    let dir = &out[0].directory;
    let r = rows(dir);
    let q = d.lowdin.clone().unwrap();
    let squares: f64 = q.iter().map(|x| x * x).sum();
    assert!((value(&r, "ats_loewdin", "0") - squares).abs() < 1e-8);
    let sum = value(&r, "charge_stats_loewdin", "positive")
        + value(&r, "charge_stats_loewdin", "negative");
    assert!(sum.abs() < 1e-6, "{sum}");
    let homo = d.frontier.clone().unwrap().0.unwrap();
    let ev = 27.211_386_245_988;
    assert!((value(&r, "koopmans_ip", "") + homo * ev).abs() < 1e-6);
    let g = d.global.clone().unwrap();
    let softness = value(&r, "softness", "");
    let expected = 1.0 / ((g.ionization_potential - g.electron_affinity) * ev);
    assert!((softness - expected).abs() < 1e-6, "{softness} {expected}");
    assert_eq!(
        r.iter().filter(|x| x[0] == "local_softness_plus").count(),
        4
    );
    assert_eq!(r.iter().filter(|x| x[0] == "morse_loewdin").count(), 32);
    for name in [
        "ppsa1",
        "pnsa1",
        "rpcg",
        "bcut_fukui_plus",
        "ats_fukui_minus",
    ] {
        assert!(r.iter().any(|x| x[0] == name), "{name}");
    }
    // Carbon positive, oxygen negative: both partial areas present.
    assert!(value(&r, "ppsa1", "") > 0.0 && value(&r, "pnsa1", "") > 0.0);
    let grad = std::fs::read_to_string(dir.join("descriptors_gradients.csv")).unwrap();
    assert!(grad.contains("\nats_loewdin,,0,"));
    assert!(grad.contains("\nkoopmans_ip,,,"));
    assert!(!grad.contains("\nsoftness,") && !grad.contains("\nppsa1,"));
    // The differences of lag 0 sum to zero over the atoms (no change under translations).
    let lag0: Vec<Vec<f64>> = grad
        .lines()
        .filter(|l| l.starts_with("ats_loewdin,,0,"))
        .map(|l| {
            l.split(',')
                .skip(4)
                .take(3)
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(lag0.len(), 4);
    for c in 0..3 {
        let sum: f64 = lag0.iter().map(|g| g[c]).sum();
        let size: f64 = lag0.iter().map(|g| g[c].abs()).sum();
        assert!(sum.abs() < 1e-4 * (1.0 + size), "{c}: {sum} of {size}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// A descriptor that is asked for by its name never goes missing without a word: the log says
/// in which file it is, or that the structure has nothing to compute it on.
#[test]
fn a_named_descriptor_is_written_or_explained() {
    let base = scratch("named");
    let input = base.join("water.xyz");
    std::fs::write(
        &input,
        "3\n0 1\nO 0.0 0.0 0.12\nH 0.0 0.76 -0.48\nH 0.0 -0.76 -0.48\n",
    )
    .unwrap();
    let input = input.to_string_lossy().into_owned();
    let registry = CalculatorRegistry::native();
    let run = |desc: &[&str]| {
        let args = [&[input.as_str(), "-os", "gfn2xtb", "-desc"][..], desc].concat();
        let config = config_from_cli(&args).unwrap();
        run_with(&config, &base, None, &registry).unwrap().remove(0)
    };
    let out = run(&[
        "mulliken_charge",
        "loewdin_charge",
        "dual_descriptor",
        "mayer_bond_order",
    ]);
    assert!(out.extended.is_none());
    let log = std::fs::read_to_string(out.directory.join("mopt.log")).unwrap();
    let read = |name: &str| std::fs::read_to_string(out.directory.join(name)).unwrap();
    for (name, file) in [
        ("mulliken_charge", "descriptors_atoms.csv"),
        ("loewdin_charge", "descriptors_atoms.csv"),
        ("dual_descriptor", "descriptors_atoms.csv"),
        ("mayer_bond_order", "descriptors_bonds.csv"),
    ] {
        assert!(log.contains(&format!("-desc {name}: in {file}")), "{log}");
    }
    // The charges of water add up to nothing, and its bonds are single ones.
    let atoms = read("descriptors_atoms.csv");
    let head: Vec<&str> = atoms.lines().next().unwrap().split(',').collect();
    let at = head.iter().position(|h| h.contains("mulliken")).unwrap();
    let charges: Vec<f64> = atoms
        .lines()
        .skip(1)
        .map(|l| l.split(',').nth(at).unwrap().parse().unwrap())
        .collect();
    assert!(
        charges.iter().sum::<f64>().abs() < 1e-6 && charges[0] < -0.3,
        "{charges:?}"
    );
    let bonds = read("descriptors_bonds.csv");
    assert_eq!(bonds.lines().count(), 3);
    for line in bonds.lines().skip(1) {
        for order in line.split(',').skip(4) {
            // Mayer, then Wiberg in the Loewdin basis (`wiberg_bond_order`).
            assert!((order.parse::<f64>().unwrap() - 1.0).abs() < 0.15, "{line}");
        }
    }
    // Water has no ring.
    let out = run(&["face_area_down", "homa"]);
    let e = out.extended.unwrap();
    assert!(e.rows.is_empty());
    assert!(
        e.missing[0].starts_with("homa, face_area_down:")
            || e.missing[0].starts_with("face_area_down, homa:"),
        "{:?}",
        e.missing
    );
    let _ = std::fs::remove_dir_all(&base);
}

/// The time of `run_descriptors -desc all` (every descriptor) on testosterone (49 atoms) with
/// g-xTB, for the documentation:
/// `cargo test --test cli_descriptors cost_of_desc_all -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn cost_of_desc_all() {
    let base = scratch("cost");
    let input = base.join("testosterone.xyz");
    std::fs::write(
        &input,
        built("C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@]34C)[C@@H]1CC[C@@H]2O"),
    )
    .unwrap();
    let input = input.to_string_lossy().into_owned();
    let registry = CalculatorRegistry::native();
    for desc in [None, Some("all")] {
        let mut args = vec![input.as_str(), "-os", "gxtb"];
        if let Some(d) = desc {
            args.extend(["-desc", d]);
        }
        let config = config_from_cli(&args).unwrap();
        let start = std::time::Instant::now();
        let out = run_with(&config, &base, None, &registry).unwrap();
        let (rows, missing) = out[0]
            .extended
            .as_ref()
            .map_or((0, 0), |e| (e.rows.len(), e.missing.len()));
        println!(
            "-desc {}: {:.2} s, {rows} rows, {missing} notes",
            desc.unwrap_or("(none)"),
            start.elapsed().as_secs_f64()
        );
        for note in out[0].extended.iter().flat_map(|e| &e.missing) {
            println!("  note: {note}");
        }
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// The dipole moments of GFN1-xTB and GFN2-xTB from the density in their basis, d functions
/// included, against tblite 0.4 (`Result.get("dipole")`), for a cation and a radical.
#[test]
fn dipole_moments_of_the_gfn_methods_are_those_of_the_density() {
    let base = scratch("gfn_dipole");
    let bohr = [
        [0.1, -0.2, 0.3],
        [2.6, 1.1, 0.4],
        [-2.3, 1.6, -0.5],
        [0.4, -1.9, -1.8],
    ];
    // Valence electrons, the weights of the centre that the moment of an ion refers to.
    let cores = [6.0, 6.0, 6.0, 1.0];
    let mut xyz = String::from("4\nHSO2\n");
    for (s, x) in ["S", "O", "O", "H"].iter().zip(&bohr) {
        let x = x.map(|v| v * mopt_rs::domain::Units::BOHR_TO_ANGSTROM);
        xyz.push_str(&format!("{s} {:.12} {:.12} {:.12}\n", x[0], x[1], x[2]));
    }
    let input = base.join("hso2.xyz");
    std::fs::write(&input, xyz).unwrap();
    let input = input.to_string_lossy().into_owned();
    let registry = CalculatorRegistry::native();
    for (method, charge, spin, reference) in [
        (
            "gfn1xtb",
            1.0,
            "1",
            [0.292054138849724, -1.7527712910994804, -0.6599972917721428],
        ),
        (
            "gfn1xtb",
            0.0,
            "2",
            [
                0.19335261334597484,
                -1.8573784463561436,
                -0.2855349753139235,
            ],
        ),
        (
            "gfn2xtb",
            1.0,
            "1",
            [0.1508724864999413, -1.827219463898847, -0.07050034162560051],
        ),
        (
            "gfn2xtb",
            0.0,
            "2",
            [0.13020017843369333, -1.60955863850554, -0.0861338863773809],
        ),
    ] {
        let q = format!("{charge}");
        let config = config_from_cli(&[
            &input, "-os", method, "-elec", &q, "-spin", spin, "-desc", "dipole",
        ])
        .unwrap();
        let out = run_with(&config, &base, None, &registry).unwrap().remove(0);
        let e = out.extended.unwrap();
        for (k, name) in ["x", "y", "z"].iter().enumerate() {
            let row = e.rows.iter().find(|r| r.component == *name).unwrap();
            assert_eq!(row.method, "density", "{method}: {:?}", e.missing);
            let centre = cores.iter().zip(&bohr).map(|(w, x)| w * x[k]).sum::<f64>()
                / cores.iter().sum::<f64>();
            let found = row.value + charge * centre;
            assert!(
                (found - reference[k]).abs() < 2e-5,
                "{method} {charge} {name}: {found} for {}",
                reference[k]
            );
        }
    }
    let _ = std::fs::remove_dir_all(&base);
}
