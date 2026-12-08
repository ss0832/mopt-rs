//! The electronic descriptors of `run_descriptors` from Molden and fchk files against PySCF
//! (`tools/golden/wavefunction_files_pyscf.py`, `tests/data/wavefunction_files`): the Molden files
//! written by PySCF and the fchk files written after Gaussian's description of the format from
//! the same calculations give PySCF's Mulliken and Loewdin charges, Mayer bond orders, HOMO and
//! LUMO, dipole, quadrupole and potential at the nuclei; the files of the ions give the Fukui
//! functions, and the fchk files their energies (IP, EA). Formaldehyde RHF/def2-SVP (with its
//! ions), formaldehyde RHF/6-31G* with Cartesian d functions, the amidogen radical UHF/def2-SVP,
//! hydrogen iodide with the effective core potential of def2-SVP on iodine.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use mopt_rs::core_infra::json::JsonValue;
use mopt_rs::io::wavefunction_files::{first_wavefunction, structure_of};
use mopt_rs::workflow::descriptors::descriptors_from_files;
use mopt_rs::workflow::descriptors_extended::{extended_from_files, ExtendedOptions};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/wavefunction_files")
}

fn floats(v: &JsonValue) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The command: an fchk file as the input with the files of its ions; the run directory has
/// the descriptors of PySCF's numbers, the log says where the orbitals came from; the options of
/// the ions without a file as the input are refused.
#[test]
fn the_command_takes_the_files() {
    use mopt_rs::cli::descriptors::{config_from_cli, run_with};
    use mopt_rs::pes::registry::CalculatorRegistry;
    let base = std::env::temp_dir().join(format!("mopt_desc_files_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    // Copies in the scratch directory (the run directory goes beside the input).
    let f = |name: &str| {
        let to = base.join(name);
        std::fs::copy(dir().join(name), &to).unwrap();
        to.to_string_lossy().into_owned()
    };
    let (n, m, p) = (
        f("formaldehyde_svp_n.fchk"),
        f("formaldehyde_svp_minus.fchk"),
        f("formaldehyde_svp_plus.fchk"),
    );
    let config = config_from_cli(&[
        &n,
        "-wfn_minus",
        &m,
        "-wfn_plus",
        &p,
        "-desc",
        "dipole",
        "reactivity",
    ])
    .unwrap();
    let out = run_with(&config, &base, None, &CalculatorRegistry::native()).unwrap();
    let run = &out[0].directory;
    let global = std::fs::read_to_string(run.join("descriptors_global.csv")).unwrap();
    assert!(global.contains("\nionization_potential,") && global.contains("\nhardness,"));
    let atoms = std::fs::read_to_string(run.join("descriptors_atoms.csv")).unwrap();
    assert_eq!(atoms.lines().count(), 5);
    let missing = std::fs::read_to_string(run.join("descriptors_missing.txt")).unwrap();
    assert!(missing.starts_with("EEQ-BC charges") && missing.lines().count() == 1);
    let log = std::fs::read_to_string(run.join("mopt.log")).unwrap();
    assert!(log.contains("no calculator is run"));
    let ext = std::fs::read_to_string(run.join("descriptors_extended.csv")).unwrap();
    assert!(ext.contains("\ndipole,,z,") && ext.contains("koopmans_ip"));
    // The ions need a file as the input.
    assert!(config_from_cli(&["mol.xyz", "-wfn_minus", &m]).is_err());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn molden_and_fchk_files_give_the_descriptors_of_pyscf() {
    let doc =
        JsonValue::parse(&std::fs::read_to_string(dir().join("reference.json")).unwrap()).unwrap();
    let options = ExtendedOptions::parse(
        &["dipole".into(), "quadrupole".into(), "esp_nucleus".into()],
        "auto",
        &[],
        &[],
        &[],
        true,
        &[],
    )
    .unwrap();
    for case in doc.get("cases").unwrap().as_array().unwrap() {
        let name = case.get("name").unwrap().as_str().unwrap();
        let reference = case.get("n").unwrap();
        for (kind, k) in [("Molden", 0), ("fchk", 1)] {
            let file = |key: &str| -> Option<PathBuf> {
                case.get(key).map(|r| {
                    dir().join(
                        r.get("files").unwrap().as_array().unwrap()[k]
                            .as_str()
                            .unwrap(),
                    )
                })
            };
            let n = file("n").unwrap();
            let what = format!("{name} ({kind})");
            let wf = first_wavefunction(&std::fs::read_to_string(&n).unwrap(), &what).unwrap();
            let sys = structure_of(&wf, None, None).unwrap();
            let m = reference.get("multiplicity").unwrap().as_i64().unwrap();
            assert_eq!(i64::from(sys.spin_charge.multiplicity), m, "{what}");
            let d =
                descriptors_from_files(&sys, &n, file("minus").as_deref(), file("plus").as_deref())
                    .unwrap();
            let q = d.mulliken.as_ref().unwrap();
            let e = worst(q, &floats(reference.get("mulliken").unwrap()));
            let l = worst(
                d.lowdin.as_ref().unwrap(),
                &floats(reference.get("loewdin").unwrap()),
            );
            assert!(
                e < 1e-6 && l < 1e-6,
                "{what}: Mulliken {e:.2e}, Loewdin {l:.2e}"
            );
            for pair in reference.get("mayer").unwrap().as_array().unwrap() {
                let p = floats(pair);
                let (a, b) = (p[0] as usize, p[1] as usize);
                let found = d
                    .bonds
                    .as_ref()
                    .unwrap()
                    .iter()
                    .find(|x| (x.a, x.b) == (a, b))
                    .unwrap();
                assert!((found.mayer - p[2]).abs() < 1e-6, "{what}: Mayer {a}-{b}");
            }
            let (h, lu) = d.frontier.clone().unwrap();
            assert!((h.unwrap() - reference.get("homo").unwrap().as_f64().unwrap()).abs() < 1e-7);
            assert!((lu.unwrap() - reference.get("lumo").unwrap().as_f64().unwrap()).abs() < 1e-7);
            // The ions: Fukui functions from the populations, energies only from fchk.
            if let (Some(minus), Some(plus)) = (case.get("minus"), case.get("plus")) {
                let pop = |r: &JsonValue| floats(r.get("mulliken_populations").unwrap());
                let (p0, pm, pp) = (pop(reference), pop(minus), pop(plus));
                for (k, f) in d.fukui.as_ref().unwrap().iter().enumerate() {
                    assert!((f.plus - (pp[k] - p0[k])).abs() < 1e-6, "{what}: f+ {k}");
                    assert!((f.minus - (p0[k] - pm[k])).abs() < 1e-6, "{what}: f- {k}");
                }
                let energy = |r: &JsonValue| r.get("energy").unwrap().as_f64().unwrap();
                match kind {
                    "fchk" => {
                        let g = d.global.as_ref().unwrap();
                        let ip = energy(minus) - energy(reference);
                        let ea = energy(reference) - energy(plus);
                        assert!((g.ionization_potential - ip).abs() < 1e-8, "{what}");
                        assert!((g.electron_affinity - ea).abs() < 1e-8, "{what}");
                    }
                    _ => assert!(
                        d.global.as_ref().unwrap_err().contains("no total energy"),
                        "{what}"
                    ),
                }
            }
            // Moments and the potential at the nuclei from the basis of the file.
            let x = extended_from_files(&sys, &d, &options).unwrap();
            let rows = |n: &str| -> Vec<f64> {
                x.rows
                    .iter()
                    .filter(|r| r.name == n && r.component != "total")
                    .map(|r| {
                        assert_eq!(r.method, "density", "{what}: {n}");
                        r.value
                    })
                    .collect()
            };
            let dip = worst(&rows("dipole"), &floats(reference.get("dipole").unwrap()));
            let quad = worst(
                &rows("quadrupole"),
                &floats(reference.get("quadrupole").unwrap()),
            );
            let esp = worst(
                &rows("esp_nucleus"),
                &floats(reference.get("esp_nuclei").unwrap()),
            );
            assert!(
                dip < 1e-5 && quad < 1e-5 && esp < 1e-5,
                "{what}: dipole {dip:.2e}, quadrupole {quad:.2e}, potential {esp:.2e}"
            );
            // No gradients of the electronic descriptors from files (the reason is noted).
            assert!(x
                .missing
                .iter()
                .any(|m| m.contains("orbitals come from files")));
            println!(
                "{what}: Mulliken {e:.1e}, Loewdin {l:.1e}, dipole {dip:.1e}, quadrupole \
                 {quad:.1e}, potential at the nuclei {esp:.1e} (largest differences from PySCF)"
            );
        }
    }
}
