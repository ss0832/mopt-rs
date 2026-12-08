//! GFN2-xTB of mopt-rs against tblite (`tests/golden/gfn2_xtb.json`, made by
//! `tools/golden/gfn2_xtb.py` with tblite 0.8.0): energies, gradients, and Mulliken charges of
//! main-group molecules, anions and cations, open shells (a doublet, a triplet, high-spin aqua
//! complexes of Fe(II) and Fe(III)), fractional occupations (a rectangle of four hydrogen
//! atoms), hydrogen-bonded and dispersion-bound dimers, halogens and halogen bonds, the heavier
//! main group, transition-metal carbonyls, halides, aqua and ammine complexes, ferrocene,
//! cisplatin, and a lanthanide; and the Hessians of six of them (closed and open shells,
//! ions, a halogen, a d-block complex): the numerical one against tblite's central
//! differences with the same step, the analytic one against the Richardson extrapolation of
//! tblite's differences, with their harmonic wavenumbers.
//!
//! tblite ends its search of the Fermi level at an electron count within about the square
//! root of the machine epsilon (`electron_count_error` of a record), and its energy moves by
//! that times the Fermi level; the energies are compared within that much more (the Fermi
//! level is below 1 Hartree in magnitude).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used)]

use faer::{Col, Mat};
use mopt_rs::core_infra::json::JsonValue;
use mopt_rs::domain::{Element, MolecularSystem, SpinCharge};
use mopt_rs::pes::native::Gfn2Xtb;
use mopt_rs::vib::normal_modes;

fn floats(v: &JsonValue) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn golden() -> JsonValue {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/gfn2_xtb.json"
    );
    JsonValue::parse(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn system_of(case: &JsonValue) -> MolecularSystem {
    let elements: Vec<Element> = case
        .get("symbols")
        .unwrap()
        .as_string_vec()
        .unwrap()
        .iter()
        .map(|s| Element::parse_token(s).unwrap())
        .collect();
    let x = floats(case.get("positions_bohr").unwrap());
    let uhf = case.get("uhf").unwrap().as_f64().unwrap() as u32;
    let spin = SpinCharge {
        charge: case.get("charge").unwrap().as_f64().unwrap() as i32,
        multiplicity: uhf + 1,
    };
    MolecularSystem::from_flat_bohr(elements, &Col::from_fn(x.len(), |i| x[i]), spin, None).unwrap()
}

/// The class of a reference system, for the summary of the largest deviations.
fn class_of(name: &str, symbols: &[String], charge: i32, uhf: u32) -> &'static str {
    let metal = symbols.iter().any(|s| {
        let z = Element::parse_token(s).unwrap().atomic_number();
        matches!(z, 21..=30 | 39..=48 | 57..=80)
    });
    if metal {
        "transition metals and lanthanides"
    } else if uhf > 0 || name == "H4_rectangle" {
        "open shells, fractional occupations"
    } else if charge != 0 {
        "anions and cations"
    } else if name.contains("dimer") || name == "Ar_HF" {
        "hydrogen-bonded and dispersion-bound dimers"
    } else if symbols.iter().any(|s| {
        let z = Element::parse_token(s).unwrap().atomic_number();
        matches!(z, 17 | 35 | 53 | 85) || z > 36
    }) {
        "halogens and the heavier main group"
    } else {
        "main group"
    }
}

#[test]
fn gfn2_xtb_reproduces_tblite() {
    let doc = golden();
    let mut failures = Vec::new();
    let mut worst: Vec<(&'static str, f64, f64, f64)> = Vec::new();
    for case in doc.get("systems").unwrap().as_array().unwrap() {
        let name = case.get("name").unwrap().as_str().unwrap();
        let sys = system_of(case);
        let symbols = case.get("symbols").unwrap().as_string_vec().unwrap();
        let class = class_of(
            name,
            &symbols,
            sys.spin_charge.charge,
            sys.spin_charge.multiplicity - 1,
        );
        let calc = Gfn2Xtb::default();
        let r = calc.compute(&sys).unwrap();
        let e_ref = case.get("energy").unwrap().as_f64().unwrap();
        let g_ref = floats(case.get("gradient").unwrap());
        let q_ref = floats(case.get("charges").unwrap());
        let de = (r.energy.total - e_ref).abs();
        let count_error = case
            .get("electron_count_error")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            .abs();
        let dg = (0..g_ref.len())
            .map(|k| (r.gradient[k] - g_ref[k]).abs())
            .fold(0.0, f64::max);
        let dq = (0..q_ref.len())
            .map(|k| (r.charges[k] - q_ref[k]).abs())
            .fold(0.0, f64::max);
        match worst.iter_mut().find(|w| w.0 == class) {
            Some(w) => {
                w.1 = w.1.max(de);
                w.2 = w.2.max(dg);
                w.3 = w.3.max(dq);
            }
            None => worst.push((class, de, dg, dq)),
        }
        println!(
            "{name:20} |dE| {de:.2e} |dg| {dg:.2e} |dq| {dq:.2e} iterations {}",
            r.iterations
        );
        if de > 2.0e-9 + count_error || dg > 1.0e-9 || dq > 1.0e-8 {
            failures.push(format!(
                "{name}: |dE| = {de:.3e} (E = {:.10}, tblite {e_ref:.10}), max |dg| = {dg:.3e}, \
                 max |dq| = {dq:.3e} ({:?})",
                r.energy.total, r.energy
            ));
        }
    }
    for (class, de, dg, dq) in &worst {
        println!("{class:45} worst |dE| {de:.2e} |dg| {dg:.2e} |dq| {dq:.2e}");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The largest difference of the symmetrized `ours` from the (symmetric) `theirs`, and the
/// largest element of `theirs`.
fn largest_difference(ours: &Mat<f64>, theirs: &[f64]) -> (f64, f64) {
    let dim = ours.nrows();
    let mut worst = 0.0_f64;
    let mut largest = 0.0_f64;
    for i in 0..dim {
        for j in 0..dim {
            let mine = 0.5 * (ours[(i, j)] + ours[(j, i)]);
            worst = worst.max((mine - theirs[i * dim + j]).abs());
            largest = largest.max(theirs[i * dim + j].abs());
        }
    }
    (worst, largest)
}

#[test]
fn gfn2_xtb_hessians_match_those_of_tblite() {
    // The numerical Hessian against tblite's with the same step (the same differences on both
    // sides); the analytic Hessian against the extrapolated differences of tblite (error of
    // the fourth order in the step), and the harmonic wavenumbers of both (translations and
    // rotations projected out).
    let doc = golden();
    let systems = doc.get("systems").unwrap().as_array().unwrap();
    let mut failures = Vec::new();
    for h in doc.get("hessians").unwrap().as_array().unwrap() {
        let name = h.get("name").unwrap().as_str().unwrap();
        let case = systems
            .iter()
            .find(|c| c.get("name").unwrap().as_str() == Some(name))
            .unwrap();
        let sys = system_of(case);
        let mut calc = Gfn2Xtb::default();
        calc.analytic_hessian = false;
        calc.hessian_step_bohr = h.get("step_bohr").unwrap().as_f64().unwrap();
        let numerical = calc.hessian(&sys).unwrap();
        let analytic = Gfn2Xtb::default().hessian(&sys).unwrap();
        let theirs = floats(h.get("hessian").unwrap());
        let extrapolated = floats(h.get("hessian_extrapolated").unwrap());
        let (worst_fd, largest) = largest_difference(&numerical, &theirs);
        let (worst_an, _) = largest_difference(&analytic, &extrapolated);
        let dim = analytic.nrows();
        let reference = Mat::from_fn(dim, dim, |i, j| extrapolated[i * dim + j]);
        let ours_nu = normal_modes(&sys, &analytic, true).unwrap().wavenumbers;
        let theirs_nu = normal_modes(&sys, &reference, true).unwrap().wavenumbers;
        let worst_nu = ours_nu
            .iter()
            .zip(&theirs_nu)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        let highest = theirs_nu.iter().fold(0.0_f64, |m, w| m.max(*w));
        println!(
            "{name:20} numerical max |dH| {worst_fd:.2e}, analytic {worst_an:.2e} (largest \
             element {largest:.2e}); wavenumbers max |d| {worst_nu:.2e} cm-1 (highest \
             {highest:.1} cm-1)"
        );
        if worst_fd > 1e-7 {
            failures.push(format!("{name}: numerical max |dH| = {worst_fd:.3e}"));
        }
        if worst_an > 1e-7 {
            failures.push(format!("{name}: analytic max |dH| = {worst_an:.3e}"));
        }
        if worst_nu > 1e-3 {
            failures.push(format!("{name}: wavenumbers max |d| = {worst_nu:.3e} cm-1"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
