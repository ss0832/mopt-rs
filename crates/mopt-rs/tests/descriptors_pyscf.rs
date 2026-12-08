//! The electronic descriptors of `mopt-descriptors` against PySCF
//! (`tools/golden/descriptors_pyscf.py`, `tests/data/descriptors_pyscf.json`):
//!
//! - with PySCF's basis and densities, the integrals of the crate (overlap, moments, potential
//!   of the nuclei) and its formulas (Mulliken and Loewdin charges and spin populations, Mayer
//!   bond orders, delocalization indices, dipole, quadrupole, potential at the nuclei) give
//!   PySCF's numbers (water def2-TZVP with f functions, formaldehyde def2-SVP, the amidogen
//!   radical UHF/def2-SVP);
//! - the values of the built-in g-xTB (`run_descriptors` with `-desc`) rank like those of
//!   HF/def2-SVP over nine molecules (Spearman correlation of Loewdin charges, delocalization
//!   indices and dipoles; the numbers themselves depend on the method and basis).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use mopt_rs::core_infra::json::JsonValue;
use mopt_rs::descriptor_formulas::electronic as f;
use mopt_rs::descriptor_formulas::gaussian::{integrals, Operator, Shell};
use mopt_rs::descriptor_formulas::matrix::{sqrt_spd, Matrix};
use mopt_rs::domain::{positions, Angstrom, Element, MolecularSystem, SpinCharge};
use mopt_rs::pes::registry::{CalculatorOptions, CalculatorRegistry};
use mopt_rs::workflow::descriptors::descriptors;
use mopt_rs::workflow::descriptors_extended::{electronic, ExtendedOptions};

fn data() -> JsonValue {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/descriptors_pyscf.json"
    );
    JsonValue::parse(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn floats(v: &JsonValue) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn matrix(v: &JsonValue) -> Matrix {
    let rows: Vec<Vec<f64>> = v.as_array().unwrap().iter().map(floats).collect();
    Matrix::from_rows(&rows).unwrap()
}

fn shells(v: &JsonValue) -> Vec<Shell> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let c = floats(s.get("center").unwrap());
            Shell {
                center: [c[0], c[1], c[2]],
                l: s.get("l").unwrap().as_usize().unwrap(),
                exponents: floats(s.get("exponents").unwrap()),
                coefficients: floats(s.get("coefficients").unwrap()),
                cartesian: false,
            }
        })
        .collect()
}

/// For every atomic orbital of the order of mopt-rs (p as y, z, x) its index in PySCF's (p as
/// x, y, z; the other shells in the same order `m = -l..l`).
fn permutation(shells: &[Shell]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut first = 0;
    for s in shells {
        if s.l == 1 {
            out.extend([first + 1, first + 2, first]);
        } else {
            out.extend(first..first + 2 * s.l + 1);
        }
        first += 2 * s.l + 1;
    }
    out
}

fn reorder(m: &Matrix, perm: &[usize]) -> Matrix {
    Matrix::from_fn(perm.len(), perm.len(), |i, j| m.get(perm[i], perm[j]))
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn atomic_numbers(v: &JsonValue) -> Vec<f64> {
    v.as_string_vec()
        .unwrap()
        .iter()
        .map(|s| f64::from(Element::parse_token(s).unwrap().atomic_number()))
        .collect()
}

#[test]
fn integrals_and_formulas_give_the_numbers_of_pyscf() {
    let doc = data();
    for entry in doc.get("formulas").unwrap().as_array().unwrap() {
        let name = entry.get("name").unwrap().as_str().unwrap();
        let sh = shells(entry.get("shells").unwrap());
        let perm = permutation(&sh);
        let z = atomic_numbers(entry.get("elements").unwrap());
        let n = z.len();
        let coords: Vec<[f64; 3]> = entry
            .get("coordinates_bohr")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                let c = floats(c);
                [c[0], c[1], c[2]]
            })
            .collect();
        let atoms_py: Vec<usize> = floats(entry.get("atom_of_ao").unwrap())
            .iter()
            .map(|a| *a as usize)
            .collect();
        let atoms: Vec<usize> = perm.iter().map(|&k| atoms_py[k]).collect();
        // The overlap of the integrals of the crate is PySCF's.
        let s = integrals(&sh, &Operator::Overlap).unwrap().remove(0);
        let s_py = reorder(&matrix(entry.get("overlap").unwrap()), &perm);
        let ds = worst(&s.data, &s_py.data);
        assert!(ds < 1e-9, "{name}: overlap differs by {ds}");
        let pa = reorder(&matrix(entry.get("density_alpha").unwrap()), &perm);
        let pb = reorder(&matrix(entry.get("density_beta").unwrap()), &perm);
        let p = pa.add(&pb).unwrap();
        let spin = pa.add(&pb.scaled(-1.0)).unwrap();
        let charges =
            |pops: Vec<f64>| -> Vec<f64> { z.iter().zip(&pops).map(|(a, b)| a - b).collect() };
        let mulliken = charges(f::mulliken_populations(&s, &p, &atoms, n).unwrap());
        let root = sqrt_spd(&s).unwrap();
        let po = f::orthogonalized(&root, &p).unwrap();
        let loewdin = charges(f::loewdin_populations(&po, &atoms, n).unwrap());
        let m_spin = f::mulliken_populations(&s, &spin, &atoms, n).unwrap();
        let l_spin =
            f::loewdin_populations(&f::orthogonalized(&root, &spin).unwrap(), &atoms, n).unwrap();
        let orth = [
            f::orthogonalized(&root, &pa).unwrap(),
            f::orthogonalized(&root, &pb).unwrap(),
        ];
        let mayer = f::mayer_bond_orders(&s, &[pa.clone(), pb.clone()], &atoms, n).unwrap();
        let mut di = f::delocalization_indices(&orth, &atoms, n).unwrap();
        for a in 0..n {
            di.set(a, a, 0.0);
        }
        let origin = f::charge_centre(&z, &coords);
        let d = integrals(&sh, &Operator::Dipole(origin)).unwrap();
        let dipole = f::dipole(
            &p,
            &[d[0].clone(), d[1].clone(), d[2].clone()],
            &z,
            &coords,
            origin,
        )
        .unwrap();
        let q = integrals(&sh, &Operator::SecondMoments(origin)).unwrap();
        let quad: [Matrix; 6] = std::array::from_fn(|k| q[k].clone());
        let quadrupole = f::quadrupole(&p, &quad, &z, &coords, origin).unwrap();
        let v = integrals(&sh, &Operator::Potential(coords.clone())).unwrap();
        let esp = f::potential_at_nuclei(&p, &v, &z, &coords).unwrap();
        let checks = [
            ("Mulliken charges", mulliken, "mulliken_charges", 1e-8),
            ("Loewdin charges", loewdin, "loewdin_charges", 1e-8),
            ("Mulliken spin", m_spin, "mulliken_spin", 1e-8),
            ("Loewdin spin", l_spin, "loewdin_spin", 1e-8),
            ("dipole", dipole.to_vec(), "dipole", 1e-7),
            ("quadrupole", quadrupole.to_vec(), "quadrupole", 1e-7),
            ("potential at the nuclei", esp, "esp_nuclei", 1e-7),
        ];
        for (what, ours, key, tol) in checks {
            let theirs = floats(entry.get(key).unwrap());
            let dev = worst(&ours, &theirs);
            println!("{name}: {what}: largest difference from PySCF {dev:.2e}");
            assert!(dev < tol, "{name}: {what}: {ours:?} vs {theirs:?}");
        }
        for (what, ours, key) in [
            ("Mayer", &mayer, "mayer"),
            ("delocalization", &di, "delocalization"),
        ] {
            let theirs = matrix(entry.get(key).unwrap());
            let dev = worst(&ours.data, &theirs.data);
            println!("{name}: {what}: largest difference from PySCF {dev:.2e}");
            assert!(dev < 1e-8, "{name}: {what}");
        }
    }
}

/// Spearman's rank correlation (ties by their mean rank).
fn spearman(a: &[f64], b: &[f64]) -> f64 {
    let rank = |v: &[f64]| -> Vec<f64> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&i, &j| v[i].total_cmp(&v[j]));
        let mut r = vec![0.0; v.len()];
        let mut k = 0;
        while k < idx.len() {
            let mut e = k;
            while e + 1 < idx.len() && (v[idx[e + 1]] - v[idx[k]]).abs() < 1e-12 {
                e += 1;
            }
            for t in k..=e {
                r[idx[t]] = (k + e) as f64 / 2.0;
            }
            k = e + 1;
        }
        r
    };
    let (ra, rb) = (rank(a), rank(b));
    let n = a.len() as f64;
    let (ma, mb) = (ra.iter().sum::<f64>() / n, rb.iter().sum::<f64>() / n);
    let cov: f64 = ra.iter().zip(&rb).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = ra.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = rb.iter().map(|y| (y - mb).powi(2)).sum();
    cov / (va * vb).sqrt()
}

#[test]
fn gxtb_ranks_like_hf() {
    let doc = data();
    let registry = CalculatorRegistry::native();
    let options = ExtendedOptions::parse(
        &[
            "dipole".to_string(),
            "ring_index".to_string(),
            "mci".to_string(),
            "pdi".to_string(),
            "av1245".to_string(),
            "avmin".to_string(),
        ],
        "auto",
        &[],
        &[],
        &[],
        false,
        &[],
    )
    .unwrap();
    let (mut q_ours, mut q_ref) = (Vec::new(), Vec::new());
    let (mut d_ours, mut d_ref) = (Vec::new(), Vec::new());
    let (mut mu_ours, mut mu_ref) = (Vec::new(), Vec::new());
    for entry in doc.get("rank").unwrap().as_array().unwrap() {
        let name = entry.get("name").unwrap().as_str().unwrap();
        let elements: Vec<Element> = entry
            .get("elements")
            .unwrap()
            .as_string_vec()
            .unwrap()
            .iter()
            .map(|s| Element::parse_token(s).unwrap())
            .collect();
        let coords: Vec<[f64; 3]> = entry
            .get("coordinates_angstrom")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                let c = floats(c);
                [c[0], c[1], c[2]]
            })
            .collect();
        let multiplicity = entry.get("multiplicity").unwrap().as_usize().unwrap() as u32;
        let sys = MolecularSystem::new(
            elements,
            &positions::<Angstrom>(&coords),
            SpinCharge::new(0, multiplicity),
            None,
        )
        .unwrap();
        let d = descriptors(&registry, "gxtb", &CalculatorOptions::default(), &sys).unwrap();
        q_ours.extend(d.lowdin.clone().unwrap());
        q_ref.extend(floats(entry.get("loewdin_charges").unwrap()));
        let o = d.systems[1].orbitals.as_ref().unwrap();
        let di = mopt_rs::analysis::descriptors::delocalization_matrix(o).unwrap();
        for pair in entry.get("delocalization").unwrap().as_array().unwrap() {
            let p = floats(pair);
            d_ours.push(di.get(p[0] as usize, p[1] as usize));
            d_ref.push(p[2]);
        }
        let rings: Vec<Vec<usize>> = entry
            .get("ring")
            .map(|r| floats(r).iter().map(|a| *a as usize).collect())
            .into_iter()
            .collect();
        let e = electronic(&sys, o, &options, &rings, None);
        let total = e
            .rows
            .iter()
            .find(|r| r.name == "dipole" && r.component == "total")
            .unwrap();
        assert_eq!(total.method, "density", "{name}: {:?}", e.missing);
        mu_ours.push(total.value);
        let mu = floats(entry.get("dipole").unwrap());
        mu_ref.push((mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2]).sqrt());
        if !rings.is_empty() {
            for key in ["ring_index", "mci", "pdi", "av1245", "avmin"] {
                let ours = e.rows.iter().find(|r| r.name == key).unwrap().value;
                let theirs = entry.get(key).unwrap().as_f64().unwrap();
                println!("{name}: {key}: g-xTB {ours:.5}, HF/def2-SVP {theirs:.5}");
                // Aromatic rings: positive multicentre indices with both methods.
                assert!(ours > 0.0 && theirs > 0.0, "{name} {key}");
            }
        }
    }
    let rq = spearman(&q_ours, &q_ref);
    let rd = spearman(&d_ours, &d_ref);
    let rm = spearman(&mu_ours, &mu_ref);
    println!(
        "Spearman g-xTB vs HF/def2-SVP: Loewdin charges {rq:.3} ({} atoms), delocalization \
         indices {rd:.3} ({} pairs), dipoles {rm:.3} ({} molecules)",
        q_ours.len(),
        d_ours.len(),
        mu_ours.len()
    );
    assert!(rq > 0.8, "{rq}");
    assert!(rd > 0.8, "{rd}");
    assert!(rm > 0.8, "{rm}");
}
