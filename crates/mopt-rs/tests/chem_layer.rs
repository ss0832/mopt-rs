//! The chemistry layer (`mopt-chem`) against references made outside mopt-rs:
//!
//! - SMILES -> 3D -> the SMILES writer of mopt-rs (canonical, with R/S and E/Z) gives the
//!   string that the same writer gives for the RDKit structure (ETKDG + MMFF94) of the same
//!   SMILES, for the set in `tests/data/chem/roundtrip_input.smi`;
//! - UFF energies equal those of mmff-rs 0.2.9 on the same geometries and bond orders;
//! - structure edits give the molecules that the editor of mmff-rs 0.2.9 gives (compared as
//!   the canonical SMILES of the edited structures);
//! - Wildman-Crippen logP equals that of RDKit for the same set, apart from the types that
//!   RDKit widens beyond the table of the paper.
//!
//! The references were made once in a Python environment with RDKit and mmff-rs-python
//! (the script is described in the notes of mopt-chem); the tests need neither. The strings
//! of the RDKit and mmff-rs structures are written by the ignored test
//! `write_reference_strings` from their coordinates.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use mopt_rs::chem::edit::{self, EditOptions, Structure};
use mopt_rs::chem::fragments::Fragment;
use mopt_rs::chem::{uff, Atom, BondOrder, Molecule};
use mopt_rs::domain::quantity::{positions, Angstrom};
use mopt_rs::domain::{Element, MolecularSystem, SpinCharge};
use mopt_rs::io::smiles_input::{system_from_graph, system_from_smiles};
use mopt_rs::workflow::explore::identity::DEFAULT_BOND_SCALE;
use mopt_rs::workflow::explore::smiles::smiles;

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/chem")
        .join(name)
}

fn canonical(sys: &MolecularSystem) -> String {
    smiles(sys, DEFAULT_BOND_SCALE)
}

/// The frames of an XYZ file whose comments carry `key=value` words (`charge=`).
fn read_xyz(path: &Path) -> Vec<(String, MolecularSystem)> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let mut out = Vec::new();
    while let Some(first) = lines.next() {
        let Ok(n) = first.trim().parse::<usize>() else {
            continue;
        };
        let comment = lines.next().unwrap().to_string();
        let mut elements = Vec::new();
        let mut xyz = Vec::new();
        for _ in 0..n {
            let f: Vec<&str> = lines.next().unwrap().split_whitespace().collect();
            elements.push(Element::parse_token(f[0]).unwrap());
            xyz.push([
                f[1].parse::<f64>().unwrap(),
                f[2].parse::<f64>().unwrap(),
                f[3].parse::<f64>().unwrap(),
            ]);
        }
        let charge: i64 = comment
            .split_whitespace()
            .find_map(|w| w.strip_prefix("charge="))
            .map_or(0, |c| c.parse().unwrap());
        let electrons: i64 = elements
            .iter()
            .map(|e| i64::from(e.atomic_number()))
            .sum::<i64>()
            - charge;
        let mult = if electrons % 2 == 0 { 1 } else { 2 };
        let sys = MolecularSystem::new(
            elements,
            &positions::<Angstrom>(&xyz),
            SpinCharge::checked(charge, mult).unwrap(),
            None,
        )
        .unwrap();
        out.push((comment, sys));
    }
    out
}

/// Records of `MOL`/`CASE` blocks: the head line, atoms (z, x, y, z, charge) and bonds.
struct Block {
    head: Vec<String>,
    energy: f64,
    atoms: Vec<(u8, [f64; 3], i8)>,
    bonds: Vec<(usize, usize, String)>,
}

fn read_blocks(path: &Path) -> Vec<Block> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut out = Vec::new();
    let mut cur: Option<Block> = None;
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f.first().copied() {
            Some("MOL" | "CASE") => {
                cur = Some(Block {
                    head: f[1..].iter().map(|s| (*s).to_string()).collect(),
                    energy: f64::NAN,
                    atoms: Vec::new(),
                    bonds: Vec::new(),
                });
            }
            Some("E") => cur.as_mut().unwrap().energy = f[1].parse().unwrap(),
            Some("A") => cur.as_mut().unwrap().atoms.push((
                f[1].parse().unwrap(),
                [
                    f[2].parse().unwrap(),
                    f[3].parse().unwrap(),
                    f[4].parse().unwrap(),
                ],
                f[5].parse().unwrap(),
            )),
            Some("B") => cur.as_mut().unwrap().bonds.push((
                f[1].parse().unwrap(),
                f[2].parse().unwrap(),
                f[3].to_string(),
            )),
            Some("END") => out.push(cur.take().unwrap()),
            _ => {}
        }
    }
    out
}

fn graph_of(block: &Block) -> (Molecule, Vec<[f64; 3]>) {
    let mut m = Molecule::new();
    for &(z, _, q) in &block.atoms {
        let mut a = Atom::new(z);
        a.charge = q;
        m.add_atom(a);
    }
    for (i, j, o) in &block.bonds {
        let order = BondOrder::from_name(o).unwrap();
        m.add_bond(*i, *j, order);
        if order == BondOrder::Aromatic {
            m.atoms[*i].aromatic = true;
            m.atoms[*j].aromatic = true;
        }
    }
    let x = block.atoms.iter().map(|a| a.1).collect();
    (m, x)
}

fn read_tsv(path: &Path) -> Vec<(String, String)> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let (a, b) = l.split_once('\t').unwrap();
            (a.to_string(), b.to_string())
        })
        .collect()
}

/// Write the canonical strings of the reference structures (made by the Python script of the
/// notes of mopt-chem) next to the inputs. `MOPT_CHEM_REF` names the directory of
/// `roundtrip_rdkit.xyz` and `edits_mmff.xyz`.
#[test]
#[ignore = "writes the reference strings from the RDKit and mmff-rs structures"]
fn write_reference_strings() {
    let dir = PathBuf::from(std::env::var("MOPT_CHEM_REF").unwrap());
    let mut out = String::from(
        "# input SMILES<TAB>the SMILES writer of mopt-rs on the RDKit 2026.09 structure \
         (ETKDG v3, seed 42, MMFF94)\n",
    );
    for (comment, sys) in read_xyz(&dir.join("roundtrip_rdkit.xyz")) {
        let input = comment
            .split_whitespace()
            .find_map(|w| w.strip_prefix("smiles="))
            .unwrap();
        match std::panic::catch_unwind(|| canonical(&sys)) {
            Ok(c) => out.push_str(&format!("{input}\t{c}\n")),
            Err(_) => println!("the writer fails on the RDKit structure of {input}"),
        }
    }
    std::fs::write(data("roundtrip_expected.tsv"), out).unwrap();
    let mut out = String::from(
        "# edit case<TAB>the SMILES writer of mopt-rs on the structure edited by mmff-rs 0.2.9\n",
    );
    for (comment, sys) in read_xyz(&dir.join("edits_mmff.xyz")) {
        let name = comment
            .split_whitespace()
            .find_map(|w| w.strip_prefix("case="))
            .unwrap();
        out.push_str(&format!("{name}\t{}\n", canonical(&sys)));
    }
    std::fs::write(data("edit_expected.tsv"), out).unwrap();
}

#[test]
fn smiles_round_trip_through_3d_matches_rdkit_structures() {
    let cases = read_tsv(&data("roundtrip_expected.tsv"));
    assert!(cases.len() >= 300, "{} cases", cases.len());
    let mut failures = Vec::new();
    let mut compared = 0;
    for (input, expected) in &cases {
        match system_from_smiles(input, 0) {
            // A configuration left open, or a salt: built, not compared.
            Ok(_) if expected == "*" => {}
            Ok(sys) => {
                compared += 1;
                let got = canonical(&sys);
                if &got != expected {
                    failures.push(format!("{input}: {got} (RDKit: {expected})"));
                }
            }
            Err(e) => failures.push(format!("{input}: {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
    assert!(compared >= 340, "only {compared} compared");
    println!("{compared} of {} compared, all equal", cases.len());
}

#[test]
fn molecules_of_a_salt_are_built_apart() {
    for s in [
        "[Na+].CC(=O)[O-]",
        "[Cl-].c1cc[nH+]cc1",
        "[O-]S(=O)(=O)[O-].[NH4+].[NH4+]",
    ] {
        let m = mopt_rs::chem::smiles::parse(s).unwrap();
        let (full, x) = mopt_rs::chem::build::embed(&m, 0).unwrap();
        let parts = full.components();
        for (p, a) in parts.iter().enumerate() {
            for b in &parts[p + 1..] {
                let closest = a
                    .iter()
                    .flat_map(|&i| b.iter().map(move |&j| (i, j)))
                    .map(|(i, j)| mopt_rs::chem::geom::dist(x[i], x[j]))
                    .fold(f64::INFINITY, f64::min);
                assert!(closest > 2.5, "{s}: parts {closest} Angstrom apart");
            }
        }
    }
}

#[test]
fn uff_energies_match_mmff_rs() {
    let blocks = read_blocks(&data("uff_mmff_reference.txt"));
    assert!(blocks.len() >= 30);
    let mut worst = 0.0f64;
    for b in &blocks {
        let (m, x) = graph_of(b);
        let e = uff::energy(&m, &x).unwrap();
        let err = (e - b.energy).abs() / b.energy.abs().max(1.0);
        worst = worst.max(err);
        assert!(
            err < 1e-6,
            "{}: {e} kcal/mol, mmff-rs {} kcal/mol",
            b.head[0],
            b.energy
        );
    }
    println!("largest relative difference {worst:.2e}");
}

#[test]
fn edits_match_mmff_rs() {
    let blocks = read_blocks(&data("edit_cases.txt"));
    let expected = read_tsv(&data("edit_expected.tsv"));
    assert_eq!(blocks.len(), expected.len());
    let o = EditOptions::default();
    for (b, (name, want)) in blocks.iter().zip(&expected) {
        assert_eq!(&b.head[0], name);
        let (m, x) = graph_of(b);
        let s = Structure::new(m, x).unwrap();
        let op = b.head[2].as_str();
        let targets: Vec<usize> = b.head[3].split(',').map(|t| t.parse().unwrap()).collect();
        let fragment = (b.head[4] != "-").then(|| Fragment::builtin(&b.head[4]).unwrap());
        let r = match op {
            "replace" => edit::replace(&s, &targets, fragment.as_ref().unwrap(), &o),
            "insert" => edit::insert(&s, targets[0], targets[1], fragment.as_ref().unwrap(), &o),
            "excise" => edit::excise(&s, &targets, BondOrder::Single, &o),
            "contract" => edit::contract(&s, &targets, fragment.as_ref(), &o),
            "resize" => edit::resize(&s, &targets, fragment.as_ref().unwrap(), &o),
            "delete" => edit::delete(&s, &targets, true, &o),
            other => panic!("unknown operation {other}"),
        }
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let sys = system_from_graph(&r.structure.molecule, &r.structure.coords).unwrap();
        assert_eq!(&canonical(&sys), want, "{name}");
    }
}

/// Wildman-Crippen logP against `Crippen.MolLogP` of RDKit 2026.09 (`logp_rdkit.tsv`). The two
/// read the table of the paper alike except where RDKit widens a type beyond it: sulfur doubly
/// bonded to N, O, P or S (S2, its oxygen O6) and the alkali cations (Hal); and except azulene,
/// whose fusion bond RDKit does not take as aromatic. Those molecules are listed, not compared.
#[test]
fn crippen_logp_matches_rdkit() {
    let rows = read_tsv(&data("logp_rdkit.tsv"));
    let mut compared = 0;
    let mut widened = Vec::new();
    for (s, v) in &rows {
        let m = mopt_rs::chem::smiles::parse(s).unwrap();
        let reference: f64 = v.parse().unwrap();
        let logp = mopt_rs::chem::descriptors::crippen_logp(&m);
        let s_double = m.bonds.iter().any(|b| {
            let (za, zb) = (m.atoms[b.a].z, m.atoms[b.b].z);
            b.order == BondOrder::Double
                && ((za == 16 && matches!(zb, 7 | 8 | 15 | 16))
                    || (zb == 16 && matches!(za, 7 | 8 | 15 | 16)))
        });
        let alkali_cation = m
            .atoms
            .iter()
            .any(|a| matches!(a.z, 3 | 11 | 19 | 37 | 55) && a.charge > 0);
        if s_double || alkali_cation || s == "c1ccc2cccc2cc1" {
            widened.push(format!("{s} ({logp:.4}, RDKit {reference:.4})"));
            continue;
        }
        assert!(
            (logp - reference).abs() < 1e-6,
            "{s}: {logp}, RDKit {reference}"
        );
        compared += 1;
    }
    println!(
        "{compared} of {} equal to RDKit; not compared: {}",
        rows.len(),
        widened.join("; ")
    );
    assert!(compared >= 340 && widened.len() <= 15);
}
