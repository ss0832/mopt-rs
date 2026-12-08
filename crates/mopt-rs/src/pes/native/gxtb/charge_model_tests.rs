//! Tests of the charge models by their energies (gate S7 of the plan): `switching`, the default
//! of the calculator, against `original`, the official program's, for connected molecules;
//! size consistency, continuity and derivatives where fragments separate.
//!
//! **What the numbers are** (energies with the calculator, `accuracy=1e-4`):
//!
//! - Connected molecules (also the noncovalent complexes): the switch is 1 for every bond and
//!   contact and the models differ by the finite stiffness only, as `1/s`. Reference records of
//!   R, U, RO and G: largest difference 1.6e-8, 1.6e-9, 1.6e-10 Eh at `s` = 1e5, 1e6, 1e7
//!   (LiH), charges 2.9e-8 e at 1e6; VCl4, a near-degenerate (Jahn-Teller) state whose SCF
//!   energy is reproducible to 1e-8 Eh only, is the one that does not fall as `1/s`.
//! - Neutral fragments: `original` keeps -8.7e-5 Eh (U, G) and -7.6e-5 Eh (RO) between CH2 and
//!   H2 at any distance; `switching` is `original` up to 12 Bohr and `fragment` from 18 Bohr on.
//! - Charged fragments are NOT size consistent without `eeqbc_fragment_charges`: a separated
//!   component takes its share `N_g Q/N` of the total charge, for Na+ and water +0.75 e on the
//!   water, an error of -2.0e-2 Eh from 25 Bohr on (`original`: -0.05 e and +1.6e-3 Eh).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::needless_range_loop)]

use std::collections::BTreeMap;

use faer::Mat;

use super::calculator::Gxtb;
use super::eeqbc;
use super::functional::{Functional, TermEnergies};
use super::geometry::GeometryLayer;
use super::options::{GxtbOptions, Reference};
use super::params::GxtbParams;
use super::scf::gates::{geometry_of, golden, seed_of};
use super::scf::{self, ElectronCount, Guess, ScfSolution, ScfState};
use crate::core_infra::json::JsonValue;
use crate::domain::{
    positions, Bohr, Element, EvalOutput, EvalRequest, MolecularSystem, SpinCharge,
};
use crate::error::MoptResult;
use crate::pes::calculator::Calculator;
use crate::pes::registry::CalculatorOptions;

type Settings<'a> = [(&'a str, &'a str)];
const ORIGINAL: &Settings<'static> = &[("eeqbc", "original")];
const SWITCHING: &Settings<'static> = &[("eeqbc", "switching")];
/// The official program's conversion factor (Bohr per Angstrom).
const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;

/// A structure to compare with the reference and the spin texture of its record.
struct Record {
    name: String,
    class: &'static str,
    reference: Reference,
    sys: MolecularSystem,
    texture: Option<String>,
}

fn items<'a>(doc: &'a JsonValue, key: &str) -> &'a [JsonValue] {
    doc.get(key).and_then(JsonValue::as_array).unwrap()
}

fn number(v: &JsonValue, key: &str) -> f64 {
    v.get(key).and_then(JsonValue::as_f64).unwrap()
}

fn text<'a>(v: &'a JsonValue, key: &str) -> &'a str {
    v.get(key).and_then(JsonValue::as_str).unwrap()
}

fn try_system(
    numbers: &[u8],
    coords: &[[f64; 3]],
    charge: i32,
    multiplicity: u32,
) -> MoptResult<MolecularSystem> {
    MolecularSystem::new(
        numbers
            .iter()
            .map(|&z| Element::from_atomic_number(z).unwrap())
            .collect(),
        &positions::<Bohr>(coords),
        SpinCharge {
            charge,
            multiplicity,
        },
        None,
    )
}

fn system(numbers: &[u8], coords: &[[f64; 3]], charge: i32, multiplicity: u32) -> MolecularSystem {
    try_system(numbers, coords, charge, multiplicity).unwrap()
}

/// The atomic numbers and the coordinates (Bohr) of `sys`.
fn atoms(sys: &MolecularSystem) -> (Vec<u8>, Vec<[f64; 3]>) {
    let x = sys.coords_flat_bohr();
    (
        sys.elements.iter().map(|e| e.atomic_number()).collect(),
        (0..sys.n_atoms())
            .map(|a| [x[3 * a], x[3 * a + 1], x[3 * a + 2]])
            .collect(),
    )
}

/// The calculator of `reference` with the settings `extra` (tight SCF).
fn calculator(
    reference: Reference,
    sys: &MolecularSystem,
    texture: Option<&str>,
    extra: &Settings<'_>,
) -> MoptResult<Gxtb> {
    let mut all = vec![("accuracy", "1e-4")];
    all.extend_from_slice(extra);
    if let Some(t) = texture {
        all.push(("spin_texture", t));
    }
    let options = CalculatorOptions {
        extra: all
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect(),
        ..CalculatorOptions::default()
    };
    Gxtb::new(
        GxtbOptions::parse(reference.calculator_name(), &options)?,
        sys,
    )
}

/// The energy of a structure with the settings `extra`.
fn energy_of(
    reference: Reference,
    sys: &MolecularSystem,
    texture: Option<&str>,
    extra: &Settings<'_>,
) -> MoptResult<f64> {
    Ok(calculator(reference, sys, texture, extra)?
        .evaluate(sys, &EvalRequest::ENERGY_ONLY)?
        .energy
        .value())
}

/// The SCF solution of a structure with the settings `extra`, from `start` where it is given,
/// and with `stability` its lowest orbital-Hessian eigenvalue inside the reference.
fn solution_of(
    reference: Reference,
    sys: &MolecularSystem,
    extra: &Settings<'_>,
    start: Option<ScfState>,
    stability: bool,
) -> MoptResult<(ScfSolution, Option<f64>)> {
    let calc = calculator(reference, sys, None, extra)?;
    let params = GxtbParams::get()?;
    let setup = calc.options().eeqbc_setup(sys)?;
    let geom = GeometryLayer::build(params, sys, &setup)?;
    let electrons = ElectronCount::of_structure(params, &geom.layout, sys.spin_charge)?;
    let guess = match start {
        Some(state) => Guess::Previous(state),
        None if reference == Reference::Generalized => {
            Guess::Texture(calc.options().texture(sys.n_atoms())?)
        }
        None => Guess::Eeqbc,
    };
    let functional = Functional { geom: &geom };
    let solution = scf::solve(
        &functional,
        reference,
        electrons,
        &calc.options().scf,
        guess,
        false,
    )?;
    let lowest = if stability {
        super::stability::analyze(&functional, &solution, false)?
            .classes
            .first()
            .map(|c| c.lowest)
    } else {
        None
    };
    Ok((solution, lowest))
}

/// The energy terms of a structure with the settings `extra`.
fn terms_of(reference: Reference, sys: &MolecularSystem, extra: &Settings<'_>) -> TermEnergies {
    solution_of(reference, sys, extra, None, false)
        .unwrap()
        .0
        .energies
}

/// Whether the energies of `original` and `switching` differ because their SCF runs end on
/// different solutions: each model, started from the converged state of the other one, then
/// reproduces the other's energy (to `gate`). The description has the energies and the lowest
/// eigenvalues inside the reference of both solutions (with `switching`).
fn another_scf_solution(r: &Record, accuracy: &str, gate: f64) -> MoptResult<(bool, String)> {
    let of = |model: &str, start: Option<ScfState>| {
        solution_of(
            r.reference,
            &r.sys,
            &[("eeqbc", model), ("accuracy", accuracy)],
            start,
            true,
        )
    };
    let (original, _) = of("original", None)?;
    let (switching, lowest) = of("switching", None)?;
    let (from_original, lowest_original) = of("switching", Some(original.state()))?;
    let (from_switching, _) = of("original", Some(switching.state()))?;
    let e = |s: &ScfSolution| s.energies.total();
    let (a, b) = (
        e(&from_original) - e(&original),
        e(&from_switching) - e(&switching),
    );
    Ok((
        (e(&switching) - e(&original)).abs() > gate && a.abs() <= gate && b.abs() <= gate,
        format!(
            "original {:.9} (switching from it {a:+.1e}, lowest eigenvalue {lowest_original:?}), \
             switching {:.9} (original from it {b:+.1e}, lowest eigenvalue {lowest:?})",
            e(&original),
            e(&switching)
        ),
    ))
}

/// The EEQ-BC charges of `sys` and, for `switching`, the weakest link of its capacitance
/// graph: the smallest `s l_AB` on a path of the strongest links (the bottleneck of the maximum
/// spanning tree; 0 for separated fragments, infinite for an atom). The charges differ from
/// those of `original` by about the charge that flows over the weakest link divided by it.
fn charges_and_link(sys: &MolecularSystem, extra: &Settings<'_>) -> (Vec<f64>, f64) {
    let calc = calculator(Reference::Generalized, sys, None, extra).unwrap();
    let (numbers, coords) = atoms(sys);
    let setup = calc.options().eeqbc_setup(sys).unwrap();
    let solution = eeqbc::solve(
        GxtbParams::get().unwrap(),
        &setup,
        &numbers,
        &coords,
        sys.spin_charge.charge,
    )
    .unwrap();
    let n = numbers.len();
    let mut link = f64::INFINITY;
    if solution.matrix.nrows() == 2 * n {
        // Prim's maximum spanning tree on the block -s L.
        let weight = |a: usize, b: usize| solution.matrix[(n + a, n + b)];
        let mut inside = vec![false; n];
        inside[0] = true;
        for _ in 1..n {
            let (mut best, mut at) = (f64::NEG_INFINITY, 0);
            for a in (0..n).filter(|&a| inside[a]) {
                for b in (0..n).filter(|&b| !inside[b]) {
                    if weight(a, b) > best {
                        best = weight(a, b);
                        at = b;
                    }
                }
            }
            inside[at] = true;
            link = link.min(best);
        }
    }
    (solution.charges, link)
}

fn class_of(numbers: &[u8], charge: i32) -> &'static str {
    let metal = numbers
        .iter()
        .any(|&z| matches!(z, 21..=30 | 39..=48 | 57..=80));
    match (numbers.len(), metal, charge) {
        (1, _, _) => "atom",
        (_, true, _) => "d- and f-block molecule",
        (_, false, 0) => "main-group molecule",
        (_, false, _) => "main-group ion",
    }
}

fn reference_of(unpaired: u32) -> Reference {
    if unpaired == 0 {
        Reference::Restricted
    } else {
        Reference::Unrestricted
    }
}

/// The records of the official set (R or U) and of the golden files of R, U, RO and G, the
/// nine molecules of the intermediates, and the charge and multiplicity set.
fn records() -> Vec<Record> {
    let mut out = Vec::new();
    for e in items(&golden("official"), "entries") {
        let (n, x) = geometry_of(e);
        let name = text(e, "name");
        let charge = number(e, "charge") as i32;
        let unpaired = number(e, "unpaired_electrons") as u32;
        out.push(Record {
            name: format!("official {name}"),
            class: if name.starts_with("nc") {
                "noncovalent complex"
            } else {
                class_of(&n, charge)
            },
            reference: reference_of(unpaired),
            sys: system(&n, &x, charge, unpaired + 1),
            texture: None,
        });
    }
    for file in ["R", "U", "RO", "G"] {
        for c in items(&golden(file), "cases") {
            let (n, x) = geometry_of(c);
            let name = text(c, "name");
            let charge = number(c, "charge") as i32;
            let texture = (file == "G").then(|| {
                seed_of(name, n.len())
                    .directions
                    .iter()
                    .enumerate()
                    .map(|(a, d)| format!("{}:{},{},{}", a + 1, d[0], d[1], d[2]))
                    .collect::<Vec<_>>()
                    .join("/")
            });
            out.push(Record {
                name: format!("{file} {name}"),
                class: class_of(&n, charge),
                reference: Reference::parse(file).unwrap(),
                sys: system(&n, &x, charge, number(c, "multiplicity") as u32),
                texture,
            });
        }
    }
    for c in items(&golden("intermediates"), "cases") {
        let (n, x) = geometry_of(c);
        out.push(Record {
            name: format!("intermediates {}", text(c, "name")),
            class: class_of(&n, 0),
            reference: Reference::Restricted,
            sys: system(&n, &x, 0, 1),
            texture: None,
        });
    }
    let doc = golden("charge_multiplicity");
    for e in items(&doc, "entries") {
        let (kind, molecule) = (text(e, "reference_kind"), text(e, "system"));
        let (n, x) = geometry_of(doc.get("geometries").unwrap().get(molecule).unwrap());
        let charge = number(e, "charge") as i32;
        let multiplicity = number(e, "multiplicity") as u32;
        let Ok(sys) = try_system(&n, &x, charge, multiplicity) else {
            continue;
        };
        out.push(Record {
            name: format!("charges {molecule} {charge:+} {multiplicity} {kind}"),
            class: "charge and multiplicity set",
            reference: Reference::parse(kind).unwrap(),
            sys,
            texture: None,
        });
    }
    out
}

/// The energy differences `switching - original` of a set of structures.
#[derive(Default)]
struct Comparison {
    /// (class, reference) -> the differences at every stiffness.
    groups: BTreeMap<(String, &'static str), Vec<Vec<f64>>>,
    worst: Vec<f64>,
    worst_charge: f64,
    refused: usize,
    above: Vec<String>,
    /// The structures of which one model gives an energy and another an error.
    failed: Vec<String>,
    /// The structures whose models end on different SCF solutions ([`another_scf_solution`]).
    other: Vec<String>,
    /// The SCF accuracy (empty: 1e-4).
    accuracy: &'static str,
}

impl Comparison {
    /// Compare one structure; differences above `gate` (Eh) at the default stiffness are looked
    /// into and listed (at another one an open f shell can end at another SCF solution, EsCl3 of
    /// the official set 3.5e-6 Eh lower; the differences there are printed).
    /// The energy with `original` (`None`: the structure is refused).
    fn add(&mut self, r: &Record, stiffness: &[&str], gate: f64) -> Option<f64> {
        let texture = r.texture.as_deref();
        let accuracy = if self.accuracy.is_empty() {
            "1e-4"
        } else {
            self.accuracy
        };
        let begun = std::time::Instant::now();
        let of = |extra: &[(&str, &str)]| {
            let mut all = extra.to_vec();
            all.push(("accuracy", accuracy));
            energy_of(r.reference, &r.sys, texture, &all)
        };
        let original = of(ORIGINAL);
        let switched: Vec<MoptResult<f64>> = stiffness
            .iter()
            .map(|s| of(&[("eeqbc", "switching"), ("eeqbc_s", s)]))
            .collect();
        let seconds = begun.elapsed().as_secs_f64();
        if seconds > 20.0 {
            println!("  {}: {seconds:.0} s", r.name);
        }
        let (Ok(original), true) = (&original, switched.iter().all(Result::is_ok)) else {
            // A structure refused by both models; an SCF that fails for one of them is said.
            if original.is_ok() || switched.iter().any(Result::is_ok) {
                self.failed.push(format!(
                    "{}: original {original:?}, switching {switched:?}",
                    r.name
                ));
            } else {
                self.refused += 1;
                if let Err(e) = &original {
                    println!("  {}: {e}", r.name);
                }
            }
            return None;
        };
        let original = *original;
        self.worst.resize(stiffness.len(), 0.0);
        let d: Vec<f64> = switched.iter().flatten().map(|e| e - original).collect();
        let (q0, _) = charges_and_link(&r.sys, ORIGINAL);
        let (q, link) = charges_and_link(&r.sys, SWITCHING);
        let dq = q
            .iter()
            .zip(&q0)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        self.worst_charge = self.worst_charge.max(dq);
        println!(
            "{:<38} {:<2} {original:>18.9} dE {}  max dq {dq:.1e}  weakest link {link:.1e}",
            r.name,
            r.reference.letter(),
            d.iter()
                .map(|x| format!("{x:>9.1e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let judged = stiffness
            .iter()
            .zip(&d)
            .filter(|(s, _)| **s == "1e6" || !stiffness.contains(&"1e6"));
        if judged.into_iter().any(|(_, x)| x.abs() > gate) {
            let line = format!(
                "{} ({}): {:?} Eh, max dq {dq:.1e}, weakest link {link:.1e}",
                r.name,
                r.reference.letter(),
                d
            );
            match another_scf_solution(r, accuracy, gate) {
                Ok((true, what)) => {
                    self.other.push(format!("{line}; {what}"));
                    return Some(original);
                }
                Ok((false, what)) => self.above.push(format!("{line}; {what}")),
                Err(e) => self.above.push(format!("{line}; {e}")),
            }
        }
        for (w, x) in self.worst.iter_mut().zip(&d) {
            *w = w.max(x.abs());
        }
        self.groups
            .entry((r.class.to_string(), r.reference.letter()))
            .or_default()
            .push(d);
        Some(original)
    }

    fn report(&self, stiffness: &[&str]) {
        println!("\nclass, reference: number, largest |dE| (mean |dE|) at s = {stiffness:?}");
        for ((class, letter), all) in &self.groups {
            let stat = |k: usize| {
                let largest = all.iter().fold(0.0_f64, |m, d| m.max(d[k].abs()));
                let mean = all.iter().map(|d| d[k].abs()).sum::<f64>() / all.len() as f64;
                format!("{largest:.1e} ({mean:.1e})")
            };
            println!(
                "{class:<30} {letter:<2} {:>4}: {}",
                all.len(),
                (0..stiffness.len())
                    .map(stat)
                    .collect::<Vec<_>>()
                    .join("  ")
            );
        }
        println!(
            "{} refused by both models; largest |dE| {:?}, largest |dq| at 1e6 {:.1e}; above the \
             gate: {:#?}; energies of one model only: {:#?}; another SCF solution (not counted): \
             {:#?}",
            self.refused, self.worst, self.worst_charge, self.above, self.failed, self.other
        );
    }
}

/// The energies of `eeqbc=switching` (stiffness 1e5, 1e6 and 1e7) against those of
/// `eeqbc=original` for every record of the reference data of mopt-rs, all four references
/// (gate 1e-6 Eh at 1e6; the numbers are in the module documentation).
#[test]
fn switching_energies_are_those_of_the_original_model_for_connected_molecules() {
    const STIFFNESS: [&str; 3] = ["1e5", "1e6", "1e7"];
    let mut all = Comparison::default();
    for r in records() {
        all.add(&r, &STIFFNESS, 1e-6);
    }
    all.report(&STIFFNESS);
    assert!(all.above.is_empty(), "{:?}", all.above);
    assert!(all.failed.is_empty(), "{:?}", all.failed);
    let w = &all.worst;
    assert!(w[0] <= 3e-8 && w[1] <= 1e-8 && w[2] <= 3e-8, "{w:?}");
    assert!(all.worst_charge <= 1e-7, "{:e}", all.worst_charge);
}

/// The whole official set of gxtb-rs (`validation/oracle/official-v2.0.1`: distorted molecules,
/// drugs, noncovalent complexes, organometallics), gate 1e-6 Eh. The set is not part of
/// mopt-rs: the test reads the directory of the environment variable `MOPT_GXTB_ORACLE` and
/// does nothing without it.
#[test]
fn switching_energies_are_those_of_the_original_model_for_the_official_set() {
    let Ok(dir) = std::env::var("MOPT_GXTB_ORACLE") else {
        println!("MOPT_GXTB_ORACLE is not set: nothing to compare");
        return;
    };
    const STIFFNESS: [&str; 3] = ["1e5", "1e6", "1e7"];
    let mut all = Comparison {
        accuracy: "1e-2",
        ..Comparison::default()
    };
    let mut from_program: Vec<(f64, String)> = Vec::new();
    for set in ["noncovalent", "drug", "organometallic", "distorted"] {
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(format!("{dir}/{set}"))
            .unwrap()
            .map(|f| f.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .collect();
        files.sort();
        for path in files {
            let doc = JsonValue::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
            let Some(input) = doc.get("input") else {
                continue;
            };
            let Some(geometry) = input.get("geometry") else {
                continue;
            };
            let numbers: Vec<u8> = items(geometry, "symbols")
                .iter()
                .map(|s| {
                    Element::parse_token(s.as_str().unwrap())
                        .unwrap()
                        .atomic_number()
                })
                .collect();
            let coords: Vec<[f64; 3]> = items(geometry, "angstrom")
                .iter()
                .map(|row| {
                    let v: Vec<f64> = row
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap() * BOHR_PER_ANGSTROM)
                        .collect();
                    [v[0], v[1], v[2]]
                })
                .collect();
            let charge = number(&doc, "charge") as i32;
            let unpaired = number(&doc, "uhf") as u32;
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            let record = Record {
                name: format!("{set} {name}"),
                class: match (set, charge) {
                    ("distorted", 0) => "distorted, neutral",
                    ("distorted", _) => "distorted, ions",
                    ("noncovalent", 0) => "noncovalent, neutral",
                    ("noncovalent", _) => "noncovalent, ions",
                    ("organometallic", 0) => "organometallic, neutral",
                    ("organometallic", _) => "organometallic, ions",
                    (_, 0) => "drug, neutral",
                    _ => "drug, ions",
                },
                reference: reference_of(unpaired),
                sys: system(&numbers, &coords, charge, unpaired + 1),
                texture: None,
            };
            let found = all.add(&record, &STIFFNESS, 1e-6);
            let official = input.get("total_eh").and_then(JsonValue::as_f64);
            if let (Some(e), Some(official)) = (found, official) {
                from_program.push(((e - official).abs(), record.name));
            }
        }
    }
    all.report(&STIFFNESS);
    from_program.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!(
        "original against the official program, {} structures: the largest {:?}",
        from_program.len(),
        &from_program[..from_program.len().min(12)]
    );
    assert!(all.above.is_empty(), "{:?}", all.above);
}

/// Two fragments with their references, and the reference of both together.
struct Probe {
    name: String,
    reference: Reference,
    fragments: Vec<(Reference, MolecularSystem)>,
}

impl Probe {
    fn charge(&self) -> i32 {
        self.fragments.iter().map(|f| f.1.spin_charge.charge).sum()
    }

    /// The second fragment moved by `distance` along x.
    fn joined(&self, distance: f64) -> MolecularSystem {
        let mut numbers = Vec::new();
        let mut coords = Vec::new();
        for (k, (_, s)) in self.fragments.iter().enumerate() {
            let (n, x) = atoms(s);
            numbers.extend(n);
            coords.extend(x.iter().map(|p| [p[0] + distance * k as f64, p[1], p[2]]));
        }
        let unpaired: u32 = self
            .fragments
            .iter()
            .map(|f| f.1.spin_charge.multiplicity - 1)
            .sum();
        system(&numbers, &coords, self.charge(), unpaired + 1)
    }

    /// `eeqbc_fragments` and `eeqbc_fragment_charges`.
    fn partition(&self) -> (String, String) {
        let range = |a: usize, b: usize| {
            if a == b {
                format!("{a}")
            } else {
                format!("{a}-{b}")
            }
        };
        let first = self.fragments[0].1.n_atoms();
        let all: usize = self.fragments.iter().map(|f| f.1.n_atoms()).sum();
        (
            format!("{}/{}", range(1, first), range(first + 1, all)),
            self.fragments
                .iter()
                .map(|f| f.1.spin_charge.charge.to_string())
                .collect::<Vec<_>>()
                .join(","),
        )
    }
}

/// The probes of `gxtb_size_consistency.json` (CH2 + H2 with U, RO and, as the U one, G; water
/// dimer; Na+ Cl-) and Na+ with the water of the official complex.
fn probes() -> Vec<Probe> {
    let mut out: Vec<Probe> = Vec::new();
    for p in items(&golden("size_consistency"), "probes") {
        let kind = text(p, "dimer_reference_kind");
        let fragments: Vec<(Reference, MolecularSystem)> = items(p, "fragments")
            .iter()
            .map(|f| {
                let (n, x) = geometry_of(f);
                (
                    Reference::parse(text(f, "reference_kind")).unwrap(),
                    system(
                        &n,
                        &x,
                        number(f, "charge") as i32,
                        number(f, "multiplicity") as u32,
                    ),
                )
            })
            .collect();
        if kind == "U" {
            out.push(Probe {
                name: text(p, "probe").to_string(),
                reference: Reference::Generalized,
                fragments: fragments
                    .iter()
                    .map(|(_, s)| (Reference::Generalized, s.clone()))
                    .collect(),
            });
        }
        out.push(Probe {
            name: text(p, "probe").to_string(),
            reference: Reference::parse(kind).unwrap(),
            fragments,
        });
    }
    let e = golden("official");
    let e = items(&e, "entries")
        .iter()
        .find(|e| text(e, "name") == "nc32_na_water")
        .unwrap();
    let (n, x) = geometry_of(e);
    let rest: Vec<usize> = (0..n.len()).filter(|&a| n[a] != 11).collect();
    out.push(Probe {
        name: "H2O + Na+".to_string(),
        reference: Reference::Restricted,
        fragments: vec![
            (
                Reference::Restricted,
                system(
                    &rest.iter().map(|&a| n[a]).collect::<Vec<_>>(),
                    &rest.iter().map(|&a| x[a]).collect::<Vec<_>>(),
                    0,
                    1,
                ),
            ),
            (Reference::Restricted, system(&[11], &[[0.0; 3]], 1, 1)),
        ],
    });
    out
}

/// The models to compare for a probe: with their names.
fn models<'a>(
    partition: &'a (String, String),
    ions: bool,
) -> Vec<(&'a str, Vec<(&'a str, &'a str)>)> {
    let of = |model: &'a str| {
        vec![
            ("eeqbc", model),
            ("eeqbc_fragments", partition.0.as_str()),
            ("eeqbc_fragment_charges", partition.1.as_str()),
        ]
    };
    let mut out = vec![
        ("original", ORIGINAL.to_vec()),
        ("switching", SWITCHING.to_vec()),
        ("fragment", of("fragment")),
    ];
    if ions {
        out.push(("switching + fragment charges", of("switching")));
    }
    out
}

/// Separated fragments, where the models are meant to differ: `E(AB) - E(A) - E(B)` with
/// `original`, `switching` and `fragment` over the distance, and the gate of the plan: CH2 + H2
/// additive at 25, 50 and 200 Bohr.
///
/// The gate asks for 1e-9 Eh. `switching` and `fragment` agree to 2e-11 Eh at all three
/// distances; at 50 and 200 Bohr both are additive to 1e-9 Eh; at 25 Bohr both leave -3.9e-8 Eh
/// (U, G; RO -4.2e-8), the interaction itself (dispersion -1.2e-7, multipoles +8.1e-8, charges
/// -7.3e-8, printed by term): the gate is not applicable there.
#[test]
fn switching_is_size_consistent_where_the_original_model_is_not() {
    for probe in &probes() {
        let partition = probe.partition();
        let ions = probe.fragments.iter().any(|f| f.1.spin_charge.charge != 0);
        let models = models(&partition, ions);
        let n_first = probe.fragments[0].1.n_atoms();
        let isolated: f64 = probe
            .fragments
            .iter()
            .map(|(r, s)| energy_of(*r, s, None, ORIGINAL).unwrap())
            .sum();
        let of_switching: f64 = probe
            .fragments
            .iter()
            .map(|(r, s)| energy_of(*r, s, None, SWITCHING).unwrap())
            .sum();
        println!(
            "{} ({}): E(A) + E(B) = {isolated:.10} (switching {:+.1e}); E(AB) - E(A) - E(B) (Eh) \
             with {}",
            probe.name,
            probe.reference.letter(),
            of_switching - isolated,
            models.iter().map(|m| m.0).collect::<Vec<_>>().join(" | ")
        );
        assert!((of_switching - isolated).abs() < 1e-8);
        let mut last = Vec::new();
        for distance in [
            8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 25.0, 50.0, 100.0, 200.0,
        ] {
            let sys = probe.joined(distance);
            last = models
                .iter()
                .map(|(_, extra)| energy_of(probe.reference, &sys, None, extra).unwrap() - isolated)
                .collect();
            let (q, link) = charges_and_link(&sys, SWITCHING);
            let (q0, _) = charges_and_link(&sys, ORIGINAL);
            let total = |q: &[f64]| q[..n_first].iter().sum::<f64>();
            println!(
                "  {distance:>5.0} Bohr: {}   (charge of A: original {:+.5}, switching {:+.5}; \
                 weakest link {link:.1e})",
                last.iter()
                    .map(|e| format!("{e:+.4e}"))
                    .collect::<Vec<_>>()
                    .join(" | "),
                total(&q0),
                total(&q)
            );
            if probe.name.starts_with("CH2") && [25.0, 50.0, 200.0].contains(&distance) {
                let terms = |extra: &Settings<'_>| {
                    let ab = terms_of(probe.reference, &sys, extra);
                    let parts: Vec<TermEnergies> = probe
                        .fragments
                        .iter()
                        .map(|(r, s)| terms_of(*r, s, extra_of_fragment(extra)))
                        .collect();
                    let of =
                        |f: fn(&TermEnergies) -> f64| f(&ab) - parts.iter().map(f).sum::<f64>();
                    (
                        of(TermEnergies::total),
                        of(|e| e.dispersion_two_body + e.dispersion_three_body),
                        of(|e| e.aes),
                        of(|e| e.first_order + e.second_order),
                    )
                };
                let (total, dispersion, aes, coulomb) = terms(SWITCHING);
                println!(
                    "        switching {total:+.3e}: dispersion {dispersion:+.3e}, multipoles \
                     {aes:+.3e}, charges {coulomb:+.3e}; switching - fragment {:+.1e}",
                    last[1] - last[2]
                );
                assert!((last[1] - last[2]).abs() <= 1e-9, "{last:?}");
                if distance > 25.0 {
                    assert!(
                        last[1].abs() <= 1e-9 && last[2].abs() <= 1e-9,
                        "{distance}: {last:?}"
                    );
                }
            }
        }
        if ions {
            // The fragment charges make `switching` the model of the fragments.
            assert!((last[3] - last[2]).abs() < 1e-8, "{last:?}");
        } else {
            // 200 Bohr: no interaction is left but that of the dipoles (1e-7 Eh).
            assert!(last[1].abs() < 5e-7 && last[2].abs() < 5e-7, "{last:?}");
        }
    }
}

/// The settings of a fragment alone (`eeqbc_fragments` belongs to the pair).
fn extra_of_fragment<'a>(extra: &'a Settings<'a>) -> &'a Settings<'a> {
    &extra[..1]
}

/// The scan 5 to 80 Bohr: the energy is continuous and the charges are bounded, for CH2 + H2
/// (neutral), Na+ with water (with and without the fragment charges) and Na+ Cl- (with them).
/// Continuity is judged by refining the steps of the part where the models separate: the largest
/// change per step falls with the step.
#[test]
fn the_energy_is_continuous_and_the_charges_are_bounded_along_a_scan() {
    let mut failed = Vec::new();
    for probe in &probes() {
        if probe.name.starts_with("H2O + H2O") || probe.reference == Reference::Generalized {
            continue;
        }
        let partition = probe.partition();
        let ions = probe.fragments.iter().any(|f| f.1.spin_charge.charge != 0);
        for (model, extra) in models(&partition, ions) {
            if probe.name.starts_with("Na+") && model == "fragment" {
                continue;
            }
            let energy =
                |r: f64| energy_of(probe.reference, &probe.joined(r), None, &extra).unwrap();
            let largest_charge = |r: f64| {
                charges_and_link(&probe.joined(r), &extra)
                    .0
                    .iter()
                    .fold(0.0_f64, |m, q| m.max(q.abs()))
            };
            // 5 to 80 Bohr in steps of 0.5.
            let coarse: Vec<(f64, f64)> = (0..=150)
                .map(|k| 5.0 + 0.5 * f64::from(k))
                .map(|r| (r, energy(r)))
                .collect();
            let charge = coarse
                .iter()
                .fold(0.0_f64, |m, (r, _)| m.max(largest_charge(*r)));
            // The largest change per step over 12 to 26 Bohr with steps of 0.4, 0.2, 0.1.
            let jump = |h: f64| {
                let n = (14.0 / h).round() as usize;
                let e: Vec<f64> = (0..=n).map(|k| energy(12.0 + h * k as f64)).collect();
                e.windows(2)
                    .enumerate()
                    .map(|(k, w)| ((w[1] - w[0]).abs(), 12.0 + h * k as f64))
                    .fold((0.0, 0.0), |m, x| if x.0 > m.0 { x } else { m })
            };
            let jumps = [jump(0.4), jump(0.2), jump(0.1)];
            println!(
                "{} ({}) {model}: largest |q| {charge:.3}; largest change per step of 0.4, 0.2, \
                 0.1 Bohr (at): {}; E(80) - E(5) = {:+.4e}",
                probe.name,
                probe.reference.letter(),
                jumps
                    .iter()
                    .map(|(d, r)| format!("{d:.2e} ({r:.1})"))
                    .collect::<Vec<_>>()
                    .join(", "),
                coarse[150].1 - coarse[0].1
            );
            let continuous = jumps[2].0 < 0.7 * jumps[1].0 && jumps[1].0 < 0.7 * jumps[0].0;
            if charge >= 2.0 || !continuous {
                failed.push(format!(
                    "{} ({}) {model}: |q| {charge}, {jumps:?}",
                    probe.name,
                    probe.reference.letter()
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Gradient (1e-7) and Hessian (1e-6) of `switching` against differences inside the switching
/// interval, all four references: CH2 + H2 with U, RO and G at 13 to 17 Bohr (weakest link
/// from 1e1 to 1e-4), water and Na+ with R at 18.5 to 20.5 Bohr.
#[test]
fn derivatives_agree_with_differences_inside_the_switching_interval() {
    let (mut worst_g, mut worst_h) = (0.0_f64, 0.0_f64);
    for probe in &probes() {
        let distances: &[f64] = match (probe.name.as_str(), probe.reference) {
            (n, _) if n.starts_with("CH2") => &[13.0, 14.5, 15.5, 16.5],
            ("H2O + Na+", _) => &[18.5, 19.5, 20.5],
            _ => continue,
        };
        for &distance in distances {
            let sys = probe.joined(distance);
            let (numbers, coords) = atoms(&sys);
            let (charge, multiplicity) = (sys.spin_charge.charge, sys.spin_charge.multiplicity);
            let moved = |k: usize, h: f64| {
                let mut x = coords.clone();
                x[k / 3][k % 3] += h;
                system(&numbers, &x, charge, multiplicity)
            };
            let tight: &Settings<'_> = &[("eeqbc", "switching"), ("accuracy", "1e-7")];
            let evaluate = |s: &MolecularSystem, request: &EvalRequest| -> EvalOutput {
                calculator(probe.reference, s, None, tight)
                    .unwrap()
                    .evaluate(s, request)
                    .unwrap()
            };
            let n = 3 * numbers.len();
            let analytic = evaluate(&sys, &EvalRequest::ENERGY_GRAD_HESS);
            let g = &analytic.gradient_bohr;
            let hessian = analytic.hessian_bohr.as_ref().unwrap();
            let energy = |k: usize, h: f64| {
                evaluate(&moved(k, h), &EvalRequest::ENERGY_ONLY)
                    .energy
                    .value()
            };
            let gradient =
                |k: usize, h: f64| evaluate(&moved(k, h), &EvalRequest::ENERGY_GRAD).gradient_bohr;
            let (mut dg, mut dh) = (0.0_f64, 0.0_f64);
            let mut numerical = Mat::<f64>::zeros(n, n);
            for k in 0..n {
                let first = |h: f64| (energy(k, h) - energy(k, -h)) / (2.0 * h);
                let h = 4e-3;
                let e1 = (4.0 * first(h) - first(2.0 * h)) / 3.0;
                dg = dg.max((g[k] - e1).abs());
                let h = 2e-3;
                let (p, m, pp, mm) = (
                    gradient(k, h),
                    gradient(k, -h),
                    gradient(k, 2.0 * h),
                    gradient(k, -2.0 * h),
                );
                for j in 0..n {
                    let d1 = (p[j] - m[j]) / (2.0 * h);
                    let d2 = (pp[j] - mm[j]) / (4.0 * h);
                    numerical[(j, k)] = (4.0 * d1 - d2) / 3.0;
                }
            }
            for j in 0..n {
                for k in 0..n {
                    dh = dh.max((hessian[(j, k)] - numerical[(j, k)]).abs());
                }
            }
            let (_, link) = charges_and_link(&sys, SWITCHING);
            let size = g.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            println!(
                "{} ({}) {distance} Bohr, weakest link {link:.1e}: gradient {dg:.1e} (largest \
                 {size:.1e}), Hessian {dh:.1e}",
                probe.name,
                probe.reference.letter()
            );
            worst_g = worst_g.max(dg);
            worst_h = worst_h.max(dh);
        }
    }
    println!("largest deviation: gradient {worst_g:.1e}, Hessian {worst_h:.1e}");
    assert!(
        worst_g <= 1e-7 && worst_h <= 1e-6,
        "{worst_g:e} {worst_h:e}"
    );
}
