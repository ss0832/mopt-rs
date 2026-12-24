//! Molden files: the structure, the Gaussian basis, the molecular orbitals and the normal modes
//! of one structure (written and read), and the spinors of the generalized reference beside
//! them (`<stem>_spinors.json`).
//!
//! The format is that of the program Molden (G. Schaftenaar, J. H. Noordik, J. Comput.-Aided
//! Mol. Des. 2000, 14, 123; the description of the format that comes with it). Sections:
//!
//! - `[Title]`: free text. mopt-rs writes what the file holds there, the hash of the structure
//!   the orbitals were computed at (`structure hash: 0123456789abcdef`), and, where the
//!   orbitals are orthonormal in another metric than the overlap of the basis (g-xTB with a
//!   floored overlap), `max |C^T S C - 1|` with the true overlap.
//! - `[Atoms] AU`: `symbol index Z x y z` (Bohr).
//! - `[GTO]`: per atom its shells, `l n 1.00` and `n` lines `exponent coefficient`, the
//!   coefficients those of normalized primitives (each contracted function is normalized by
//!   the reader). **Every atom has its own shells**: the q-vSZP basis of g-xTB depends on the
//!   charge of every atom, so two atoms of one element have different contractions, and the
//!   basis written is that of exactly this structure.
//! - `[5D7F]` (and `[9G]` for g shells): spherical functions. Their order in the file is
//!   Molden's, `d: d0, d+1, d-1, d+2, d-2`; `f: f0, f+1, f-1, f+2, f-2, f+3, f-3`; p as `x, y, z`;
//!   the real solid harmonics have the usual signs (`d+1 = xz`, `d-2 = xy`, `f-3 = y(3x^2 -
//!   y^2)`, ...), so that mopt-rs's order `m = -l, ..., l` ([`crate::domain::GaussianBasis`]) is
//!   only permuted ([`MOLDEN_ORDER`]).
//! - `[MO]`: per orbital `Sym=`, `Ene=` (Hartree), `Spin=` (`Alpha` or `Beta`), `Occup=` and
//!   the coefficients `index value`. A closed shell is written as one set with occupations up to
//!   2, an open shell (U, RO) as the alpha and then the beta set. Spinors (the generalized
//!   reference) do not fit the format: the file holds the natural orbitals of the charge density
//!   (real, `Ene= 0`, occupations 0 to 2 summing to the electrons), and the spinors go to
//!   `<stem>_spinors.json` ([`spinors_json`]).
//! - `[FREQ]` (cm^-1, imaginary ones negative), `[FR-COORD]` (Bohr) and `[FR-NORM-COORD]`
//!   (`vibration k` and the Cartesian displacements of every atom); `[INT]`: the infrared
//!   intensity of every mode (km/mol), where it was computed.
//!
//! The reader takes these sections (coordinates in AU or Angstrom, spherical d and f functions
//! only, coefficients with `E` or `D` exponents) and returns the orbitals in mopt-rs's order
//! of the atomic orbitals.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.4.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use faer::Col;

use crate::core_infra::json::JsonValue;
use crate::domain::{
    structure_hash, Element, GaussianBasis, GaussianShell, MolecularSystem, Orbitals, Units,
};
use crate::error::{MoptError, MoptResult};

/// For every angular momentum (s to g), the component of mopt-rs's order (`m = -l..l`; p:
/// y, z, x) that stands at each place of Molden's order.
pub const MOLDEN_ORDER: [&[usize]; 5] = [
    &[0],
    &[2, 0, 1],
    &[2, 3, 1, 4, 0],
    &[3, 4, 2, 5, 1, 6, 0],
    &[4, 5, 3, 6, 2, 7, 1, 8, 0],
];

const SHELL_LETTERS: [&str; 5] = ["s", "p", "d", "f", "g"];

/// The normal modes of a structure as written to a Molden file.
#[derive(Debug, Clone, PartialEq)]
pub struct MoldenModes {
    /// Wavenumbers (cm^-1; imaginary ones negative).
    pub wavenumbers: Vec<f64>,
    /// Cartesian displacements of every mode (length `3N`).
    pub displacements: Vec<Vec<f64>>,
    /// Infrared intensities (km/mol) where they are known (`[INT]`, one number per mode).
    pub infrared: Option<Vec<f64>>,
}

/// One molecular orbital as a Molden file holds it.
#[derive(Debug, Clone, PartialEq)]
pub struct MoldenOrbital {
    /// The symmetry label (`Sym=`).
    pub symmetry: String,
    /// Energy (Hartree).
    pub energy: f64,
    /// Beta spin (`Spin= Beta`).
    pub beta: bool,
    /// Occupation.
    pub occupation: f64,
    /// Coefficients in mopt-rs's order of the atomic orbitals.
    pub coefficients: Vec<f64>,
}

/// What a Molden file holds.
#[derive(Debug, Clone, PartialEq)]
pub struct MoldenFile {
    /// The lines of `[Title]`.
    pub title: Vec<String>,
    /// The atoms.
    pub elements: Vec<Element>,
    /// Their positions (Bohr).
    pub coords_bohr: Vec<[f64; 3]>,
    /// The basis (`[GTO]`), in mopt-rs's order of the atomic orbitals.
    pub basis: Option<GaussianBasis>,
    /// The orbitals (`[MO]`).
    pub orbitals: Vec<MoldenOrbital>,
    /// The normal modes (`[FREQ]`, `[FR-NORM-COORD]`).
    pub modes: Option<MoldenModes>,
    /// The hash of the structure of the orbitals, from the title.
    pub structure_hash: Option<u64>,
}

fn number(x: f64) -> String {
    // Twelve significant digits after the point: the orbitals keep their normalization to
    // about 1e-12.
    format!("{x:.12E}")
}

/// The text of a Molden file of `sys` with `orbitals` (their basis is needed) and `modes`
/// (either may be missing); `comments` go to the title. Orbitals of another structure than
/// `sys` (by their hash) are refused.
pub fn molden_text(
    sys: &MolecularSystem,
    orbitals: Option<&Orbitals>,
    modes: Option<&MoldenModes>,
    comments: &[String],
) -> MoptResult<String> {
    let mut out = String::from("[Molden Format]\n[Title]\n");
    for c in comments {
        for line in c.lines() {
            let _ = writeln!(out, "{line}");
        }
    }
    let x = sys.coords_flat_bohr();
    if let Some(o) = orbitals {
        let hash = o.structure_hash.ok_or_else(|| {
            MoptError::config("Molden file: the orbitals do not say which structure they belong to")
        })?;
        if hash != structure_hash(sys) {
            return Err(MoptError::config(
                "Molden file: the orbitals were computed at another structure than the one \
                 written (their basis belongs to that structure)",
            ));
        }
        let _ = writeln!(
            out,
            "{} orbitals; structure hash: {hash:016x}",
            o.label.as_deref().unwrap_or("molecular")
        );
        if let Some(d) = o.metric_deviation {
            let _ = writeln!(
                out,
                "the SCF metric was floored (two atoms nearly on top of each other): max |C^T S \
                 C - 1| with the true overlap of the basis = {d:.3e}"
            );
        }
        if o.spinors.is_some() {
            let _ = writeln!(
                out,
                "generalized (two-component) reference: [MO] holds the natural orbitals of the \
                 charge density; the spinors are in <stem>_spinors.json"
            );
        }
    }
    out.push_str("[Atoms] AU\n");
    for (a, e) in sys.elements.iter().enumerate() {
        let _ = writeln!(
            out,
            "{:<3} {:>5} {:>3} {:>20.12} {:>20.12} {:>20.12}",
            e.symbol(),
            a + 1,
            e.atomic_number(),
            x[3 * a],
            x[3 * a + 1],
            x[3 * a + 2]
        );
    }
    if let Some(o) = orbitals {
        let basis = o.basis.as_ref().ok_or_else(|| {
            MoptError::unsupported(
                "Molden file: the calculator does not say in which Gaussian basis its orbitals \
                 are",
            )
        })?;
        write_basis(&mut out, basis, sys.n_atoms())?;
        write_orbitals(&mut out, basis, o)?;
    }
    if let Some(m) = modes {
        write_modes(&mut out, sys, m)?;
    }
    Ok(out)
}

fn write_basis(out: &mut String, basis: &GaussianBasis, atoms: usize) -> MoptResult<()> {
    if basis.shells.iter().any(|s| s.l > 4 || s.atom >= atoms) {
        return Err(MoptError::unsupported(
            "Molden file: shells beyond g, or on atoms the structure does not have",
        ));
    }
    if basis.shells.iter().any(|s| s.cartesian && s.l > 1) {
        return Err(MoptError::unsupported(
            "Molden file: mopt-rs writes spherical functions only (these orbitals are in \
             Cartesian ones, from the file of another program)",
        ));
    }
    out.push_str("[GTO]\n");
    for a in 0..atoms {
        let _ = writeln!(out, "{:>5} 0", a + 1);
        for s in basis.shells.iter().filter(|s| s.atom == a) {
            let _ = writeln!(out, " {} {:>3} 1.00", SHELL_LETTERS[s.l], s.exponents.len());
            for (e, c) in s.exponents.iter().zip(&s.coefficients) {
                let _ = writeln!(out, " {:>22} {:>22}", number(*e), number(*c));
            }
        }
        out.push('\n');
    }
    out.push_str("[5D7F]\n");
    if basis.shells.iter().any(|s| s.l == 4) {
        out.push_str("[9G]\n");
    }
    Ok(())
}

/// The permutation of the atomic orbitals of `basis` into Molden's order: entry `k` of the
/// file is mopt-rs's atomic orbital `order[k]`.
fn molden_permutation(basis: &GaussianBasis) -> Vec<usize> {
    // The file lists the shells atom by atom.
    let mut first = Vec::with_capacity(basis.shells.len());
    let mut ao = 0;
    for s in &basis.shells {
        first.push(ao);
        ao += 2 * s.l + 1;
    }
    let mut shells: Vec<usize> = (0..basis.shells.len()).collect();
    shells.sort_by_key(|&k| basis.shells[k].atom);
    shells
        .into_iter()
        .flat_map(|k| {
            let (l, start) = (basis.shells[k].l, first[k]);
            MOLDEN_ORDER[l].iter().map(move |&c| start + c)
        })
        .collect()
}

fn write_orbitals(out: &mut String, basis: &GaussianBasis, o: &Orbitals) -> MoptResult<()> {
    let order = molden_permutation(basis);
    out.push_str("[MO]\n");
    let sets: Vec<(bool, &crate::domain::OrbitalSet)> = match &o.beta {
        Some(beta) if o.spinors.is_none() => vec![(false, &o.alpha), (true, beta)],
        _ => vec![(false, &o.alpha)],
    };
    for (beta, set) in sets {
        for (k, (energy, occupation)) in set.energies.iter().zip(&set.occupations).enumerate() {
            let _ = writeln!(out, " Sym= A");
            let _ = writeln!(out, " Ene= {}", number(*energy));
            let _ = writeln!(out, " Spin= {}", if beta { "Beta" } else { "Alpha" });
            let _ = writeln!(out, " Occup= {occupation:.10}");
            for (i, &mu) in order.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "{:>6} {:>22}",
                    i + 1,
                    number(set.coefficients[(mu, k)])
                );
            }
        }
    }
    Ok(())
}

fn write_modes(out: &mut String, sys: &MolecularSystem, m: &MoldenModes) -> MoptResult<()> {
    let n = sys.n_atoms();
    if m.displacements.len() != m.wavenumbers.len()
        || m.displacements.iter().any(|d| d.len() != 3 * n)
    {
        return Err(MoptError::config(
            "Molden file: normal modes of another number of atoms",
        ));
    }
    out.push_str("[FREQ]\n");
    for w in &m.wavenumbers {
        let _ = writeln!(out, "{w:>14.4}");
    }
    if let Some(intensities) = &m.infrared {
        if intensities.len() != m.wavenumbers.len() {
            return Err(MoptError::config(
                "Molden file: infrared intensities of another number of modes",
            ));
        }
        out.push_str("[INT]\n");
        for v in intensities {
            let _ = writeln!(out, "{v:>14.6}");
        }
    }
    out.push_str("[FR-COORD]\n");
    let x = sys.coords_flat_bohr();
    for (a, e) in sys.elements.iter().enumerate() {
        let _ = writeln!(
            out,
            "{:<3} {:>20.12} {:>20.12} {:>20.12}",
            e.symbol(),
            x[3 * a],
            x[3 * a + 1],
            x[3 * a + 2]
        );
    }
    out.push_str("[FR-NORM-COORD]\n");
    for (k, d) in m.displacements.iter().enumerate() {
        let _ = writeln!(out, "vibration {:>5}", k + 1);
        for a in 0..n {
            let _ = writeln!(
                out,
                "{:>16.10} {:>16.10} {:>16.10}",
                d[3 * a],
                d[3 * a + 1],
                d[3 * a + 2]
            );
        }
    }
    Ok(())
}

/// The normal modes `indices` of `modes` (all of them where `None`) for a Molden file.
pub fn molden_modes(modes: &crate::vib::NormalModes, indices: &[usize]) -> MoldenModes {
    let disp = |d: &Col<f64>| (0..d.nrows()).map(|i| d[i]).collect::<Vec<f64>>();
    MoldenModes {
        wavenumbers: indices.iter().map(|&k| modes.wavenumbers[k]).collect(),
        displacements: indices
            .iter()
            .map(|&k| disp(&modes.displacements[k]))
            .collect(),
        infrared: None,
    }
}

/// The spinors of `orbitals` (the generalized reference) as the JSON file beside a Molden
/// file: the hash of the structure, energies, occupations, and the real and imaginary parts
/// of the alpha and beta components of every spinor in the atomic orbitals of the `[GTO]`
/// section, in the order of the file. `None` without spinors or basis.
pub fn spinors_json(orbitals: &Orbitals) -> Option<String> {
    let s = orbitals.spinors.as_ref()?;
    let basis = orbitals.basis.as_ref()?;
    let order = molden_permutation(basis);
    let n = s.n_basis();
    let numbers = |v: &[f64]| JsonValue::Array(v.iter().map(|x| JsonValue::Number(*x)).collect());
    let part = |spin: usize, imaginary: bool| {
        JsonValue::Array(
            (0..s.coefficients.ncols())
                .map(|k| {
                    let column: Vec<f64> = order
                        .iter()
                        .map(|&mu| {
                            let c = s.coefficients[(spin * n + mu, k)];
                            if imaginary {
                                c.im
                            } else {
                                c.re
                            }
                        })
                        .collect();
                    numbers(&column)
                })
                .collect(),
        )
    };
    let mut m = BTreeMap::new();
    m.insert(
        "format".to_string(),
        JsonValue::String("mopt-rs spinors 1".to_string()),
    );
    m.insert(
        "structure_hash".to_string(),
        JsonValue::String(
            orbitals
                .structure_hash
                .map_or_else(String::new, |h| format!("{h:016x}")),
        ),
    );
    m.insert(
        "label".to_string(),
        JsonValue::String(orbitals.label.clone().unwrap_or_default()),
    );
    m.insert(
        "atomic_orbitals".to_string(),
        JsonValue::String(
            "those of the [GTO] section of the Molden file, in its order (spherical, [5D7F])"
                .to_string(),
        ),
    );
    m.insert("n_ao".to_string(), JsonValue::Number(n as f64));
    m.insert("energies_hartree".to_string(), numbers(&s.energies));
    m.insert("occupations".to_string(), numbers(&s.occupations));
    m.insert("alpha_real".to_string(), part(0, false));
    m.insert("alpha_imaginary".to_string(), part(0, true));
    m.insert("beta_real".to_string(), part(1, false));
    m.insert("beta_imaginary".to_string(), part(1, true));
    Some(JsonValue::Object(m).to_string_pretty())
}

/// Write `<dir>/<stem>.molden` (and `<stem>_spinors.json` for spinors); the paths written.
pub fn write_molden(
    dir: &Path,
    stem: &str,
    sys: &MolecularSystem,
    orbitals: Option<&Orbitals>,
    modes: Option<&MoldenModes>,
    comments: &[String],
) -> MoptResult<Vec<std::path::PathBuf>> {
    let path = dir.join(format!("{stem}.molden"));
    std::fs::write(&path, molden_text(sys, orbitals, modes, comments)?)?;
    let mut written = vec![path];
    if let Some(json) = orbitals.and_then(spinors_json) {
        let p = dir.join(format!("{stem}_spinors.json"));
        std::fs::write(&p, json)?;
        written.push(p);
    }
    Ok(written)
}

fn parse_number(token: &str) -> MoptResult<f64> {
    token
        .trim()
        .replace(['D', 'd'], "E")
        .parse::<f64>()
        .map_err(|_| MoptError::parse(format!("Molden file: '{token}' is not a number")))
}

/// Read the text of a Molden file (module documentation).
pub fn read_molden(text: &str) -> MoptResult<MoldenFile> {
    // Split into sections: (name in lower case, the rest of its header line, its lines).
    let mut sections: Vec<(String, String, Vec<&str>)> = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix('[') {
            if let Some(end) = rest.find(']') {
                sections.push((
                    rest[..end].trim().to_ascii_lowercase(),
                    rest[end + 1..].trim().to_string(),
                    Vec::new(),
                ));
                continue;
            }
        }
        if let Some(last) = sections.last_mut() {
            last.2.push(line);
        }
    }
    let find = |name: &str| sections.iter().find(|s| s.0 == name);
    let title: Vec<String> = find("title")
        .map(|s| s.2.iter().map(|l| l.to_string()).collect())
        .unwrap_or_default();
    let structure_hash = title.iter().find_map(|l| {
        let at = l.find("structure hash:")?;
        let hex = l[at + "structure hash:".len()..]
            .split_whitespace()
            .next()?;
        u64::from_str_radix(hex.trim_end_matches([';', ',', '.']), 16).ok()
    });
    let (elements, coords_bohr) = match find("atoms") {
        Some((_, unit, lines)) => read_atoms(unit, lines)?,
        None => match find("fr-coord") {
            Some((_, _, lines)) => read_atoms("au", lines)?,
            None => return Err(MoptError::parse("Molden file: no [Atoms] section")),
        },
    };
    let spherical_d = sections
        .iter()
        .any(|s| matches!(s.0.as_str(), "5d" | "5d7f" | "5d10f"));
    let spherical_f = sections
        .iter()
        .any(|s| matches!(s.0.as_str(), "5d" | "5d7f" | "7f"));
    let spherical_g = sections.iter().any(|s| s.0 == "9g");
    let basis = match find("gto") {
        Some((_, _, lines)) => {
            let b = read_basis(lines, elements.len())?;
            for s in &b.shells {
                let ok = match s.l {
                    2 => spherical_d,
                    3 => spherical_f,
                    4 => spherical_g,
                    _ => true,
                };
                if !ok {
                    return Err(MoptError::unsupported(format!(
                        "Molden file: Cartesian {} functions; mopt-rs reads spherical ones \
                         ([5D7F])",
                        SHELL_LETTERS[s.l]
                    )));
                }
            }
            Some(b)
        }
        None => None,
    };
    let orbitals = match (find("mo"), &basis) {
        (Some((_, _, lines)), Some(b)) => read_orbitals(lines, b)?,
        (Some(_), None) => {
            return Err(MoptError::parse(
                "Molden file: orbitals ([MO]) without a basis ([GTO])",
            ))
        }
        _ => Vec::new(),
    };
    let modes = match (find("freq"), find("fr-norm-coord")) {
        (Some((_, _, f)), Some((_, _, d))) => {
            let mut modes = read_modes(f, d, elements.len())?;
            if let Some((_, _, lines)) = find("int") {
                modes.infrared = Some(read_intensities(lines, modes.wavenumbers.len())?);
            }
            Some(modes)
        }
        _ => None,
    };
    Ok(MoldenFile {
        title,
        elements,
        coords_bohr,
        basis,
        orbitals,
        modes,
        structure_hash,
    })
}

/// Read a Molden file.
pub fn read_molden_file(path: &Path) -> MoptResult<MoldenFile> {
    let text = std::fs::read_to_string(path)?;
    read_molden(&text).map_err(|e| e.context(path.display().to_string()))
}

fn read_atoms(unit: &str, lines: &[&str]) -> MoptResult<(Vec<Element>, Vec<[f64; 3]>)> {
    let scale = if unit.to_ascii_lowercase().starts_with("ang") {
        Units::ANGSTROM_TO_BOHR
    } else {
        1.0
    };
    let mut elements = Vec::new();
    let mut coords = Vec::new();
    for line in lines {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        // `[Atoms]`: symbol index Z x y z; `[FR-COORD]`: symbol x y z.
        let (element, xyz) = match f.len() {
            6.. => (
                f[2].parse::<u8>()
                    .ok()
                    .map_or_else(|| Element::parse_token(f[0]), Element::from_atomic_number)?,
                &f[3..6],
            ),
            4 => (Element::parse_token(f[0])?, &f[1..4]),
            _ => {
                return Err(MoptError::parse(format!(
                    "Molden file: '{line}' is not an atom"
                )))
            }
        };
        elements.push(element);
        coords.push([
            parse_number(xyz[0])? * scale,
            parse_number(xyz[1])? * scale,
            parse_number(xyz[2])? * scale,
        ]);
    }
    Ok((elements, coords))
}

fn read_basis(lines: &[&str], atoms: usize) -> MoptResult<GaussianBasis> {
    let mut shells = Vec::new();
    let mut atom: Option<usize> = None;
    let mut k = 0;
    while k < lines.len() {
        let f: Vec<&str> = lines[k].split_whitespace().collect();
        k += 1;
        if f.is_empty() {
            continue;
        }
        let letter = f[0].to_ascii_lowercase();
        if let Some(l) = SHELL_LETTERS.iter().position(|s| *s == letter) {
            let a = atom.ok_or_else(|| MoptError::parse("Molden file: a shell before its atom"))?;
            let count: usize = f
                .get(1)
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| MoptError::parse("Molden file: a shell without its size"))?;
            let mut exponents = Vec::with_capacity(count);
            let mut coefficients = Vec::with_capacity(count);
            for _ in 0..count {
                let p: Vec<&str> = lines
                    .get(k)
                    .ok_or_else(|| MoptError::parse("Molden file: a shell is cut short"))?
                    .split_whitespace()
                    .collect();
                k += 1;
                if p.len() < 2 {
                    return Err(MoptError::parse(
                        "Molden file: a primitive without coefficient",
                    ));
                }
                exponents.push(parse_number(p[0])?);
                coefficients.push(parse_number(p[1])?);
            }
            shells.push(GaussianShell {
                atom: a,
                l,
                exponents,
                coefficients,
                cartesian: false,
            });
        } else if let Ok(index) = f[0].parse::<usize>() {
            if index == 0 || index > atoms {
                return Err(MoptError::parse(format!(
                    "Molden file: the basis of atom {index} of {atoms}"
                )));
            }
            atom = Some(index - 1);
        } else {
            return Err(MoptError::unsupported(format!(
                "Molden file: the shell '{}' (mopt-rs reads s, p, d, f and g shells)",
                f[0]
            )));
        }
    }
    shells.sort_by_key(|s| s.atom);
    Ok(GaussianBasis { shells })
}

fn read_orbitals(lines: &[&str], basis: &GaussianBasis) -> MoptResult<Vec<MoldenOrbital>> {
    let order = molden_permutation(basis);
    let n = order.len();
    let mut out: Vec<MoldenOrbital> = Vec::new();
    let mut current: Option<MoldenOrbital> = None;
    let mut in_coefficients = false;
    for line in lines {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some((key, value)) = t.split_once('=') {
            if in_coefficients {
                if let Some(done) = current.take() {
                    out.push(done);
                }
                in_coefficients = false;
            }
            let orbital = current.get_or_insert_with(|| MoldenOrbital {
                symmetry: String::new(),
                energy: 0.0,
                beta: false,
                occupation: 0.0,
                coefficients: vec![0.0; n],
            });
            let value = value.trim();
            match key.trim().to_ascii_lowercase().as_str() {
                "sym" => orbital.symmetry = value.to_string(),
                "ene" => orbital.energy = parse_number(value)?,
                "spin" => orbital.beta = value.to_ascii_lowercase().starts_with('b'),
                "occup" => orbital.occupation = parse_number(value)?,
                _ => {}
            }
            continue;
        }
        let f: Vec<&str> = t.split_whitespace().collect();
        let orbital = current
            .as_mut()
            .ok_or_else(|| MoptError::parse("Molden file: coefficients before Ene= or Occup="))?;
        in_coefficients = true;
        let index: usize = f
            .first()
            .and_then(|v| v.parse().ok())
            .filter(|i: &usize| (1..=n).contains(i))
            .ok_or_else(|| {
                MoptError::parse(format!("Molden file: '{t}' is not a coefficient of {n}"))
            })?;
        let value = parse_number(
            f.get(1)
                .ok_or_else(|| MoptError::parse("Molden file: a coefficient without value"))?,
        )?;
        orbital.coefficients[order[index - 1]] = value;
    }
    if let Some(done) = current {
        out.push(done);
    }
    Ok(out)
}

/// The infrared intensities of `[INT]`: the first number of every line, one line per mode.
fn read_intensities(lines: &[&str], modes: usize) -> MoptResult<Vec<f64>> {
    let values = lines
        .iter()
        .filter_map(|l| l.split_whitespace().next())
        .map(parse_number)
        .collect::<MoptResult<Vec<f64>>>()?;
    if values.len() != modes {
        return Err(MoptError::parse(format!(
            "Molden file: {} intensities of {modes} modes",
            values.len()
        )));
    }
    Ok(values)
}

fn read_modes(freq: &[&str], disp: &[&str], atoms: usize) -> MoptResult<MoldenModes> {
    let wavenumbers: Vec<f64> = freq
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| parse_number(l.split_whitespace().next().unwrap_or("")))
        .collect::<MoptResult<_>>()?;
    let mut displacements: Vec<Vec<f64>> = Vec::new();
    for line in disp {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        if f[0].eq_ignore_ascii_case("vibration") {
            displacements.push(Vec::with_capacity(3 * atoms));
            continue;
        }
        let d = displacements
            .last_mut()
            .ok_or_else(|| MoptError::parse("Molden file: a displacement before its vibration"))?;
        for v in f.iter().take(3) {
            d.push(parse_number(v)?);
        }
    }
    if displacements.len() != wavenumbers.len()
        || displacements.iter().any(|d| d.len() != 3 * atoms)
    {
        return Err(MoptError::parse(format!(
            "Molden file: {} wavenumbers and {} vibrations of {atoms} atoms",
            wavenumbers.len(),
            displacements.len()
        )));
    }
    Ok(MoldenModes {
        wavenumbers,
        displacements,
        infrared: None,
    })
}

/// The frames of an animation of `mode` of the structure (`elements`, `coords_bohr`) as xyz
/// text (Angstrom, about the centroid): `frames` frames over one period, the atom that moves
/// most displaced by `amplitude` Angstrom at the turning points; the comment of every frame
/// names the mode and its wavenumber.
pub fn mode_frames(
    elements: &[Element],
    coords_bohr: &[[f64; 3]],
    number: usize,
    wavenumber: f64,
    displacement: &[f64],
    frames: usize,
    amplitude: f64,
) -> String {
    let n = elements.len();
    let frames = frames.max(2);
    let center: [f64; 3] =
        std::array::from_fn(|c| coords_bohr.iter().map(|r| r[c]).sum::<f64>() / n.max(1) as f64);
    let largest = (0..n)
        .map(|a| {
            (0..3)
                .map(|c| displacement.get(3 * a + c).copied().unwrap_or(0.0).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .fold(0.0_f64, f64::max);
    let scale = if largest > 0.0 {
        amplitude * Units::ANGSTROM_TO_BOHR / largest
    } else {
        0.0
    };
    let frequency = if wavenumber < 0.0 {
        format!("{:.1}i", wavenumber.abs())
    } else {
        format!("{wavenumber:.1}")
    };
    let mut text = String::new();
    for frame in 0..frames {
        let phase = 2.0 * std::f64::consts::PI * frame as f64 / (frames - 1) as f64;
        let _ = writeln!(text, "{n}");
        let _ = writeln!(
            text,
            "Mode {number}, Freq: {frequency} cm-1, Frame: {}/{frames}",
            frame + 1
        );
        for (a, (element, r)) in elements.iter().zip(coords_bohr).enumerate() {
            let p: [f64; 3] = std::array::from_fn(|c| {
                (r[c] - center[c]
                    + scale * phase.sin() * displacement.get(3 * a + c).copied().unwrap_or(0.0))
                    * Units::BOHR_TO_ANGSTROM
            });
            let _ = writeln!(
                text,
                "{} {:.6} {:.6} {:.6}",
                element.symbol(),
                p[0],
                p[1],
                p[2]
            );
        }
    }
    text
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::domain::{positions, Angstrom, OrbitalSet, SpinCharge};
    use faer::Mat;

    fn water() -> MolecularSystem {
        MolecularSystem::new(
            vec![Element::O, Element::H, Element::H],
            &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.30, 0.99, 0.05]]),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    }

    /// A made-up basis with every angular momentum up to f on one atom, orbitals that are the
    /// identity: the reader puts every coefficient back where it was.
    #[test]
    fn orbitals_and_modes_come_back_in_the_order_of_mopt_rs() {
        let sys = water();
        let shell = |atom, l| GaussianShell {
            atom,
            l,
            exponents: vec![1.5, 0.3],
            coefficients: vec![0.4, 0.7],
            cartesian: false,
        };
        let basis = GaussianBasis {
            shells: vec![
                shell(0, 0),
                shell(0, 1),
                shell(0, 2),
                shell(0, 3),
                shell(1, 0),
                shell(2, 1),
            ],
        };
        let n = basis.n_ao();
        assert_eq!(n, 1 + 3 + 5 + 7 + 1 + 3);
        let c = Mat::from_fn(n, n, |i, k| (i * n + k) as f64 * 1e-3 - 0.1);
        let set = OrbitalSet::new(c.clone(), (0..n).map(|k| k as f64 - 3.0).collect(), {
            let mut v = vec![0.0; n];
            v[0] = 2.0;
            v[1] = 1.25;
            v
        })
        .unwrap();
        let o = Orbitals::new(Mat::identity(n, n), set.clone(), Some(set))
            .unwrap()
            .with_basis(basis.clone(), structure_hash(&sys))
            .unwrap();
        let modes = MoldenModes {
            wavenumbers: vec![-321.5, 1600.25],
            displacements: vec![(0..9).map(|k| k as f64 * 0.1).collect(), vec![0.5; 9]],
            infrared: Some(vec![12.5, 0.0]),
        };
        let text = molden_text(&sys, Some(&o), Some(&modes), &["a test".to_string()]).unwrap();
        assert!(text.contains("[5D7F]") && text.contains("Spin= Beta"));
        let back = read_molden(&text).unwrap();
        assert_eq!(back.structure_hash, Some(structure_hash(&sys)));
        assert_eq!(back.elements, sys.elements);
        let x = sys.coords_flat_bohr();
        for a in 0..3 {
            for k in 0..3 {
                assert!((back.coords_bohr[a][k] - x[3 * a + k]).abs() < 1e-11);
            }
        }
        assert_eq!(
            back.basis.as_ref().unwrap().shells.len(),
            basis.shells.len()
        );
        for (a, b) in back
            .basis
            .as_ref()
            .unwrap()
            .shells
            .iter()
            .zip(&basis.shells)
        {
            assert_eq!((a.atom, a.l), (b.atom, b.l));
            for (u, v) in a.coefficients.iter().zip(&b.coefficients) {
                assert!((u - v).abs() < 1e-12);
            }
        }
        assert_eq!(back.orbitals.len(), 2 * n);
        for k in 0..n {
            let mo = &back.orbitals[k];
            assert!(!mo.beta && back.orbitals[n + k].beta);
            assert!((mo.energy - (k as f64 - 3.0)).abs() < 1e-12);
            for i in 0..n {
                assert!((mo.coefficients[i] - c[(i, k)]).abs() < 1e-12, "{i} {k}");
            }
        }
        assert!((back.orbitals[1].occupation - 1.25).abs() < 1e-12);
        let m = back.modes.unwrap();
        assert_eq!(m.wavenumbers, modes.wavenumbers);
        for (u, v) in m.displacements.iter().zip(&modes.displacements) {
            for (p, q) in u.iter().zip(v) {
                assert!((p - q).abs() < 1e-9);
            }
        }
        // Orbitals of another structure are refused.
        let moved = sys
            .with_flat_coords_bohr(&Col::from_fn(9, |k| x[k] + 1e-6))
            .unwrap();
        assert!(molden_text(&moved, Some(&o), None, &[]).is_err());
        // Without orbitals: atoms and modes only.
        let plain = molden_text(&moved, None, Some(&modes), &[]).unwrap();
        assert!(!plain.contains("[GTO]") && plain.contains("[FR-NORM-COORD]"));
    }

    /// The order of the d and f functions of a Molden file is a permutation of mopt-rs's.
    #[test]
    fn the_molden_order_is_a_permutation() {
        for (l, order) in MOLDEN_ORDER.iter().enumerate() {
            let mut sorted = order.to_vec();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..2 * l + 1).collect::<Vec<_>>());
            // m = 0 first, then +1, -1, +2, -2, ... (p: x, y, z).
            if l >= 2 {
                assert_eq!(order[0], l);
                assert_eq!(order[1], l + 1);
                assert_eq!(order[2], l - 1);
            }
        }
    }

    /// The frames of a mode move the atom that moves most by the amplitude.
    #[test]
    fn mode_frames_move_the_fastest_atom_by_the_amplitude() {
        let sys = water();
        let x = sys.coords_flat_bohr();
        let coords: Vec<[f64; 3]> = (0..3)
            .map(|a| [x[3 * a], x[3 * a + 1], x[3 * a + 2]])
            .collect();
        let d = vec![0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.1, 0.0];
        let text = mode_frames(&sys.elements, &coords, 1, -500.0, &d, 21, 0.3);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 21 * 5);
        assert!(lines[1].contains("500.0i"));
        // A quarter period: frame 6 (phase pi/2) moves atom 2 by 0.3 Angstrom along x.
        let first: f64 = lines[3].split_whitespace().nth(1).unwrap().parse().unwrap();
        let quarter: f64 = lines[5 * 5 + 3]
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        assert!((quarter - first - 0.3).abs() < 1e-5, "{first} {quarter}");
    }
}
