//! What the outputs of electronic-structure programs say about a molecule: its structures, the
//! frequencies, normal modes, IR intensities and Raman activities, NMR shieldings, atomic charges
//! and orbital energies, and the Hessian, read from
//!
//! - Gaussian output (`.log`, `.out`), and the file `g98.out` of xtb, which writes its
//!   frequencies in the layout of Gaussian's: the tables `Standard orientation` (else `Input
//!   orientation`), `SCF Done`, `Charge = q Multiplicity = m`, the blocks of `Frequencies --`
//!   with `Red. masses`, `IR Inten`, `Raman Activ` and the displacements of every atom (the
//!   blocks of three modes with two decimals; the high-precision blocks of `freq=hpmodes` are not
//!   read), the `Isotropic =` values after `Magnetic shielding tensor (ppm)`, the charges of
//!   `Mulliken charges`, `Lowdin Atomic Charges`, `APT charges`, `ESP charges` and the Hirshfeld
//!   and CM5 columns of `Hirshfeld charges, spin densities, dipoles, and CM5 charges`, and the
//!   `occ. eigenvalues` and `virt. eigenvalues` of the last population analysis;
//! - ORCA output: `CARTESIAN COORDINATES (ANGSTROEM)`, `FINAL SINGLE POINT ENERGY`,
//!   `VIBRATIONAL FREQUENCIES`, `NORMAL MODES`, `IR SPECTRUM` (the column `Int`, km/mol, where
//!   the table has one; older tables have only `T**2`, which is then taken and named so), `RAMAN
//!   SPECTRUM` (the activity), `CHEMICAL SHIELDING SUMMARY (ppm)`, `MULLIKEN`, `LOEWDIN`,
//!   `HIRSHFELD` and `CHELPG` charges and `ORBITAL ENERGIES` (both spins);
//! - ORCA `.hess` files: `$atoms` (Bohr), `$hessian`, `$vibrational_frequencies`,
//!   `$normal_modes`, `$ir_spectrum` (seven columns: the third, km/mol; five: the second,
//!   `T**2`), `$raman_spectrum` (the activity);
//! - the Hessian file of xtb (`hessian`: `$hessian` and the full matrix row by row, Hartree per
//!   Bohr^2; no atoms, so it needs the structure from elsewhere);
//! - VASP: `POSCAR`, `CONTCAR` and `OUTCAR` through [`crate::vasp`].
//!
//! The last occurrence of a table is taken (an optimization prints many). Every reader is
//! written from the layout the programs print and describe in their manuals; none is taken from
//! another program. [`modes_from_hessian`] turns a Cartesian Hessian into normal modes
//! (translations and rotations projected out, as in E. B. Wilson, J. C. Decius, P. C. Cross,
//! Molecular Vibrations, McGraw-Hill 1955, chapter 2).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::aim::fortran_numbers;
use crate::elements::BOHR_TO_ANGSTROM;
use crate::error::{DescriptorError, Result};
use crate::matrix::{symmetric_eigen, Matrix};
use crate::wavefunction::{atomic_number, number, Modes};

/// One structure of an output.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Frame {
    /// Atomic numbers.
    pub atomic_numbers: Vec<u8>,
    /// Positions (Angstrom).
    pub coords: Vec<[f64; 3]>,
    /// Its energy (Hartree), where printed.
    pub energy: Option<f64>,
}

/// NMR shieldings.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Shieldings {
    /// The isotropic shielding of every atom (ppm; `None` where not computed).
    pub isotropic: Vec<Option<f64>>,
    /// The anisotropy, where printed.
    pub anisotropy: Vec<Option<f64>>,
}

/// Orbital energies (Hartree) with their occupation (true: occupied).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OrbitalEnergies {
    /// The alpha (or restricted) orbitals.
    pub alpha: Vec<(f64, bool)>,
    /// The beta orbitals of an unrestricted calculation.
    pub beta: Option<Vec<(f64, bool)>>,
}

/// What an output file gives.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ProgramOutput {
    /// The program (and file kind).
    pub program: String,
    /// The structures, the last one the final one.
    pub frames: Vec<Frame>,
    /// The cell (Angstrom) of a periodic file.
    pub cell: Option<[[f64; 3]; 3]>,
    /// The normal modes (with intensities) and the frame they belong to.
    pub vibrations: Option<(usize, Modes)>,
    /// The NMR shieldings and the frame they belong to.
    pub shieldings: Option<(usize, Shieldings)>,
    /// Atomic charges by name.
    pub charges: Vec<(String, Vec<f64>)>,
    /// Orbital energies.
    pub orbitals: Option<OrbitalEnergies>,
    /// The Cartesian Hessian (Hartree/Bohr^2, row by row) and its order.
    pub hessian: Option<(usize, Vec<f64>)>,
    /// Charge and multiplicity, where printed.
    pub charge_multiplicity: Option<(i32, u32)>,
    /// How things were read (units, columns).
    pub notes: Vec<String>,
}

impl ProgramOutput {
    /// The number of atoms (of the last frame).
    pub fn atoms(&self) -> usize {
        self.frames.last().map_or(0, |f| f.atomic_numbers.len())
    }
}

/// The last index of a line containing `key`.
fn last(lines: &[&str], key: &str) -> Option<usize> {
    lines.iter().rposition(|l| l.contains(key))
}

fn is_dashes(l: &str) -> bool {
    let t = l.trim();
    !t.is_empty() && t.chars().all(|c| c == '-')
}

/// Whether `text` looks like a Gaussian output (or the g98.out of xtb).
pub fn is_gaussian(text: &str) -> bool {
    let head = crate::wavefunction::head(text, 50_000);
    head.contains("Entering Gaussian System")
        || head.contains("Gaussian, Inc.")
        || (text.contains("Frequencies --") && text.contains("orientation:"))
}

/// Whether `text` looks like an ORCA output.
pub fn is_orca(text: &str) -> bool {
    let head = crate::wavefunction::head(text, 50_000);
    head.contains("O   R   C   A") || text.contains("CARTESIAN COORDINATES (ANGSTROEM)")
}

/// Whether `text` looks like an ORCA `.hess` file.
pub fn is_orca_hess(text: &str) -> bool {
    text.trim_start().starts_with("$orca_hessian_file")
        || (text.contains("\n$atoms") && text.contains("$hessian"))
}

/// Whether `text` is a Hessian of xtb (`$hessian` and numbers only).
pub fn is_xtb_hessian(text: &str) -> bool {
    let t = text.trim_start();
    t.starts_with("$hessian") && !text.contains("$atoms")
}

/// Read a Gaussian output (or g98.out of xtb; module documentation).
pub fn read_gaussian(text: &str) -> Result<ProgramOutput> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = ProgramOutput {
        program: if text.contains("xtb") && !text.contains("Gaussian, Inc.") {
            "xtb (g98.out)".into()
        } else {
            "Gaussian".into()
        },
        ..ProgramOutput::default()
    };
    let standard = lines.iter().any(|l| l.contains("Standard orientation:"));
    let key = if standard {
        "Standard orientation:"
    } else {
        "Input orientation:"
    };
    let mut k = 0;
    let mut frame_at: Vec<usize> = Vec::new();
    while k < lines.len() {
        let l = lines[k];
        if l.contains(key) {
            // Header, dashes, two lines of titles, dashes, rows, dashes.
            let mut j = k + 1;
            let mut dashes = 0;
            while j < lines.len() && dashes < 2 {
                if is_dashes(lines[j]) {
                    dashes += 1;
                }
                j += 1;
            }
            let mut f = Frame::default();
            while j < lines.len() && !is_dashes(lines[j]) {
                let v: Vec<f64> = lines[j]
                    .split_whitespace()
                    .map(number)
                    .collect::<Result<_>>()?;
                if v.len() < 5 {
                    return Err(DescriptorError::new(format!(
                        "Gaussian: '{}' is not a row of an orientation",
                        lines[j]
                    )));
                }
                let z = v[1].round();
                if !(1.0..=118.0).contains(&z) {
                    return Err(DescriptorError::new(
                        "Gaussian: an atomic number out of range",
                    ));
                }
                f.atomic_numbers.push(z as u8);
                let n = v.len();
                f.coords.push([v[n - 3], v[n - 2], v[n - 1]]);
                j += 1;
            }
            if !f.atomic_numbers.is_empty() {
                out.frames.push(f);
                frame_at.push(k);
            }
            k = j;
            continue;
        }
        if let Some(rest) = l.trim_start().strip_prefix("SCF Done:") {
            let e = rest
                .split('=')
                .nth(1)
                .and_then(|r| r.split_whitespace().next())
                .map(number)
                .transpose()?;
            if let (Some(f), Some(e)) = (out.frames.last_mut(), e) {
                f.energy = Some(e);
            }
        }
        if l.contains("Charge =")
            && l.contains("Multiplicity =")
            && out.charge_multiplicity.is_none()
        {
            let f: Vec<&str> = l.split_whitespace().collect();
            let after = |w: &str| {
                f.iter()
                    .position(|t| *t == w)
                    .and_then(|p| f.get(p + 2))
                    .and_then(|t| t.parse::<i64>().ok())
            };
            if let (Some(q), Some(m)) = (after("Charge"), after("Multiplicity")) {
                out.charge_multiplicity = Some((q as i32, m.max(1) as u32));
            }
        }
        k += 1;
    }
    if out.frames.is_empty() {
        return Err(DescriptorError::new(
            "Gaussian: no orientation table (Standard or Input orientation)",
        ));
    }
    let n = out.atoms();
    let frame_before = |line: usize| -> usize {
        frame_at
            .iter()
            .rposition(|&f| f < line)
            .unwrap_or(out.frames.len() - 1)
    };
    // Frequencies: the low-precision blocks of the last frequency section.
    let section = last(&lines, "Harmonic frequencies (cm**-1)").unwrap_or(0);
    let mut modes = Modes::default();
    let (mut ir, mut raman) = (Vec::new(), Vec::new());
    let mut k = section;
    let mut first_block = None;
    while k < lines.len() {
        let t = lines[k].trim_start();
        if let Some(rest) = t.strip_prefix("Frequencies --") {
            if rest.starts_with('-') {
                k += 1;
                continue;
            }
            first_block.get_or_insert(k);
            let w = fortran_numbers(rest)?;
            let m = w.len();
            let (mut i_ir, mut i_ra) = (None, None);
            let mut j = k + 1;
            while j < lines.len() {
                let u = lines[j].trim_start();
                let values = || u.split_once("--").map(|(_, r)| fortran_numbers(r));
                if u.starts_with("IR Inten") {
                    i_ir = values().transpose()?;
                } else if u.starts_with("Raman Activ") {
                    i_ra = values().transpose()?;
                } else if u.starts_with("Atom") {
                    break;
                }
                j += 1;
            }
            let mut disp = vec![Vec::with_capacity(3 * n); m];
            for a in 0..n {
                let row = lines.get(j + 1 + a).copied().unwrap_or("");
                let v = fortran_numbers(row)?;
                if v.len() < 2 + 3 * m {
                    return Err(DescriptorError::new(format!(
                        "Gaussian: the displacements of atom {} ('{row}')",
                        a + 1
                    )));
                }
                for (q, d) in disp.iter_mut().enumerate() {
                    d.extend_from_slice(&v[2 + 3 * q..5 + 3 * q]);
                }
            }
            modes.wavenumbers.extend(w);
            modes.displacements.extend(disp);
            match i_ir {
                Some(v) if v.len() == m => ir.extend(v),
                _ => ir.clear(),
            }
            match i_ra {
                Some(v) if v.len() == m => raman.extend(v),
                _ => raman.clear(),
            }
            k = j + 1 + n;
            continue;
        }
        k += 1;
    }
    if !modes.wavenumbers.is_empty() {
        let m = modes.wavenumbers.len();
        if ir.len() == m {
            modes.ir_intensities = Some(ir);
        }
        if raman.len() == m {
            modes.raman_activities = Some(raman);
        }
        let f = frame_before(first_block.unwrap_or(section));
        out.vibrations = Some((f, modes));
        out.notes.push(
            "frequencies in cm^-1, IR intensities in km/mol, Raman activities in A^4/amu \
             (Gaussian's units); displacements with two decimals"
                .into(),
        );
    }
    // NMR shieldings.
    if let Some(at) = last(&lines, "Magnetic shielding tensor (ppm)") {
        let mut s = Shieldings {
            isotropic: vec![None; n],
            anisotropy: vec![None; n],
        };
        let mut found = 0;
        for l in &lines[at + 1..] {
            if !l.contains("Isotropic =") {
                if found > 0 && l.trim().is_empty() {
                    break;
                }
                continue;
            }
            let f: Vec<&str> = l.split_whitespace().collect();
            let index: usize = f.first().and_then(|t| t.parse().ok()).unwrap_or(0);
            let value_after = |key: &str| {
                f.iter()
                    .position(|t| *t == key)
                    .and_then(|p| f.get(p + 2))
                    .and_then(|t| number(t).ok())
            };
            if (1..=n).contains(&index) {
                s.isotropic[index - 1] = value_after("Isotropic");
                s.anisotropy[index - 1] = value_after("Anisotropy");
                found += 1;
            }
            if found == n {
                break;
            }
        }
        if found > 0 {
            out.shieldings = Some((frame_before(at), s));
        }
    }
    // Charges: tables of "index element value".
    // Rows "index element value ..." after a header (lines of column titles skipped).
    let table = |at: usize, column: usize| -> Option<Vec<f64>> {
        let mut q = vec![f64::NAN; n];
        let mut seen = 0;
        for l in &lines[at + 1..] {
            let f: Vec<&str> = l.split_whitespace().collect();
            let index = f.first().and_then(|t| t.parse::<usize>().ok());
            let value = f.get(column).and_then(|t| number(t).ok());
            match (index, value) {
                (Some(i), Some(v)) if (1..=n).contains(&i) => {
                    q[i - 1] = v;
                    seen += 1;
                    if seen == n {
                        break;
                    }
                }
                _ if seen > 0 => break,
                _ => {}
            }
        }
        (seen == n).then_some(q)
    };
    // The header itself (not "Sum of ..." and not the table with hydrogens summed).
    let header = |key: &str| {
        lines.iter().rposition(|l| {
            let t = l.trim_start();
            t.starts_with(key) && !t.contains("summed")
        })
    };
    for (key, name) in [
        ("Mulliken charges", "Mulliken"),
        ("Mulliken atomic charges", "Mulliken"),
        ("Lowdin Atomic Charges", "Loewdin"),
        ("APT charges", "APT"),
        ("ESP charges", "ESP"),
    ] {
        if out.charges.iter().any(|(n0, _)| n0 == name) {
            continue;
        }
        if let Some(q) = header(key).and_then(|at| table(at, 2)) {
            out.charges.push((name.to_string(), q));
        }
    }
    if let Some(at) = last(
        &lines,
        "Hirshfeld charges, spin densities, dipoles, and CM5 charges",
    ) {
        if let Some(q) = table(at + 1, 2) {
            out.charges.push(("Hirshfeld".into(), q));
        }
        if let Some(q) = table(at + 1, 7) {
            out.charges.push(("CM5".into(), q));
        }
    }
    // Orbital energies of the last population analysis.
    if let Some(end) = last(&lines, "eigenvalues --") {
        let mut start = end;
        while start > 0 && lines[start - 1].contains("eigenvalues --") {
            start -= 1;
        }
        let mut o = OrbitalEnergies::default();
        let mut beta: Vec<(f64, bool)> = Vec::new();
        for l in &lines[start..=end] {
            let Some((head, rest)) = l.split_once("--") else {
                continue;
            };
            let occupied = head.contains("occ.");
            let values = fortran_numbers(rest)?;
            let list = if head.trim_start().starts_with("Beta") {
                &mut beta
            } else {
                &mut o.alpha
            };
            list.extend(values.into_iter().map(|e| (e, occupied)));
        }
        if !beta.is_empty() {
            o.beta = Some(beta);
        }
        out.orbitals = Some(o);
    }
    Ok(out)
}

/// The rows of a table of ORCA after the line `at` whose first token ends in `:` or is an
/// index: `(index from 0, the tokens after it)`, until a row that is not one (after some).
fn orca_rows(lines: &[&str], at: usize) -> Vec<(usize, Vec<String>)> {
    let mut rows = Vec::new();
    for l in &lines[at + 1..] {
        let f: Vec<&str> = l.split_whitespace().collect();
        let index = f
            .first()
            .and_then(|t| t.trim_end_matches(':').parse::<usize>().ok());
        match index {
            Some(i) if f.len() > 1 => {
                rows.push((i, f[1..].iter().map(|s| (*s).to_string()).collect()));
            }
            _ if !rows.is_empty() && !is_dashes(l) => break,
            _ => {}
        }
    }
    rows
}

/// A matrix printed in blocks of columns (a line of column numbers from `base`, then rows of a
/// row number and the values), from line `start` until a line that is neither.
fn blocks(lines: &[&str], start: usize, base: usize, order: usize) -> Result<Vec<f64>> {
    let mut m = vec![f64::NAN; order * order];
    let mut columns: Vec<usize> = Vec::new();
    let mut k = start;
    while k < lines.len() {
        let f: Vec<&str> = lines[k].split_whitespace().collect();
        k += 1;
        if f.is_empty() {
            continue;
        }
        if let Some(cols) = f
            .iter()
            .map(|t| t.parse::<usize>().ok())
            .collect::<Option<Vec<usize>>>()
        {
            if cols.iter().any(|c| *c < base || c - base >= order) {
                break;
            }
            columns = cols.iter().map(|c| c - base).collect();
            continue;
        }
        let row = f[0]
            .parse::<usize>()
            .ok()
            .filter(|r| *r >= base && r - base < order);
        let values: Option<Vec<f64>> = f[1..].iter().map(|t| number(t).ok()).collect();
        let (Some(row), Some(values)) = (row, values) else {
            break;
        };
        if columns.is_empty() || values.len() > columns.len() {
            break;
        }
        for (c, v) in columns.iter().zip(values) {
            m[(row - base) * order + c] = v;
        }
    }
    if m.iter().any(|v| v.is_nan()) {
        return Err(DescriptorError::new(
            "a matrix in blocks has missing elements",
        ));
    }
    Ok(m)
}

/// Read an ORCA output (module documentation).
pub fn read_orca(text: &str) -> Result<ProgramOutput> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = ProgramOutput {
        program: "ORCA".into(),
        ..ProgramOutput::default()
    };
    let mut frame_at = Vec::new();
    let mut k = 0;
    while k < lines.len() {
        let l = lines[k];
        if l.contains("CARTESIAN COORDINATES (ANGSTROEM)") {
            let mut f = Frame::default();
            let mut j = k + 1;
            while j < lines.len()
                && (is_dashes(lines[j]) || lines[j].trim().is_empty())
                && j < k + 3
            {
                j += 1;
            }
            while j < lines.len() && !lines[j].trim().is_empty() {
                let w: Vec<&str> = lines[j].split_whitespace().collect();
                if w.len() < 4 {
                    break;
                }
                let z = atomic_number(w[0]).ok_or_else(|| {
                    DescriptorError::new(format!("ORCA: '{}' is not an element", w[0]))
                })?;
                f.atomic_numbers.push(z);
                f.coords.push([number(w[1])?, number(w[2])?, number(w[3])?]);
                j += 1;
            }
            if !f.atomic_numbers.is_empty() {
                out.frames.push(f);
                frame_at.push(k);
            }
            k = j;
            continue;
        }
        if let Some(rest) = l.trim_start().strip_prefix("FINAL SINGLE POINT ENERGY") {
            if let (Some(f), Some(t)) = (out.frames.last_mut(), rest.split_whitespace().next()) {
                f.energy = number(t).ok();
            }
        }
        k += 1;
    }
    if out.frames.is_empty() {
        return Err(DescriptorError::new(
            "ORCA: no CARTESIAN COORDINATES (ANGSTROEM)",
        ));
    }
    let charge = lines
        .iter()
        .find(|l| l.contains("Total Charge") && l.contains("...."))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|t| t.parse::<i32>().ok());
    let mult = lines
        .iter()
        .find(|l| l.contains("Multiplicity") && l.contains("Mult") && l.contains("...."))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|t| t.parse::<u32>().ok());
    if let (Some(q), Some(m)) = (charge, mult) {
        out.charge_multiplicity = Some((q, m));
    }
    let n = out.atoms();
    let frame_before = |line: usize| -> usize {
        frame_at
            .iter()
            .rposition(|&f| f < line)
            .unwrap_or(out.frames.len() - 1)
    };
    if let Some(at) = last(&lines, "VIBRATIONAL FREQUENCIES") {
        let mut w = Vec::new();
        for l in &lines[at + 1..] {
            if let Some((i, rest)) = l.split_once(':') {
                if i.trim().parse::<usize>().is_ok() && rest.contains("cm**-1") {
                    w.push(number(rest.split_whitespace().next().unwrap_or(""))?);
                    continue;
                }
            }
            if !w.is_empty() && !l.trim().is_empty() {
                break;
            }
        }
        if w.len() == 3 * n {
            let modes_at = last(&lines, "NORMAL MODES")
                .ok_or_else(|| DescriptorError::new("ORCA: frequencies without NORMAL MODES"))?;
            let start = (modes_at + 1..lines.len())
                .find(|&j| {
                    let f: Vec<&str> = lines[j].split_whitespace().collect();
                    !f.is_empty() && f.iter().all(|t| t.parse::<usize>().is_ok())
                })
                .ok_or_else(|| DescriptorError::new("ORCA: NORMAL MODES without numbers"))?;
            let m = blocks(&lines, start, 0, 3 * n)?;
            let mut modes = Modes::default();
            let mut ir: Vec<Option<f64>> = vec![None; 3 * n];
            let mut raman: Vec<Option<f64>> = vec![None; 3 * n];
            if let Some(at) = last(&lines, "IR SPECTRUM") {
                let head = lines[at + 1..]
                    .iter()
                    .take(4)
                    .find(|l| l.contains("Mode") && l.contains("freq"))
                    .copied()
                    .unwrap_or("");
                let labels: Vec<&str> = head.split_whitespace().skip(1).collect();
                let column = labels
                    .iter()
                    .filter(|w| !w.starts_with('('))
                    .position(|w| *w == "Int");
                if column.is_none() {
                    out.notes.push(
                        "IR: this table of ORCA has no column Int; its T**2 column is taken".into(),
                    );
                }
                for (i, rest) in orca_rows(&lines, at) {
                    let numbers: Vec<f64> = rest
                        .iter()
                        .take_while(|t| !t.starts_with('('))
                        .filter_map(|t| number(t).ok())
                        .collect();
                    let c = column.unwrap_or(1);
                    if i < 3 * n {
                        ir[i] = numbers.get(c).copied();
                    }
                }
            }
            if let Some(at) = last(&lines, "RAMAN SPECTRUM") {
                for (i, rest) in orca_rows(&lines, at) {
                    let numbers: Vec<f64> = rest.iter().filter_map(|t| number(t).ok()).collect();
                    if i < 3 * n {
                        raman[i] = numbers.get(1).copied();
                    }
                }
            }
            let (mut irs, mut ras) = (Vec::new(), Vec::new());
            for (q, wq) in w.iter().enumerate() {
                // ORCA lists the six (five) zero modes of translation and rotation first.
                if wq.abs() < 1e-6 {
                    continue;
                }
                modes.wavenumbers.push(*wq);
                modes
                    .displacements
                    .push((0..3 * n).map(|r| m[r * 3 * n + q]).collect());
                irs.push(ir[q]);
                ras.push(raman[q]);
            }
            if irs.iter().all(Option::is_some) && !irs.is_empty() {
                modes.ir_intensities = Some(irs.into_iter().flatten().collect());
            }
            if ras.iter().all(Option::is_some) && !ras.is_empty() {
                modes.raman_activities = Some(ras.into_iter().flatten().collect());
            }
            out.vibrations = Some((frame_before(at), modes));
        }
    }
    if let Some(at) = last(&lines, "CHEMICAL SHIELDING SUMMARY (ppm)") {
        let mut s = Shieldings {
            isotropic: vec![None; n],
            anisotropy: vec![None; n],
        };
        let mut found = 0;
        for (i, rest) in orca_rows(&lines, at) {
            if i < n && rest.len() >= 2 {
                if atomic_number(&rest[0]).is_none() {
                    continue;
                }
                s.isotropic[i] = number(&rest[1]).ok();
                s.anisotropy[i] = rest.get(2).and_then(|t| number(t).ok());
                found += 1;
            }
        }
        if found > 0 {
            out.shieldings = Some((frame_before(at), s));
        }
    }
    for (key, name) in [
        ("MULLIKEN ATOMIC CHARGES", "Mulliken"),
        ("LOEWDIN ATOMIC CHARGES", "Loewdin"),
        ("HIRSHFELD ANALYSIS", "Hirshfeld"),
        ("CHELPG Charges", "CHELPG"),
    ] {
        let Some(at) = last(&lines, key) else {
            continue;
        };
        let mut q = vec![f64::NAN; n];
        let mut seen = 0;
        for (i, rest) in orca_rows(&lines, at) {
            // "0 O : -0.33" or "0 O -0.33 0.00".
            let values: Vec<f64> = rest
                .iter()
                .filter(|t| *t != ":")
                .skip(1)
                .filter_map(|t| number(t).ok())
                .collect();
            if i < n {
                if let Some(v) = values.first() {
                    q[i] = *v;
                    seen += 1;
                }
            }
        }
        if seen == n {
            out.charges.push((name.to_string(), q));
        }
    }
    if let Some(at) = last(&lines, "ORBITAL ENERGIES") {
        let mut o = OrbitalEnergies::default();
        let mut beta: Option<Vec<(f64, bool)>> = None;
        let mut down = false;
        let mut started = false;
        for l in &lines[at + 1..] {
            let t = l.trim();
            if t.starts_with("SPIN DOWN") {
                down = true;
                beta = Some(Vec::new());
                continue;
            }
            let f: Vec<&str> = t.split_whitespace().collect();
            let row = f.len() >= 3
                && f[0].parse::<usize>().is_ok()
                && number(f[1]).is_ok()
                && number(f[2]).is_ok();
            if row {
                started = true;
                let occ = number(f[1])?;
                let e = number(f[2])?;
                let list = if down {
                    beta.get_or_insert_with(Vec::new)
                } else {
                    &mut o.alpha
                };
                list.push((e, occ > 0.5));
            } else if started && !t.is_empty() && !t.starts_with("NO") && !t.starts_with("SPIN") {
                break;
            }
        }
        o.beta = beta;
        if !o.alpha.is_empty() {
            out.orbitals = Some(o);
        }
    }
    Ok(out)
}

/// The line after `$name` and the index of the line after that.
fn hess_section<'a>(lines: &[&'a str], name: &str) -> Option<(usize, &'a str)> {
    let at = lines
        .iter()
        .position(|l| l.trim().eq_ignore_ascii_case(name))?;
    lines.get(at + 1).map(|l| (at + 2, *l))
}

/// Read an ORCA `.hess` file (module documentation).
pub fn read_orca_hess(text: &str) -> Result<ProgramOutput> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = ProgramOutput {
        program: "ORCA (.hess)".into(),
        ..ProgramOutput::default()
    };
    if let Some((start, count)) = hess_section(&lines, "$atoms") {
        let n: usize = count
            .trim()
            .parse()
            .map_err(|_| DescriptorError::new("ORCA .hess: $atoms without a count"))?;
        let mut f = Frame::default();
        for a in 0..n {
            let w: Vec<&str> = lines
                .get(start + a)
                .copied()
                .unwrap_or("")
                .split_whitespace()
                .collect();
            if w.len() < 5 {
                return Err(DescriptorError::new("ORCA .hess: an atom of $atoms"));
            }
            f.atomic_numbers.push(atomic_number(w[0]).ok_or_else(|| {
                DescriptorError::new(format!("ORCA .hess: '{}' is not an element", w[0]))
            })?);
            f.coords.push([
                number(w[2])? * BOHR_TO_ANGSTROM,
                number(w[3])? * BOHR_TO_ANGSTROM,
                number(w[4])? * BOHR_TO_ANGSTROM,
            ]);
        }
        out.frames.push(f);
    }
    if let Some((start, count)) = hess_section(&lines, "$hessian") {
        let order: usize = count
            .trim()
            .parse()
            .map_err(|_| DescriptorError::new("ORCA .hess: $hessian without its order"))?;
        out.hessian = Some((order, blocks(&lines, start, 0, order)?));
    }
    let n = out.atoms();
    if let Some((start, count)) = hess_section(&lines, "$vibrational_frequencies") {
        let m: usize = count.trim().parse().unwrap_or(0);
        let mut w = Vec::with_capacity(m);
        for l in lines.iter().skip(start).take(m) {
            let v: Vec<f64> = l.split_whitespace().map(number).collect::<Result<_>>()?;
            w.push(v.get(1).copied().unwrap_or(f64::NAN));
        }
        let modes_start = hess_section(&lines, "$normal_modes").map(|(s, _)| s);
        if let (Some(s), true) = (modes_start, m == 3 * n && n > 0) {
            let mat = blocks(&lines, s, 0, m)?;
            let mut ir: Vec<Option<f64>> = vec![None; m];
            let mut raman: Vec<Option<f64>> = vec![None; m];
            if let Some((s, _)) = hess_section(&lines, "$ir_spectrum") {
                for (q, l) in lines.iter().skip(s).take(m).enumerate() {
                    let v: Vec<f64> = l
                        .split_whitespace()
                        .filter_map(|t| number(t).ok())
                        .collect();
                    ir[q] = match v.len() {
                        7.. => v.get(2).copied(),
                        5 | 6 => v.get(1).copied(),
                        _ => None,
                    };
                }
                if lines
                    .get(s)
                    .is_some_and(|l| (5..7).contains(&l.split_whitespace().count()))
                {
                    out.notes
                        .push("IR: the $ir_spectrum has five columns; its T**2 is taken".into());
                }
            }
            if let Some((s, _)) = hess_section(&lines, "$raman_spectrum") {
                for (q, l) in lines.iter().skip(s).take(m).enumerate() {
                    let v: Vec<f64> = l
                        .split_whitespace()
                        .filter_map(|t| number(t).ok())
                        .collect();
                    raman[q] = v.get(1).copied();
                }
            }
            let mut modes = Modes::default();
            let (mut irs, mut ras) = (Vec::new(), Vec::new());
            for (q, wq) in w.iter().enumerate() {
                if wq.abs() < 1e-6 {
                    continue;
                }
                modes.wavenumbers.push(*wq);
                modes
                    .displacements
                    .push((0..m).map(|r| mat[r * m + q]).collect());
                irs.push(ir[q]);
                ras.push(raman[q]);
            }
            if !irs.is_empty() && irs.iter().all(Option::is_some) {
                modes.ir_intensities = Some(irs.into_iter().flatten().collect());
            }
            if !ras.is_empty() && ras.iter().all(Option::is_some) {
                modes.raman_activities = Some(ras.into_iter().flatten().collect());
            }
            out.vibrations = Some((0, modes));
        }
    }
    if out.frames.is_empty() && out.hessian.is_none() {
        return Err(DescriptorError::new(
            "ORCA .hess: no $atoms and no $hessian",
        ));
    }
    Ok(out)
}

/// Read the Hessian file of xtb (module documentation): no atoms.
pub fn read_xtb_hessian(text: &str) -> Result<ProgramOutput> {
    let mut values = Vec::new();
    for l in text
        .lines()
        .skip_while(|l| !l.trim_start().starts_with("$hessian"))
        .skip(1)
    {
        if l.trim_start().starts_with('$') {
            break;
        }
        values.extend(fortran_numbers(l)?);
    }
    let order = (values.len() as f64).sqrt().round() as usize;
    if order == 0 || order * order != values.len() || !order.is_multiple_of(3) {
        return Err(DescriptorError::new(format!(
            "xtb hessian: {} numbers are no square matrix of three coordinates per atom",
            values.len()
        )));
    }
    Ok(ProgramOutput {
        program: "xtb (hessian)".into(),
        hessian: Some((order, values)),
        ..ProgramOutput::default()
    })
}

/// Wavenumbers (cm^-1) per square root of an eigenvalue of the mass-weighted Hessian in
/// Hartree / (Bohr^2 u) (CODATA 2018: E_h, a_0, u and c).
pub fn wavenumber_per_sqrt_au() -> f64 {
    let hartree: f64 = 4.359_744_722_207_1e-18;
    let bohr = 5.291_772_109_03e-11;
    let dalton = 1.660_539_066_60e-27;
    let c_cm = 2.997_924_58e10;
    (hartree / (bohr * bohr * dalton)).sqrt() / (2.0 * core::f64::consts::PI * c_cm)
}

/// The normal modes of the Cartesian Hessian `hessian` (Hartree/Bohr^2, row by row) of atoms
/// with `masses` (u) at `coords` (Angstrom): the translations and rotations about the centre of
/// mass projected out of the mass-weighted Hessian, its other eigenvalues as wavenumbers
/// (imaginary ones negative) and the eigenvectors divided by the square roots of the masses
/// and normalized as Cartesian displacements, lowest first.
pub fn modes_from_hessian(hessian: &[f64], masses: &[f64], coords: &[[f64; 3]]) -> Result<Modes> {
    let n = masses.len();
    let d = 3 * n;
    if hessian.len() != d * d || coords.len() != n || n == 0 {
        return Err(DescriptorError::new(format!(
            "a Hessian of {} numbers for {n} atoms",
            hessian.len()
        )));
    }
    if masses.iter().any(|m| m.is_nan() || *m <= 0.0) {
        return Err(DescriptorError::new("a mass is not positive"));
    }
    let total: f64 = masses.iter().sum();
    let com: [f64; 3] = core::array::from_fn(|k| {
        masses
            .iter()
            .zip(coords)
            .map(|(m, x)| m * x[k])
            .sum::<f64>()
            / total
    });
    // The six directions of rigid motion, mass-weighted, made orthonormal.
    let mut rigid: Vec<Vec<f64>> = Vec::new();
    for k in 0..3 {
        let mut v = vec![0.0; d];
        for (a, m) in masses.iter().enumerate() {
            v[3 * a + k] = m.sqrt();
        }
        rigid.push(v);
    }
    for k in 0..3 {
        let mut v = vec![0.0; d];
        for (a, (m, x)) in masses.iter().zip(coords).enumerate() {
            let r = [x[0] - com[0], x[1] - com[1], x[2] - com[2]];
            let mut e = [0.0; 3];
            e[k] = 1.0;
            let c = [
                e[1] * r[2] - e[2] * r[1],
                e[2] * r[0] - e[0] * r[2],
                e[0] * r[1] - e[1] * r[0],
            ];
            for j in 0..3 {
                v[3 * a + j] = m.sqrt() * c[j];
            }
        }
        rigid.push(v);
    }
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for mut v in rigid {
        for b in &basis {
            let p: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
            for (x, y) in v.iter_mut().zip(b) {
                *x -= p * y;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-6 * total.sqrt() {
            basis.push(v.iter().map(|x| x / norm).collect());
        }
    }
    let inv_sqrt: Vec<f64> = (0..d).map(|i| 1.0 / masses[i / 3].sqrt()).collect();
    let hm = Matrix::from_fn(d, d, |i, j| {
        0.5 * (hessian[i * d + j] + hessian[j * d + i]) * inv_sqrt[i] * inv_sqrt[j]
    });
    // An orthonormal basis of the internal space (the complement of the rigid motions), from
    // the unit vectors made orthogonal to everything before them.
    let rigid = basis.len();
    let mut internal: Vec<Vec<f64>> = Vec::new();
    for i in 0..d {
        if internal.len() == d - rigid {
            break;
        }
        let mut v = vec![0.0; d];
        v[i] = 1.0;
        for _ in 0..2 {
            for b in basis.iter().chain(&internal) {
                let p: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
                for (x, y) in v.iter_mut().zip(b) {
                    *x -= p * y;
                }
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-6 {
            internal.push(v.iter().map(|x| x / norm).collect());
        }
    }
    let m = internal.len();
    let hv: Vec<Vec<f64>> = internal
        .iter()
        .map(|v| {
            (0..d)
                .map(|i| (0..d).map(|j| hm.get(i, j) * v[j]).sum())
                .collect()
        })
        .collect();
    let reduced = Matrix::from_fn(m, m, |a, b| {
        internal[a].iter().zip(&hv[b]).map(|(x, y)| x * y).sum()
    });
    let (values, vectors) = symmetric_eigen(&reduced)?;
    let factor = wavenumber_per_sqrt_au();
    let mut found: Vec<(f64, Vec<f64>)> = Vec::new();
    for (k, &lambda) in values.iter().enumerate() {
        let q: Vec<f64> = (0..d)
            .map(|i| (0..m).map(|a| vectors.get(a, k) * internal[a][i]).sum())
            .collect();
        let mut x: Vec<f64> = q.iter().zip(&inv_sqrt).map(|(a, b)| a * b).collect();
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 0.0 {
            x.iter_mut().for_each(|v| *v /= norm);
        }
        let w = lambda.abs().sqrt() * factor * lambda.signum();
        found.push((w, x));
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(Modes {
        wavenumbers: found.iter().map(|f| f.0).collect(),
        displacements: found.into_iter().map(|f| f.1).collect(),
        ..Modes::default()
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) mod tests {
    use super::*;

    /// A synthetic Gaussian output (written after the layout Gaussian prints, two modes of
    /// water and one more): orientation, energy, frequencies with IR and Raman, NMR, charges,
    /// orbital energies.
    pub(crate) const GAUSSIAN: &str = " Entering Gaussian System, Link 0=g16
 Charge =  0 Multiplicity = 1
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          8           0        0.000000    0.000000    0.117300
      2          1           0        0.000000    0.757200   -0.469200
      3          1           0        0.000000   -0.757200   -0.469200
 ---------------------------------------------------------------------
 SCF Done:  E(RHF) =  -76.0107465151     A.U. after   10 cycles
 Alpha  occ. eigenvalues --  -20.55296  -1.33621  -0.69885  -0.56631  -0.49298
 Alpha virt. eigenvalues --    0.18545   0.25633
 Mulliken charges:
               1
     1  O   -0.330000
     2  H    0.165000
     3  H    0.165000
 Sum of Mulliken charges =   0.00000
 Harmonic frequencies (cm**-1), IR intensities (KM/Mole), Raman scattering
 activities (A**4/AMU), depolarization ratios for plane and unpolarized
 incident light, reduced masses (AMU), force constants (mDyne/A),
 and normal coordinates:
                      1                      2                      3
                     A1                     A1                     B2
 Frequencies --   1776.7656              4113.6118              4212.0430
 Red. masses --      1.0823                 1.0451                 1.0810
 Frc consts  --      2.0130                10.4199                11.2995
 IR Inten    --    107.4050                17.6913                61.6578
 Raman Activ --      5.3500                65.2000                30.1000
 Depolar (P) --      0.6000                 0.2000                 0.7500
 Depolar (U) --      0.7500                 0.3300                 0.8600
  Atom  AN      X      Y      Z        X      Y      Z        X      Y      Z
     1   8     0.00   0.00   0.07     0.00   0.00  -0.05     0.00   0.07   0.00
     2   1     0.00  -0.43  -0.56     0.00   0.59   0.39     0.00  -0.56  -0.43
     3   1     0.00   0.43  -0.56     0.00  -0.59   0.39     0.00  -0.56   0.43
 SCF GIAO Magnetic shielding tensor (ppm):
      1  O    Isotropic =   328.1000   Anisotropy =    50.2000
   XX=   330.0000   YX=     0.0000   ZX=     0.0000
      2  H    Isotropic =    30.9000   Anisotropy =    18.0000
   XX=    30.0000   YX=     0.0000   ZX=     0.0000
      3  H    Isotropic =    30.9000   Anisotropy =    18.0000
   XX=    30.0000   YX=     0.0000   ZX=     0.0000
 Normal termination of Gaussian
";

    #[test]
    fn gaussian_output() {
        assert!(is_gaussian(GAUSSIAN) && !is_orca(GAUSSIAN));
        let g = read_gaussian(GAUSSIAN).unwrap();
        assert_eq!(g.program, "Gaussian");
        assert_eq!(g.frames.len(), 1);
        assert_eq!(g.frames[0].atomic_numbers, vec![8, 1, 1]);
        assert_eq!(g.frames[0].energy, Some(-76.010_746_515_1));
        assert_eq!(g.charge_multiplicity, Some((0, 1)));
        let (f, m) = g.vibrations.as_ref().unwrap();
        assert_eq!(*f, 0);
        assert_eq!(m.wavenumbers, vec![1776.7656, 4113.6118, 4212.0430]);
        assert_eq!(m.ir_intensities.as_ref().unwrap()[2], 61.6578);
        assert_eq!(m.raman_activities.as_ref().unwrap()[1], 65.2);
        assert_eq!(m.displacements[1][4], 0.59);
        assert_eq!(m.displacements[2][8], 0.43);
        let (_, s) = g.shieldings.as_ref().unwrap();
        assert_eq!(s.isotropic, vec![Some(328.1), Some(30.9), Some(30.9)]);
        assert_eq!(g.charges[0].0, "Mulliken");
        assert_eq!(g.charges[0].1, vec![-0.33, 0.165, 0.165]);
        let o = g.orbitals.as_ref().unwrap();
        assert_eq!(o.alpha.len(), 7);
        assert_eq!(o.alpha[4], (-0.49298, true));
        assert_eq!(o.alpha[5], (0.18545, false));
    }

    /// A synthetic ORCA output (the layout of ORCA 5).
    pub(crate) const ORCA: &str = "                                 * O   R   C   A *
 Total Charge           Charge          ....    0
 Multiplicity           Mult            ....    1
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.117300
  H      0.000000    0.757200   -0.469200
  H      0.000000   -0.757200   -0.469200

FINAL SINGLE POINT ENERGY       -76.326814

ORBITAL ENERGIES
----------------

  NO   OCC          E(Eh)            E(eV)
   0   2.0000     -20.555300      -559.3428
   1   2.0000      -1.336200       -36.3601
   2   0.0000       0.185400         5.0450

MULLIKEN ATOMIC CHARGES
-----------------------
   0 O :   -0.330000
   1 H :    0.165000
   2 H :    0.165000
Sum of atomic charges:    0.0000000

-----------------------
VIBRATIONAL FREQUENCIES
-----------------------

Scaling factor for frequencies =  1.000000000 (already applied!)

   0:         0.00 cm**-1
   1:         0.00 cm**-1
   2:         0.00 cm**-1
   3:         0.00 cm**-1
   4:         0.00 cm**-1
   5:         0.00 cm**-1
   6:      1647.63 cm**-1
   7:      3779.66 cm**-1
   8:      3903.14 cm**-1


------------
NORMAL MODES
------------

These modes are the Cartesian displacements weighted by the diagonal matrix
M(i,i)=1/sqrt(m[i]) where m[i] is the mass of the displaced atom
Thus, these vectors are normalized but *not* orthogonal

                  0          1          2          3          4          5
      0       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      1       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      2       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      3       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      4       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      5       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      6       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      7       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      8       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
                  6          7          8
      0       0.000000   0.000000   0.000000
      1      -0.000000  -0.000000   0.070000
      2       0.070000  -0.050000   0.000000
      3       0.000000   0.000000   0.000000
      4      -0.430000   0.590000  -0.560000
      5      -0.560000   0.390000  -0.430000
      6       0.000000   0.000000   0.000000
      7       0.430000  -0.590000  -0.560000
      8      -0.560000   0.390000   0.430000

-----------
IR SPECTRUM
-----------

 Mode   freq       eps      Int      T**2         TX        TY        TZ
       cm**-1   L/(mol*cm) km/mol    a.u.
----------------------------------------------------------------------------
  6:   1647.63   0.012000   62.39  0.004500  ( 0.000000  0.000000 -0.067580)
  7:   3779.66   0.001000    4.10  0.000300  ( 0.000000  0.000000  0.017300)
  8:   3903.14   0.004000   20.80  0.001600  ( 0.000000  0.040000  0.000000)

--------------
RAMAN SPECTRUM
--------------

 Mode    freq (cm**-1)   Activity   Depolarization
-------------------------------------------------------------------
  6:      1647.63      5.350000      0.600000
  7:      3779.66     65.200000      0.200000
  8:      3903.14     30.100000      0.750000

--------------------------------
CHEMICAL SHIELDING SUMMARY (ppm)
--------------------------------


  Nucleus  Element    Isotropic     Anisotropy
  -------  -------  ------------   ------------
      0       O          328.100         50.200
      1       H           30.900         18.000
      2       H           30.900         18.000

";

    #[test]
    fn orca_output() {
        assert!(is_orca(ORCA) && !is_gaussian(ORCA));
        let o = read_orca(ORCA).unwrap();
        assert_eq!(o.frames[0].atomic_numbers, vec![8, 1, 1]);
        assert_eq!(o.frames[0].energy, Some(-76.326_814));
        assert_eq!(o.charge_multiplicity, Some((0, 1)));
        let (_, m) = o.vibrations.as_ref().unwrap();
        assert_eq!(m.wavenumbers, vec![1647.63, 3779.66, 3903.14]);
        assert_eq!(m.ir_intensities, Some(vec![62.39, 4.10, 20.80]));
        assert_eq!(m.raman_activities, Some(vec![5.35, 65.2, 30.1]));
        assert_eq!(m.displacements[1][4], 0.59);
        assert_eq!(m.displacements[0][2], 0.07);
        let (_, s) = o.shieldings.as_ref().unwrap();
        assert_eq!(s.isotropic, vec![Some(328.1), Some(30.9), Some(30.9)]);
        assert_eq!(
            o.charges[0],
            ("Mulliken".to_string(), vec![-0.33, 0.165, 0.165])
        );
        let e = o.orbitals.as_ref().unwrap();
        assert_eq!(
            e.alpha,
            vec![(-20.5553, true), (-1.3362, true), (0.1854, false)]
        );
        assert!(o.notes.is_empty());
    }

    #[test]
    fn orca_hess_and_xtb_hessian_give_modes() {
        // Water: a model Hessian of two springs (O-H) of 0.5 Hartree/Bohr^2.
        let x = [
            [0.0, 0.0, 0.1173],
            [0.0, 0.7572, -0.4692],
            [0.0, -0.7572, -0.4692],
        ];
        let mut h = vec![0.0; 81];
        for b in [1usize, 2] {
            let d: Vec<f64> = (0..3).map(|k| x[b][k] - x[0][k]).collect();
            let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
            let u: Vec<f64> = d.iter().map(|v| v / r).collect();
            for i in 0..3 {
                for j in 0..3 {
                    let k = 0.5 * u[i] * u[j];
                    for (p, q, s) in [(0, 0, 1.0), (b, b, 1.0), (0, b, -1.0), (b, 0, -1.0)] {
                        h[(3 * p + i) * 9 + 3 * q + j] += s * k;
                    }
                }
            }
        }
        let mut text = String::from("$orca_hessian_file\n\n$hessian\n9\n");
        for block in [0..5, 5..9] {
            text.push_str(&format!(
                "      {}\n",
                block
                    .clone()
                    .map(|c| format!("{c:>10}"))
                    .collect::<String>()
            ));
            for r in 0..9 {
                text.push_str(&format!("{r:>6}"));
                for c in block.clone() {
                    text.push_str(&format!("{:>16.8E}", h[r * 9 + c]));
                }
                text.push('\n');
            }
        }
        text.push_str("\n$atoms\n3\n O     15.99900   0.000000   0.000000   0.221663\n H      1.00800   0.000000   1.430894  -0.886652\n H      1.00800   0.000000  -1.430894  -0.886652\n$end\n");
        assert!(is_orca_hess(&text));
        let o = read_orca_hess(&text).unwrap();
        let (order, hh) = o.hessian.clone().unwrap();
        assert_eq!(order, 9);
        // Nine significant digits in the file.
        assert!(hh.iter().zip(&h).all(|(a, b)| (a - b).abs() < 1e-8));
        assert!((o.frames[0].coords[1][1] - 0.757_2).abs() < 1e-5);
        let masses = [15.999, 1.008, 1.008];
        let m = modes_from_hessian(&hh, &masses, &o.frames[0].coords).unwrap();
        // Two springs: two stretches; the bend has no force constant (near zero).
        assert_eq!(m.wavenumbers.len(), 3);
        assert!(m.wavenumbers[0].abs() < 1.0, "{:?}", m.wavenumbers);
        assert!(m.wavenumbers[1] > 1000.0 && m.wavenumbers[2] > m.wavenumbers[1]);
        // The symmetric stretch of two springs: sqrt(k (1/m_H)) in the limit of a heavy centre.
        // xtb's file: the same matrix as numbers only.
        let mut xtb = String::from(" $hessian\n");
        for r in 0..9 {
            for c in 0..9 {
                xtb.push_str(&format!(" {:.10}", h[r * 9 + c]));
            }
            xtb.push('\n');
        }
        assert!(is_xtb_hessian(&xtb) && !is_orca_hess(&xtb));
        let x = read_xtb_hessian(&xtb).unwrap();
        assert_eq!(x.hessian.as_ref().unwrap().0, 9);
        assert!(x.frames.is_empty());
        // 5140.48 cm^-1 per sqrt(Hartree/(Bohr^2 u)).
        assert!((wavenumber_per_sqrt_au() - 5140.487).abs() < 0.01);
    }
}
