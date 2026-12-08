//! Wavefunctions of the AIM files `.wfn` and `.wfx`: orbitals written on primitive Cartesian
//! Gaussian functions, each with its own centre, exponent and type, as [`Wavefunction`]s of
//! [`crate::wavefunction`] (so that orbitals, densities, charges and IGMH work with them as with
//! Molden and fchk files).
//!
//! - `.wfn`: the format of the program AIMPAC of R. F. W. Bader's group (F. W. Biegler-Koenig,
//!   R. F. W. Bader, T.-H. Tang, J. Comput. Chem. 1982, 3, 317-328, DOI: 10.1002/jcc.540030306):
//!   a title, a line with the numbers of orbitals (`MOL ORBITALS`), primitives (`PRIMITIVES`)
//!   and nuclei (`NUCLEI`), one line per nucleus (its name, `(CENTRE n)`, the position in Bohr,
//!   `CHARGE = q`), `CENTRE ASSIGNMENTS`, `TYPE ASSIGNMENTS` and `EXPONENTS` of the primitives,
//!   then per orbital `MO n ... OCC NO = n ORB. ENERGY = e` and its coefficients, `END DATA`,
//!   and the energy (`ENERGY = e`). Fortran fields may run together (`-0.1D+01-0.2D+01`,
//!   `1 1100`): numbers are split at their signs, and the assignments are read in fields of three
//!   columns from column 21 when the blanks do not give one number per primitive.
//! - `.wfx`: the format of AIMAll (T. A. Keith, aim.tkgristmill.com/wfxformat.html): sections
//!   between `<Tag>` and `</Tag>` in any order, all in atomic units, `<Atomic Numbers>`,
//!   `<Nuclear Charges>` (lower than the atomic numbers by the electrons of effective core
//!   potentials), `<Nuclear Cartesian Coordinates>`, `<Primitive Centers>`, `<Primitive Types>`,
//!   `<Primitive Exponents>`, `<Molecular Orbital Occupation Numbers>`, `<Molecular Orbital
//!   Energies>`, `<Molecular Orbital Spin Types>` (`Alpha and Beta`, `Alpha`, `Beta`),
//!   `<Molecular Orbital Primitive Coefficients>` (`<MO Number>` and the coefficients of each),
//!   `<Net Charge>`, `<Electronic Spin Multiplicity>`, `<Energy = T + Vne + Vee + Vnn>`. The core
//!   densities of `<Additional Electron Density Function (EDF)>` are not read: the densities are
//!   those of the orbitals.
//!
//! The types of the primitives are those of the description of the wfx format (1 s; 2-4 x, y, z;
//! 5-10 xx, yy, zz, xy, xz, yz; 11-20 xxx, yyy, zzz, xxy, xxz, yyz, xyy, xzz, yzz, xyz; 21-35 g;
//! 36-56 h), also for wfn files. The coefficients are those of unnormalized primitives
//! `x^i y^j z^k exp(-a r^2)` (both descriptions): the primitives of one centre, angular momentum
//! and exponent become one uncontracted Cartesian shell of [`crate::gaussian`] (normalized
//! functions), and every coefficient is multiplied by the norm of its primitive,
//! `sqrt((2i-1)!! (2j-1)!! (2k-1)!! / (4a)^(i+j+k) (pi / 2a)^(3/2))`.
//!
//! The spins: a wfx file says them; a wfn file does not, so its orbitals are a closed shell when
//! every occupation is 0 or 2, and otherwise one set whose density is right but whose spins are
//! unknown ([`Wavefunction::spins_unknown`]: no Mayer bond orders).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use core::f64::consts::PI;
use std::collections::HashMap;

use crate::error::{DescriptorError, Result};
use crate::gaussian::cartesians;
use crate::wavefunction::{atomic_number, number, BasisShell, Format, OrbitalSet, Wavefunction};

/// The powers `(x, y, z)` of the primitive types 1 to 56 (the table of the wfx description).
const TYPES: [[u8; 3]; 56] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [2, 0, 0],
    [0, 2, 0],
    [0, 0, 2],
    [1, 1, 0],
    [1, 0, 1],
    [0, 1, 1],
    [3, 0, 0],
    [0, 3, 0],
    [0, 0, 3],
    [2, 1, 0],
    [2, 0, 1],
    [0, 2, 1],
    [1, 2, 0],
    [1, 0, 2],
    [0, 1, 2],
    [1, 1, 1],
    [4, 0, 0],
    [0, 4, 0],
    [0, 0, 4],
    [3, 1, 0],
    [3, 0, 1],
    [1, 3, 0],
    [0, 3, 1],
    [1, 0, 3],
    [0, 1, 3],
    [2, 2, 0],
    [2, 0, 2],
    [0, 2, 2],
    [2, 1, 1],
    [1, 2, 1],
    [1, 1, 2],
    [0, 0, 5],
    [0, 1, 4],
    [0, 2, 3],
    [0, 3, 2],
    [0, 4, 1],
    [0, 5, 0],
    [1, 0, 4],
    [1, 1, 3],
    [1, 2, 2],
    [1, 3, 1],
    [1, 4, 0],
    [2, 0, 3],
    [2, 1, 2],
    [2, 2, 1],
    [2, 3, 0],
    [3, 0, 2],
    [3, 1, 1],
    [3, 2, 0],
    [4, 0, 1],
    [4, 1, 0],
    [5, 0, 0],
];

/// The powers of primitive type `t` (from 1).
pub fn type_powers(t: usize) -> Result<[usize; 3]> {
    TYPES
        .get(t.wrapping_sub(1))
        .map(|p| p.map(usize::from))
        .ok_or_else(|| DescriptorError::new(format!("primitive type {t} (1 to 56 are read)")))
}

/// `(2n - 1)!!` (1 for `n = 0`).
fn double_factorial_odd(n: usize) -> f64 {
    (1..=n).map(|k| (2 * k - 1) as f64).product()
}

/// The norm of the primitive `x^i y^j z^k exp(-a r^2)`.
pub fn primitive_norm(p: [usize; 3], a: f64) -> f64 {
    let l = p[0] + p[1] + p[2];
    let num = double_factorial_odd(p[0]) * double_factorial_odd(p[1]) * double_factorial_odd(p[2]);
    (num / (4.0 * a).powi(l as i32) * (PI / (2.0 * a)).powf(1.5)).sqrt()
}

/// The numbers of a line of Fortran output, also where fields run together: a sign that follows
/// a digit or a point (not an exponent letter) starts a new number.
pub fn fortran_numbers(text: &str) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    for token in text.split_whitespace() {
        let mut start = 0;
        let bytes = token.as_bytes();
        for k in 1..bytes.len() {
            let c = bytes[k];
            let prev = bytes[k - 1];
            if (c == b'-' || c == b'+') && (prev.is_ascii_digit() || prev == b'.') {
                out.push(number(&token[start..k])?);
                start = k;
            }
        }
        out.push(number(&token[start..])?);
    }
    Ok(out)
}

/// Whether `text` looks like a wfx file.
pub fn is_wfx(text: &str) -> bool {
    let head = crate::wavefunction::head(text, 4000);
    head.contains("<Number of Nuclei>") || head.contains("<Number of Primitives>")
}

/// Whether `text` looks like a wfn file (its second line has the counts).
pub fn is_wfn(text: &str) -> bool {
    text.lines().take(3).any(|l| {
        let u = l.to_ascii_uppercase();
        u.contains("MOL ORBITALS") && u.contains("PRIMITIVES") && u.contains("NUCLEI")
    })
}

/// A primitive: centre (from 0), type powers, exponent.
struct Primitive {
    center: usize,
    powers: [usize; 3],
    exponent: f64,
}

/// The shells of the primitives (one per centre, angular momentum and exponent, atom by atom)
/// and, for every primitive, the function it is (its index in the basis) and the factor of its
/// coefficient (its norm).
fn shells_of(prims: &[Primitive], atoms: usize) -> Result<(Vec<BasisShell>, Vec<(usize, f64)>)> {
    let mut key_of: HashMap<(usize, usize, u64), usize> = HashMap::new();
    let mut shells: Vec<BasisShell> = Vec::new();
    let mut shell_of = Vec::with_capacity(prims.len());
    for p in prims {
        if p.center >= atoms {
            return Err(DescriptorError::new(format!(
                "a primitive on centre {} of {atoms}",
                p.center + 1
            )));
        }
        if p.exponent.is_nan() || p.exponent <= 0.0 {
            return Err(DescriptorError::new(
                "a primitive without a positive exponent",
            ));
        }
        let l = p.powers.iter().sum::<usize>();
        let key = (p.center, l, p.exponent.to_bits());
        let s = *key_of.entry(key).or_insert_with(|| {
            shells.push(BasisShell {
                atom: p.center,
                l,
                exponents: vec![p.exponent],
                coefficients: vec![1.0],
                cartesian: true,
            });
            shells.len() - 1
        });
        shell_of.push(s);
    }
    // Atom by atom (stable), then the offsets of the shells.
    let mut order: Vec<usize> = (0..shells.len()).collect();
    order.sort_by_key(|&k| shells[k].atom);
    let mut new_index = vec![0; shells.len()];
    for (new, &old) in order.iter().enumerate() {
        new_index[old] = new;
    }
    let sorted: Vec<BasisShell> = order.iter().map(|&k| shells[k].clone()).collect();
    let mut offsets = Vec::with_capacity(sorted.len());
    let mut at = 0;
    for s in &sorted {
        offsets.push(at);
        at += s.len();
    }
    let mut place = Vec::with_capacity(prims.len());
    for (p, &s) in prims.iter().zip(&shell_of) {
        let s = new_index[s];
        let m = cartesians(sorted[s].l)
            .iter()
            .position(|q| *q == p.powers)
            .ok_or_else(|| DescriptorError::new("a primitive type not found in its shell"))?;
        place.push((offsets[s] + m, primitive_norm(p.powers, p.exponent)));
    }
    Ok((sorted, place))
}

/// The coefficients of the functions of the basis for the primitive coefficients `c`.
fn on_basis(c: &[f64], place: &[(usize, f64)], n: usize) -> Vec<f64> {
    let mut v = vec![0.0; n];
    for (x, (k, norm)) in c.iter().zip(place) {
        v[*k] += x * norm;
    }
    v
}

/// Read a wfn text (module documentation).
pub fn read_wfn(text: &str) -> Result<Wavefunction> {
    let lines: Vec<&str> = text.lines().collect();
    let count_at = lines
        .iter()
        .position(|l| {
            let u = l.to_ascii_uppercase();
            u.contains("MOL ORBITALS") && u.contains("PRIMITIVES")
        })
        .ok_or_else(|| DescriptorError::new("wfn: no line with the numbers of orbitals"))?;
    let tokens: Vec<&str> = lines[count_at].split_whitespace().collect();
    let before = |word: &str| -> Result<usize> {
        let k = tokens
            .iter()
            .position(|t| t.eq_ignore_ascii_case(word))
            .ok_or_else(|| DescriptorError::new(format!("wfn: no count of {word}")))?;
        tokens
            .get(k.wrapping_sub(1))
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| DescriptorError::new(format!("wfn: no count of {word}")))
    };
    let n_mo = before("MOL")?;
    let n_prim = before("PRIMITIVES")?;
    let n_atoms = before("NUCLEI")?;
    let mut wf = Wavefunction {
        title: lines[..count_at].join("\n").trim().to_string(),
        format: Format::Aim,
        ..Wavefunction::default()
    };
    let mut k = count_at + 1;
    let mut charges = Vec::with_capacity(n_atoms);
    for _ in 0..n_atoms {
        let line = lines
            .get(k)
            .ok_or_else(|| DescriptorError::new("wfn: the nuclei are cut short"))?;
        k += 1;
        let close = line
            .find(')')
            .ok_or_else(|| DescriptorError::new(format!("wfn: '{line}' is not a nucleus")))?;
        let charge_at = line
            .to_ascii_uppercase()
            .find("CHARGE")
            .ok_or_else(|| DescriptorError::new(format!("wfn: '{line}' has no CHARGE")))?;
        let x = fortran_numbers(&line[close + 1..charge_at])?;
        if x.len() != 3 {
            return Err(DescriptorError::new(format!(
                "wfn: '{line}' has no position"
            )));
        }
        let q = line[charge_at..]
            .split('=')
            .nth(1)
            .map(fortran_numbers)
            .transpose()?
            .and_then(|v| v.first().copied())
            .ok_or_else(|| DescriptorError::new(format!("wfn: '{line}' has no charge")))?;
        let name = line.split_whitespace().next().unwrap_or("");
        let z = atomic_number(name)
            .ok_or_else(|| DescriptorError::new(format!("wfn: '{name}' is not an element")))?;
        wf.atomic_numbers.push(z);
        wf.coords_bohr.push([x[0], x[1], x[2]]);
        charges.push(q);
    }
    wf.nuclear_charges = Some(charges);
    // The assignments: blanks, or fields of three columns from column 21.
    let section = |k: &mut usize, label: &str| -> Result<Vec<usize>> {
        let mut rows = Vec::new();
        while let Some(line) = lines.get(*k) {
            if !line.to_ascii_uppercase().starts_with(label) {
                break;
            }
            rows.push(*line);
            *k += 1;
        }
        let by_blanks: Option<Vec<usize>> = rows
            .iter()
            .flat_map(|l| l[label.len().min(l.len())..].split_whitespace())
            .map(|t| t.parse().ok())
            .collect();
        if let Some(v) = by_blanks.filter(|v| v.len() == n_prim) {
            return Ok(v);
        }
        let mut v = Vec::new();
        for l in &rows {
            let body = l.get(20..).unwrap_or("");
            let chars: Vec<char> = body.chars().collect();
            for chunk in chars.chunks(3) {
                let t: String = chunk.iter().collect();
                if t.trim().is_empty() {
                    continue;
                }
                v.push(t.trim().parse().map_err(|_| {
                    DescriptorError::new(format!("wfn: '{t}' in {label} is not a number"))
                })?);
            }
        }
        if v.len() != n_prim {
            return Err(DescriptorError::new(format!(
                "wfn: {} {label} for {n_prim} primitives",
                v.len()
            )));
        }
        Ok(v)
    };
    let centres = section(&mut k, "CENTRE ASSIGNMENTS")?;
    let types = section(&mut k, "TYPE ASSIGNMENTS")?;
    let mut exponents = Vec::with_capacity(n_prim);
    while let Some(line) = lines.get(k) {
        if !line.to_ascii_uppercase().starts_with("EXPONENTS") {
            break;
        }
        exponents.extend(fortran_numbers(&line["EXPONENTS".len()..])?);
        k += 1;
    }
    if exponents.len() != n_prim {
        return Err(DescriptorError::new(format!(
            "wfn: {} exponents for {n_prim} primitives",
            exponents.len()
        )));
    }
    let prims: Vec<Primitive> = centres
        .iter()
        .zip(&types)
        .zip(&exponents)
        .map(|((&c, &t), &e)| {
            Ok(Primitive {
                center: c.wrapping_sub(1),
                powers: type_powers(t)?,
                exponent: e,
            })
        })
        .collect::<Result<_>>()?;
    let (shells, place) = shells_of(&prims, n_atoms)?;
    wf.shells = shells;
    let n = wf.n_ao();
    let mut energies = Vec::new();
    let mut occupations = Vec::new();
    let mut vectors = Vec::new();
    let value_after = |line: &str, key: &str| -> Option<f64> {
        let u = line.to_ascii_uppercase();
        let at = u.find(key)?;
        let rest = line[at + key.len()..]
            .trim_start()
            .trim_start_matches('=')
            .trim_start();
        let token = rest.split_whitespace().next()?;
        fortran_numbers(token).ok()?.first().copied()
    };
    while vectors.len() < n_mo {
        let line = lines
            .get(k)
            .ok_or_else(|| DescriptorError::new("wfn: the orbitals are cut short"))?;
        k += 1;
        if !line.trim_start().to_ascii_uppercase().starts_with("MO") {
            continue;
        }
        let occ = value_after(line, "OCC NO")
            .ok_or_else(|| DescriptorError::new(format!("wfn: '{line}' has no OCC NO")))?;
        let energy = value_after(line, "ENERGY").unwrap_or(0.0);
        let mut c = Vec::with_capacity(n_prim);
        while c.len() < n_prim {
            let row = lines
                .get(k)
                .ok_or_else(|| DescriptorError::new("wfn: an orbital is cut short"))?;
            k += 1;
            c.extend(fortran_numbers(row)?);
        }
        if c.len() != n_prim {
            return Err(DescriptorError::new(format!(
                "wfn: {} coefficients for {n_prim} primitives",
                c.len()
            )));
        }
        energies.push(energy);
        occupations.push(occ);
        vectors.push(on_basis(&c, &place, n));
    }
    for line in &lines[k..] {
        if let Some(e) = value_after(line, "ENERGY") {
            wf.energy = Some(e);
            break;
        }
    }
    let closed = occupations
        .iter()
        .all(|o| o.abs() < 1e-8 || (o - 2.0).abs() < 1e-8);
    wf.spins_unknown = !closed;
    let mut set = OrbitalSet::default();
    for ((e, o), v) in energies.into_iter().zip(occupations).zip(vectors) {
        set.energies.push(e);
        set.occupations.push(o);
        set.symmetries.push(String::new());
        set.coefficients.push(v);
    }
    wf.alpha = set;
    Ok(wf)
}

/// The text between `<tag>` and `</tag>` (the first such section).
fn wfx_section<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = text.find(&open)? + open.len();
    let end = text[start..].find(&close)? + start;
    Some(&text[start..end])
}

/// Read a wfx text (module documentation).
pub fn read_wfx(text: &str) -> Result<Wavefunction> {
    let need = |tag: &str| {
        wfx_section(text, tag).ok_or_else(|| DescriptorError::new(format!("wfx: no <{tag}>")))
    };
    let floats = |tag: &str| -> Result<Vec<f64>> { fortran_numbers(need(tag)?) };
    let counts = |tag: &str| -> Result<Vec<usize>> {
        need(tag)?
            .split_whitespace()
            .map(|t| {
                t.parse()
                    .map_err(|_| DescriptorError::new(format!("wfx: '{t}' in <{tag}>")))
            })
            .collect()
    };
    let one = |tag: &str| -> Result<usize> {
        counts(tag)?
            .first()
            .copied()
            .ok_or_else(|| DescriptorError::new(format!("wfx: <{tag}> is empty")))
    };
    let n_atoms = one("Number of Nuclei")?;
    let n_prim = one("Number of Primitives")?;
    let mut wf = Wavefunction {
        title: wfx_section(text, "Title").unwrap_or("").trim().to_string(),
        format: Format::Aim,
        ..Wavefunction::default()
    };
    wf.atomic_numbers = counts("Atomic Numbers")?
        .into_iter()
        .map(|z| u8::try_from(z).ok().filter(|z| (1..=118).contains(z)))
        .collect::<Option<Vec<u8>>>()
        .ok_or_else(|| DescriptorError::new("wfx: an atomic number out of range"))?;
    let x = floats("Nuclear Cartesian Coordinates")?;
    if wf.atomic_numbers.len() != n_atoms || x.len() != 3 * n_atoms {
        return Err(DescriptorError::new(format!(
            "wfx: {} atomic numbers and {} coordinates for {n_atoms} nuclei",
            wf.atomic_numbers.len(),
            x.len()
        )));
    }
    wf.coords_bohr = x.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    if let Some(q) = wfx_section(text, "Nuclear Charges") {
        let q = fortran_numbers(q)?;
        if q.len() == n_atoms {
            wf.nuclear_charges = Some(q);
        }
    }
    let centres = counts("Primitive Centers")?;
    let types = counts("Primitive Types")?;
    let exponents = floats("Primitive Exponents")?;
    if centres.len() != n_prim || types.len() != n_prim || exponents.len() != n_prim {
        return Err(DescriptorError::new(format!(
            "wfx: {} centres, {} types and {} exponents for {n_prim} primitives",
            centres.len(),
            types.len(),
            exponents.len()
        )));
    }
    let prims: Vec<Primitive> = centres
        .iter()
        .zip(&types)
        .zip(&exponents)
        .map(|((&c, &t), &e)| {
            Ok(Primitive {
                center: c.wrapping_sub(1),
                powers: type_powers(t)?,
                exponent: e,
            })
        })
        .collect::<Result<_>>()?;
    let (shells, place) = shells_of(&prims, n_atoms)?;
    wf.shells = shells;
    let n = wf.n_ao();
    let occupations = floats("Molecular Orbital Occupation Numbers")?;
    let energies = floats("Molecular Orbital Energies")?;
    let spins: Vec<String> = need("Molecular Orbital Spin Types")?
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    let block = need("Molecular Orbital Primitive Coefficients")?;
    let mut vectors: Vec<Vec<f64>> = Vec::new();
    let mut rest = block;
    while let Some(at) = rest.find("</MO Number>") {
        let after = &rest[at + "</MO Number>".len()..];
        let end = after.find("<MO Number>").unwrap_or(after.len());
        let c = fortran_numbers(&after[..end])?;
        if c.len() != n_prim {
            return Err(DescriptorError::new(format!(
                "wfx: orbital {} has {} coefficients for {n_prim} primitives",
                vectors.len() + 1,
                c.len()
            )));
        }
        vectors.push(on_basis(&c, &place, n));
        rest = &after[end..];
    }
    let m = vectors.len();
    if occupations.len() != m || energies.len() != m || spins.len() != m {
        return Err(DescriptorError::new(format!(
            "wfx: {m} orbitals with {} occupations, {} energies and {} spin types",
            occupations.len(),
            energies.len(),
            spins.len()
        )));
    }
    let mut alpha = OrbitalSet::default();
    let mut beta = OrbitalSet::default();
    let both = spins.iter().all(|s| s.contains("and"));
    for (((&e, &occ), s), v) in energies.iter().zip(&occupations).zip(&spins).zip(&vectors) {
        let push = |set: &mut OrbitalSet, o: f64| {
            set.energies.push(e);
            set.occupations.push(o);
            set.symmetries.push(String::new());
            set.coefficients.push(v.clone());
        };
        if both {
            push(&mut alpha, occ);
        } else if s.contains("and") {
            push(&mut alpha, 0.5 * occ);
            push(&mut beta, 0.5 * occ);
        } else if s.contains("beta") {
            push(&mut beta, occ);
        } else if s.contains("alpha") {
            push(&mut alpha, occ);
        } else {
            return Err(DescriptorError::new(format!("wfx: the spin type '{s}'")));
        }
    }
    wf.alpha = alpha;
    if !both {
        wf.beta = Some(beta);
    }
    wf.charge = wfx_section(text, "Net Charge")
        .and_then(|t| fortran_numbers(t).ok())
        .and_then(|v| v.first().copied());
    wf.multiplicity = wfx_section(text, "Electronic Spin Multiplicity")
        .and_then(|t| fortran_numbers(t).ok())
        .and_then(|v| v.first().copied());
    wf.energy = wfx_section(text, "Energy = T + Vne + Vee + Vnn")
        .and_then(|t| fortran_numbers(t).ok())
        .and_then(|v| v.first().copied());
    Ok(wf)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::field::{BasisSet, DensityTerms};
    use crate::wavefunction::read;

    /// H2 with a contracted s function (STO-3G) per atom as a Molden file, and the same
    /// orbital written on its six primitives as a wfn and a wfx file (synthetic files written
    /// by hand after the two descriptions): the three give the same density everywhere.
    const MOLDEN: &str = "[Molden Format]
[Atoms] AU
H 1 1 0.0 0.0 0.0
H 2 1 0.0 0.0 1.4
[GTO]
1 0
s 3 1.00
 3.42525091 0.15432897
 0.62391373 0.53532814
 0.16885540 0.44463454

2 0
s 3 1.00
 3.42525091 0.15432897
 0.62391373 0.53532814
 0.16885540 0.44463454

[MO]
Ene= -0.578
Spin= Alpha
Occup= 2.0
 1 0.5489
 2 0.5489
";

    /// The coefficients of the unnormalized primitives of the orbital of [`MOLDEN`]: 0.5489
    /// times the contraction coefficient times the norm of the normalized primitive times the
    /// factor that normalizes the contraction.
    fn primitive_coefficients() -> Vec<f64> {
        let exps = [3.425_250_91, 0.623_913_73, 0.168_855_40];
        let coefs = [0.154_328_97, 0.535_328_14, 0.444_634_54];
        // (2a/pi)^(3/4) normalizes a primitive s function.
        let prim: Vec<f64> = exps
            .iter()
            .zip(&coefs)
            .map(|(a, c)| c * (2.0 * a / PI).powf(0.75))
            .collect();
        let mut s = 0.0;
        for (i, a) in exps.iter().enumerate() {
            for (j, b) in exps.iter().enumerate() {
                s += prim[i] * prim[j] * (PI / (a + b)).powf(1.5);
            }
        }
        let f = 0.5489 / s.sqrt();
        let one: Vec<f64> = prim.iter().map(|c| c * f).collect();
        one.iter().chain(one.iter()).copied().collect()
    }

    fn wfn() -> String {
        let c = primitive_coefficients();
        let fmt = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{:16.8E}", x).replace('E', "D"))
                .collect::<String>()
        };
        format!(
            "H2 test\nGAUSSIAN              1 MOL ORBITALS      6 PRIMITIVES        2 NUCLEI\n  H    1    (CENTRE  1)   0.00000000  0.00000000  0.00000000  CHARGE =  1.0\n  H    2    (CENTRE  2)   0.00000000  0.00000000  1.40000000  CHARGE =  1.0\nCENTRE ASSIGNMENTS    1  1  1  2  2  2\nTYPE ASSIGNMENTS      1  1  1  1  1  1\nEXPONENTS  0.3425251D+01 0.6239137D+00 0.1688554D+00 0.3425251D+01 0.6239137D+00\nEXPONENTS  0.1688554D+00\nMO    1     MO 0.0        OCC NO =    2.0000000  ORB. ENERGY =   -0.578000\n{}\n{}\nEND DATA\n TOTAL ENERGY =     -1.116700000000 THE VIRIAL(-V/T)=   2.00000000\n",
            fmt(&c[..5]),
            fmt(&c[5..])
        )
    }

    fn wfx() -> String {
        let c = primitive_coefficients();
        let list = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{x:.10E}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        format!(
            "<Title>\nH2 test\n</Title>\n<Number of Nuclei>\n2\n</Number of Nuclei>\n<Number of Primitives>\n6\n</Number of Primitives>\n<Atomic Numbers>\n1\n1\n</Atomic Numbers>\n<Nuclear Charges>\n1.0\n1.0\n</Nuclear Charges>\n<Nuclear Cartesian Coordinates>\n0.0 0.0 0.0\n0.0 0.0 1.4\n</Nuclear Cartesian Coordinates>\n<Net Charge>\n0\n</Net Charge>\n<Electronic Spin Multiplicity>\n1\n</Electronic Spin Multiplicity>\n<Primitive Centers>\n1 1 1 2 2 2\n</Primitive Centers>\n<Primitive Types>\n1 1 1 1 1 1\n</Primitive Types>\n<Primitive Exponents>\n3.42525091 0.62391373 0.16885540 3.42525091 0.62391373 0.16885540\n</Primitive Exponents>\n<Molecular Orbital Occupation Numbers>\n2.0\n</Molecular Orbital Occupation Numbers>\n<Molecular Orbital Energies>\n-0.578\n</Molecular Orbital Energies>\n<Molecular Orbital Spin Types>\nAlpha and Beta\n</Molecular Orbital Spin Types>\n<Molecular Orbital Primitive Coefficients>\n<MO Number>\n1\n</MO Number>\n{}\n</Molecular Orbital Primitive Coefficients>\n<Energy = T + Vne + Vee + Vnn>\n-1.1167\n</Energy = T + Vne + Vee + Vnn>\n",
            list(&c)
        )
    }

    fn density(text: &str, r: [f64; 3]) -> f64 {
        let wf = &read(text).unwrap()[0];
        let basis = BasisSet::new(&wf.gaussian_shells()).unwrap();
        let terms: DensityTerms = wf.density_terms(None);
        let n = basis.len();
        terms
            .at(&basis, r, &mut vec![0.0; n], &mut vec![[0.0; 3]; n])
            .0
    }

    #[test]
    fn wfn_and_wfx_give_the_density_of_the_molden_file() {
        assert!(is_wfn(&wfn()) && !is_wfx(&wfn()));
        assert!(is_wfx(&wfx()));
        let w = &read(&wfn()).unwrap()[0];
        assert_eq!(w.format, Format::Aim);
        assert_eq!(w.shells.len(), 6);
        assert_eq!(w.nuclear_charges, Some(vec![1.0, 1.0]));
        assert_eq!(w.energy, Some(-1.1167));
        assert!(!w.spins_unknown);
        let x = &read(&wfx()).unwrap()[0];
        assert_eq!((x.charge, x.multiplicity), (Some(0.0), Some(1.0)));
        assert!(x.beta.is_none());
        for r in [
            [0.0, 0.0, 0.7],
            [0.3, -0.2, 0.1],
            [1.0, 0.5, 2.2],
            [0.0, 0.0, -1.5],
        ] {
            let m = density(MOLDEN, r);
            for (what, t) in [("wfn", wfn()), ("wfx", wfx())] {
                let d = density(&t, r);
                assert!((d - m).abs() < 1e-6 * m.max(1e-3), "{what} {r:?}: {d} {m}");
            }
        }
        // The charges of the primitive basis: two neutral atoms (the coefficient 0.5489 of the
        // file normalizes the orbital to 1e-4).
        let p = w.properties(None).unwrap();
        assert!(
            p.mulliken.iter().all(|q| q.abs() < 1e-3),
            "{:?}",
            p.mulliken
        );
        assert!((p.mulliken[0] - p.mulliken[1]).abs() < 1e-12);
    }

    #[test]
    fn fortran_fields_that_run_together() {
        assert_eq!(
            fortran_numbers(" 0.1D+01-0.25D+00  -12.5-3.0 4.0E-02").unwrap(),
            vec![1.0, -0.25, -12.5, -3.0, 0.04]
        );
        assert_eq!(type_powers(5).unwrap(), [2, 0, 0]);
        assert_eq!(type_powers(20).unwrap(), [1, 1, 1]);
        assert_eq!(type_powers(35).unwrap(), [1, 1, 2]);
        assert_eq!(type_powers(56).unwrap(), [5, 0, 0]);
        assert!(type_powers(57).is_err() && type_powers(0).is_err());
        // The norm of a primitive s function: (pi / 2a)^(3/4).
        assert!((primitive_norm([0, 0, 0], 0.8) - (PI / 1.6).powf(0.75)).abs() < 1e-14);
    }
}
