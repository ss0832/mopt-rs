//! Files of VASP: structures with their cell (`POSCAR`, `CONTCAR`) and the vibrations of an
//! `OUTCAR`, after the descriptions of the VASP manual (www.vasp.at/wiki: POSCAR, OUTCAR).
//!
//! - `POSCAR`/`CONTCAR`: a comment; the scaling factor (one number, or three for the three axes;
//!   a negative one is the volume of the cell in cubic Angstrom); the three lattice vectors
//!   (Angstrom, times the factor); the element symbols (VASP 5 and later; a file without them is
//!   refused, because the elements would have to be guessed); the number of atoms of each element;
//!   `Selective dynamics` (optional, its flags are read); `Direct` (fractional coordinates) or
//!   `Cartesian` (Angstrom, times the factor; a first letter C or K); the positions. Velocities
//!   after them are not read.
//! - `OUTCAR`: the elements (`TITEL` or, without it, `POTCAR:` lines, one per type) and their
//!   numbers (`ions per type`), the cell (`direct lattice vectors`), the structures of the ionic
//!   steps (`POSITION ... TOTAL-FORCE`), and the vibrations of a finite-difference or
//!   linear-response calculation: every mode `n f = ... cm-1` (`f/i` imaginary, given negative)
//!   with its displacements; the block `Eigenvectors after division by SQRT(mass)` (Cartesian
//!   displacements) where VASP wrote it, else `Eigenvectors and eigenvalues of the dynamical
//!   matrix` (the eigenvectors of the mass-weighted matrix; the notes say which).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::error::{DescriptorError, Result};
use crate::wavefunction::{atomic_number, number, Modes};

/// A structure with its cell.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CellStructure {
    /// The comment (first line).
    pub comment: String,
    /// The lattice vectors (Angstrom, scaled).
    pub cell: [[f64; 3]; 3],
    /// Atomic numbers.
    pub atomic_numbers: Vec<u8>,
    /// Positions (Angstrom, Cartesian).
    pub coords: Vec<[f64; 3]>,
    /// The flags of `Selective dynamics` (true: free), where given.
    pub selective: Option<Vec<[bool; 3]>>,
}

/// The volume of the cell `a`.
pub fn cell_volume(a: &[[f64; 3]; 3]) -> f64 {
    let c = [
        a[1][1] * a[2][2] - a[1][2] * a[2][1],
        a[1][2] * a[2][0] - a[1][0] * a[2][2],
        a[1][0] * a[2][1] - a[1][1] * a[2][0],
    ];
    (a[0][0] * c[0] + a[0][1] * c[1] + a[0][2] * c[2]).abs()
}

/// The element of a symbol as VASP writes it (`Fe_pv`, `O_h`, `Si/a1b2`, `H1.25`).
fn element_of(symbol: &str) -> Option<u8> {
    let letters: String = symbol
        .chars()
        .take_while(char::is_ascii_alphabetic)
        .take(2)
        .collect();
    atomic_number(&letters).or_else(|| atomic_number(&letters[..letters.len().min(1)]))
}

fn numbers_of(line: &str) -> Result<Vec<f64>> {
    line.split_whitespace().map(number).collect()
}

/// Read a POSCAR or CONTCAR text; also the head of a CHGCAR or LOCPOT. Returns the structure
/// and the number of lines it took.
pub fn read_poscar(text: &str) -> Result<(CellStructure, usize)> {
    let lines: Vec<&str> = text.lines().collect();
    let line = |k: usize| -> Result<&str> {
        lines
            .get(k)
            .copied()
            .ok_or_else(|| DescriptorError::new("POSCAR: the file is cut short"))
    };
    let comment = line(0)?.trim().to_string();
    let scale = numbers_of(line(1)?.split('!').next().unwrap_or(""))?;
    let mut cell = [[0.0; 3]; 3];
    for (k, row) in cell.iter_mut().enumerate() {
        let v = numbers_of(line(2 + k)?)?;
        if v.len() < 3 {
            return Err(DescriptorError::new(
                "POSCAR: a lattice vector is not three numbers",
            ));
        }
        *row = [v[0], v[1], v[2]];
    }
    let factors: [f64; 3] = match scale[..] {
        [s] if s < 0.0 => {
            let f = (-s / cell_volume(&cell)).cbrt();
            [f; 3]
        }
        [s] => [s; 3],
        [a, b, c] => [a, b, c],
        _ => {
            return Err(DescriptorError::new(
                "POSCAR: the second line is not one or three scaling factors",
            ))
        }
    };
    for row in &mut cell {
        for (k, v) in row.iter_mut().enumerate() {
            *v *= factors[k.min(2)];
        }
    }
    // With three factors each Cartesian axis is scaled; with one, everything.
    let mut k = 5;
    let tokens: Vec<&str> = line(k)?.split_whitespace().collect();
    if tokens.iter().all(|t| t.parse::<f64>().is_ok()) {
        return Err(DescriptorError::new(
            "POSCAR: no line of element symbols (a file of VASP 4): the elements are not guessed; \
             add the symbols above the numbers of atoms",
        ));
    }
    let elements: Vec<u8> = tokens
        .iter()
        .map(|t| {
            element_of(t)
                .ok_or_else(|| DescriptorError::new(format!("POSCAR: '{t}' is not an element")))
        })
        .collect::<Result<_>>()?;
    k += 1;
    let counts: Vec<usize> = line(k)?
        .split_whitespace()
        .map(|t| {
            t.parse().map_err(|_| {
                DescriptorError::new(format!("POSCAR: '{t}' is not a number of atoms"))
            })
        })
        .collect::<Result<_>>()?;
    if counts.len() != elements.len() {
        return Err(DescriptorError::new(format!(
            "POSCAR: {} elements and {} numbers of atoms",
            elements.len(),
            counts.len()
        )));
    }
    k += 1;
    let mut mode = line(k)?.trim().to_string();
    let selective = mode.to_ascii_lowercase().starts_with('s');
    if selective {
        k += 1;
        mode = line(k)?.trim().to_string();
    }
    let cartesian = matches!(mode.chars().next(), Some('c' | 'C' | 'k' | 'K'));
    k += 1;
    let n: usize = counts.iter().sum();
    let mut out = CellStructure {
        comment,
        cell,
        ..CellStructure::default()
    };
    let mut flags = Vec::new();
    for (z, c) in elements.iter().zip(&counts) {
        for _ in 0..*c {
            out.atomic_numbers.push(*z);
        }
    }
    for a in 0..n {
        let l = line(k + a)?;
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() < 3 {
            return Err(DescriptorError::new(format!(
                "POSCAR: '{l}' is not a position"
            )));
        }
        let v = [number(f[0])?, number(f[1])?, number(f[2])?];
        let x = if cartesian {
            [v[0] * factors[0], v[1] * factors[1], v[2] * factors[2]]
        } else {
            core::array::from_fn(|j| v[0] * cell[0][j] + v[1] * cell[1][j] + v[2] * cell[2][j])
        };
        out.coords.push(x);
        if selective {
            let flag =
                |t: Option<&&str>| !t.is_some_and(|t| t.to_ascii_uppercase().starts_with('F'));
            flags.push([flag(f.get(3)), flag(f.get(4)), flag(f.get(5))]);
        }
    }
    if selective {
        out.selective = Some(flags);
    }
    Ok((out, k + n))
}

/// What an OUTCAR gives.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Outcar {
    /// Atomic numbers.
    pub atomic_numbers: Vec<u8>,
    /// The cell (Angstrom), the last one printed.
    pub cell: Option<[[f64; 3]; 3]>,
    /// The structures of the ionic steps (Angstrom).
    pub frames: Vec<Vec<[f64; 3]>>,
    /// The vibrations, with the structure they belong to.
    pub modes: Option<(Vec<[f64; 3]>, Modes)>,
    /// What was read how.
    pub notes: Vec<String>,
}

/// Whether `text` looks like an OUTCAR.
pub fn is_outcar(text: &str) -> bool {
    let head = crate::wavefunction::head(text, 20_000);
    head.contains("POTCAR:") && (head.contains("vasp.") || head.contains("ions per type"))
}

/// Read an OUTCAR text (module documentation).
pub fn read_outcar(text: &str) -> Result<Outcar> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Outcar::default();
    // The elements: TITEL lines, else the first block of POTCAR: lines.
    let mut types: Vec<u8> = Vec::new();
    for l in &lines {
        if let Some(rest) = l.trim_start().strip_prefix("TITEL") {
            let word = rest
                .trim_start()
                .trim_start_matches('=')
                .split_whitespace()
                .nth(1)
                .unwrap_or("");
            types.push(
                element_of(word)
                    .ok_or_else(|| DescriptorError::new(format!("OUTCAR: '{word}' in TITEL")))?,
            );
        }
    }
    if types.is_empty() {
        for l in &lines {
            if let Some(rest) = l.trim_start().strip_prefix("POTCAR:") {
                let word = rest.split_whitespace().nth(1).unwrap_or("");
                let z = element_of(word)
                    .ok_or_else(|| DescriptorError::new(format!("OUTCAR: '{word}' in POTCAR:")))?;
                // The lines come twice; the first block is the list of types.
                if !types.is_empty() && types[0] == z && types.len() > 1 {
                    break;
                }
                types.push(z);
            }
        }
    }
    let counts: Vec<usize> = lines
        .iter()
        .find_map(|l| l.split_once("ions per type ="))
        .map(|(_, rest)| {
            rest.split_whitespace()
                .map(|t| t.parse().unwrap_or(0))
                .collect()
        })
        .ok_or_else(|| DescriptorError::new("OUTCAR: no 'ions per type'"))?;
    if counts.len() != types.len() {
        return Err(DescriptorError::new(format!(
            "OUTCAR: {} element types and {} numbers of ions",
            types.len(),
            counts.len()
        )));
    }
    for (z, c) in types.iter().zip(&counts) {
        out.atomic_numbers.extend(core::iter::repeat_n(*z, *c));
    }
    let n = out.atomic_numbers.len();
    let mut k = 0;
    while k < lines.len() {
        let l = lines[k];
        if l.contains("direct lattice vectors") {
            let mut cell = [[0.0; 3]; 3];
            for (j, row) in cell.iter_mut().enumerate() {
                let v = numbers_of(lines.get(k + 1 + j).copied().unwrap_or(""))?;
                if v.len() < 3 {
                    return Err(DescriptorError::new("OUTCAR: a lattice vector"));
                }
                *row = [v[0], v[1], v[2]];
            }
            out.cell = Some(cell);
            k += 4;
            continue;
        }
        if l.contains("POSITION") && l.contains("TOTAL-FORCE") {
            let mut frame = Vec::with_capacity(n);
            for a in 0..n {
                let v = numbers_of(lines.get(k + 2 + a).copied().unwrap_or(""))?;
                if v.len() < 3 {
                    return Err(DescriptorError::new("OUTCAR: a position of an ionic step"));
                }
                frame.push([v[0], v[1], v[2]]);
            }
            out.frames.push(frame);
            k += n + 2;
            continue;
        }
        k += 1;
    }
    let header = |key: &str| lines.iter().rposition(|l| l.contains(key));
    let (start, cartesian) = match (
        header("Eigenvectors after division by SQRT(mass)"),
        header("Eigenvectors and eigenvalues of the dynamical matrix"),
    ) {
        (Some(s), _) => (Some(s), true),
        (None, Some(s)) => (Some(s), false),
        (None, None) => (None, false),
    };
    if let Some(start) = start {
        let mut modes = Modes::default();
        let mut structure = Vec::new();
        let mut k = start + 1;
        while k < lines.len() {
            let l = lines[k];
            let t = l.trim();
            if t.starts_with("ELASTIC") || t.starts_with("Eigenvectors") {
                break;
            }
            let is_mode = l.contains("cm-1") && (t.contains(" f  =") || t.contains(" f/i="));
            if !is_mode {
                k += 1;
                continue;
            }
            let f: Vec<&str> = t.split_whitespace().collect();
            let cm = f
                .iter()
                .position(|w| *w == "cm-1")
                .and_then(|p| f.get(p.wrapping_sub(1)))
                .map(|w| number(w))
                .transpose()?
                .ok_or_else(|| DescriptorError::new(format!("OUTCAR: '{t}'")))?;
            let imaginary = t.contains("f/i");
            let mut d = Vec::with_capacity(3 * n);
            let mut x = Vec::with_capacity(n);
            for a in 0..n {
                let v = numbers_of(lines.get(k + 2 + a).copied().unwrap_or(""))?;
                if v.len() < 6 {
                    return Err(DescriptorError::new(format!(
                        "OUTCAR: mode {} has {a} of its {n} atoms",
                        modes.wavenumbers.len() + 1
                    )));
                }
                x.push([v[0], v[1], v[2]]);
                d.extend_from_slice(&v[3..6]);
            }
            modes
                .wavenumbers
                .push(if imaginary { -cm.abs() } else { cm });
            modes.displacements.push(d);
            structure = x;
            k += n + 2;
        }
        if !modes.wavenumbers.is_empty() {
            out.notes.push(if cartesian {
                "the modes are Cartesian displacements (eigenvectors after division by \
                 SQRT(mass))"
                    .into()
            } else {
                "the modes are the eigenvectors of the mass-weighted dynamical matrix (VASP wrote \
                 no Cartesian displacements; NWRITE=3 does)"
                    .into()
            });
            out.modes = Some((structure, modes));
        }
    }
    if out.frames.is_empty() && out.modes.is_none() {
        return Err(DescriptorError::new(
            "OUTCAR: no structure (POSITION ... TOTAL-FORCE) and no vibrations",
        ));
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Synthetic files written after the descriptions of the VASP manual.
    const POSCAR: &str = "water in a box
  -1000.0
   10.0  0.0  0.0
    0.0 10.0  0.0
    0.0  0.0 10.0
   O   H
   1   2
Selective dynamics
Direct
  0.00 0.00 0.00 F F F
  0.0757 0.0586 0.0  T T T
 -0.0757 0.0586 0.0  T T F
";

    #[test]
    fn poscar_with_a_volume_and_selective_dynamics() {
        let (s, used) = read_poscar(POSCAR).unwrap();
        assert_eq!(used, 12);
        assert_eq!(s.atomic_numbers, vec![8, 1, 1]);
        // A volume of 1000 A^3 for a cube of 10 A: the factor is 1.
        assert!((cell_volume(&s.cell) - 1000.0).abs() < 1e-9);
        assert!((s.coords[1][0] - 0.757).abs() < 1e-12);
        assert_eq!(s.selective.as_ref().unwrap()[0], [false; 3]);
        assert_eq!(s.selective.as_ref().unwrap()[2], [true, true, false]);
        // Cartesian, a factor of 2, VASP 6 symbols with hashes.
        let cart = "c\n2.0\n1 0 0\n0 1 0\n0 0 1\nSi/abcd\n1\nCartesian\n0.5 0.25 0.0\n";
        let (c, _) = read_poscar(cart).unwrap();
        assert_eq!(c.atomic_numbers, vec![14]);
        assert_eq!(c.coords[0], [1.0, 0.5, 0.0]);
        assert_eq!(c.cell[0], [2.0, 0.0, 0.0]);
        // VASP 4 (no symbols) is refused.
        assert!(read_poscar("c\n1.0\n1 0 0\n0 1 0\n0 0 1\n1\nDirect\n0 0 0\n").is_err());
    }

    #[test]
    fn outcar_structures_and_modes() {
        let text = " vasp.6.4.2 test
   POTCAR:    PAW_PBE O 08Apr2002
   POTCAR:    PAW_PBE H 15Jun2001
   TITEL  = PAW_PBE O 08Apr2002
   TITEL  = PAW_PBE H 15Jun2001
   ions per type =               1   2
      direct lattice vectors                 reciprocal lattice vectors
    10.000000000  0.000000000  0.000000000     0.100000000  0.000000000  0.000000000
     0.000000000 10.000000000  0.000000000     0.000000000  0.100000000  0.000000000
     0.000000000  0.000000000 10.000000000     0.000000000  0.000000000  0.100000000
 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.00000      0.00000      0.11730         0.000000      0.000000     -0.010000
      0.00000      0.75720     -0.46920         0.000000      0.001000      0.005000
      0.00000     -0.75720     -0.46920         0.000000     -0.001000      0.005000
 -----------------------------------------------------------------------------------
 Eigenvectors and eigenvalues of the dynamical matrix
 ----------------------------------------------------


   1 f  =  113.000000 THz   709.999 2PiTHz 3769.300000 cm-1   467.3 meV
             X         Y         Z           dx          dy          dz
      0.000000  0.000000  0.117300            0.000000    0.000000    0.070000
      0.000000  0.757200 -0.469200            0.000000    0.580000   -0.400000
      0.000000 -0.757200 -0.469200            0.000000   -0.580000   -0.400000

   2 f/i=    1.000000 THz     6.283 2PiTHz   33.356000 cm-1     4.1 meV
             X         Y         Z           dx          dy          dz
      0.000000  0.000000  0.117300            0.100000    0.000000    0.000000
      0.000000  0.757200 -0.469200            0.100000    0.000000    0.000000
      0.000000 -0.757200 -0.469200            0.100000    0.000000    0.000000

 ELASTIC MODULI
";
        assert!(is_outcar(text));
        let o = read_outcar(text).unwrap();
        assert_eq!(o.atomic_numbers, vec![8, 1, 1]);
        assert_eq!(o.frames.len(), 1);
        assert_eq!(o.cell.unwrap()[1][1], 10.0);
        let (x, m) = o.modes.unwrap();
        assert_eq!(m.wavenumbers, vec![3769.3, -33.356]);
        assert_eq!(m.displacements[0][4], 0.58);
        assert_eq!(x[1], [0.0, 0.7572, -0.4692]);
        assert!(o.notes[0].contains("mass-weighted"));
    }
}
