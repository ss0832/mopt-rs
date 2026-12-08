//! Which reader a file needs, from its name and its first lines, for the command `moledit` and
//! its page: wavefunctions ([`crate::wavefunction`], [`crate::aim`]: Molden, fchk, wfn, wfx),
//! outputs of programs ([`crate::programs`], [`crate::vasp`]: Gaussian, xtb's `g98.out` and
//! `hessian`, ORCA output and `.hess`, VASP `POSCAR`, `CONTCAR`, `OUTCAR`) and values on grids
//! ([`crate::volumetric`]: cube, `CHGCAR`, `LOCPOT`).
//!
//! The name decides where it is plain (extensions `.molden`, `.molf`, `.fchk`, `.fch`, `.wfn`,
//! `.wfx`, `.cube`, `.cub`, `.hess`, `.vasp`; the names of VASP, `POSCAR*`, `CONTCAR*`,
//! `OUTCAR*`, `CHGCAR*`, `CHG`, `AECCAR*`, `PARCHG*`, `LOCPOT*`; xtb's `hessian`); otherwise the
//! content (the marks of each format, checked in that order).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::error::{DescriptorError, Result};
use crate::programs::{self, Frame, ProgramOutput};
use crate::vasp;
use crate::volumetric::{self, VaspGrid, Volume};
use crate::wavefunction::{self, Wavefunction};

/// The kinds of files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Molden, fchk, wfn, wfx.
    Wavefunction,
    /// Gaussian output or xtb's g98.out.
    Gaussian,
    /// ORCA output.
    Orca,
    /// ORCA `.hess`.
    OrcaHess,
    /// xtb's `hessian`.
    XtbHessian,
    /// VASP `POSCAR` or `CONTCAR`.
    Poscar,
    /// VASP `OUTCAR`.
    Outcar,
    /// A cube file.
    Cube,
    /// VASP `CHGCAR` and the like.
    Chgcar,
    /// VASP `LOCPOT`.
    Locpot,
}

/// What a file holds.
#[derive(Debug, Clone, PartialEq)]
pub enum FileData {
    /// The frames of a wavefunction file.
    Wavefunction(Vec<Wavefunction>),
    /// The output of a program.
    Output(ProgramOutput),
    /// Values on a grid.
    Volume(Volume),
}

/// The kind of the file `name` (a path or a file name) with `text`, if one is known.
pub fn kind_of(name: &str, text: &str) -> Option<Kind> {
    let base = name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(name)
        .to_ascii_lowercase();
    let ext = base.rsplit_once('.').map_or("", |(_, e)| e);
    let starts = |p: &str| base.starts_with(p);
    match ext {
        "molden" | "molf" | "fchk" | "fch" | "wfn" | "wfx" => return Some(Kind::Wavefunction),
        "cube" | "cub" => return Some(Kind::Cube),
        "hess" => return Some(Kind::OrcaHess),
        "vasp" | "poscar" => return Some(Kind::Poscar),
        _ => {}
    }
    if starts("poscar") || starts("contcar") {
        return Some(Kind::Poscar);
    }
    if starts("outcar") {
        return Some(Kind::Outcar);
    }
    if starts("chgcar") || base == "chg" || starts("aeccar") || starts("parchg") {
        return Some(Kind::Chgcar);
    }
    if starts("locpot") {
        return Some(Kind::Locpot);
    }
    if base == "hessian" || programs::is_xtb_hessian(text) {
        return Some(Kind::XtbHessian);
    }
    if wavefunction::is_fchk(text)
        || crate::aim::is_wfx(text)
        || crate::aim::is_wfn(text)
        || wavefunction::head(text, 20_000)
            .to_ascii_lowercase()
            .contains("[molden format]")
    {
        return Some(Kind::Wavefunction);
    }
    if programs::is_orca_hess(text) {
        return Some(Kind::OrcaHess);
    }
    if programs::is_gaussian(text) {
        return Some(Kind::Gaussian);
    }
    if programs::is_orca(text) {
        return Some(Kind::Orca);
    }
    if vasp::is_outcar(text) {
        return Some(Kind::Outcar);
    }
    if volumetric::is_cube(text) {
        return Some(Kind::Cube);
    }
    None
}

/// The output of a POSCAR or CONTCAR.
fn poscar_output(text: &str) -> Result<ProgramOutput> {
    let (s, _) = vasp::read_poscar(text)?;
    Ok(ProgramOutput {
        program: "VASP (POSCAR)".into(),
        frames: vec![Frame {
            atomic_numbers: s.atomic_numbers,
            coords: s.coords,
            energy: None,
        }],
        cell: Some(s.cell),
        ..ProgramOutput::default()
    })
}

/// The output of an OUTCAR: its ionic steps, and the structure of its modes as a frame of its
/// own unless it is one of them.
fn outcar_output(text: &str) -> Result<ProgramOutput> {
    let o = vasp::read_outcar(text)?;
    let z = o.atomic_numbers.clone();
    let mut out = ProgramOutput {
        program: "VASP (OUTCAR)".into(),
        frames: o
            .frames
            .iter()
            .map(|x| Frame {
                atomic_numbers: z.clone(),
                coords: x.clone(),
                energy: None,
            })
            .collect(),
        cell: o.cell,
        notes: o.notes,
        ..ProgramOutput::default()
    };
    if let Some((x, modes)) = o.modes {
        let same = |a: &Vec<[f64; 3]>| {
            a.len() == x.len()
                && a.iter()
                    .zip(&x)
                    .all(|(p, q)| (0..3).all(|k| (p[k] - q[k]).abs() < 1e-4))
        };
        let frame = match o.frames.iter().position(same) {
            Some(f) => f,
            None => {
                out.frames.push(Frame {
                    atomic_numbers: z,
                    coords: x,
                    energy: None,
                });
                out.frames.len() - 1
            }
        };
        out.vibrations = Some((frame, modes));
    }
    Ok(out)
}

/// Read the file `name` with `text` (module documentation).
pub fn read_file(name: &str, text: &str) -> Result<FileData> {
    let kind = kind_of(name, text).ok_or_else(|| {
        DescriptorError::new(format!(
            "{name}: not a file of a known kind (Molden, fchk, wfn, wfx, Gaussian or ORCA output, \
             ORCA .hess, xtb g98.out or hessian, cube, VASP POSCAR, CONTCAR, OUTCAR, CHGCAR, \
             LOCPOT)"
        ))
    })?;
    Ok(match kind {
        Kind::Wavefunction => FileData::Wavefunction(wavefunction::read(text)?),
        Kind::Gaussian => FileData::Output(programs::read_gaussian(text)?),
        Kind::Orca => FileData::Output(programs::read_orca(text)?),
        Kind::OrcaHess => FileData::Output(programs::read_orca_hess(text)?),
        Kind::XtbHessian => FileData::Output(programs::read_xtb_hessian(text)?),
        Kind::Poscar => FileData::Output(poscar_output(text)?),
        Kind::Outcar => FileData::Output(outcar_output(text)?),
        Kind::Cube => FileData::Volume(volumetric::read_cube(text)?),
        Kind::Chgcar => FileData::Volume(volumetric::read_vasp_grid(text, VaspGrid::Charge)?),
        Kind::Locpot => FileData::Volume(volumetric::read_vasp_grid(text, VaspGrid::Potential)?),
    })
}

/// The atoms (atomic numbers, Angstrom) of the structure a file gives: the first frame of a
/// wavefunction, the last structure of an output, the atoms of a grid; and the cell (Angstrom)
/// of a periodic file. An error for a file without atoms (xtb's `hessian`).
pub fn atoms_of(data: &FileData) -> Result<(Vec<u8>, Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    let b = crate::elements::BOHR_TO_ANGSTROM;
    match data {
        FileData::Wavefunction(frames) => {
            let f = frames
                .first()
                .ok_or_else(|| DescriptorError::new("the file has no structure"))?;
            Ok((
                f.atomic_numbers.clone(),
                f.coords_bohr.iter().map(|p| p.map(|v| v * b)).collect(),
                None,
            ))
        }
        FileData::Output(o) => {
            let f = o.frames.last().ok_or_else(|| {
                DescriptorError::new(format!(
                    "{}: the file has no structure (load the structure first)",
                    o.program
                ))
            })?;
            Ok((f.atomic_numbers.clone(), f.coords.clone(), o.cell))
        }
        FileData::Volume(v) => Ok((
            v.atomic_numbers.clone(),
            v.coords_bohr.iter().map(|p| p.map(|x| x * b)).collect(),
            v.cell_bohr.map(|c| c.map(|a| a.map(|x| x * b))),
        )),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn kinds_by_name_and_by_content() {
        assert_eq!(kind_of("a/b/water.molden", ""), Some(Kind::Wavefunction));
        assert_eq!(kind_of("C:\\x\\CONTCAR", ""), Some(Kind::Poscar));
        assert_eq!(kind_of("CHGCAR.gz.txt", ""), Some(Kind::Chgcar));
        assert_eq!(kind_of("LOCPOT", ""), Some(Kind::Locpot));
        assert_eq!(kind_of("run.hess", ""), Some(Kind::OrcaHess));
        assert_eq!(kind_of("hessian", ""), Some(Kind::XtbHessian));
        assert_eq!(kind_of("density.cub", ""), Some(Kind::Cube));
        assert_eq!(
            kind_of("job.log", crate::programs::tests::GAUSSIAN),
            Some(Kind::Gaussian)
        );
        assert_eq!(
            kind_of("job.out", crate::programs::tests::ORCA),
            Some(Kind::Orca)
        );
        assert_eq!(kind_of("notes.txt", "hello\n"), None);
        assert!(read_file("notes.txt", "hello\n").is_err());
        let g = read_file("job.log", crate::programs::tests::GAUSSIAN).unwrap();
        let (z, x, cell) = atoms_of(&g).unwrap();
        assert_eq!(z, vec![8, 1, 1]);
        assert_eq!(x[1][1], 0.7572);
        assert!(cell.is_none());
        let h = read_file(
            "hessian",
            " $hessian\n 1 0 0 0 1 0 0 0 1\n 0 0 0 0 0 0 0 0 0\n",
        )
        .unwrap_err();
        assert!(h.to_string().contains("square matrix"));
    }
}
