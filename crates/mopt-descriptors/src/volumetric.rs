//! Values on grids read from files, and their isosurfaces without a basis: Gaussian cube files
//! and the `CHGCAR` and `LOCPOT` files of VASP.
//!
//! - Cube (the description of the format in the documentation of Gaussian's `cubegen`): two
//!   comment lines; the number of atoms (negative: a line of orbital numbers follows the atoms)
//!   and the origin, with an optional fifth number, the values per point; for each of the three
//!   axes the number of points and the step vector (a negative number of points: Angstrom,
//!   otherwise Bohr); per atom its atomic number, its charge and its position; the values with
//!   the third axis running fastest and, at every point, the values of the orbitals (or of the
//!   values per point) one after the other.
//! - `CHGCAR`, `LOCPOT` (the VASP manual): the head of a POSCAR ([`crate::vasp::read_poscar`]),
//!   a blank line, the numbers of points `NGX NGY NGZ`, the values with x running fastest; a
//!   spin-polarized file has a second set after the first (after its augmentation occupancies),
//!   announced by the same three numbers. The values of a CHGCAR are the density times the
//!   volume of the cell: they are divided by the volume (electrons per cubic Angstrom); those of
//!   a LOCPOT are a potential in eV. The point `(i, j, k)` is at the fractional position
//!   `(i/NGX, j/NGY, k/NGZ)`; the grid is closed over the cell by repeating the first layer of
//!   every axis at its far side.
//!
//! [`Volume::surface`] finds the isosurface on the grid of steps (marching tetrahedra of
//! [`crate::isosurface`]) and maps the corners through the step vectors, so oblique cells work
//! as well as rectangular boxes.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::elements::BOHR_TO_ANGSTROM;
use crate::error::{DescriptorError, Result};
use crate::field::Grid;
use crate::isosurface::{surface, Mesh};
use crate::vasp::{cell_volume, read_poscar};
use crate::wavefunction::number;

/// Values on a grid with its atoms.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Volume {
    /// The title (comment lines).
    pub title: String,
    /// The program or format (`cube`, `CHGCAR`, `LOCPOT`).
    pub format: String,
    /// Atomic numbers.
    pub atomic_numbers: Vec<u8>,
    /// Positions (Bohr).
    pub coords_bohr: Vec<[f64; 3]>,
    /// The cell of a periodic file (Bohr).
    pub cell_bohr: Option<[[f64; 3]; 3]>,
    /// The first point (Bohr).
    pub origin: [f64; 3],
    /// The step along each axis (Bohr).
    pub axes: [[f64; 3]; 3],
    /// The numbers of points along the three axes.
    pub dims: [usize; 3],
    /// The sets of values (name, values with the first axis fastest: the index of `(i, j, k)` is
    /// `i + n1 (j + n2 k)`).
    pub sets: Vec<(String, Vec<f64>)>,
    /// The unit of the values.
    pub unit: String,
}

impl Volume {
    /// The number of points.
    pub fn len(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Whether there are no points.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The isosurface of set `set` at `level` (inside above it, or below it), in Bohr, at most
    /// `max_triangles` triangles.
    pub fn surface(
        &self,
        set: usize,
        level: f64,
        above: bool,
        max_triangles: usize,
    ) -> Result<Mesh> {
        let values = &self
            .sets
            .get(set)
            .ok_or_else(|| DescriptorError::new(format!("no set of values {}", set + 1)))?
            .1;
        surface_on_axes(
            self.origin,
            self.axes,
            self.dims,
            values,
            level,
            above,
            max_triangles,
        )
    }
}

/// The isosurface of `values` on the grid of `origin`, step vectors `axes` and `dims` points
/// (first axis fastest), its corners in the units of `origin` and `axes`.
pub fn surface_on_axes(
    origin: [f64; 3],
    axes: [[f64; 3]; 3],
    dims: [usize; 3],
    values: &[f64],
    level: f64,
    above: bool,
    max_triangles: usize,
) -> Result<Mesh> {
    let steps = Grid {
        origin: [0.0; 3],
        spacing: 1.0,
        dims,
    };
    let mut mesh = surface(&steps, values, level, above, None, max_triangles)?;
    for t in &mut mesh.triangles {
        for p in t.iter_mut() {
            let u = *p;
            *p = core::array::from_fn(|k| {
                origin[k] + u[0] * axes[0][k] + u[1] * axes[1][k] + u[2] * axes[2][k]
            });
        }
    }
    Ok(mesh)
}

/// Whether `text` looks like a cube file (the third line has a count and an origin, the next
/// three a count and a vector each).
pub fn is_cube(text: &str) -> bool {
    let lines: Vec<&str> = text.lines().take(6).collect();
    if lines.len() < 6 {
        return false;
    }
    let ints = |l: &str, n: usize| {
        let f: Vec<&str> = l.split_whitespace().collect();
        f.len() >= n
            && f[0].parse::<i64>().is_ok()
            && f[1..n].iter().all(|t| t.parse::<f64>().is_ok())
    };
    ints(lines[2], 4) && ints(lines[3], 4) && ints(lines[4], 4) && ints(lines[5], 4)
}

/// Read a cube text (module documentation).
pub fn read_cube(text: &str) -> Result<Volume> {
    let lines: Vec<&str> = text.lines().collect();
    let line = |k: usize| -> Result<&str> {
        lines
            .get(k)
            .copied()
            .ok_or_else(|| DescriptorError::new("cube: the file is cut short"))
    };
    let head: Vec<f64> = line(2)?
        .split_whitespace()
        .map(number)
        .collect::<Result<_>>()?;
    if head.len() < 4 {
        return Err(DescriptorError::new(
            "cube: the third line is not a count and an origin",
        ));
    }
    let natoms = head[0].round() as i64;
    let per_point_given = head.get(4).map_or(1, |v| v.round().max(1.0) as usize);
    let mut dims = [0usize; 3];
    let mut axes = [[0.0; 3]; 3];
    let mut angstrom = false;
    for a in 0..3 {
        let v: Vec<f64> = line(3 + a)?
            .split_whitespace()
            .map(number)
            .collect::<Result<_>>()?;
        if v.len() < 4 {
            return Err(DescriptorError::new(
                "cube: an axis is not a count and a vector",
            ));
        }
        let n = v[0].round() as i64;
        if a == 0 {
            angstrom = n < 0;
        }
        dims[a] = n.unsigned_abs() as usize;
        axes[a] = [v[1], v[2], v[3]];
    }
    let scale = if angstrom {
        1.0 / BOHR_TO_ANGSTROM
    } else {
        1.0
    };
    let mut vol = Volume {
        title: format!("{}\n{}", line(0)?.trim(), line(1)?.trim())
            .trim()
            .to_string(),
        format: "cube".into(),
        origin: [head[1] * scale, head[2] * scale, head[3] * scale],
        axes: axes.map(|v| v.map(|x| x * scale)),
        dims,
        unit: "a.u.".into(),
        ..Volume::default()
    };
    let mut k = 6;
    for _ in 0..natoms.unsigned_abs() {
        let v: Vec<f64> = line(k)?
            .split_whitespace()
            .map(number)
            .collect::<Result<_>>()?;
        k += 1;
        if v.len() < 5 {
            return Err(DescriptorError::new("cube: an atom is not five numbers"));
        }
        let z = v[0].round();
        if !(0.0..=118.0).contains(&z) {
            return Err(DescriptorError::new("cube: an atomic number out of range"));
        }
        vol.atomic_numbers.push(z as u8);
        vol.coords_bohr
            .push([v[2] * scale, v[3] * scale, v[4] * scale]);
    }
    let mut names: Vec<String> = Vec::new();
    if natoms < 0 {
        let mut ids: Vec<f64> = Vec::new();
        let mut count = None;
        while count.is_none_or(|c: usize| ids.len() <= c) {
            let v: Vec<f64> = line(k)?
                .split_whitespace()
                .map(number)
                .collect::<Result<_>>()?;
            k += 1;
            ids.extend(v);
            if count.is_none() {
                count = ids.first().map(|c| c.round().max(0.0) as usize);
            }
        }
        names = ids[1..]
            .iter()
            .map(|v| format!("orbital {}", v.round()))
            .collect();
    }
    let per_point = if natoms < 0 {
        names.len().max(1)
    } else {
        per_point_given
    };
    if names.is_empty() {
        names = if per_point == 1 {
            vec!["values".to_string()]
        } else {
            (1..=per_point).map(|v| format!("values {v}")).collect()
        };
    }
    let n = dims[0] * dims[1] * dims[2];
    let mut raw = Vec::with_capacity(n * per_point);
    for l in &lines[k..] {
        for t in l.split_whitespace() {
            raw.push(number(t)?);
        }
        if raw.len() >= n * per_point {
            break;
        }
    }
    if raw.len() < n * per_point {
        return Err(DescriptorError::new(format!(
            "cube: {} values for {n} points of {per_point} values",
            raw.len()
        )));
    }
    let [n1, n2, n3] = dims;
    for (s, name) in names.into_iter().enumerate() {
        let mut v = vec![0.0; n];
        for i in 0..n1 {
            for j in 0..n2 {
                for l in 0..n3 {
                    let file = ((i * n2 + j) * n3 + l) * per_point + s;
                    v[i + n1 * (j + n2 * l)] = raw[file];
                }
            }
        }
        vol.sets.push((name, v));
    }
    Ok(vol)
}

/// What the values of a VASP grid are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaspGrid {
    /// A `CHGCAR` (or `CHG`): the density times the volume of the cell.
    Charge,
    /// A `LOCPOT`: a potential (eV).
    Potential,
}

/// Read a CHGCAR or LOCPOT text (module documentation).
pub fn read_vasp_grid(text: &str, kind: VaspGrid) -> Result<Volume> {
    let (s, used) = read_poscar(text)?;
    let lines: Vec<&str> = text.lines().collect();
    let mut k = used;
    while lines.get(k).is_some_and(|l| l.trim().is_empty()) {
        k += 1;
    }
    let dims_line = lines
        .get(k)
        .copied()
        .ok_or_else(|| DescriptorError::new("VASP grid: no numbers of points"))?;
    let d: Vec<usize> = dims_line
        .split_whitespace()
        .map(|t| t.parse().ok())
        .collect::<Option<_>>()
        .filter(|v: &Vec<usize>| v.len() == 3 && v.iter().all(|x| *x > 0))
        .ok_or_else(|| {
            DescriptorError::new(format!("VASP grid: '{dims_line}' is not NGX NGY NGZ"))
        })?;
    let (nx, ny, nz) = (d[0], d[1], d[2]);
    let n = nx * ny * nz;
    let volume = cell_volume(&s.cell);
    let mut sets = Vec::new();
    k += 1;
    loop {
        let mut v = Vec::with_capacity(n);
        while v.len() < n && k < lines.len() {
            for t in lines[k].split_whitespace() {
                v.push(number(t)?);
            }
            k += 1;
        }
        if v.len() < n {
            return Err(DescriptorError::new(format!(
                "VASP grid: {} of {n} values",
                v.len()
            )));
        }
        v.truncate(n);
        if kind == VaspGrid::Charge {
            for x in &mut v {
                *x /= volume;
            }
        }
        let name = match (kind, sets.len()) {
            (VaspGrid::Charge, 0) => "density (total)",
            (VaspGrid::Charge, _) => "magnetization density",
            (VaspGrid::Potential, 0) => "potential",
            (VaspGrid::Potential, _) => "potential (second spin)",
        };
        sets.push((name.to_string(), v));
        // A second set is announced by the same numbers of points.
        match lines[k..].iter().position(|l| l.trim() == dims_line.trim()) {
            Some(p) if sets.len() < 2 => k += p + 1,
            _ => break,
        }
    }
    // Closed over the cell: the first layer of every axis again at the far side.
    let closed: Vec<(String, Vec<f64>)> = sets
        .into_iter()
        .map(|(name, v)| {
            let mut w = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
            for kk in 0..=nz {
                for j in 0..=ny {
                    for i in 0..=nx {
                        w.push(v[(i % nx) + nx * ((j % ny) + ny * (kk % nz))]);
                    }
                }
            }
            (name, w)
        })
        .collect();
    let b = 1.0 / BOHR_TO_ANGSTROM;
    let cell_bohr = s.cell.map(|a| a.map(|x| x * b));
    Ok(Volume {
        title: s.comment.clone(),
        format: match kind {
            VaspGrid::Charge => "CHGCAR".into(),
            VaspGrid::Potential => "LOCPOT".into(),
        },
        atomic_numbers: s.atomic_numbers.clone(),
        coords_bohr: s.coords.iter().map(|p| p.map(|x| x * b)).collect(),
        cell_bohr: Some(cell_bohr),
        origin: [0.0; 3],
        axes: [
            cell_bohr[0].map(|x| x / nx as f64),
            cell_bohr[1].map(|x| x / ny as f64),
            cell_bohr[2].map(|x| x / nz as f64),
        ],
        dims: [nx + 1, ny + 1, nz + 1],
        sets: closed,
        unit: match kind {
            VaspGrid::Charge => "e/Angstrom^3".into(),
            VaspGrid::Potential => "eV".into(),
        },
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A synthetic cube of a Gaussian at the origin on an oblique grid (Angstrom), with two
    /// "orbitals" per point (the second the negative of the first): the surface of the first
    /// at `0.5` is a closed shape around the origin, and both sets are put in x-fastest order.
    fn cube(n: usize, angstrom: bool) -> String {
        let h = 0.3;
        let o = -h * (n - 1) as f64 / 2.0;
        let sign = if angstrom { -1i64 } else { 1 };
        let mut t = format!(
            "test cube\nsecond line\n{:5} {o:12.6} {o:12.6} {o:12.6}\n",
            -1
        );
        t.push_str(&format!("{:5} {h:12.6} 0.0 0.0\n", sign * n as i64));
        t.push_str(&format!("{:5} 0.0 {h:12.6} 0.0\n", sign * n as i64));
        t.push_str(&format!("{:5} 0.0 0.0 {h:12.6}\n", sign * n as i64));
        t.push_str("    1   1.000000    0.000000    0.000000    0.000000\n");
        t.push_str("    2    7    8\n");
        let mut count = 0;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let p = [o + h * i as f64, o + h * j as f64, o + h * k as f64];
                    let r2: f64 = p.iter().map(|x| x * x).sum();
                    let v = (-r2).exp() + 0.01 * p[0];
                    t.push_str(&format!(" {v:12.5E} {:12.5E}", -v));
                    count += 1;
                    if count % 3 == 0 {
                        t.push('\n');
                    }
                }
            }
        }
        t.push('\n');
        t
    }

    #[test]
    fn cube_files_in_both_units_and_their_surfaces() {
        for angstrom in [false, true] {
            let text = cube(15, angstrom);
            assert!(is_cube(&text));
            let v = read_cube(&text).unwrap();
            assert_eq!(v.dims, [15, 15, 15]);
            assert_eq!(v.sets.len(), 2);
            assert_eq!(v.sets[0].0, "orbital 7");
            let f = if angstrom {
                1.0 / BOHR_TO_ANGSTROM
            } else {
                1.0
            };
            assert!((v.axes[0][0] - 0.3 * f).abs() < 1e-12);
            // x fastest: the value at (i, j, k) = (10, 7, 7) is that of x = 0.9 (units of the
            // file), with the slope in x.
            let at = 10 + 15 * (7 + 15 * 7);
            let expect = (-(0.9f64 * 0.9)).exp() + 0.009;
            assert!(
                (v.sets[0].1[at] - expect).abs() < 1e-4,
                "{}",
                v.sets[0].1[at]
            );
            assert_eq!(v.sets[1].1[at], -v.sets[0].1[at]);
            let mesh = v.surface(0, 0.5, true, 100_000).unwrap();
            assert!(mesh.triangles.len() > 50);
            // The surface of exp(-r^2) = 0.5 lies at r = 0.83 (units of the file).
            for t in &mesh.triangles {
                for p in t {
                    let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() / f;
                    assert!((r - 0.8326).abs() < 0.08, "{r}");
                }
            }
        }
        assert!(!is_cube("3\nwater\nO 0 0 0\n"));
    }

    #[test]
    fn chgcar_and_locpot_close_the_cell() {
        let mut t =
            String::from("box\n1.0\n2.0 0 0\n0 2.0 0\n0 0 2.0\nH\n1\nDirect\n0 0 0\n\n 2 2 2\n");
        t.push_str(" 8.0 16.0 8.0 16.0 8.0 16.0 8.0 16.0\n");
        t.push_str("augmentation occupancies 1 1\n 0.1\n 2 2 2\n");
        t.push_str(" 1 1 1 1 1 1 1 1\n");
        let c = read_vasp_grid(&t, VaspGrid::Charge).unwrap();
        assert_eq!(c.dims, [3, 3, 3]);
        assert_eq!(c.sets.len(), 2);
        // Divided by the volume of 8 A^3; x fastest; the far layer repeats the first.
        assert_eq!(c.sets[0].1[0], 1.0);
        assert_eq!(c.sets[0].1[1], 2.0);
        assert_eq!(c.sets[0].1[2], 1.0);
        assert_eq!(c.sets[1].0, "magnetization density");
        let b = 1.0 / BOHR_TO_ANGSTROM;
        assert!((c.axes[0][0] - b).abs() < 1e-12);
        let p = read_vasp_grid(&t, VaspGrid::Potential).unwrap();
        assert_eq!(p.sets[0].1[1], 16.0);
        assert_eq!(p.unit, "eV");
    }
}
