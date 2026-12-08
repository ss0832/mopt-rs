//! Isosurfaces of a field on a regular grid ([`crate::field::Grid`]) by marching tetrahedra:
//! every cube of eight neighbouring points is cut into six tetrahedra about its diagonal from
//! `(0, 0, 0)` to `(1, 1, 1)` (the cuts of neighbouring cubes meet on their faces, so the surface
//! is closed where the field is inside the grid), and in every tetrahedron the surface is the
//! triangle or the two triangles through the points of its edges where the field, linearly
//! interpolated, takes the value of the surface (A. Doi, A. Koide, IEICE Trans. 1991, E74,
//! 214-224; the cubes of W. E. Lorensen, H. E. Cline, Comput. Graph. 1987, 21(4), 163-169,
//! without their table of cases). The triangles turn their front (the order of their corners,
//! counter-clockwise seen from outside) away from the inside: the points where the field is
//! above the value (`above`) or below it.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::error::{DescriptorError, Result};
use crate::field::Grid;

/// The corners of a cube (offsets along x, y, z).
const CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
];

/// The six tetrahedra about the diagonal 0-6.
const TETRAHEDRA: [[usize; 4]; 6] = [
    [0, 6, 1, 2],
    [0, 6, 2, 3],
    [0, 6, 3, 7],
    [0, 6, 7, 4],
    [0, 6, 4, 5],
    [0, 6, 5, 1],
];

/// The triangles of a surface, with a second field interpolated at their corners.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mesh {
    /// The corners of every triangle (the units of the grid).
    pub triangles: Vec<[[f64; 3]; 3]>,
    /// The second field at the corners of every triangle (empty without one).
    pub colours: Vec<[f64; 3]>,
}

impl Mesh {
    /// The area of the surface.
    pub fn area(&self) -> f64 {
        self.triangles
            .iter()
            .map(|t| 0.5 * norm(cross(sub(t[1], t[0]), sub(t[2], t[0]))))
            .sum()
    }

    /// The volume inside the surface (by the divergence theorem; a closed surface).
    pub fn volume(&self) -> f64 {
        self.triangles
            .iter()
            .map(|t| dot(t[0], cross(t[1], t[2])) / 6.0)
            .sum()
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// The surface where `values` (on `grid`, index order of [`Grid::index`]) equal `level`; the
/// inside is where they are above it (`above`) or below it. `colours` (on the same grid) are
/// interpolated at the corners of the triangles. At most `max_triangles` triangles: more is an
/// error (choose another value or a coarser grid).
pub fn surface(
    grid: &Grid,
    values: &[f64],
    level: f64,
    above: bool,
    colours: Option<&[f64]>,
    max_triangles: usize,
) -> Result<Mesh> {
    if values.len() != grid.len() || colours.is_some_and(|c| c.len() != grid.len()) {
        return Err(DescriptorError::new(format!(
            "{} values (and {} colours) on a grid of {} points",
            values.len(),
            colours.map_or(0, <[f64]>::len),
            grid.len()
        )));
    }
    let mut mesh = Mesh::default();
    let [nx, ny, nz] = grid.dims;
    if nx < 2 || ny < 2 || nz < 2 {
        return Ok(mesh);
    }
    let inside = |v: f64| if above { v > level } else { v < level };
    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let idx: [usize; 8] = core::array::from_fn(|c| {
                    grid.index(i + CORNERS[c][0], j + CORNERS[c][1], k + CORNERS[c][2])
                });
                let v: [f64; 8] = core::array::from_fn(|c| values[idx[c]]);
                let ins: [bool; 8] = core::array::from_fn(|c| inside(v[c]));
                if ins.iter().all(|&b| b) || ins.iter().all(|&b| !b) {
                    continue;
                }
                let pos: [[f64; 3]; 8] = core::array::from_fn(|c| {
                    grid.point(i + CORNERS[c][0], j + CORNERS[c][1], k + CORNERS[c][2])
                });
                let col: [f64; 8] = core::array::from_fn(|c| colours.map_or(0.0, |f| f[idx[c]]));
                for t in &TETRAHEDRA {
                    tetrahedron(t, &v, &ins, &pos, &col, level, colours.is_some(), &mut mesh);
                }
                if mesh.triangles.len() > max_triangles {
                    return Err(DescriptorError::new(format!(
                        "the surface has more than {max_triangles} triangles"
                    )));
                }
            }
        }
    }
    Ok(mesh)
}

/// The triangles of one tetrahedron (corners `t` of the cube).
#[allow(clippy::too_many_arguments)]
fn tetrahedron(
    t: &[usize; 4],
    v: &[f64; 8],
    ins: &[bool; 8],
    pos: &[[f64; 3]; 8],
    col: &[f64; 8],
    level: f64,
    coloured: bool,
    mesh: &mut Mesh,
) {
    let inner: Vec<usize> = t.iter().copied().filter(|&c| ins[c]).collect();
    let outer: Vec<usize> = t.iter().copied().filter(|&c| !ins[c]).collect();
    if inner.is_empty() || outer.is_empty() {
        return;
    }
    // The point of the edge a-b where the interpolated field takes the value of the surface.
    let cut = |a: usize, b: usize| -> ([f64; 3], f64) {
        let d = v[b] - v[a];
        let s = if d.abs() > 1e-300 {
            ((level - v[a]) / d).clamp(0.0, 1.0)
        } else {
            0.5
        };
        (
            core::array::from_fn(|k| pos[a][k] + s * (pos[b][k] - pos[a][k])),
            col[a] + s * (col[b] - col[a]),
        )
    };
    // A direction from the inside to the outside of this tetrahedron.
    let centre = |list: &[usize]| -> [f64; 3] {
        let mut c = [0.0; 3];
        for &x in list {
            for k in 0..3 {
                c[k] += pos[x][k] / list.len() as f64;
            }
        }
        c
    };
    let outward = sub(centre(&outer), centre(&inner));
    let mut emit = |p: [([f64; 3], f64); 3]| {
        let n = cross(sub(p[1].0, p[0].0), sub(p[2].0, p[0].0));
        let (a, b, c) = if dot(n, outward) < 0.0 {
            (p[0], p[2], p[1])
        } else {
            (p[0], p[1], p[2])
        };
        mesh.triangles.push([a.0, b.0, c.0]);
        if coloured {
            mesh.colours.push([a.1, b.1, c.1]);
        }
    };
    match (inner.len(), outer.len()) {
        (1, 3) => {
            let a = inner[0];
            emit([cut(a, outer[0]), cut(a, outer[1]), cut(a, outer[2])]);
        }
        (3, 1) => {
            let b = outer[0];
            emit([cut(inner[0], b), cut(inner[1], b), cut(inner[2], b)]);
        }
        _ => {
            // Two inside, two outside: the quadrilateral of the four cut edges.
            let (a0, a1, b0, b1) = (inner[0], inner[1], outer[0], outer[1]);
            let q = [cut(a0, b0), cut(a0, b1), cut(a1, b1), cut(a1, b0)];
            emit([q[0], q[1], q[2]]);
            emit([q[0], q[2], q[3]]);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sphere_grid(h: f64) -> (Grid, Vec<f64>) {
        let grid = Grid::around(&[[0.1, -0.05, 0.02]], 2.0, h, 10_000_000).unwrap();
        let mut values = vec![0.0; grid.len()];
        for k in 0..grid.dims[2] {
            for j in 0..grid.dims[1] {
                for i in 0..grid.dims[0] {
                    let p = grid.point(i, j, k);
                    values[grid.index(i, j, k)] = dot(p, p).sqrt();
                }
            }
        }
        (grid, values)
    }

    /// The sphere `|r| = 1`: its area and volume within a few tenths of a percent, the surface
    /// closed (every edge in two triangles) and turned outwards (a positive volume).
    #[test]
    fn a_sphere_is_closed_and_has_its_area_and_volume() {
        let (grid, values) = sphere_grid(0.05);
        let mesh = surface(&grid, &values, 1.0, false, Some(&values), 10_000_000).unwrap();
        let pi = core::f64::consts::PI;
        let area = mesh.area();
        let volume = mesh.volume();
        assert!((area / (4.0 * pi) - 1.0).abs() < 5e-3, "{area}");
        assert!((volume / (4.0 * pi / 3.0) - 1.0).abs() < 5e-3, "{volume}");
        // The colour (here the field itself) is the value of the surface at every corner.
        assert!(mesh
            .colours
            .iter()
            .flatten()
            .all(|c| (c - 1.0).abs() < 1e-12));
        // Closed: the edges (corners rounded to the grid) pair up.
        let key = |p: [f64; 3]| p.map(|x| (x * 1e6).round() as i64);
        let mut edges = std::collections::BTreeMap::new();
        for t in &mesh.triangles {
            for e in 0..3 {
                let (a, b) = (key(t[e]), key(t[(e + 1) % 3]));
                if a == b {
                    continue;
                }
                let k = if a < b { (a, b) } else { (b, a) };
                *edges.entry(k).or_insert(0) += 1;
            }
        }
        let open = edges.values().filter(|&&n| n % 2 != 0).count();
        assert_eq!(open, 0);
        // Inside as "above" of the negated field: the same surface.
        let negated: Vec<f64> = values.iter().map(|v| -v).collect();
        let other = surface(&grid, &negated, -1.0, true, None, 10_000_000).unwrap();
        assert_eq!(other.triangles.len(), mesh.triangles.len());
        assert!((other.volume() - volume).abs() < 1e-9);
        assert!(other.colours.is_empty());
    }

    #[test]
    fn limits_and_wrong_sizes() {
        let (grid, values) = sphere_grid(0.2);
        assert!(surface(&grid, &values, 1.0, false, None, 10).is_err());
        assert!(surface(&grid, &values[1..], 1.0, false, None, 10).is_err());
        // A value outside the field: no triangles.
        let none = surface(&grid, &values, 100.0, true, None, 10).unwrap();
        assert!(none.triangles.is_empty());
    }
}
