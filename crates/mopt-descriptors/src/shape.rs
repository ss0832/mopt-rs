//! Descriptors of the shape and size of a molecule: the radius of gyration, the principal
//! moments of inertia, the asphericity and relative shape anisotropy of the gyration tensor
//! (D. N. Theodorou, U. W. Suter, Macromolecules 1985, 18, 1206-1214, DOI:
//! 10.1021/ma00148a028), and the van der Waals volume and the area of the solvent-accessible
//! surface of the union of atomic spheres by the point method of A. Shrake, J. A. Rupley
//! (J. Mol. Biol. 1973, 79, 351-371, DOI: 10.1016/0022-2836(73)90011-9): points spread evenly on
//! every sphere (a Fibonacci lattice), those inside no other sphere are on the surface. The
//! volume inside the van der Waals surface follows from the same points by the divergence
//! theorem, `V = (1/3) sum (r - c) . n dA` over the exposed points.
//!
//! The gyration tensor is `S = (1/M) sum m_i (r_i - c)(r_i - c)^T` about the centre of mass `c`
//! with eigenvalues `l1 <= l2 <= l3`: `R_g^2 = l1 + l2 + l3`, the asphericity
//! `b = l3 - (l1 + l2)/2` and `kappa^2 = 1 - 3 (l1 l2 + l2 l3 + l3 l1) / (l1 + l2 + l3)^2`
//! (0 for a sphere, 1 for a rod).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use core::f64::consts::PI;

use crate::error::{DescriptorError, Result};
use crate::geometry::symmetric3_eigenvalues;

/// The shape of a set of masses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    /// The centre of mass.
    pub centre: [f64; 3],
    /// The radius of gyration (the unit of the positions).
    pub radius_of_gyration: f64,
    /// The principal moments of inertia, ascending (mass times length^2).
    pub principal_moments: [f64; 3],
    /// The eigenvalues of the gyration tensor, ascending (length^2).
    pub gyration_eigenvalues: [f64; 3],
    /// The asphericity `b` (length^2).
    pub asphericity: f64,
    /// The relative shape anisotropy `kappa^2`.
    pub anisotropy: f64,
}

/// The shape of the masses `masses` at `positions`.
pub fn shape(positions: &[[f64; 3]], masses: &[f64]) -> Result<Shape> {
    if positions.is_empty() || positions.len() != masses.len() {
        return Err(DescriptorError::new(format!(
            "{} positions and {} masses",
            positions.len(),
            masses.len()
        )));
    }
    let total: f64 = masses.iter().sum();
    if total <= 0.0 || total.is_nan() {
        return Err(DescriptorError::new("the masses sum to no positive value"));
    }
    let mut c = [0.0; 3];
    for (p, m) in positions.iter().zip(masses) {
        for k in 0..3 {
            c[k] += m * p[k] / total;
        }
    }
    let mut s = [[0.0; 3]; 3];
    for (p, m) in positions.iter().zip(masses) {
        let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        for a in 0..3 {
            for b in 0..3 {
                s[a][b] += m * d[a] * d[b] / total;
            }
        }
    }
    let l = symmetric3_eigenvalues(s).map(|v| v.max(0.0));
    // The trace of the tensor itself (exact; the closed-form eigenvalues are not where two are
    // equal).
    let trace = s[0][0] + s[1][1] + s[2][2];
    // The inertia tensor is M (tr S - S): its eigenvalues M (tr S - l_k), ascending in reverse.
    let principal_moments = [
        total * (trace - l[2]),
        total * (trace - l[1]),
        total * (trace - l[0]),
    ];
    let anisotropy = if trace > 0.0 {
        1.0 - 3.0 * (l[0] * l[1] + l[1] * l[2] + l[2] * l[0]) / (trace * trace)
    } else {
        0.0
    };
    Ok(Shape {
        centre: c,
        radius_of_gyration: trace.sqrt(),
        principal_moments,
        gyration_eigenvalues: l,
        asphericity: l[2] - 0.5 * (l[0] + l[1]),
        anisotropy,
    })
}

/// `n` points spread evenly on the unit sphere (a Fibonacci lattice).
pub fn sphere_points(n: usize) -> Vec<[f64; 3]> {
    let golden = PI * (3.0 - 5f64.sqrt());
    (0..n)
        .map(|k| {
            let z = 1.0 - 2.0 * (k as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let t = golden * k as f64;
            [r * libm::cos(t), r * libm::sin(t), z]
        })
        .collect()
}

/// The exposed area of the union of the spheres (`radii` plus `probe`) at `positions`, and the
/// volume inside it, with `points` points per sphere; the area of every atom as well.
pub fn surface_and_volume(
    positions: &[[f64; 3]],
    radii: &[f64],
    probe: f64,
    points: usize,
) -> Result<(f64, f64, Vec<f64>)> {
    if positions.len() != radii.len() {
        return Err(DescriptorError::new(format!(
            "{} positions and {} radii",
            positions.len(),
            radii.len()
        )));
    }
    if radii.iter().any(|r| r.is_nan() || *r <= 0.0) || probe < 0.0 || points == 0 {
        return Err(DescriptorError::new(
            "the radii must be positive, the probe zero or more, and the points some",
        ));
    }
    let unit = sphere_points(points);
    let big: Vec<f64> = radii.iter().map(|r| r + probe).collect();
    let n = positions.len();
    // Neighbours whose spheres overlap.
    let near: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            (0..n)
                .filter(|&j| {
                    j != i && {
                        let d: f64 = (0..3)
                            .map(|k| (positions[i][k] - positions[j][k]).powi(2))
                            .sum::<f64>()
                            .sqrt();
                        d < big[i] + big[j]
                    }
                })
                .collect()
        })
        .collect();
    let mut total = 0.0;
    let mut volume = 0.0;
    let mut per_atom = vec![0.0; n];
    for i in 0..n {
        let area = 4.0 * PI * big[i] * big[i] / points as f64;
        for u in &unit {
            let p = [
                positions[i][0] + big[i] * u[0],
                positions[i][1] + big[i] * u[1],
                positions[i][2] + big[i] * u[2],
            ];
            let buried = near[i].iter().any(|&j| {
                let d2: f64 = (0..3).map(|k| (p[k] - positions[j][k]).powi(2)).sum();
                d2 < big[j] * big[j]
            });
            if !buried {
                per_atom[i] += area;
                volume += (p[0] * u[0] + p[1] * u[1] + p[2] * u[2]) * area / 3.0;
            }
        }
        total += per_atom[i];
    }
    Ok((total, volume, per_atom))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn shapes_of_a_rod_and_a_cube() {
        // Two equal masses: a rod, kappa^2 = 1, I = (0, m d^2/2, m d^2/2) for d = 2.
        let s = shape(&[[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], &[2.0, 2.0]).unwrap();
        // The closed-form eigenvalues lose digits where two are equal.
        assert!((s.anisotropy - 1.0).abs() < 1e-7);
        assert!(s.principal_moments[0].abs() < 1e-7);
        assert!((s.principal_moments[2] - 4.0).abs() < 1e-7);
        assert!((s.radius_of_gyration - 1.0).abs() < 1e-12);
        assert!((s.asphericity - 1.0).abs() < 1e-7);
        // The corners of a cube: a sphere for the gyration tensor.
        let mut cube = Vec::new();
        for k in 0..8 {
            cube.push([
                f64::from(k & 1) - 0.5,
                f64::from((k >> 1) & 1) - 0.5,
                f64::from((k >> 2) & 1) - 0.5,
            ]);
        }
        let s = shape(&cube, &[1.0; 8]).unwrap();
        assert!(s.anisotropy.abs() < 1e-7 && s.asphericity.abs() < 1e-7);
        assert!((s.radius_of_gyration - 0.75f64.sqrt()).abs() < 1e-12);
        assert!(shape(&[], &[]).is_err());
    }

    #[test]
    fn area_and_volume_of_spheres() {
        // One sphere: 4 pi r^2, 4/3 pi r^3.
        let (a, v, per) = surface_and_volume(&[[0.3, 0.1, -0.2]], &[1.5], 0.0, 2000).unwrap();
        assert!((a - 4.0 * PI * 2.25).abs() < 1e-9);
        assert!((v / (4.0 / 3.0 * PI * 3.375) - 1.0).abs() < 1e-3, "{v}");
        assert_eq!(per.len(), 1);
        // Two spheres of radius 1 at distance 1: the lens volume removed once.
        let (a2, v2, _) =
            surface_and_volume(&[[0.0; 3], [1.0, 0.0, 0.0]], &[1.0, 1.0], 0.0, 20000).unwrap();
        // Each cap of height 1/2 has the area 2 pi r h = pi and the volume pi h^2 (3r - h)/3.
        let cap_v = PI * 0.25 * (3.0 - 0.5) / 3.0;
        let exact_v = 2.0 * (4.0 / 3.0 * PI) - 2.0 * cap_v;
        assert!((a2 - (2.0 * 4.0 * PI - 2.0 * PI)).abs() < 2e-3 * a2, "{a2}");
        assert!((v2 / exact_v - 1.0).abs() < 2e-3, "{v2} {exact_v}");
        // A probe grows the radii.
        let (ap, _, _) = surface_and_volume(&[[0.0; 3]], &[1.0], 0.5, 500).unwrap();
        assert!((ap - 4.0 * PI * 2.25).abs() < 1e-9);
    }
}
