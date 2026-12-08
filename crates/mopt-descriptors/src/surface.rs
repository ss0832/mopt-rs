//! The solvent-accessible area of each face of a ring (a pi plane), smooth in the coordinates.
//!
//! The solvent-accessible surface of A. Shrake and J. A. Rupley (J. Mol. Biol. 1973, 79, 351-371,
//! DOI: 10.1016/0022-2836(73)90011-9): every atom carries a sphere of its van der Waals radius
//! plus the radius of the solvent probe, `R_i = r_i + r_probe`, with points on it; the area of
//! the atom is `4 pi R_i^2` times the fraction of its points that lie in no other sphere. Here
//! the points are `n` points of a golden spiral ([`crate::real::sphere_points`]) placed in the
//! frame of the ring (normal and first atom), so that the areas turn with the molecule; the
//! burial of a point `p` by atom `j` is the smooth step `1 - s((|p - r_j| - R_j) / w)` with the
//! logistic `s` of width `w` ([`crate::smooth::logistic`]), and the face is chosen by the step
//! `s(h / w_face)` of the height `h = n . (p - c)` of the point over the mean plane of the ring
//! (`up`: the side the normal points to, [`crate::geometry::ring_frame`]; `down`: the other
//! side). The two faces add up to the solvent-accessible area of the ring atoms. As `w` and
//! `w_face` tend to zero the areas tend to those of Shrake and Rupley with the same points (tested).
//! Pairs farther apart than `R_i + R_j + 20 w` are skipped (their factor differs from one by
//! less than `exp(-20)`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use core::f64::consts::PI;

use crate::error::{DescriptorError, Result};
use crate::geometry::ring_frame;
use crate::real::{dot, frame_about, in_frame, norm, sphere_points, sub, values, Real, V3};
use crate::smooth::logistic;

/// The settings of the surface (lengths in Bohr).
#[derive(Debug, Clone, Copy)]
pub struct SurfaceSettings {
    /// The radius of the solvent probe.
    pub probe: f64,
    /// The width of the step of burial.
    pub width: f64,
    /// The width of the step between the faces.
    pub face_width: f64,
    /// Points per atom.
    pub points: usize,
}

/// The areas (Bohr^2) of the two faces of a ring.
#[derive(Debug, Clone, Copy)]
pub struct FaceAreas<R> {
    /// The side the normal of the ring points to.
    pub up: R,
    /// The other side.
    pub down: R,
}

/// The solvent-accessible areas of the faces of the ring `ring` (indices into `positions`)
/// among all atoms `positions` with van der Waals radii `radii` (Bohr).
pub fn face_areas<R: Real>(
    ring: &[usize],
    positions: &[V3<R>],
    radii: &[f64],
    s: &SurfaceSettings,
) -> Result<FaceAreas<R>> {
    if radii.len() != positions.len() || ring.iter().any(|&i| i >= positions.len()) {
        return Err(DescriptorError::new(
            "face areas: the ring atoms, positions and radii do not match",
        ));
    }
    if s.points == 0 || s.probe.is_nan() || s.probe < 0.0 {
        return Err(DescriptorError::new(
            "face areas: needs points and a probe radius",
        ));
    }
    let atoms: Vec<V3<R>> = ring.iter().map(|&i| positions[i]).collect();
    let f = ring_frame(&atoms)?;
    let frame = frame_about(f.normal, &[sub(atoms[0], f.centroid)]);
    let grid = sphere_points(s.points);
    let big: Vec<f64> = radii.iter().map(|r| r + s.probe).collect();
    let value_of: Vec<[f64; 3]> = positions.iter().map(|p| values(*p)).collect();
    let mut up = R::zero();
    let mut down = R::zero();
    for &i in ring {
        let ri = big[i];
        let near: Vec<usize> = (0..positions.len())
            .filter(|&j| {
                j != i && {
                    let d = value_of[i]
                        .iter()
                        .zip(&value_of[j])
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>()
                        .sqrt();
                    d < ri + big[j] + 20.0 * s.width
                }
            })
            .collect();
        let weight = R::from_f64(4.0 * PI * ri * ri / s.points as f64);
        let mut sum_up = R::zero();
        let mut sum_down = R::zero();
        for g in &grid {
            let p = in_frame(positions[i], &frame, [g[0] * ri, g[1] * ri, g[2] * ri]);
            let mut exposed = R::one();
            for &j in &near {
                let gap = norm(sub(p, positions[j])) - R::from_f64(big[j]);
                if s.width > 0.0 && gap.val() > 20.0 * s.width {
                    continue;
                }
                exposed = exposed * logistic(gap, s.width);
                if exposed.val() == 0.0 {
                    break;
                }
            }
            if exposed.val() == 0.0 {
                continue;
            }
            let h = dot(sub(p, f.centroid), f.normal);
            let side = logistic(h, s.face_width);
            sum_up += exposed * side;
            sum_down += exposed * (R::one() - side);
        }
        up += weight * sum_up;
        down += weight * sum_down;
    }
    Ok(FaceAreas { up, down })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A lone flat ring of three atoms far apart: each sphere is free, half of it on each side.
    #[test]
    fn free_spheres_are_split_in_halves() {
        let pos = vec![[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 30.0, 0.0]];
        let s = SurfaceSettings {
            probe: 1.0,
            width: 0.05,
            face_width: 0.05,
            points: 2000,
        };
        let a = face_areas(&[0, 1, 2], &pos, &[2.0, 2.0, 2.0], &s).unwrap();
        let sphere = 4.0 * PI * 9.0;
        assert!((a.up + a.down - 3.0 * sphere).abs() < 1e-9 * sphere);
        assert!((a.up - a.down).abs() < 0.01 * sphere, "{a:?}");
    }

    /// A ring with an atom above it: the upper face loses area, and the smooth areas tend to
    /// the sharp count of Shrake and Rupley as the widths go to zero.
    #[test]
    fn a_cap_buries_one_face_and_the_widths_converge() {
        let mut pos: Vec<[f64; 3]> = (0..6)
            .map(|j| {
                let t = PI / 3.0 * j as f64;
                [2.6 * libm::cos(t), 2.6 * libm::sin(t), 0.0]
            })
            .collect();
        // The normal of this ring is -z (atoms counterclockwise from above): the cap at -z is
        // over the upper face.
        pos.push([0.0, 0.0, -3.4]);
        let radii = vec![3.2; 7];
        let ring = [0, 1, 2, 3, 4, 5];
        let sharp = face_areas(
            &ring,
            &pos,
            &radii,
            &SurfaceSettings {
                probe: 2.6,
                width: 0.0,
                face_width: 0.0,
                points: 1000,
            },
        )
        .unwrap();
        assert!(sharp.up < sharp.down, "{sharp:?}");
        let errors: Vec<f64> = [0.2, 0.01, 1e-4]
            .iter()
            .map(|&w| {
                let a = face_areas(
                    &ring,
                    &pos,
                    &radii,
                    &SurfaceSettings {
                        probe: 2.6,
                        width: w,
                        face_width: w,
                        points: 1000,
                    },
                )
                .unwrap();
                (a.up - sharp.up).abs() + (a.down - sharp.down).abs()
            })
            .collect();
        let total = sharp.up + sharp.down;
        assert!(errors[2] < errors[0], "{errors:?}");
        assert!(errors[2] < 1e-3 * total, "{errors:?} of {total}");
    }
}
