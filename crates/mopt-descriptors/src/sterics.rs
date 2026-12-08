//! Steric descriptors of ligands and substituents, smooth in the coordinates: the cone angle,
//! the solid cone angle, the percent buried volume and the Sterimol parameters.
//!
//! Positions and radii are in Bohr. Every maximum, minimum and cutoff of the definitions is
//! replaced by its smooth version with a parameter ([`crate::smooth`]); the tests check the
//! convergence to the sharp definition.
//!
//! - **Cone angle** (C. A. Tolman, J. Am. Chem. Soc. 1970, 92, 2956, DOI: 10.1021/ja00713a007;
//!   Chem. Rev. 1977, 77, 313, DOI: 10.1021/cr60307a002): the apex angle of the cone with its
//!   apex at the metal `M` and its axis along `M -> D` (the donor atom) that holds the van der
//!   Waals spheres of all atoms of the ligand. Atom `i` at distance `d_i` from `M`, at the angle
//!   `alpha_i` from the axis, with radius `r_i` needs the half-angle `theta_i = alpha_i +
//!   asin(r_i / d_i)`; the cone angle is `2 max_i theta_i`, here with the smooth maximum of
//!   sharpness `beta` (1/rad). For a ligand of three equal substituents this is Tolman's
//!   construction; Tolman's mean over the three substituents of an unsymmetrical ligand and the
//!   cone of the exact cone angle (whose axis is not along `M -> D`) are other definitions.
//! - **Solid cone angle** (A. Immirzi, A. Musco, Inorg. Chim. Acta 1977, 25, L41, DOI:
//!   10.1016/S0020-1693(00)95635-4; I. A. Guzei,
//!   M. Wendt, Dalton Trans. 2006, 3991, DOI: 10.1039/B605102B): the solid angle `Omega` of the shadow the van der Waals spheres of the
//!   ligand cast on a sphere around `M`, as the cone angle of the same solid angle, `Theta = 2
//!   acos(1 - Omega / (2 pi))`, and as the percentage `G = 100 Omega / (4 pi)` of the sphere.
//!   The shadow of atom `i` is the cone of half-angle `beta_i = asin(r_i / d_i)` about `M ->
//!   r_i`; a direction `u` is in it where `u . (r_i - M)/d_i > cos beta_i`, smoothed by the logistic
//!   step of width `w` (in the cosine); the directions are shadowed by the union `1 - prod_i (1
//!   - s_i)` and integrated over `n` golden-spiral directions in the frame of the ligand.
//! - **Percent buried volume** (A. C. Hillier, W. J. Sommer, B. S. Yong, J. L. Petersen, L.
//!   Cavallo, S. P. Nolan, Organometallics 2003, 22, 4322, DOI: 10.1021/om034016k; A. Poater, B.
//!   Cosenza, A. Correa, S. Giudice, F. Ragone, V. Scarano, L. Cavallo, Eur. J. Inorg. Chem.
//!   2009, 1759, DOI: 10.1002/ejic.200801160): the percentage of a sphere of radius `R` (3.5
//!   Angstrom) around the metal that the spheres of the ligand atoms (Bondi radii times 1.17)
//!   fill, on a cubic grid of spacing `h` (0.1 Angstrom) in the frame of the ligand; a grid point
//!   `p` is filled by `1 - prod_i (1 - s((r_i - |p - r_i|) / w))` with the logistic `s` of width
//!   `w` instead of the sharp count. The metal is the atom given (the program SambVca places it
//!   at 2.0 or 2.28 Angstrom from the donor for a free ligand; here the structure decides).
//! - **Sterimol** (A. Verloop, W. Hoogenstraaten, J. Tipker, in Drug Design, ed. E. J. Ariens,
//!   Academic Press, 1976, vol. VII, 165-207): for a
//!   substituent bonded through its first atom `B` to the atom `A` of the parent, along the axis
//!   `e = (r_B - r_A)/|r_B - r_A|`: `L = max_i (e . (r_i - r_A) + r_i)` (the length from `A`),
//!   `B5 = max_i (rho_i + r_i)` with `rho_i` the distance of atom `i` from the axis (the largest
//!   width), and `B1 = min_phi max_i (p_i . u(phi) + r_i)` (the smallest width: over the
//!   directions `u(phi)` perpendicular to the axis, `p_i` the part of `r_i - r_A` perpendicular to
//!   it), with smooth maxima and minimum of sharpness `beta` (1/Bohr) and `n` directions in the
//!   frame of the substituent. The radii are those given (Bondi's by default here; Verloop used
//!   his own set, so the numbers differ from his tables by the radii).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use core::f64::consts::PI;

use crate::error::{DescriptorError, Result};
use crate::real::{
    angle, centroid, dot, frame_about, in_frame, norm, norm2, scale, sphere_points, sub, unit,
    values, Real, V3,
};
use crate::smooth::{logistic, smooth_max, smooth_min};

fn check(atoms: usize, radii: usize, what: &str) -> Result<()> {
    if atoms == 0 || atoms != radii {
        return Err(DescriptorError::new(format!(
            "{what}: needs the atoms of the ligand and one radius for each"
        )));
    }
    Ok(())
}

/// The half-angle `asin(r / d)` of the cone a sphere of radius `r` at distance `d` fills (pi/2
/// where the sphere holds the apex).
fn shadow_half_angle<R: Real>(d: R, r: f64) -> R {
    if r >= d.val() {
        return R::from_f64(PI / 2.0);
    }
    (R::from_f64(r) / d).asin()
}

/// The cone angle (rad) at `metal` along the axis to `atoms[donor]` holding `atoms` with van der
/// Waals radii `radii` (module documentation), with the smooth maximum of sharpness `beta`.
pub fn cone_angle<R: Real>(
    metal: V3<R>,
    atoms: &[V3<R>],
    radii: &[f64],
    donor: usize,
    beta: f64,
) -> Result<R> {
    check(atoms.len(), radii.len(), "cone angle")?;
    if donor >= atoms.len() {
        return Err(DescriptorError::new(
            "cone angle: the donor is not an atom of the ligand",
        ));
    }
    let axis = sub(atoms[donor], metal);
    if norm2(axis).val() == 0.0 {
        return Err(DescriptorError::new(
            "cone angle: the donor sits on the metal",
        ));
    }
    let mut half = Vec::with_capacity(atoms.len());
    for (k, p) in atoms.iter().enumerate() {
        let v = sub(*p, metal);
        let d = norm(v);
        if d.val() == 0.0 {
            return Err(DescriptorError::new(
                "cone angle: a ligand atom sits on the metal",
            ));
        }
        let alpha = if k == donor {
            R::zero()
        } else {
            angle(axis, v)
        };
        half.push(alpha + shadow_half_angle(d, radii[k]));
    }
    let m = smooth_max(&half, beta).ok_or_else(|| DescriptorError::new("cone angle: no atoms"))?;
    Ok(R::from_f64(2.0) * m)
}

/// The solid angle (sr) of the shadow of `atoms` (radii `radii`) seen from `metal` (module
/// documentation), with the step width `width` (in the cosine) and `points` directions.
pub fn shadow_solid_angle<R: Real>(
    metal: V3<R>,
    atoms: &[V3<R>],
    radii: &[f64],
    width: f64,
    points: usize,
) -> Result<R> {
    check(atoms.len(), radii.len(), "solid cone angle")?;
    if points == 0 {
        return Err(DescriptorError::new("solid cone angle: needs directions"));
    }
    let rel: Vec<V3<R>> = atoms.iter().map(|p| sub(*p, metal)).collect();
    if rel.iter().any(|v| norm2(*v).val() == 0.0) {
        return Err(DescriptorError::new(
            "solid cone angle: a ligand atom sits on the metal",
        ));
    }
    let dirs: Vec<V3<R>> = rel.iter().map(|v| unit(*v)).collect();
    let cosines: Vec<R> = rel
        .iter()
        .zip(radii)
        .map(|(v, r)| shadow_half_angle(norm(*v), *r).cos())
        .collect();
    let f = frame_about(centroid(&rel), &rel);
    let origin = [R::zero(); 3];
    let mut covered = R::zero();
    for g in sphere_points(points) {
        let u = in_frame(origin, &f, g);
        let mut free = R::one();
        for (d, c) in dirs.iter().zip(&cosines) {
            let t = dot(u, *d) - *c;
            if width > 0.0 && t.val() < -20.0 * width {
                continue;
            }
            free = free * (R::one() - logistic(t, width));
            if free.val() == 0.0 {
                break;
            }
        }
        covered += R::one() - free;
    }
    Ok(covered * R::from_f64(4.0 * PI / points as f64))
}

/// The solid cone angle `2 acos(1 - Omega / (2 pi))` (rad) of a solid angle `omega`.
pub fn solid_cone_angle<R: Real>(omega: R) -> R {
    R::from_f64(2.0) * (R::one() - omega / R::from_f64(2.0 * PI)).acos()
}

/// The percent buried volume of the sphere of radius `sphere` (Bohr) around `metal` by `atoms`
/// with radii `radii` (Bohr, already scaled), on a grid of spacing `spacing` with the step width
/// `width` (module documentation).
pub fn buried_volume<R: Real>(
    metal: V3<R>,
    atoms: &[V3<R>],
    radii: &[f64],
    sphere: f64,
    spacing: f64,
    width: f64,
) -> Result<R> {
    check(atoms.len(), radii.len(), "buried volume")?;
    if spacing.is_nan() || sphere.is_nan() || spacing <= 0.0 || sphere <= spacing {
        return Err(DescriptorError::new(
            "buried volume: needs a sphere larger than the spacing of the grid",
        ));
    }
    let rel: Vec<V3<R>> = atoms.iter().map(|p| sub(*p, metal)).collect();
    let f = frame_about(centroid(&rel), &rel);
    // The local coordinates of the atoms in the frame.
    let local: Vec<V3<R>> = rel
        .iter()
        .map(|v| [dot(*v, f[0]), dot(*v, f[1]), dot(*v, f[2])])
        .collect();
    let k = libm::floor(sphere / spacing) as i64;
    let side = (2 * k + 1) as usize;
    let index = |i: i64, j: i64, l: i64| -> usize {
        (((i + k) as usize * side) + (j + k) as usize) * side + (l + k) as usize
    };
    let inside = |i: i64, j: i64, l: i64| -> bool {
        let (x, y, z) = (i as f64 * spacing, j as f64 * spacing, l as f64 * spacing);
        x * x + y * y + z * z < sphere * sphere
    };
    let mut free: Vec<Option<R>> = vec![None; side * side * side];
    let reach = if width > 0.0 { 20.0 * width } else { 0.0 };
    for (p, r) in local.iter().zip(radii) {
        let c = values(*p);
        let lim = r + reach;
        let lo: [i64; 3] = core::array::from_fn(|a| libm::ceil((c[a] - lim) / spacing) as i64);
        let hi: [i64; 3] = core::array::from_fn(|a| libm::floor((c[a] + lim) / spacing) as i64);
        for i in lo[0].max(-k)..=hi[0].min(k) {
            for j in lo[1].max(-k)..=hi[1].min(k) {
                for l in lo[2].max(-k)..=hi[2].min(k) {
                    if !inside(i, j, l) {
                        continue;
                    }
                    let g = [
                        R::from_f64(i as f64 * spacing),
                        R::from_f64(j as f64 * spacing),
                        R::from_f64(l as f64 * spacing),
                    ];
                    let dist = norm(sub(g, *p));
                    if dist.val() > lim {
                        continue;
                    }
                    let s = logistic(R::from_f64(*r) - dist, width);
                    let slot = &mut free[index(i, j, l)];
                    let now = slot.unwrap_or_else(R::one);
                    *slot = Some(now * (R::one() - s));
                }
            }
        }
    }
    let mut count = 0usize;
    for i in -k..=k {
        for j in -k..=k {
            for l in -k..=k {
                if inside(i, j, l) {
                    count += 1;
                }
            }
        }
    }
    let mut filled = R::zero();
    for v in free.iter().flatten() {
        filled += R::one() - *v;
    }
    Ok(filled * R::from_f64(100.0 / count as f64))
}

/// The Sterimol parameters (Bohr).
#[derive(Debug, Clone, Copy)]
pub struct Sterimol<R> {
    /// The length `L` from the atom of the parent.
    pub l: R,
    /// The smallest width `B1`.
    pub b1: R,
    /// The largest width `B5`.
    pub b5: R,
}

/// The Sterimol parameters of the substituent `atoms` (its first atom `atoms[first]` bonded to
/// the atom `parent` of the rest of the molecule) with radii `radii` (module documentation),
/// with smooth extrema of sharpness `beta` (1/Bohr) and `directions` directions for B1.
pub fn sterimol<R: Real>(
    parent: V3<R>,
    atoms: &[V3<R>],
    radii: &[f64],
    first: usize,
    beta: f64,
    directions: usize,
) -> Result<Sterimol<R>> {
    check(atoms.len(), radii.len(), "Sterimol")?;
    if first >= atoms.len() || directions == 0 {
        return Err(DescriptorError::new(
            "Sterimol: the first atom is not an atom of the substituent",
        ));
    }
    let axis = sub(atoms[first], parent);
    if norm2(axis).val() == 0.0 {
        return Err(DescriptorError::new(
            "Sterimol: the first atom sits on the atom of the parent",
        ));
    }
    let e = unit(axis);
    let rel: Vec<V3<R>> = atoms.iter().map(|p| sub(*p, parent)).collect();
    let along: Vec<R> = rel.iter().map(|v| dot(*v, e)).collect();
    let perp: Vec<V3<R>> = rel
        .iter()
        .zip(&along)
        .enumerate()
        .map(|(k, (v, t))| {
            if k == first {
                [R::zero(); 3]
            } else {
                sub(*v, scale(e, *t))
            }
        })
        .collect();
    let lengths: Vec<R> = along
        .iter()
        .zip(radii)
        .map(|(t, r)| *t + R::from_f64(*r))
        .collect();
    let widths: Vec<R> = perp
        .iter()
        .zip(radii)
        .map(|(p, r)| {
            let n2 = norm2(*p);
            let rho = if n2.val() <= 1e-24 {
                R::from_f64(n2.val().max(0.0).sqrt())
            } else {
                n2.sqrt()
            };
            rho + R::from_f64(*r)
        })
        .collect();
    let f = frame_about(e, &perp);
    let mut extents = Vec::with_capacity(directions);
    for k in 0..directions {
        let phi = 2.0 * PI * k as f64 / directions as f64;
        let u = in_frame([R::zero(); 3], &f, [libm::cos(phi), libm::sin(phi), 0.0]);
        let reach: Vec<R> = perp
            .iter()
            .zip(radii)
            .map(|(p, r)| dot(*p, u) + R::from_f64(*r))
            .collect();
        extents.push(smooth_max(&reach, beta).unwrap_or_else(R::zero));
    }
    let none = || DescriptorError::new("Sterimol: no atoms");
    Ok(Sterimol {
        l: smooth_max(&lengths, beta).ok_or_else(none)?,
        b1: smooth_min(&extents, beta).ok_or_else(none)?,
        b5: smooth_max(&widths, beta).ok_or_else(none)?,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// One sphere: the cone angle is `2 (alpha + asin(r/d))` and the solid angle that of its
    /// shadow, `2 pi (1 - cos beta)`, so the solid cone angle of a sphere on the axis is
    /// `2 asin(r/d)`.
    #[test]
    fn one_sphere_has_its_cones() {
        let m = [0.0; 3];
        let atoms = [[0.0, 0.0, 4.0]];
        let c = cone_angle(m, &atoms, &[2.0], 0, f64::INFINITY).unwrap();
        assert!((c - 2.0 * 0.5f64.asin()).abs() < 1e-14);
        let exact = 2.0 * PI * (1.0 - (1.0 - 0.25f64).sqrt());
        let omega: f64 = shadow_solid_angle(m, &atoms, &[2.0], 1e-6, 40_000).unwrap();
        assert!((omega - exact).abs() < 2e-3 * exact, "{omega} {exact}");
        let theta = solid_cone_angle(omega);
        assert!((theta - 2.0 * 0.5f64.asin()).abs() < 2e-3, "{theta}");
    }

    /// A ligand of four atoms: the smooth cone angle lies above the sharp one by at most
    /// 2 ln(n) / beta and converges to it.
    #[test]
    fn smooth_cone_angles_converge() {
        let m = [0.0; 3];
        let atoms = [
            [0.0, 0.0, 4.3],
            [2.0, 0.0, 5.5],
            [-1.0, 1.7, 5.6],
            [-1.0, -1.7, 5.4],
        ];
        let radii = [3.4, 2.3, 2.3, 2.3];
        let sharp = cone_angle(m, &atoms, &radii, 0, f64::INFINITY).unwrap();
        for beta in [50.0, 500.0, 5000.0] {
            let c = cone_angle(m, &atoms, &radii, 0, beta).unwrap();
            assert!(
                c >= sharp && c - sharp <= 2.0 * 4f64.ln() / beta + 1e-12,
                "{beta}"
            );
        }
    }

    /// A sphere of radius `r` centred on the metal fills `min(r, R)^3 / R^3` of the sphere;
    /// the smooth count tends to the sharp one.
    #[test]
    fn buried_volume_of_a_centred_sphere() {
        let m = [0.0; 3];
        let atoms = [[1e-3, 0.0, 0.0]];
        let sphere = 6.6;
        let sharp = buried_volume(m, &atoms, &[3.0], sphere, 0.1, 0.0).unwrap();
        let exact = 100.0 * (3.0f64 / sphere).powi(3);
        assert!((sharp - exact).abs() < 0.02 * exact, "{sharp} {exact}");
        let mut last = f64::INFINITY;
        for w in [0.2, 0.05, 0.005] {
            let smooth = buried_volume(m, &atoms, &[3.0], sphere, 0.1, w).unwrap();
            let err = (smooth - sharp).abs();
            assert!(err < last, "{w}: {err}");
            last = err;
        }
        assert!(last < 0.01 * exact, "{last}");
        let full = buried_volume(m, &atoms, &[10.0], sphere, 0.2, 0.0).unwrap();
        assert!((full - 100.0).abs() < 1e-9, "{full}");
    }

    /// A methyl-like substituent: L, B1, B5 by hand and the convergence of the smooth values.
    #[test]
    fn sterimol_of_a_symmetric_substituent() {
        let parent = [0.0, 0.0, 0.0];
        let b = [0.0, 0.0, 2.9];
        let hs: Vec<[f64; 3]> = (0..3)
            .map(|k| {
                let t = 2.0 * PI * k as f64 / 3.0;
                [1.94 * libm::cos(t), 1.94 * libm::sin(t), 3.6]
            })
            .collect();
        let atoms = vec![b, hs[0], hs[1], hs[2]];
        let radii = [3.2, 2.27, 2.27, 2.27];
        let sharp = sterimol(parent, &atoms, &radii, 0, f64::INFINITY, 3600).unwrap();
        assert!((sharp.l - (3.6f64 + 2.27).max(2.9 + 3.2)).abs() < 1e-12);
        assert!((sharp.b5 - (1.94 + 2.27f64).max(3.2)).abs() < 1e-12);
        // B1: the narrowest width, between two hydrogens (cos 60 degrees of 1.94 + 2.27).
        let b1 = (1.94 * 0.5 + 2.27f64).max(3.2);
        assert!((sharp.b1 - b1).abs() < 1e-3, "{} {b1}", sharp.b1);
        for beta in [20.0, 200.0, 2000.0] {
            let s = sterimol(parent, &atoms, &radii, 0, beta, 3600).unwrap();
            let err = (s.l - sharp.l).abs() + (s.b1 - sharp.b1).abs() + (s.b5 - sharp.b5).abs();
            assert!(err < 30.0 / beta, "{beta}: {err}");
        }
    }
}
