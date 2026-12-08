//! Descriptors of the size and shape of a molecule, differentiable in the Cartesian coordinates
//! through [`Real`] (exact gradients and Hessians by the automatic differentiation of mopt-rs).
//! Positions in Bohr, masses the standard atomic weights in u
//! ([`crate::properties::atomic_weight`]).
//!
//! With the centre of mass `c`, the total mass `M` and the mass-weighted gyration tensor
//! `S = (1/M) sum_i m_i (r_i - c)(r_i - c)^T` with eigenvalues `l1 <= l2 <= l3`:
//!
//! - the radius of gyration `R_g = sqrt(tr S)` (mass-weighted here, with every atom);
//! - the principal moments of inertia `I1 <= I2 <= I3`, the eigenvalues of the inertia tensor
//!   `M (tr S - S)`: `I_k = M (tr S - l_(4-k))`;
//! - the normalized principal moment ratios `NPR1 = I1 / I3`, `NPR2 = I2 / I3` (W. H. B. Sauer,
//!   M. K. Schwarz, J. Chem. Inf. Comput. Sci. 2003, 43, 987-1003, DOI: 10.1021/ci025599w): a
//!   rod at (0, 1), a disc at (1/2, 1/2), a sphere at (1, 1), and `NPR1 + NPR2 >= 1`;
//! - the asphericity `A = (1/2) sum_{i<j} (l_i - l_j)^2 / (l1 + l2 + l3)^2` (J. A. Aronovitz,
//!   D. R. Nelson, J. Physique 1986, 47, 1445-1456; J. Rudnick, G. Gaspari, J. Phys. A: Math.
//!   Gen. 1986, 19, L191, DOI: 10.1088/0305-4470/19/4/004; the relative shape anisotropy of
//!   D. N. Theodorou, U. W. Suter, Macromolecules 1985, 18, 1206, DOI: 10.1021/ma00148a028;
//!   checked against equation 3 of V. Blavatska, W. Janke, J. Chem. Phys. 2010, 133, 184903,
//!   which states it for equal weights: mass-weighted here), as `1 - 3 e2 / (tr S)^2` with the
//!   second invariant `e2` of `S`, smooth everywhere: 0 for a sphere, 1/4 for a disc, 1 for a
//!   rod;
//! - the eccentricity `sqrt(I3^2 - I1^2) / I3`, the inertial shape factor `I2 / (I1 I3)` and
//!   the spherocity `3 l1' / (l1' + l2' + l3')` with the eigenvalues `l'` of the gyration tensor
//!   of the unweighted positions, attributed to R. Todeschini and V. Consonni (Handbook of
//!   Molecular Descriptors, Wiley-VCH 2000, DOI: 10.1002/9783527613106) and stated so by
//!   secondary sources (the handbook itself not read; for the eccentricity the secondary
//!   sources disagree on the form, to verify);
//! - the gravitational indices `G = sum m_i m_j / r_ij^2` over the bonded pairs (A. R.
//!   Katritzky, L. Mu, V. S. Lobanov, M. Karelson, J. Phys. Chem. 1996, 100, 10400-10407, DOI:
//!   10.1021/jp953224q; as M. I. Delgado, J. Jana, Int. J. Mol. Sci. 2009, 10, 1031 restate it)
//!   and over all pairs of atoms (the all-pairs variant: its source to verify);
//! - the geometric radius and diameter, the smallest and the largest of the geometric
//!   eccentricities `max_j r_ij` of the atoms (the three-dimensional counterparts of the
//!   topological radius and diameter), and the shape coefficient `(D - R) / R` of these, with
//!   the smooth maxima and minima of [`crate::smooth`] (sharpness `beta`; infinite for the sharp
//!   ones). M. Petitjean's coefficient of the same form (J. Chem. Inf. Comput. Sci. 1992, 32,
//!   331-337, DOI: 10.1021/ci00008a012; not read) may take `R` as the radius of the smallest
//!   sphere that holds the atoms, as his program RADI does; these values are then not his.
//!
//! The principal moments are eigenvalues: where two are equal (symmetric tops) the individual
//! moments and the ratios built from them are not differentiable (their derivatives there are
//! those of the closed form); `R_g`, the asphericity and the gravitational indices are smooth.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::error::{DescriptorError, Result};
use crate::geometry::symmetric3_eigenvalue;
use crate::properties::Weight;
use crate::real::{norm, norm2, sub, Real, V3};
use crate::smooth::{smooth_max, smooth_min};

/// The masses (u) of the elements `z`.
pub fn masses_of(z: &[u8]) -> Result<Vec<f64>> {
    Weight::Mass.of_all(z)
}

/// The weighted gyration tensor `(1/M) sum m_i (r_i - c)(r_i - c)^T` and `M`.
pub fn gyration_tensor<R: Real>(pos: &[V3<R>], m: &[f64]) -> Result<([[R; 3]; 3], f64)> {
    if pos.is_empty() || pos.len() != m.len() {
        return Err(DescriptorError::new(format!(
            "{} positions and {} masses",
            pos.len(),
            m.len()
        )));
    }
    let total: f64 = m.iter().sum();
    if total.is_nan() || total <= 0.0 {
        return Err(DescriptorError::new("the masses sum to no positive value"));
    }
    let mut c = [R::zero(); 3];
    for (p, &mi) in pos.iter().zip(m) {
        for k in 0..3 {
            c[k] += p[k] * R::from_f64(mi / total);
        }
    }
    let mut s = [[R::zero(); 3]; 3];
    for (p, &mi) in pos.iter().zip(m) {
        let d = sub(*p, c);
        let w = R::from_f64(mi / total);
        for (a, row) in s.iter_mut().enumerate() {
            for (b, x) in row.iter_mut().enumerate() {
                // d[a] d[b] = d[b] d[a] exactly: the tensor is symmetric.
                *x += w * (d[a] * d[b]);
            }
        }
    }
    Ok((s, total))
}

fn trace<R: Real>(s: &[[R; 3]; 3]) -> R {
    s[0][0] + s[1][1] + s[2][2]
}

/// The radius of gyration.
pub fn radius_of_gyration<R: Real>(pos: &[V3<R>], m: &[f64]) -> Result<R> {
    let (s, _) = gyration_tensor(pos, m)?;
    Ok(trace(&s).sqrt())
}

/// The principal moments of inertia, ascending (u Bohr^2).
pub fn principal_moments<R: Real>(pos: &[V3<R>], m: &[f64]) -> Result<[R; 3]> {
    let (s, total) = gyration_tensor(pos, m)?;
    let t = trace(&s);
    let mt = R::from_f64(total);
    Ok([
        mt * (t - symmetric3_eigenvalue(&s, 2)),
        mt * (t - symmetric3_eigenvalue(&s, 1)),
        mt * (t - symmetric3_eigenvalue(&s, 0)),
    ])
}

/// The largest moment, or an error for a single point.
fn largest<R: Real>(i: &[R; 3]) -> Result<R> {
    if i[2].val() <= 0.0 {
        return Err(DescriptorError::new(
            "the atoms are on one point (no moment of inertia)",
        ));
    }
    Ok(i[2])
}

/// `NPR1` and `NPR2`.
pub fn npr<R: Real>(pos: &[V3<R>], m: &[f64]) -> Result<[R; 2]> {
    let i = principal_moments(pos, m)?;
    let i3 = largest(&i)?;
    Ok([i[0] / i3, i[1] / i3])
}

/// The asphericity (module text).
pub fn asphericity<R: Real>(pos: &[V3<R>], m: &[f64]) -> Result<R> {
    let (s, _) = gyration_tensor(pos, m)?;
    let t = trace(&s);
    if t.val() <= 0.0 {
        return Err(DescriptorError::new("the atoms are on one point"));
    }
    // tr(S^2) of the symmetric S: the sum of the squares of its elements.
    let mut ss = R::zero();
    for x in s.iter().flatten() {
        ss += *x * *x;
    }
    let e2 = (t * t - ss) * R::from_f64(0.5);
    Ok(R::one() - R::from_f64(3.0) * e2 / (t * t))
}

/// The eccentricity `sqrt(I3^2 - I1^2) / I3`.
pub fn eccentricity<R: Real>(pos: &[V3<R>], m: &[f64]) -> Result<R> {
    let i = principal_moments(pos, m)?;
    let i3 = largest(&i)?;
    Ok((i3 * i3 - i[0] * i[0]).sqrt() / i3)
}

/// The inertial shape factor `I2 / (I1 I3)` (1 / (u Bohr^2)); an error for a linear molecule.
pub fn inertial_shape_factor<R: Real>(pos: &[V3<R>], m: &[f64]) -> Result<R> {
    let i = principal_moments(pos, m)?;
    let i3 = largest(&i)?;
    if i[0].val() <= 1e-12 * i3.val() {
        return Err(DescriptorError::new(
            "the smallest moment of inertia is zero (a linear molecule)",
        ));
    }
    Ok(i[1] / (i[0] * i3))
}

/// The spherocity of the unweighted positions.
pub fn spherocity<R: Real>(pos: &[V3<R>]) -> Result<R> {
    let ones = vec![1.0; pos.len()];
    let (s, _) = gyration_tensor(pos, &ones)?;
    let t = trace(&s);
    if t.val() <= 0.0 {
        return Err(DescriptorError::new("the atoms are on one point"));
    }
    Ok(R::from_f64(3.0) * symmetric3_eigenvalue(&s, 0) / t)
}

/// The gravitational index over the pairs `pairs` (all pairs for `None`), u^2 / Bohr^2.
pub fn gravitational<R: Real>(
    pos: &[V3<R>],
    m: &[f64],
    pairs: Option<&[(usize, usize)]>,
) -> Result<R> {
    if pos.len() != m.len() {
        return Err(DescriptorError::new("one mass for every position"));
    }
    let mut g = R::zero();
    let mut term = |i: usize, j: usize| -> Result<()> {
        let r2 = norm2(sub(pos[i], pos[j]));
        if r2.val() <= 0.0 {
            return Err(DescriptorError::new(format!(
                "atoms {} and {} are on one point",
                i + 1,
                j + 1
            )));
        }
        g += R::from_f64(m[i] * m[j]) / r2;
        Ok(())
    };
    match pairs {
        None => {
            for i in 0..pos.len() {
                for j in i + 1..pos.len() {
                    term(i, j)?;
                }
            }
        }
        Some(p) => {
            for &(i, j) in p {
                if i >= pos.len() || j >= pos.len() || i == j {
                    return Err(DescriptorError::new(format!(
                        "the pair {}-{} is no pair of the atoms",
                        i + 1,
                        j + 1
                    )));
                }
                term(i, j)?;
            }
        }
    }
    Ok(g)
}

/// The geometric radius, diameter and shape coefficient with the sharpness `beta`.
pub fn geometric_extent<R: Real>(pos: &[V3<R>], beta: f64) -> Result<[R; 3]> {
    let n = pos.len();
    if n < 2 {
        return Err(DescriptorError::new("the geometric radius needs two atoms"));
    }
    let mut ecc = Vec::with_capacity(n);
    let mut all = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        let row: Vec<R> = (0..n)
            .filter(|&j| j != i)
            .map(|j| norm(sub(pos[i], pos[j])))
            .collect();
        for (k, r) in row.iter().enumerate() {
            if k >= i {
                all.push(*r);
            }
        }
        ecc.push(smooth_max(&row, beta).ok_or_else(|| DescriptorError::new("no atoms"))?);
    }
    let radius = smooth_min(&ecc, beta).ok_or_else(|| DescriptorError::new("no atoms"))?;
    let diameter = smooth_max(&all, beta).ok_or_else(|| DescriptorError::new("no atoms"))?;
    if radius.val() <= 0.0 {
        return Err(DescriptorError::new("the atoms are on one point"));
    }
    Ok([radius, diameter, (diameter - radius) / radius])
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn ring(n: usize, r: f64) -> Vec<[f64; 3]> {
        (0..n)
            .map(|k| {
                let t = 2.0 * core::f64::consts::PI * k as f64 / n as f64;
                [r * t.cos(), r * t.sin(), 0.0]
            })
            .collect()
    }

    /// The corners of the PMI triangle: a rod (0, 1), a disc (1/2, 1/2), a sphere (1, 1); and
    /// NPR1 + NPR2 >= 1 for an irregular body.
    #[test]
    fn corners_of_the_pmi_triangle() {
        let rod = [[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.5]];
        let [a, b] = npr(&rod, &[1.0, 2.0, 1.0]).unwrap();
        assert!(a.abs() < 1e-7 && (b - 1.0).abs() < 1e-7, "{a} {b}");
        let disc = ring(6, 1.3);
        let [a, b] = npr(&disc, &[1.0; 6]).unwrap();
        assert!((a - 0.5).abs() < 1e-7 && (b - 0.5).abs() < 1e-7, "{a} {b}");
        let mut cube = Vec::new();
        for k in 0..8 {
            cube.push([
                f64::from(k & 1) - 0.5,
                f64::from((k >> 1) & 1) - 0.5,
                f64::from((k >> 2) & 1) - 0.5,
            ]);
        }
        let [a, b] = npr(&cube, &[1.0; 8]).unwrap();
        assert!((a - 1.0).abs() < 1e-7 && (b - 1.0).abs() < 1e-7);
        let body = [
            [0.1, 0.3, -0.2],
            [1.4, -0.2, 0.3],
            [-0.7, 1.1, 0.4],
            [0.2, -0.9, 1.6],
            [2.3, 0.8, -0.5],
        ];
        let [a, b] = npr(&body, &[12.0, 1.0, 16.0, 14.0, 1.0]).unwrap();
        assert!(a + b >= 1.0 - 1e-12 && a <= b && b <= 1.0, "{a} {b}");
        // Asphericity: rod 1, disc 1/4, sphere 0.
        assert!((asphericity(&rod, &[1.0, 2.0, 1.0]).unwrap() - 1.0).abs() < 1e-12);
        assert!((asphericity(&disc, &[1.0; 6]).unwrap() - 0.25).abs() < 1e-12);
        assert!(asphericity(&cube, &[1.0; 8]).unwrap().abs() < 1e-12);
        // Eccentricity: rod 1, sphere 0, disc sqrt(3)/2.
        assert!((eccentricity(&disc, &[1.0; 6]).unwrap() - 0.75f64.sqrt()).abs() < 1e-7);
        assert!(eccentricity(&cube, &[1.0; 8]).unwrap().abs() < 1e-6);
        assert!(inertial_shape_factor(&rod, &[1.0, 2.0, 1.0]).is_err());
        // Spherocity: 1 for a cube, 0 for a disc.
        assert!((spherocity(&cube).unwrap() - 1.0).abs() < 1e-7);
        assert!(spherocity(&disc).unwrap().abs() < 1e-7);
        // R_g of two unit masses at distance 2: 1.
        let rg = radius_of_gyration(&[[0.0; 3], [0.0, 2.0, 0.0]], &[1.0, 1.0]).unwrap();
        assert!((rg - 1.0).abs() < 1e-15);
        // Gravitation: two masses 2 and 3 at distance 2: 6/4.
        let g = gravitational(&[[0.0; 3], [0.0, 2.0, 0.0]], &[2.0, 3.0], None).unwrap();
        assert!((g - 1.5).abs() < 1e-15);
        // Geometric radius and diameter of a square of side 1, sharp: radius = diameter =
        // sqrt 2, coefficient 0; smooth ones converge.
        let sq = [[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let e = geometric_extent(&sq, f64::INFINITY).unwrap();
        assert!((e[0] - 2f64.sqrt()).abs() < 1e-15 && e[2].abs() < 1e-15);
        let smooth = geometric_extent(&sq, 1e4).unwrap();
        assert!((smooth[1] - e[1]).abs() < 1e-3);
    }
}
