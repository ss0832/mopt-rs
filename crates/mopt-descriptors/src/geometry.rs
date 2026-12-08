//! Geometric descriptors of rings and their neighbours, differentiable through [`Real`]:
//! the mean plane of a ring, its planarity, the aromaticity indices from bond lengths, the
//! puckering coordinates, the torsions of substituents, the contacts of rings (pi stacking,
//! CH-pi, cation-pi, metal-ring) and the pyramidalization of a centre.
//!
//! Positions are in Bohr, lengths come out in Bohr and angles in radians.
//!
//! - **Mean plane** (D. Cremer, J. A. Pople, J. Am. Chem. Soc. 1975, 97, 1354-1358, DOI:
//!   10.1021/ja00839a011): with the atoms `r_j` (`j = 0..N-1`, in the order around the ring)
//!   taken from their centroid, `R' = sum_j r_j sin(2 pi j / N)`, `R'' = sum_j r_j cos(2 pi j /
//!   N)`, the unit normal `n = R' x R'' / |R' x R''|` and the heights `z_j = r_j . n`. Seen from the
//!   side `n` points to, the atoms run clockwise. A closed form, smooth wherever the ring is
//!   not degenerate (the least-squares plane would need an eigenvector).
//! - **Planarity**: the root mean square of the heights; the largest height `max_j |z_j|` as the
//!   smooth maximum of `{z_j, -z_j}` ([`crate::smooth::smooth_max`], sharpness `beta`); the
//!   normalized inertia defect `2 lambda_1 / (lambda_2 + lambda_3)` of the gyration tensor
//!   `G = (1/N) sum_j r_j r_j^T` (eigenvalues ascending; with unit masses the principal moments
//!   are `I_a + I_b - I_c = 2 N lambda_1`, zero for a planar ring), with `lambda_1` from the closed
//!   form for a symmetric 3x3 matrix (O. K. Smith, Commun. ACM 1961, 4, 168, DOI:
//!   10.1145/355578.366316) refined by three Newton steps on `det(G - lambda) = 0` in the scalar
//!   of the derivatives, which makes its first and second derivatives exact (those of the
//!   implicit function).
//! - **HOMA** (J. Kruszewski, T. M. Krygowski, Tetrahedron Lett. 1972, 13, 3839-3842, DOI:
//!   10.1016/S0040-4039(01)94175-9; heteroatom types: T. M. Krygowski, J. Chem. Inf. Comput. Sci.
//!   1993, 33, 70-78, DOI: 10.1021/ci00011a011): `HOMA = 1 - (1/n) sum_j alpha_j (R_opt,j -
//!   R_j)^2` over the `n` bonds of the ring (lengths in Angstrom, parameters of
//!   [`crate::elements::homa_parameters`]). Its split into `EN` and `GEO` (T. M. Krygowski, M.
//!   Cyranski, Tetrahedron 1996, 52, 1713-1722, DOI: 10.1016/0040-4020(95)01007-6), here per bond
//!   type `t` with `n_t` bonds of mean length `R_t`: `EN = (1/n) sum_t alpha_t n_t (R_opt,t -
//!   R_t)^2`, `GEO = (1/n) sum_t alpha_t sum_{j in t} (R_j - R_t)^2`, so that `HOMA = 1 - EN - GEO`
//!   (for a carbocycle the formulas of that paper).
//! - **Julg's index** (A. Julg, P. Francois, Theor. Chim. Acta 1967, 8, 249, DOI:
//!   10.1007/BF00527311): `A = 1 - (225/n)
//!   sum_j (1 - R_j / R_mean)^2` over the bonds of the ring, the factor making `A = 0` for the
//!   Kekule structure of 1.33 and 1.52 Angstrom; from the lengths alone (no bond types).
//! - **Bird's index** (C. W. Bird, Tetrahedron 1985, 41, 1409, DOI:
//!   10.1016/S0040-4020(01)96543-3; 1986, 42, 89, DOI: 10.1016/S0040-4020(01)87405-6): Gordy bond orders
//!   `N_j = a / R_j^2 - b`, `V = (100 / N_mean) sqrt(sum_j (N_j - N_mean)^2 / n)` and `I = 100 (1 -
//!   V / V_K)` with `V_K` the value of the Kekule structure of bond orders 1 and 2: 35 for five
//!   (I5) and 33.3 for six (I6) members. Not differentiable where all bond orders are equal (the
//!   square root at zero, `I = 100`).
//! - **Bond length alternation**: the mean length of the odd bonds less that of the even bonds
//!   (bonds 1, 3, 5, ... and 2, 4, ... along a chain, or around a ring of an even number of
//!   members): signed and smooth.
//! - **Cremer-Pople puckering** (the paper above): `q_m cos phi_m = sqrt(2/N) sum_j z_j cos(2 pi m
//!   j / N)`, `q_m sin phi_m = -sqrt(2/N) sum_j z_j sin(2 pi m j / N)` for `2 <= m <= (N-1)/2`,
//!   `q_{N/2} = N^-1/2 sum_j (-1)^j z_j` for even `N`, the total amplitude `Q = sqrt(sum_j z_j^2)`;
//!   for six members `theta = atan2(q_2, q_3)` in `[0, pi]` (0 or pi a chair, by the numbering),
//!   and the phase `phi_2` in `[0, 2 pi)`.
//! - **Substituents**: the torsion `ortho-ipso-X-Y`, the ring angle at the ipso atom, the torsion
//!   of a biaryl `A_1-A_0-B_0-B_1` about the bond `A_0-B_0` of the two rings, and the angle between
//!   two ring planes (folded into `[0, pi/2]`).
//! - **Contacts** of a ring (centroid `c`, normal `n`) with a point `p` (a ring centroid, an atom,
//!   a metal): the distance `|p - c|`, the height `|n . (p - c)|` over the plane, the offset (slip)
//!   `sqrt(|p - c|^2 - (n . (p - c))^2)` in the plane, and the slip angle between `p - c` and the
//!   normal, `atan2(offset, height)` (C. Janiak, J. Chem. Soc., Dalton Trans. 2000, 3885, DOI:
//!   10.1039/B003010O, for the geometry of pi stacking); for CH-pi also the angle C-H...centroid
//!   at H (M. Nishio, CrystEngComm 2004, 6, 130, DOI: 10.1039/B313104A); for a metal over a ring
//!   the mean and the standard deviation of the metal-ring atom distances.
//! - **POAV** (R. C. Haddon, J. Am. Chem. Soc. 1986, 108, 2837, DOI: 10.1021/ja00271a009;
//!   R. C. Haddon, Acc. Chem. Res. 1988, 21, 243, DOI: 10.1021/ar00150a005): the pi-orbital axis
//!   vector of a centre with three neighbours makes equal angles `theta_sigma_pi` with the three
//!   bonds (POAV1); it is the normal of the plane through the tips of the three unit bond
//!   vectors, pointing away from them, and the pyramidalization angle is `theta_sigma_pi - 90
//!   degrees` (zero at a planar centre, where it is not differentiable).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use core::f64::consts::PI;

use crate::elements::{gordy_constants, homa_parameters, symbol, BOHR_TO_ANGSTROM};
use crate::error::{DescriptorError, Result};
use crate::real::{
    add, angle, bond_angle, centroid, cross, dihedral, dot, norm, norm2, scale, sub, unit, Real, V3,
};
use crate::smooth::smooth_max;

/// The mean plane of a ring.
#[derive(Debug, Clone)]
pub struct RingFrame<R> {
    /// The centroid of the ring atoms.
    pub centroid: V3<R>,
    /// The unit normal of Cremer and Pople.
    pub normal: V3<R>,
    /// The height of every atom over the plane.
    pub heights: Vec<R>,
}

/// The mean plane of the ring `ring` (positions in the order around it, at least three).
pub fn ring_frame<R: Real>(ring: &[V3<R>]) -> Result<RingFrame<R>> {
    let n = ring.len();
    if n < 3 {
        return Err(DescriptorError::new(format!(
            "a ring needs at least three atoms, got {n}"
        )));
    }
    let c = centroid(ring);
    let mut r1 = [R::zero(); 3];
    let mut r2 = [R::zero(); 3];
    for (j, p) in ring.iter().enumerate() {
        let t = 2.0 * PI * j as f64 / n as f64;
        let d = sub(*p, c);
        r1 = add(r1, scale(d, R::from_f64(libm::sin(t))));
        r2 = add(r2, scale(d, R::from_f64(libm::cos(t))));
    }
    let nv = cross(r1, r2);
    let size = norm2(r1).val().max(norm2(r2).val());
    if norm2(nv).val() <= 1e-20 * size * size || size == 0.0 {
        return Err(DescriptorError::new(
            "the ring has no mean plane (its atoms are on a line or on one point)",
        ));
    }
    let normal = unit(nv);
    let heights = ring.iter().map(|p| dot(sub(*p, c), normal)).collect();
    Ok(RingFrame {
        centroid: c,
        normal,
        heights,
    })
}

/// The root mean square of the heights of the ring atoms over the mean plane.
pub fn planarity_rms<R: Real>(ring: &[V3<R>]) -> Result<R> {
    let f = ring_frame(ring)?;
    let mut s = R::zero();
    for z in &f.heights {
        s += *z * *z;
    }
    Ok((s / R::from_f64(ring.len() as f64)).sqrt())
}

/// The largest height `max_j |z_j|` over the mean plane, smoothed with `beta` (1/Bohr).
pub fn max_deviation<R: Real>(ring: &[V3<R>], beta: f64) -> Result<R> {
    let f = ring_frame(ring)?;
    let both: Vec<R> = f.heights.iter().flat_map(|z| [*z, -*z]).collect();
    smooth_max(&both, beta).ok_or_else(|| DescriptorError::new("no ring atoms"))
}

/// The eigenvalues (ascending) of the symmetric 3x3 matrix `a` (closed form of Smith).
pub fn symmetric3_eigenvalues(a: [[f64; 3]; 3]) -> [f64; 3] {
    let p1 = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    let q = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
    let p2 = (a[0][0] - q).powi(2) + (a[1][1] - q).powi(2) + (a[2][2] - q).powi(2) + 2.0 * p1;
    if p2 <= 0.0 {
        return [q; 3];
    }
    let p = libm::sqrt(p2 / 6.0);
    let b: [[f64; 3]; 3] = core::array::from_fn(|i| {
        core::array::from_fn(|j| (a[i][j] - if i == j { q } else { 0.0 }) / p)
    });
    let det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    let r = (det / 2.0).clamp(-1.0, 1.0);
    let phi = libm::acos(r) / 3.0;
    let largest = q + 2.0 * p * libm::cos(phi);
    let smallest = q + 2.0 * p * libm::cos(phi + 2.0 * PI / 3.0);
    [smallest, 3.0 * q - largest - smallest, largest]
}

/// `det(a - lambda)` and its derivative in `lambda`.
fn characteristic<R: Real>(a: &[[R; 3]; 3], lambda: R) -> (R, R) {
    let (d0, d1, d2) = (a[0][0] - lambda, a[1][1] - lambda, a[2][2] - lambda);
    let (x, y, z) = (a[0][1], a[0][2], a[1][2]);
    let det = d0 * (d1 * d2 - z * z) - x * (x * d2 - z * y) + y * (x * z - d1 * y);
    let slope = -((d1 * d2 - z * z) + (d0 * d2 - y * y) + (d0 * d1 - x * x));
    (det, slope)
}

/// The eigenvalue `k` (0: the smallest) of the symmetric 3x3 matrix `a`, with exact first and
/// second derivatives where it is simple (three Newton steps from the value of the closed form).
pub fn symmetric3_eigenvalue<R: Real>(a: &[[R; 3]; 3], k: usize) -> R {
    let values = symmetric3_eigenvalues(core::array::from_fn(|i| {
        core::array::from_fn(|j| a[i][j].val())
    }));
    let mut lambda = R::from_f64(values[k.min(2)]);
    for _ in 0..3 {
        let (p, dp) = characteristic(a, lambda);
        if dp.val().abs() <= 1e-14 * (1.0 + values[2].abs()).powi(2) {
            break;
        }
        lambda -= p / dp;
    }
    lambda
}

/// The gyration tensor `(1/N) sum_j (r_j - c)(r_j - c)^T` of `points`.
pub fn gyration<R: Real>(points: &[V3<R>]) -> [[R; 3]; 3] {
    let c = centroid(points);
    let mut g = [[R::zero(); 3]; 3];
    for p in points {
        let d = sub(*p, c);
        for i in 0..3 {
            for j in 0..3 {
                g[i][j] += d[i] * d[j];
            }
        }
    }
    let w = R::one() / R::from_f64(points.len().max(1) as f64);
    g.map(|row| row.map(|v| v * w))
}

/// The normalized inertia defect `2 lambda_1 / (lambda_2 + lambda_3)` of the ring atoms
/// (zero for a planar ring).
pub fn inertia_planarity<R: Real>(ring: &[V3<R>]) -> Result<R> {
    if ring.len() < 3 {
        return Err(DescriptorError::new("a ring needs at least three atoms"));
    }
    let g = gyration(ring);
    let l1 = symmetric3_eigenvalue(&g, 0);
    let trace = g[0][0] + g[1][1] + g[2][2];
    let rest = trace - l1;
    if rest.val() <= 0.0 {
        return Err(DescriptorError::new("the ring atoms are on one point"));
    }
    Ok(R::from_f64(2.0) * l1 / rest)
}

/// HOMA and its parts.
#[derive(Debug, Clone, Copy)]
pub struct Homa<R> {
    /// `1 - EN - GEO`.
    pub homa: R,
    /// The part of the mean bond lengths.
    pub en: R,
    /// The part of the alternation of the bond lengths.
    pub geo: R,
}

/// The bonds of a ring (consecutive atoms, the last to the first): lengths in Angstrom.
fn ring_bond_lengths<R: Real>(ring: &[V3<R>]) -> Vec<R> {
    let n = ring.len();
    (0..n)
        .map(|j| norm(sub(ring[(j + 1) % n], ring[j])) * R::from_f64(BOHR_TO_ANGSTROM))
        .collect()
}

/// HOMA with its EN and GEO parts of the ring `ring` with the elements `z`.
pub fn homa<R: Real>(ring: &[V3<R>], z: &[u8]) -> Result<Homa<R>> {
    let n = ring.len();
    if n < 3 || z.len() != n {
        return Err(DescriptorError::new(
            "HOMA needs a ring of at least three atoms and their elements",
        ));
    }
    let lengths = ring_bond_lengths(ring);
    // Bond types in the order of their first bond.
    let mut types: Vec<((u8, u8), f64, f64, Vec<usize>)> = Vec::new();
    for j in 0..n {
        let (a, b) = (z[j], z[(j + 1) % n]);
        let key = if a <= b { (a, b) } else { (b, a) };
        let (r_opt, alpha) = homa_parameters(a, b).ok_or_else(|| {
            DescriptorError::new(format!(
                "HOMA has no parameters for the bond {}-{} (types: C-C, C-N, C-O, C-P, C-S, \
                 N-N, N-O)",
                symbol(a),
                symbol(b)
            ))
        })?;
        match types.iter_mut().find(|t| t.0 == key) {
            Some(t) => t.3.push(j),
            None => types.push((key, r_opt, alpha, vec![j])),
        }
    }
    let inv_n = R::one() / R::from_f64(n as f64);
    let mut en = R::zero();
    let mut geo = R::zero();
    for (_, r_opt, alpha, bonds) in &types {
        let count = R::from_f64(bonds.len() as f64);
        let mut mean = R::zero();
        for &j in bonds {
            mean += lengths[j];
        }
        mean = mean / count;
        let d = R::from_f64(*r_opt) - mean;
        en += R::from_f64(*alpha) * count * d * d;
        for &j in bonds {
            let e = lengths[j] - mean;
            geo += R::from_f64(*alpha) * e * e;
        }
    }
    let (en, geo) = (en * inv_n, geo * inv_n);
    Ok(Homa {
        homa: R::one() - en - geo,
        en,
        geo,
    })
}

/// Julg's aromaticity index `A = 1 - (225/n) sum_j (1 - R_j / R_mean)^2` of the ring `ring`.
pub fn julg_index<R: Real>(ring: &[V3<R>]) -> Result<R> {
    let n = ring.len();
    if n < 3 {
        return Err(DescriptorError::new(
            "Julg's index needs a ring of at least three atoms",
        ));
    }
    let lengths = ring_bond_lengths(ring);
    let count = R::from_f64(n as f64);
    let mut mean = R::zero();
    for r in &lengths {
        mean += *r;
    }
    mean = mean / count;
    let mut sum = R::zero();
    for r in &lengths {
        let d = R::one() - *r / mean;
        sum += d * d;
    }
    Ok(R::one() - R::from_f64(225.0) * sum / count)
}

/// Bird's aromaticity index (I5 or I6) of the ring `ring` with the elements `z`.
pub fn bird_index<R: Real>(ring: &[V3<R>], z: &[u8]) -> Result<R> {
    let n = ring.len();
    let vk = match n {
        5 => 35.0,
        6 => 33.3,
        _ => {
            return Err(DescriptorError::new(format!(
                "Bird's index is defined for rings of five and six members, not {n}"
            )))
        }
    };
    if z.len() != n {
        return Err(DescriptorError::new("Bird's index needs the elements"));
    }
    let lengths = ring_bond_lengths(ring);
    let mut orders = Vec::with_capacity(n);
    for j in 0..n {
        let (a, b) = (z[j], z[(j + 1) % n]);
        let (ga, gb) = gordy_constants(a, b).ok_or_else(|| {
            DescriptorError::new(format!(
                "Bird's index has no Gordy constants for the bond {}-{}",
                symbol(a),
                symbol(b)
            ))
        })?;
        orders.push(R::from_f64(ga) / (lengths[j] * lengths[j]) - R::from_f64(gb));
    }
    let count = R::from_f64(n as f64);
    let mut mean = R::zero();
    for o in &orders {
        mean += *o;
    }
    mean = mean / count;
    let mut var = R::zero();
    for o in &orders {
        var += (*o - mean) * (*o - mean);
    }
    let v = R::from_f64(100.0) / mean * (var / count).sqrt();
    Ok(R::from_f64(100.0) * (R::one() - v / R::from_f64(vk)))
}

/// The bond length alternation (Bohr) of the path `atoms`: the mean of the bonds 1, 3, 5, ...
/// less that of the bonds 2, 4, ...; `cyclic` closes the path into a ring (an even number of
/// members).
pub fn bond_length_alternation<R: Real>(atoms: &[V3<R>], cyclic: bool) -> Result<R> {
    let n = atoms.len();
    let bonds = if cyclic { n } else { n.saturating_sub(1) };
    if bonds < 2 || (cyclic && !n.is_multiple_of(2)) {
        return Err(DescriptorError::new(if cyclic {
            "the alternation around a ring needs an even number of members"
        } else {
            "the alternation along a chain needs at least three atoms"
        }));
    }
    let mut sums = [R::zero(); 2];
    let mut counts = [0usize; 2];
    for k in 0..bonds {
        let b = norm(sub(atoms[(k + 1) % n], atoms[k]));
        sums[k % 2] += b;
        counts[k % 2] += 1;
    }
    Ok(sums[0] / R::from_f64(counts[0] as f64) - sums[1] / R::from_f64(counts[1] as f64))
}

/// The puckering coordinates of Cremer and Pople.
#[derive(Debug, Clone)]
pub struct Puckering<R> {
    /// The total amplitude `Q` (Bohr).
    pub total: R,
    /// `(m, q_m cos phi_m, q_m sin phi_m)` for `2 <= m <= (N-1)/2`.
    pub pairs: Vec<(usize, R, R)>,
    /// `q_{N/2}` for an even number of members.
    pub half: Option<R>,
}

/// The puckering coordinates of the ring `ring`.
pub fn puckering<R: Real>(ring: &[V3<R>]) -> Result<Puckering<R>> {
    let n = ring.len();
    if n < 4 {
        return Err(DescriptorError::new(
            "puckering coordinates need a ring of at least four members",
        ));
    }
    let f = ring_frame(ring)?;
    let mut total = R::zero();
    for z in &f.heights {
        total += *z * *z;
    }
    let mut pairs = Vec::new();
    let w = libm::sqrt(2.0 / n as f64);
    for m in 2..=(n - 1) / 2 {
        let mut c = R::zero();
        let mut s = R::zero();
        for (j, z) in f.heights.iter().enumerate() {
            let t = 2.0 * PI * (m * j) as f64 / n as f64;
            c += *z * R::from_f64(libm::cos(t));
            s -= *z * R::from_f64(libm::sin(t));
        }
        pairs.push((m, c * R::from_f64(w), s * R::from_f64(w)));
    }
    let half = n.is_multiple_of(2).then(|| {
        let mut q = R::zero();
        for (j, z) in f.heights.iter().enumerate() {
            q += if j.is_multiple_of(2) { *z } else { -*z };
        }
        q / R::from_f64(libm::sqrt(n as f64))
    });
    Ok(Puckering {
        total: total.sqrt(),
        pairs,
        half,
    })
}

/// The total puckering amplitude `Q` (Bohr).
pub fn puckering_amplitude<R: Real>(ring: &[V3<R>]) -> Result<R> {
    Ok(puckering(ring)?.total)
}

/// `theta` of a six-membered ring (rad, in `[0, pi]`).
pub fn puckering_theta<R: Real>(ring: &[V3<R>]) -> Result<R> {
    if ring.len() != 6 {
        return Err(DescriptorError::new(
            "the puckering angle theta is that of six-membered rings",
        ));
    }
    let p = puckering(ring)?;
    let (_, c, s) = p.pairs[0];
    let q2 = (c * c + s * s).sqrt();
    let q3 = p.half.unwrap_or(R::zero());
    Ok(q2.atan2(q3))
}

/// The phase `phi_2` (rad, in `[0, 2 pi)`) of a ring of at least five members.
pub fn puckering_phi<R: Real>(ring: &[V3<R>]) -> Result<R> {
    if ring.len() < 5 {
        return Err(DescriptorError::new(
            "the puckering phase phi_2 needs a ring of at least five members",
        ));
    }
    let p = puckering(ring)?;
    let (_, c, s) = p.pairs[0];
    let phi = s.atan2(c);
    Ok(if phi.val() < 0.0 {
        phi + R::from_f64(2.0 * PI)
    } else {
        phi
    })
}

/// The angle (rad, in `[0, pi/2]`) between the planes of two rings.
pub fn plane_angle<R: Real>(a: &[V3<R>], b: &[V3<R>]) -> Result<R> {
    let (fa, fb) = (ring_frame(a)?, ring_frame(b)?);
    let c = dot(fa.normal, fb.normal);
    let c = if c.val() < 0.0 { -c } else { c };
    let s2 = norm2(cross(fa.normal, fb.normal));
    let s = if s2.val() <= 1e-28 {
        R::from_f64(s2.val().max(0.0).sqrt())
    } else {
        s2.sqrt()
    };
    Ok(s.atan2(c))
}

/// The geometry of a point `p` over a ring: distance to the centroid, height over the plane,
/// offset in the plane and the angle between `p - c` and the normal.
#[derive(Debug, Clone, Copy)]
pub struct OverRing<R> {
    /// `|p - c|`.
    pub distance: R,
    /// `|n . (p - c)|`.
    pub height: R,
    /// `sqrt(|p - c|^2 - (n . (p - c))^2)`.
    pub offset: R,
    /// `atan2(offset, height)`, in `[0, pi/2]`.
    pub slip_angle: R,
}

/// The geometry of the point `p` over the ring `ring`.
pub fn over_ring<R: Real>(ring: &[V3<R>], p: V3<R>) -> Result<OverRing<R>> {
    let f = ring_frame(ring)?;
    let d = sub(p, f.centroid);
    let h = dot(d, f.normal);
    let height = if h.val() < 0.0 { -h } else { h };
    let d2 = norm2(d);
    let o2 = d2 - h * h;
    let offset = if o2.val() <= 1e-24 * (1.0 + d2.val()) {
        R::from_f64(o2.val().max(0.0).sqrt())
    } else {
        o2.sqrt()
    };
    Ok(OverRing {
        distance: d2.sqrt(),
        height,
        offset,
        slip_angle: offset.atan2(height),
    })
}

/// The C-H...centroid angle (rad) at the hydrogen `h` bonded to `c` over the ring `ring`.
pub fn ch_pi_angle<R: Real>(ring: &[V3<R>], c: V3<R>, h: V3<R>) -> Result<R> {
    let f = ring_frame(ring)?;
    Ok(bond_angle(c, h, f.centroid))
}

/// The distances from the point `m` to every ring atom: their mean and standard deviation.
pub fn distances_to_ring<R: Real>(ring: &[V3<R>], m: V3<R>) -> Result<(R, R)> {
    if ring.is_empty() {
        return Err(DescriptorError::new("no ring atoms"));
    }
    let d: Vec<R> = ring.iter().map(|p| norm(sub(*p, m))).collect();
    let count = R::from_f64(d.len() as f64);
    let mut mean = R::zero();
    for v in &d {
        mean += *v;
    }
    mean = mean / count;
    let mut var = R::zero();
    for v in &d {
        var += (*v - mean) * (*v - mean);
    }
    let var = var / count;
    let sd = if var.val() <= 1e-24 * (1.0 + mean.val() * mean.val()) {
        R::from_f64(var.val().max(0.0).sqrt())
    } else {
        var.sqrt()
    };
    Ok((mean, sd))
}

/// The POAV1 pyramidalization angle (rad) of the centre `c` with the neighbours `n`.
pub fn poav_pyramidalization<R: Real>(c: V3<R>, n: [V3<R>; 3]) -> Result<R> {
    let u: [V3<R>; 3] = core::array::from_fn(|k| unit(sub(n[k], c)));
    if u.iter().any(|v| norm2(*v).val() == 0.0) {
        return Err(DescriptorError::new("POAV: a neighbour sits on the centre"));
    }
    let v = cross(sub(u[1], u[0]), sub(u[2], u[0]));
    if norm2(v).val() <= 1e-24 {
        return Err(DescriptorError::new(
            "POAV: the tips of the bond vectors are on a line",
        ));
    }
    let sum = add(add(u[0], u[1]), u[2]);
    let v = if dot(v, sum).val() > 0.0 {
        scale(v, -R::one())
    } else {
        v
    };
    Ok(angle(v, u[0]) - R::from_f64(PI / 2.0))
}

/// The torsion `a-b-c-d` (rad).
pub fn torsion<R: Real>(a: V3<R>, b: V3<R>, c: V3<R>, d: V3<R>) -> R {
    dihedral(a, b, c, d)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::elements::ANGSTROM_TO_BOHR;

    /// A regular ring of `n` atoms of bond length `bond` (Angstrom), in the xy-plane, given in
    /// Bohr.
    pub(crate) fn regular_ring(n: usize, bond: f64) -> Vec<[f64; 3]> {
        let r = bond / (2.0 * libm::sin(PI / n as f64)) * ANGSTROM_TO_BOHR;
        (0..n)
            .map(|j| {
                let t = 2.0 * PI * j as f64 / n as f64;
                [r * libm::cos(t), r * libm::sin(t), 0.0]
            })
            .collect()
    }

    #[test]
    fn benzene_is_planar_and_aromatic() {
        let ring = regular_ring(6, 1.388);
        let z = [6u8; 6];
        let h = homa(&ring, &z).unwrap();
        assert!((h.homa - 1.0).abs() < 1e-12, "{h:?}");
        assert!(h.en.abs() < 1e-12 && h.geo.abs() < 1e-12);
        // At 1.397 Angstrom (benzene in the gas phase): 1 - 257.7 * 0.009^2.
        let h = homa(&regular_ring(6, 1.397), &z).unwrap();
        assert!(
            (h.homa - (1.0 - 257.7 * 0.009f64.powi(2))).abs() < 1e-9,
            "{h:?}"
        );
        assert!((h.homa + h.en + h.geo - 1.0).abs() < 1e-14 && h.geo.abs() < 1e-12);
        assert!(planarity_rms(&ring).unwrap() < 1e-12);
        assert!(inertia_planarity(&ring).unwrap().abs() < 1e-12);
        // A regular ring has equal bond orders: I6 = 100.
        assert!((bird_index(&ring, &z).unwrap() - 100.0).abs() < 1e-9);
        assert!(bond_length_alternation(&ring, true).unwrap().abs() < 1e-12);
        assert!((julg_index(&ring).unwrap() - 1.0).abs() < 1e-14);
        // The normal: the atoms run counterclockwise in the xy-plane, the normal is -z.
        let f = ring_frame(&ring).unwrap();
        assert!((f.normal[2] + 1.0).abs() < 1e-14, "{:?}", f.normal);
    }

    /// A Kekule ring of the lengths of the parameters of HOMA has HOMA = 0, I6 = 0 when its
    /// Gordy bond orders are 1 and 2, and EN = 0 at the mean length R_opt.
    #[test]
    fn a_kekule_ring_is_not_aromatic() {
        // Alternating 1.467 / 1.349 Angstrom with 120-degree angles.
        let mut ring = vec![[0.0f64; 3]];
        let mut dir: f64 = 0.0;
        for k in 0..5 {
            let b = if k % 2 == 0 { 1.467 } else { 1.349 } * ANGSTROM_TO_BOHR;
            let last = ring[ring.len() - 1];
            ring.push([
                last[0] + b * libm::cos(dir),
                last[1] + b * libm::sin(dir),
                0.0,
            ]);
            dir += PI / 3.0;
        }
        let z = [6u8; 6];
        let h = homa(&ring, &z).unwrap();
        // The sixth bond closes the hexagon of equal angles: 1.349 again.
        assert!(h.homa.abs() < 2e-3, "{h:?}");
        // GEO = alpha 0.059^2 = 0.897, EN = alpha 0.020^2 = 0.103 (mean length 1.408).
        assert!((h.geo - 257.7 * 0.059f64.powi(2)).abs() < 1e-3, "{h:?}");
        assert!((h.en - 257.7 * 0.020f64.powi(2)).abs() < 1e-3, "{h:?}");
        let bla = bond_length_alternation(&ring, true).unwrap() * BOHR_TO_ANGSTROM;
        assert!((bla - 0.118).abs() < 1e-9, "{bla}");
        // Julg: the Kekule ring of 1.33 and 1.52 Angstrom has A = 0.
        let mut julg = vec![[0.0f64; 3]];
        let mut dir: f64 = 0.0;
        for k in 0..5 {
            let b = if k % 2 == 0 { 1.52 } else { 1.33 } * ANGSTROM_TO_BOHR;
            let last = julg[julg.len() - 1];
            julg.push([
                last[0] + b * libm::cos(dir),
                last[1] + b * libm::sin(dir),
                0.0,
            ]);
            dir += PI / 3.0;
        }
        let a = julg_index(&julg).unwrap();
        assert!(a.abs() < 1e-12, "{a}");
        // Gordy orders 1 and 2 exactly: V = V_K up to the rounding of 33.3.
        let (a, b) = gordy_constants(6, 6).unwrap();
        let r1 = (a / (1.0 + b)).sqrt();
        let r2 = (a / (2.0 + b)).sqrt();
        let mut kekule = vec![[0.0f64; 3]];
        let mut dir: f64 = 0.0;
        for k in 0..5 {
            let len = if k % 2 == 0 { r1 } else { r2 } * ANGSTROM_TO_BOHR;
            let last = kekule[kekule.len() - 1];
            kekule.push([
                last[0] + len * libm::cos(dir),
                last[1] + len * libm::sin(dir),
                0.0,
            ]);
            dir += PI / 3.0;
        }
        let i6 = bird_index(&kekule, &z).unwrap();
        assert!(i6.abs() < 0.2, "{i6}");
    }

    /// Chair cyclohexane: theta 0 or 180 degrees, Q from the heights; a boat: theta 90.
    #[test]
    fn cyclohexane_puckering() {
        let (r, h) = (1.45 * ANGSTROM_TO_BOHR, 0.25 * ANGSTROM_TO_BOHR);
        let chair: Vec<[f64; 3]> = (0..6)
            .map(|j| {
                let t = PI / 3.0 * j as f64;
                [
                    r * libm::cos(t),
                    r * libm::sin(t),
                    if j % 2 == 0 { h } else { -h },
                ]
            })
            .collect();
        let theta = puckering_theta(&chair).unwrap().to_degrees();
        assert!(theta < 1e-6 || (180.0 - theta) < 1e-6, "{theta}");
        assert!((puckering_amplitude(&chair).unwrap() - h * 6f64.sqrt()).abs() < 1e-12);
        // Numbered from the next atom, the other chair angle.
        let shifted: Vec<[f64; 3]> = (0..6).map(|j| chair[(j + 1) % 6]).collect();
        let back = puckering_theta(&shifted).unwrap().to_degrees();
        assert!((theta + back - 180.0).abs() < 1e-6, "{theta} {back}");
        // A boat: atoms 0 and 3 up.
        let boat: Vec<[f64; 3]> = (0..6)
            .map(|j| {
                let t = PI / 3.0 * j as f64;
                [
                    r * libm::cos(t),
                    r * libm::sin(t),
                    if j % 3 == 0 { h } else { -h / 2.0 },
                ]
            })
            .collect();
        let theta = puckering_theta(&boat).unwrap().to_degrees();
        assert!((theta - 90.0).abs() < 1e-6, "{theta}");
        let phi = puckering_phi(&boat).unwrap().to_degrees();
        assert!((0.0..360.0).contains(&phi));
        assert!(planarity_rms(&chair).unwrap() > 0.0);
        let dev = max_deviation(&chair, f64::INFINITY).unwrap();
        assert!((dev - h).abs() < 1e-12);
        for beta in [10.0, 100.0, 1e4] {
            let smooth = max_deviation(&chair, beta).unwrap();
            assert!(smooth >= h && smooth - h <= 12f64.ln() / beta + 1e-12);
        }
        assert!(inertia_planarity(&chair).unwrap() > 0.0);
    }

    #[test]
    fn eigenvalues_of_a_symmetric_matrix() {
        let a = [[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]];
        let e = symmetric3_eigenvalues(a);
        for l in e {
            let (p, _) = characteristic(&a, l);
            assert!(p.abs() < 1e-12, "{l}: {p}");
        }
        assert!(e[0] <= e[1] && e[1] <= e[2]);
        assert!((e.iter().sum::<f64>() - 9.0).abs() < 1e-12);
        assert!((symmetric3_eigenvalue(&a, 0) - e[0]).abs() < 1e-14);
    }

    #[test]
    fn contacts_over_a_ring() {
        let ring = regular_ring(6, 1.39);
        let p = [1.0, 0.0, 6.0];
        let o = over_ring(&ring, p).unwrap();
        assert!((o.height - 6.0).abs() < 1e-12 && (o.offset - 1.0).abs() < 1e-12);
        assert!((o.distance - 37f64.sqrt()).abs() < 1e-12);
        assert!((o.slip_angle - (1.0f64).atan2(6.0)).abs() < 1e-12);
        let (mean, sd) = distances_to_ring(&ring, [0.0, 0.0, 3.0]).unwrap();
        let r = norm(ring[0]);
        assert!((mean - (r * r + 9.0).sqrt()).abs() < 1e-12 && sd < 1e-9);
        // Two parallel rings: a plane angle of zero; perpendicular: 90 degrees.
        let up: Vec<[f64; 3]> = ring.iter().map(|p| [p[0], p[1], p[2] + 7.0]).collect();
        assert!(plane_angle(&ring, &up).unwrap() < 1e-7);
        let side: Vec<[f64; 3]> = ring.iter().map(|p| [p[2] + 9.0, p[1], p[0]]).collect();
        assert!((plane_angle(&ring, &side).unwrap() - PI / 2.0).abs() < 1e-12);
    }

    #[test]
    fn poav_of_planar_and_tetrahedral_centres() {
        let planar = [
            [1.0, 0.0, 0.0],
            [-0.5, 0.75f64.sqrt(), 0.0],
            [-0.5, -(0.75f64.sqrt()), 0.0],
        ];
        let p = poav_pyramidalization([0.0; 3], planar).unwrap();
        assert!(p.abs() < 1e-12, "{p}");
        // A tetrahedral centre: theta_sigma_pi = 109.47 degrees, 19.47 degrees of
        // pyramidalization.
        let t = [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]];
        let p = poav_pyramidalization([0.0; 3], t).unwrap().to_degrees();
        assert!((p - 19.471_220_634_490_7).abs() < 1e-9, "{p}");
    }
}
