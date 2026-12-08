//! One-electron integrals over contracted spherical Gaussian functions: overlap, first and
//! second moments, and the potential `1/|r - C|` of unit point charges, for the moments of the
//! density and the electrostatic potential at the nuclei ([`crate::electronic`]).
//!
//! The method of L. E. McMurchie and E. R. Davidson (J. Comput. Phys. 1978, 26, 218, DOI:
//! 10.1016/0021-9991(78)90092-X), as set out in T. Helgaker, P. Jorgensen, J. Olsen, Molecular
//! Electronic-Structure Theory (Wiley, 2000), chapter 9: the product of two Cartesian Gaussians is
//! expanded in Hermite Gaussians with the coefficients `E^ij_t` (their recurrences in the
//! coordinate along each axis); overlaps are `E^ij_0 sqrt(pi/p)`, moments about a point `C` use
//! the Hermite moments `M^e_t` (`M^0_t = delta_t0 sqrt(pi/p)`,
//! `M^(e+1)_t = t M^e_(t-1) + X_PC M^e_t + M^e_(t+1) / (2p)`), and the potential of a point charge
//! is `(2 pi / p) sum E^ij_t E^kl_u E^mn_v R_tuv` with the Hermite integrals `R_tuv` from the Boys
//! function `F_n(T)` (a series and downward recursion below `T = 30`, the error function and
//! upward recursion above).
//!
//! The spherical functions are the real solid harmonics `S_lm` of Helgaker, Jorgensen and Olsen
//! (their eq. 6.4.47-6.4.50) in the order `m = -l, ..., l` with their signs: p as y, z, x; d as
//! xy, yz, 2z^2 - x^2 - y^2, xz, x^2 - y^2; f from y(3x^2 - y^2) to x(x^2 - 3y^2), the convention of
//! the orbitals of mopt-rs. A shell may instead hold the Cartesian functions `x^i y^j z^k`
//! (`i + j + k = l`, `(l + 1)(l + 2)/2` of them in the order of [`cartesians`]: `i` from `l` down,
//! then `j` from `l - i` down; d as xx, xy, xz, yy, yz, zz), as the Cartesian shells of Molden,
//! fchk, wfn and wfx files. Every primitive is normalized, the contraction coefficients are
//! those of normalized primitives, and every contracted function, spherical or Cartesian, is
//! normalized on its own (numerically, with the overlap of this module).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use core::f64::consts::PI;

use crate::error::{DescriptorError, Result};
use crate::matrix::Matrix;

/// A contracted shell of spherical (or Cartesian) Gaussian functions.
#[derive(Debug, Clone, PartialEq)]
pub struct Shell {
    /// Its centre (Bohr).
    pub center: [f64; 3],
    /// The angular momentum.
    pub l: usize,
    /// The exponents (Bohr^-2).
    pub exponents: Vec<f64>,
    /// The coefficients of the normalized primitives.
    pub coefficients: Vec<f64>,
    /// The Cartesian functions of [`cartesians`] instead of the spherical ones.
    pub cartesian: bool,
}

impl Shell {
    /// The number of its functions.
    pub fn len(&self) -> usize {
        function_count(self.l, self.cartesian)
    }

    /// Whether it has no functions (never: an s shell has one).
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// The number of functions of a shell of angular momentum `l`: `2l + 1` spherical ones or
/// `(l + 1)(l + 2)/2` Cartesian ones.
pub fn function_count(l: usize, cartesian: bool) -> usize {
    if cartesian {
        (l + 1) * (l + 2) / 2
    } else {
        2 * l + 1
    }
}

/// The Cartesian powers `(i, j, k)` with `i + j + k = l`, in the order of the Cartesian
/// functions of a shell.
pub fn cartesians(l: usize) -> Vec<[usize; 3]> {
    let mut out = Vec::new();
    for i in (0..=l).rev() {
        for j in (0..=l - i).rev() {
            out.push([i, j, l - i - j]);
        }
    }
    out
}

fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let mut r = 1.0;
    for i in 0..k {
        r = r * (n - i) as f64 / (i + 1) as f64;
    }
    r
}

/// The coefficients of the real solid harmonics of degree `l` (rows `m = -l..l`) on the
/// Cartesian monomials of [`cartesians`] (without the normalization, which is applied
/// numerically).
fn solid_harmonics(l: usize) -> Vec<Vec<f64>> {
    let cart = cartesians(l);
    let mut rows = Vec::with_capacity(2 * l + 1);
    for m in -(l as i64)..=(l as i64) {
        let am = m.unsigned_abs() as usize;
        // v runs over integers (m >= 0) or half-integers (m < 0); w = 2v.
        let wm = usize::from(m < 0);
        let mut row = vec![0.0; cart.len()];
        for t in 0..=(l - am) / 2 {
            for u in 0..=t {
                let mut w = wm;
                // v from v_m to floor(|m|/2 - v_m) + v_m.
                let w_max = 2 * ((am as f64 / 2.0 - wm as f64 / 2.0).floor() as usize) + wm;
                while w <= w_max {
                    let sign_exp = t + (w - wm) / 2;
                    let sign = if sign_exp.is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    let c = sign
                        * 0.25f64.powi(t as i32)
                        * binomial(l, t)
                        * binomial(l - t, am + t)
                        * binomial(t, u)
                        * binomial(am, w);
                    let px = 2 * t + am - 2 * u - w;
                    let py = 2 * u + w;
                    let pz = l - 2 * t - am;
                    if let Some(k) = cart.iter().position(|c3| *c3 == [px, py, pz]) {
                        row[k] += c;
                    }
                    w += 2;
                }
            }
        }
        rows.push(row);
    }
    rows
}

/// The Hermite coefficients `E[i][j][t]` along one axis.
fn hermite(la: usize, lb: usize, a: f64, b: f64, xa: f64, xb: f64) -> Vec<Vec<Vec<f64>>> {
    let p = a + b;
    let mu = a * b / p;
    let xab = xa - xb;
    let xp = (a * xa + b * xb) / p;
    let (xpa, xpb) = (xp - xa, xp - xb);
    let tmax = la + lb + 1;
    let mut e = vec![vec![vec![0.0; tmax + 1]; lb + 1]; la + 1];
    e[0][0][0] = libm::exp(-mu * xab * xab);
    let get = |e: &Vec<Vec<Vec<f64>>>, i: usize, j: usize, t: i64| -> f64 {
        if t < 0 || t as usize > i + j {
            0.0
        } else {
            e[i][j][t as usize]
        }
    };
    for i in 0..=la {
        for j in 0..=lb {
            if i == 0 && j == 0 {
                continue;
            }
            for t in 0..=(i + j) {
                let ti = t as i64;
                e[i][j][t] = if i > 0 {
                    get(&e, i - 1, j, ti - 1) / (2.0 * p)
                        + xpa * get(&e, i - 1, j, ti)
                        + (ti + 1) as f64 * get(&e, i - 1, j, ti + 1)
                } else {
                    get(&e, i, j - 1, ti - 1) / (2.0 * p)
                        + xpb * get(&e, i, j - 1, ti)
                        + (ti + 1) as f64 * get(&e, i, j - 1, ti + 1)
                };
            }
        }
    }
    e
}

/// The Hermite moments `M^e_t` (`e <= 2`, `t <= e`) about the coordinate `xc` for the centre
/// `xp` and exponent `p`.
fn hermite_moments(p: f64, xp: f64, xc: f64) -> [[f64; 3]; 3] {
    let x = xp - xc;
    let s = libm::sqrt(PI / p);
    let mut m = [[0.0; 3]; 3];
    m[0][0] = s;
    for e in 0..2 {
        for t in 0..=e + 1 {
            let lower = if t > 0 { t as f64 * m[e][t - 1] } else { 0.0 };
            let same = if t <= e { x * m[e][t] } else { 0.0 };
            let upper = if t < e { m[e][t + 1] / (2.0 * p) } else { 0.0 };
            m[e + 1][t] = lower + same + upper;
        }
    }
    m
}

/// The Boys functions `F_0(t) .. F_nmax(t)`.
pub fn boys(nmax: usize, t: f64) -> Vec<f64> {
    let mut f = vec![0.0; nmax + 1];
    if t < 1e-14 {
        for (n, v) in f.iter_mut().enumerate() {
            *v = 1.0 / (2 * n + 1) as f64;
        }
        return f;
    }
    let et = libm::exp(-t);
    if t > 30.0 {
        f[0] = 0.5 * libm::sqrt(PI / t) * libm::erf(libm::sqrt(t));
        for n in 0..nmax {
            f[n + 1] = ((2 * n + 1) as f64 * f[n] - et) / (2.0 * t);
        }
        return f;
    }
    // The series for F_nmax, then downward.
    let mut term = 1.0 / (2 * nmax + 1) as f64;
    let mut sum = term;
    let mut k = 1;
    while term > 1e-17 * sum && k < 1000 {
        term *= 2.0 * t / (2 * nmax + 2 * k + 1) as f64;
        sum += term;
        k += 1;
    }
    f[nmax] = et * sum;
    for n in (0..nmax).rev() {
        f[n] = (2.0 * t * f[n + 1] + et) / (2 * n + 1) as f64;
    }
    f
}

/// The Hermite integrals `R_tuv` (`t + u + v <= l`) for exponent `p` and `PC = P - C`.
fn hermite_coulomb(l: usize, p: f64, pc: [f64; 3]) -> Vec<f64> {
    let d = l + 1;
    let at = |n: usize, t: usize, u: usize, v: usize| ((n * d + t) * d + u) * d + v;
    let mut r = vec![0.0; d * d * d * d];
    let t2 = p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
    let f = boys(l, t2);
    let mut scale = 1.0;
    for n in 0..=l {
        r[at(n, 0, 0, 0)] = scale * f[n];
        scale *= -2.0 * p;
    }
    for total in 1..=l {
        for n in 0..=l - total {
            for t in 0..=total {
                for u in 0..=total - t {
                    let v = total - t - u;
                    let val = if t > 0 {
                        let a = if t >= 2 {
                            (t - 1) as f64 * r[at(n + 1, t - 2, u, v)]
                        } else {
                            0.0
                        };
                        a + pc[0] * r[at(n + 1, t - 1, u, v)]
                    } else if u > 0 {
                        let a = if u >= 2 {
                            (u - 1) as f64 * r[at(n + 1, t, u - 2, v)]
                        } else {
                            0.0
                        };
                        a + pc[1] * r[at(n + 1, t, u - 1, v)]
                    } else {
                        let a = if v >= 2 {
                            (v - 1) as f64 * r[at(n + 1, t, u, v - 2)]
                        } else {
                            0.0
                        };
                        a + pc[2] * r[at(n + 1, t, u, v - 1)]
                    };
                    r[at(n, t, u, v)] = val;
                }
            }
        }
    }
    (0..d * d * d).map(|k| r[k]).collect()
}

/// What to integrate.
#[derive(Debug, Clone)]
pub enum Operator {
    /// The overlap.
    Overlap,
    /// The first moments `x_k - O_k` about `O` (three matrices).
    Dipole([f64; 3]),
    /// The second moments `(x_a - O_a)(x_b - O_b)` about `O` (six matrices: xx, yy, zz, xy,
    /// xz, yz).
    SecondMoments([f64; 3]),
    /// The potential `1/|r - C|` of every point `C` (one matrix each).
    Potential(Vec<[f64; 3]>),
}

impl Operator {
    fn count(&self) -> usize {
        match self {
            Self::Overlap => 1,
            Self::Dipole(_) => 3,
            Self::SecondMoments(_) => 6,
            Self::Potential(c) => c.len(),
        }
    }
}

/// The Cartesian integrals of two primitives (`ncart_a x ncart_b` per operator component).
fn primitive_pair(a: &Shell, pa: usize, b: &Shell, pb: usize, op: &Operator) -> Vec<Vec<Vec<f64>>> {
    let (ea, eb) = (a.exponents[pa], b.exponents[pb]);
    let (ca, cb) = (cartesians(a.l), cartesians(b.l));
    let p = ea + eb;
    let e: Vec<Vec<Vec<Vec<f64>>>> = (0..3)
        .map(|k| hermite(a.l, b.l, ea, eb, a.center[k], b.center[k]))
        .collect();
    let pc: [f64; 3] = core::array::from_fn(|k| (ea * a.center[k] + eb * b.center[k]) / p);
    let mut out = vec![vec![vec![0.0; cb.len()]; ca.len()]; op.count()];
    // One-dimensional moments up to second order per axis.
    let moments = |origin: [f64; 3]| -> Vec<[[f64; 3]; 3]> {
        (0..3)
            .map(|k| hermite_moments(p, pc[k], origin[k]))
            .collect()
    };
    let one_d = |k: usize, i: usize, j: usize, mom: &[[f64; 3]; 3], order: usize| -> f64 {
        let mut s = 0.0;
        for t in 0..=order.min(i + j) {
            s += e[k][i][j][t] * mom[order][t];
        }
        s
    };
    match op {
        Operator::Overlap | Operator::Dipole(_) | Operator::SecondMoments(_) => {
            let origin = match op {
                Operator::Dipole(o) | Operator::SecondMoments(o) => *o,
                _ => [0.0; 3],
            };
            let mom = moments(origin);
            for (x, pa3) in ca.iter().enumerate() {
                for (y, pb3) in cb.iter().enumerate() {
                    let d: Vec<[f64; 3]> = (0..3)
                        .map(|k| {
                            [
                                one_d(k, pa3[k], pb3[k], &mom[k], 0),
                                one_d(k, pa3[k], pb3[k], &mom[k], 1),
                                one_d(k, pa3[k], pb3[k], &mom[k], 2),
                            ]
                        })
                        .collect();
                    match op {
                        Operator::Overlap => out[0][x][y] = d[0][0] * d[1][0] * d[2][0],
                        Operator::Dipole(_) => {
                            out[0][x][y] = d[0][1] * d[1][0] * d[2][0];
                            out[1][x][y] = d[0][0] * d[1][1] * d[2][0];
                            out[2][x][y] = d[0][0] * d[1][0] * d[2][1];
                        }
                        _ => {
                            out[0][x][y] = d[0][2] * d[1][0] * d[2][0];
                            out[1][x][y] = d[0][0] * d[1][2] * d[2][0];
                            out[2][x][y] = d[0][0] * d[1][0] * d[2][2];
                            out[3][x][y] = d[0][1] * d[1][1] * d[2][0];
                            out[4][x][y] = d[0][1] * d[1][0] * d[2][1];
                            out[5][x][y] = d[0][0] * d[1][1] * d[2][1];
                        }
                    }
                }
            }
        }
        Operator::Potential(points) => {
            let l = a.l + b.l;
            let d = l + 1;
            for (k, c) in points.iter().enumerate() {
                let r = hermite_coulomb(l, p, [pc[0] - c[0], pc[1] - c[1], pc[2] - c[2]]);
                for (x, pa3) in ca.iter().enumerate() {
                    for (y, pb3) in cb.iter().enumerate() {
                        let mut s = 0.0;
                        for t in 0..=pa3[0] + pb3[0] {
                            for u in 0..=pa3[1] + pb3[1] {
                                for v in 0..=pa3[2] + pb3[2] {
                                    s += e[0][pa3[0]][pb3[0]][t]
                                        * e[1][pa3[1]][pb3[1]][u]
                                        * e[2][pa3[2]][pb3[2]][v]
                                        * r[(t * d + u) * d + v];
                                }
                            }
                        }
                        out[k][x][y] = 2.0 * PI / p * s;
                    }
                }
            }
        }
    }
    out
}

/// A shell made ready: the factors of every primitive on the Cartesian monomials for every
/// spherical component, normalized.
#[derive(Debug, Clone)]
pub(crate) struct Prepared {
    pub(crate) shell: Shell,
    /// `weights[m][p][c]`: the factor of the Cartesian monomial `c` of primitive `p` in
    /// component `m`.
    pub(crate) weights: Vec<Vec<Vec<f64>>>,
}

pub(crate) fn prepare(shell: &Shell) -> Result<Prepared> {
    if shell.exponents.is_empty()
        || shell.exponents.len() != shell.coefficients.len()
        || shell.exponents.iter().any(|a| a.is_nan() || *a <= 0.0)
    {
        return Err(DescriptorError::new(
            "a shell needs positive exponents and one coefficient each",
        ));
    }
    let harm = if shell.cartesian {
        let n = function_count(shell.l, true);
        (0..n)
            .map(|c| (0..n).map(|d| f64::from(u8::from(c == d))).collect())
            .collect()
    } else {
        solid_harmonics(shell.l)
    };
    let np = shell.exponents.len();
    // The self-overlap of every primitive component, then of the contraction.
    let mut weights = Vec::with_capacity(harm.len());
    for row in &harm {
        let mut w = Vec::with_capacity(np);
        for p in 0..np {
            let s = primitive_pair(shell, p, shell, p, &Operator::Overlap);
            let mut norm = 0.0;
            for (x, cx) in row.iter().enumerate() {
                for (y, cy) in row.iter().enumerate() {
                    norm += cx * cy * s[0][x][y];
                }
            }
            if norm.is_nan() || norm <= 0.0 {
                return Err(DescriptorError::new("a primitive of zero norm"));
            }
            let f = shell.coefficients[p] / norm.sqrt();
            w.push(row.iter().map(|c| c * f).collect::<Vec<f64>>());
        }
        let mut total = 0.0;
        for p in 0..np {
            for q in 0..np {
                let s = primitive_pair(shell, p, shell, q, &Operator::Overlap);
                for (x, cx) in w[p].iter().enumerate() {
                    for (y, cy) in w[q].iter().enumerate() {
                        total += cx * cy * s[0][x][y];
                    }
                }
            }
        }
        if total.is_nan() || total <= 0.0 {
            return Err(DescriptorError::new("a contracted function of zero norm"));
        }
        let f = 1.0 / total.sqrt();
        weights.push(
            w.into_iter()
                .map(|v| v.iter().map(|c| c * f).collect())
                .collect(),
        );
    }
    Ok(Prepared {
        shell: shell.clone(),
        weights,
    })
}

/// The integrals of `op` over the basis `shells` (spherical functions shell by shell, `2l + 1`
/// each in the order `m = -l..l`, or the Cartesian ones of a Cartesian shell): one matrix per
/// component of the operator.
pub fn integrals(shells: &[Shell], op: &Operator) -> Result<Vec<Matrix>> {
    let prepared: Vec<Prepared> = shells.iter().map(prepare).collect::<Result<_>>()?;
    let offsets: Vec<usize> = prepared
        .iter()
        .scan(0, |acc, p| {
            let o = *acc;
            *acc += p.weights.len();
            Some(o)
        })
        .collect();
    let n: usize = prepared.iter().map(|p| p.weights.len()).sum();
    let mut out = vec![Matrix::zeros(n, n); op.count()];
    for (ia, a) in prepared.iter().enumerate() {
        for (ib, b) in prepared.iter().enumerate().skip(ia) {
            let mut block = vec![vec![vec![0.0; b.weights.len()]; a.weights.len()]; op.count()];
            for pa in 0..a.shell.exponents.len() {
                for pb in 0..b.shell.exponents.len() {
                    let prim = primitive_pair(&a.shell, pa, &b.shell, pb, op);
                    for (k, comp) in prim.iter().enumerate() {
                        for (ma, wa) in a.weights.iter().enumerate() {
                            for (mb, wb) in b.weights.iter().enumerate() {
                                let mut s = 0.0;
                                for (x, cx) in wa[pa].iter().enumerate() {
                                    if *cx == 0.0 {
                                        continue;
                                    }
                                    for (y, cy) in wb[pb].iter().enumerate() {
                                        s += cx * cy * comp[x][y];
                                    }
                                }
                                block[k][ma][mb] += s;
                            }
                        }
                    }
                }
            }
            for (k, m) in out.iter_mut().enumerate() {
                for (ma, row) in block[k].iter().enumerate() {
                    for (mb, v) in row.iter().enumerate() {
                        m.set(offsets[ia] + ma, offsets[ib] + mb, *v);
                        m.set(offsets[ib] + mb, offsets[ia] + ma, *v);
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn shell(center: [f64; 3], l: usize, exps: &[f64], coefs: &[f64]) -> Shell {
        Shell {
            center,
            l,
            exponents: exps.to_vec(),
            coefficients: coefs.to_vec(),
            cartesian: false,
        }
    }

    #[test]
    fn solid_harmonics_have_the_signs_of_mopt_rs() {
        // d: xy, yz, 2z^2 - x^2 - y^2, xz, x^2 - y^2 (cartesians: xx, xy, xz, yy, yz, zz).
        let d = solid_harmonics(2);
        assert!(d[0][1] > 0.0 && d[0].iter().filter(|c| **c != 0.0).count() == 1);
        assert!(d[1][4] > 0.0);
        assert!(d[2][5] > 0.0 && d[2][0] < 0.0 && (d[2][0] - d[2][3]).abs() < 1e-15);
        assert!(d[3][2] > 0.0);
        assert!(d[4][0] > 0.0 && (d[4][0] + d[4][3]).abs() < 1e-15);
        let p = solid_harmonics(1);
        // p: y, z, x (cartesians x, y, z).
        assert!(p[0][1] > 0.0 && p[1][2] > 0.0 && p[2][0] > 0.0);
        let f = solid_harmonics(3);
        // f_-3 = y(3x^2 - y^2): x^2 y three times -y^3.
        let c = cartesians(3);
        let at = |pw: [usize; 3]| c.iter().position(|v| *v == pw).unwrap();
        assert!((f[0][at([2, 1, 0])] + 3.0 * f[0][at([0, 3, 0])]).abs() < 1e-12);
        assert!(f[0][at([2, 1, 0])] > 0.0);
        assert!(f[6][at([3, 0, 0])] > 0.0);
    }

    #[test]
    fn overlaps_moments_and_potentials_of_known_cases() {
        let a = 0.8;
        let b = 1.3;
        let r = [0.0, 0.3, 1.1];
        let shells = vec![
            shell([0.0; 3], 0, &[a], &[1.0]),
            shell(r, 0, &[b], &[1.0]),
            shell([0.0; 3], 1, &[a], &[1.0]),
            shell([0.0; 3], 2, &[0.7, 2.0], &[0.6, 0.5]),
            shell(r, 3, &[0.9], &[1.0]),
        ];
        let s = &integrals(&shells, &Operator::Overlap).unwrap()[0];
        let r2 = r.iter().map(|x| x * x).sum::<f64>();
        let exact = (2.0 * (a * b).sqrt() / (a + b)).powf(1.5) * (-a * b / (a + b) * r2).exp();
        assert!((s.get(0, 1) - exact).abs() < 1e-14, "{}", s.get(0, 1));
        for i in 0..s.rows {
            assert!((s.get(i, i) - 1.0).abs() < 1e-12, "{i}: {}", s.get(i, i));
        }
        // Components of one shell are orthogonal (p: 2..5, d: 5..10, f: 10..17).
        for (lo, hi) in [(2, 5), (5, 10), (10, 17)] {
            for i in lo..hi {
                for j in lo..i {
                    assert!(s.get(i, j).abs() < 1e-12, "{i} {j}: {}", s.get(i, j));
                }
            }
        }
        // <s|x|p_x> = 1 / (2 sqrt(a)) at one centre (p_x is the third p function).
        let d = integrals(&shells, &Operator::Dipole([0.0; 3])).unwrap();
        assert!((d[0].get(0, 4) - 0.5 / a.sqrt()).abs() < 1e-13);
        assert!(d[0].get(0, 2).abs() < 1e-14 && (d[1].get(0, 2) - 0.5 / a.sqrt()).abs() < 1e-13);
        // <s|r^2|s> = 3 / (4 a) at its centre.
        let q = integrals(&shells, &Operator::SecondMoments([0.0; 3])).unwrap();
        let r2s = q[0].get(0, 0) + q[1].get(0, 0) + q[2].get(0, 0);
        assert!((r2s - 0.75 / a).abs() < 1e-13);
        // <s|1/r|s> = 2 sqrt(2a/pi) at its centre; far away 1/R.
        let v = integrals(
            &shells,
            &Operator::Potential(vec![[0.0; 3], [0.0, 0.0, 400.0]]),
        )
        .unwrap();
        assert!((v[0].get(0, 0) - 2.0 * (2.0 * a / PI).sqrt()).abs() < 1e-13);
        assert!((v[1].get(0, 0) - 1.0 / 400.0).abs() < 1e-12);
        // The potential of a p function far away: 1/R times its norm.
        assert!((v[1].get(3, 3) - 1.0 / 400.0).abs() < 1e-7);
    }

    /// Cartesian d and f shells: every function normalized on its own; `xy` is the spherical
    /// `d-2` itself; the spherical d functions lie in the span of the Cartesian ones and are
    /// orthogonal to `x^2 + y^2 + z^2`.
    #[test]
    fn cartesian_shells_hold_the_spherical_functions() {
        let c = [0.2, -0.1, 0.4];
        let exps = [1.7, 0.45];
        let coefs = [0.5, 0.6];
        let mut cart = shell(c, 2, &exps, &coefs);
        cart.cartesian = true;
        let sph = shell(c, 2, &exps, &coefs);
        let mut f_cart = shell(c, 3, &[0.9], &[1.0]);
        f_cart.cartesian = true;
        assert_eq!((cart.len(), sph.len(), f_cart.len()), (6, 5, 10));
        let s = &integrals(&[cart, sph, f_cart], &Operator::Overlap).unwrap()[0];
        assert_eq!(s.rows, 21);
        for i in 0..21 {
            assert!((s.get(i, i) - 1.0).abs() < 1e-12, "{i}");
        }
        // Cartesian order xx, xy, xz, yy, yz, zz (0..6); spherical d-2 .. d+2 (6..11).
        assert!((s.get(1, 6) - 1.0).abs() < 1e-12);
        assert!((s.get(2, 9) - 1.0).abs() < 1e-12);
        // Each spherical function is a combination of the Cartesian ones: the projection on
        // their span keeps its norm.
        let cs = Matrix::from_fn(6, 6, |i, j| s.get(i, j));
        let inv = {
            let (w, v) = crate::matrix::symmetric_eigen(&cs).unwrap();
            Matrix::from_fn(6, 6, |i, j| {
                (0..6).map(|k| v.get(i, k) * v.get(j, k) / w[k]).sum()
            })
        };
        for m in 6..11 {
            let b: Vec<f64> = (0..6).map(|i| s.get(i, m)).collect();
            let mut kept = 0.0;
            for i in 0..6 {
                for j in 0..6 {
                    kept += b[i] * inv.get(i, j) * b[j];
                }
            }
            assert!((kept - 1.0).abs() < 1e-10, "{m}: {kept}");
            // r^2 = xx + yy + zz is orthogonal to every d function.
            let r2 = s.get(0, m) + s.get(3, m) + s.get(5, m);
            assert!(r2.abs() < 1e-12, "{m}: {r2}");
        }
    }

    #[test]
    fn boys_functions_by_both_routes() {
        for t in [0.0, 1e-3, 0.7, 5.0, 29.9, 30.1, 60.0] {
            let f = boys(6, t);
            // F_0 = sqrt(pi/t)/2 erf(sqrt t).
            let f0 = if t == 0.0 {
                1.0
            } else {
                0.5 * (PI / t).sqrt() * libm::erf(t.sqrt())
            };
            assert!((f[0] - f0).abs() < 1e-14, "{t}");
            // The recursion holds.
            for n in 0..6 {
                let lhs = (2 * n + 1) as f64 * f[n];
                let rhs = 2.0 * t * f[n + 1] + (-t).exp();
                assert!((lhs - rhs).abs() < 1e-13, "{t} {n}");
            }
        }
    }
}
