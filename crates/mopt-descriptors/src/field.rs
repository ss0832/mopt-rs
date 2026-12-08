//! Values of contracted spherical Gaussian functions, of molecular orbitals and of the electron
//! density (with its gradient) at points and on regular grids: the fields of the isosurfaces of
//! [`crate::isosurface`] and of the interaction regions of [`crate::igm`].
//!
//! The functions are those of [`crate::gaussian`]: real solid harmonics of T. Helgaker,
//! P. Jorgensen, J. Olsen, Molecular Electronic-Structure Theory (Wiley, 2000), eq. 6.4.47-6.4.50,
//! in the order `m = -l..l` (p as y, z, x), or the Cartesian functions of a Cartesian shell,
//! every primitive and every contracted function normalized. A function is `sum_p sum_c w[m][p][c] x^i y^j z^k exp(-a_p r^2)` with the
//! Cartesian monomials `c = (i, j, k)` of degree `l` about its centre; its gradient follows from
//! `d/dx (x^i exp(-a r^2)) = (i x^(i-1) - 2 a x^(i+1)) exp(-a r^2)`. A shell is skipped where
//! `a_min r^2 > 46` (its primitives below `1e-20`).
//!
//! The density is `sum_t w_t (sum_mu c_t,mu phi_mu)^2` over terms `t` with real coefficient
//! vectors: an orbital with its occupation, or the four real parts (real and imaginary parts of
//! the alpha and beta components) of a two-component spinor with its occupation.
//!
//! Grids are regular, with one spacing on the three axes; the point `(i, j, k)` is
//! `origin + spacing (i, j, k)` and has the index `i + nx (j + ny k)` (x fastest, z slowest: the
//! layers of one `k` are contiguous, for work split over layers).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use core::ops::Range;

use crate::error::{DescriptorError, Result};
use crate::gaussian::{cartesians, prepare, Prepared, Shell};

/// Beyond `a_min r^2` of this value a shell is taken as zero.
const SHELL_CUTOFF: f64 = 46.0;

/// A regular grid (Bohr).
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    /// The first point (Bohr).
    pub origin: [f64; 3],
    /// The distance between neighbouring points (Bohr).
    pub spacing: f64,
    /// The numbers of points along x, y and z.
    pub dims: [usize; 3],
}

impl Grid {
    /// The number of points.
    pub fn len(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Whether the grid has no points.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The index of the point `(i, j, k)`.
    pub fn index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.dims[0] * (j + self.dims[1] * k)
    }

    /// The position (Bohr) of the point `(i, j, k)`.
    pub fn point(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        [
            self.origin[0] + self.spacing * i as f64,
            self.origin[1] + self.spacing * j as f64,
            self.origin[2] + self.spacing * k as f64,
        ]
    }

    /// The points of one layer `k` (index order).
    pub fn layer_len(&self) -> usize {
        self.dims[0] * self.dims[1]
    }

    /// The box around `points` (Bohr) with `margin` on every side, at `spacing`, or at the
    /// smallest larger spacing that keeps the grid at `max_points` points at most.
    pub fn around(
        points: &[[f64; 3]],
        margin: f64,
        spacing: f64,
        max_points: usize,
    ) -> Result<Self> {
        if points.is_empty() {
            return Err(DescriptorError::new("a grid around no atoms"));
        }
        let usable = spacing > 0.0 && margin >= 0.0 && spacing.is_finite() && margin.is_finite();
        if !usable {
            return Err(DescriptorError::new(
                "a grid needs a positive spacing and a margin of zero or more",
            ));
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in points {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k] - margin);
                hi[k] = hi[k].max(p[k] + margin);
            }
        }
        if lo.iter().chain(hi.iter()).any(|v| !v.is_finite()) {
            return Err(DescriptorError::new("a position is not finite"));
        }
        let span: [f64; 3] = core::array::from_fn(|k| hi[k] - lo[k]);
        let mut h = spacing;
        loop {
            let dims: [usize; 3] = core::array::from_fn(|k| (span[k] / h).ceil() as usize + 1);
            let n = dims[0] * dims[1] * dims[2];
            if n <= max_points.max(8) {
                // Centred on the box.
                let origin: [f64; 3] =
                    core::array::from_fn(|k| lo[k] - 0.5 * ((dims[k] - 1) as f64 * h - span[k]));
                return Ok(Self {
                    origin,
                    spacing: h,
                    dims,
                });
            }
            h *= 1.05;
        }
    }
}

/// A basis ready for evaluation at points.
#[derive(Debug, Clone)]
pub struct BasisSet {
    shells: Vec<Prepared>,
    powers: Vec<Vec<[usize; 3]>>,
    offsets: Vec<usize>,
    reach: Vec<f64>,
    n: usize,
}

impl BasisSet {
    /// The basis of `shells` (spherical functions shell by shell, `2l + 1` each in the order
    /// `m = -l..l`, or the Cartesian functions of a Cartesian shell).
    pub fn new(shells: &[Shell]) -> Result<Self> {
        let prepared: Vec<Prepared> = shells.iter().map(prepare).collect::<Result<_>>()?;
        let mut offsets = Vec::with_capacity(prepared.len());
        let mut n = 0;
        for p in &prepared {
            offsets.push(n);
            n += p.weights.len();
        }
        let powers = prepared.iter().map(|p| cartesians(p.shell.l)).collect();
        let reach = prepared
            .iter()
            .map(|p| {
                let a = p
                    .shell
                    .exponents
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                SHELL_CUTOFF / a
            })
            .collect();
        Ok(Self {
            shells: prepared,
            powers,
            offsets,
            reach,
            n,
        })
    }

    /// The number of functions.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether the basis has no functions.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The values of every function at `r` (Bohr) into `out` (length [`Self::len`]).
    pub fn values(&self, r: [f64; 3], out: &mut [f64]) {
        out.iter_mut().for_each(|v| *v = 0.0);
        for (s, p) in self.shells.iter().enumerate() {
            let d = [
                r[0] - p.shell.center[0],
                r[1] - p.shell.center[1],
                r[2] - p.shell.center[2],
            ];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 > self.reach[s] {
                continue;
            }
            let l = p.shell.l;
            let pw = powers_of(d, l);
            let mono: Vec<f64> = self.powers[s]
                .iter()
                .map(|c| pw[0][c[0]] * pw[1][c[1]] * pw[2][c[2]])
                .collect();
            for (k, &a) in p.shell.exponents.iter().enumerate() {
                let e = libm::exp(-a * r2);
                for (m, w) in p.weights.iter().enumerate() {
                    let mut v = 0.0;
                    for (c, x) in w[k].iter().zip(&mono) {
                        v += c * x;
                    }
                    out[self.offsets[s] + m] += v * e;
                }
            }
        }
    }

    /// The values and gradients of every function at `r` (Bohr).
    pub fn values_gradients(&self, r: [f64; 3], val: &mut [f64], grad: &mut [[f64; 3]]) {
        val.iter_mut().for_each(|v| *v = 0.0);
        grad.iter_mut().for_each(|g| *g = [0.0; 3]);
        for (s, p) in self.shells.iter().enumerate() {
            let d = [
                r[0] - p.shell.center[0],
                r[1] - p.shell.center[1],
                r[2] - p.shell.center[2],
            ];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 > self.reach[s] {
                continue;
            }
            let l = p.shell.l;
            let pw = powers_of(d, l + 1);
            let pow = |axis: usize, e: usize| pw[axis][e];
            for (k, &a) in p.shell.exponents.iter().enumerate() {
                let e = libm::exp(-a * r2);
                for (m, w) in p.weights.iter().enumerate() {
                    let mut v = 0.0;
                    let mut g = [0.0; 3];
                    for (c, cw) in self.powers[s].iter().zip(&w[k]) {
                        if *cw == 0.0 {
                            continue;
                        }
                        let x = [pow(0, c[0]), pow(1, c[1]), pow(2, c[2])];
                        v += cw * x[0] * x[1] * x[2];
                        for axis in 0..3 {
                            let n = c[axis];
                            let lower = if n > 0 {
                                n as f64 * pow(axis, n - 1)
                            } else {
                                0.0
                            };
                            let dx = lower - 2.0 * a * pow(axis, n + 1);
                            let others: f64 = (0..3).filter(|&b| b != axis).map(|b| x[b]).product();
                            g[axis] += cw * dx * others;
                        }
                    }
                    let mu = self.offsets[s] + m;
                    val[mu] += v * e;
                    for axis in 0..3 {
                        grad[mu][axis] += g[axis] * e;
                    }
                }
            }
        }
    }
}

/// `pw[axis][e] = d[axis]^e` for `e <= l`.
fn powers_of(d: [f64; 3], l: usize) -> [Vec<f64>; 3] {
    core::array::from_fn(|axis| {
        let mut v = Vec::with_capacity(l + 1);
        let mut x = 1.0;
        for _ in 0..=l {
            v.push(x);
            x *= d[axis];
        }
        v
    })
}

/// The values of the function `sum_mu c_mu phi_mu` on the layers `layers` of `grid` (index order
/// from the first point of the first layer).
pub fn orbital_on_layers(
    basis: &BasisSet,
    coefficients: &[f64],
    grid: &Grid,
    layers: Range<usize>,
) -> Result<Vec<f64>> {
    if coefficients.len() != basis.len() {
        return Err(DescriptorError::new(format!(
            "{} coefficients for {} functions",
            coefficients.len(),
            basis.len()
        )));
    }
    let mut phi = vec![0.0; basis.len()];
    let mut out = Vec::with_capacity(layers.len() * grid.layer_len());
    for k in layers {
        for j in 0..grid.dims[1] {
            for i in 0..grid.dims[0] {
                basis.values(grid.point(i, j, k), &mut phi);
                out.push(phi.iter().zip(coefficients).map(|(p, c)| p * c).sum());
            }
        }
    }
    Ok(out)
}

/// The density as weighted squares of real functions (module documentation).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DensityTerms {
    /// The weight of every term (an occupation).
    pub weights: Vec<f64>,
    /// The coefficients of every term on the basis.
    pub vectors: Vec<Vec<f64>>,
}

impl DensityTerms {
    /// Add the term `weight (c . phi)^2` (nothing for a zero weight).
    pub fn push(&mut self, weight: f64, vector: Vec<f64>) {
        if weight != 0.0 {
            self.weights.push(weight);
            self.vectors.push(vector);
        }
    }

    /// The density and its gradient at `r` (Bohr); `val` and `grad` are scratch of the length
    /// of the basis.
    pub fn at(
        &self,
        basis: &BasisSet,
        r: [f64; 3],
        val: &mut [f64],
        grad: &mut [[f64; 3]],
    ) -> (f64, [f64; 3]) {
        basis.values_gradients(r, val, grad);
        let mut rho = 0.0;
        let mut g = [0.0; 3];
        for (w, c) in self.weights.iter().zip(&self.vectors) {
            let mut psi = 0.0;
            let mut dpsi = [0.0; 3];
            for (mu, cm) in c.iter().enumerate() {
                if *cm == 0.0 {
                    continue;
                }
                psi += cm * val[mu];
                for axis in 0..3 {
                    dpsi[axis] += cm * grad[mu][axis];
                }
            }
            rho += w * psi * psi;
            for axis in 0..3 {
                g[axis] += 2.0 * w * psi * dpsi[axis];
            }
        }
        (rho, g)
    }

    /// The density on the layers `layers` of `grid`.
    pub fn on_layers(&self, basis: &BasisSet, grid: &Grid, layers: Range<usize>) -> Vec<f64> {
        let mut val = vec![0.0; basis.len()];
        let mut grad = vec![[0.0; 3]; basis.len()];
        let mut out = Vec::with_capacity(layers.len() * grid.layer_len());
        for k in layers {
            for j in 0..grid.dims[1] {
                for i in 0..grid.dims[0] {
                    let (rho, _) = self.at(basis, grid.point(i, j, k), &mut val, &mut grad);
                    out.push(rho);
                }
            }
        }
        out
    }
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

    fn basis() -> BasisSet {
        let mut cart_d = shell([0.3, 0.1, -0.2], 2, &[0.7], &[1.0]);
        cart_d.cartesian = true;
        BasisSet::new(&[
            shell([0.1, -0.2, 0.3], 0, &[3.4, 0.6], &[0.4, 0.7]),
            shell([0.1, -0.2, 0.3], 1, &[0.9], &[1.0]),
            shell([-0.5, 0.4, 0.0], 2, &[0.8, 2.1], &[0.5, 0.6]),
            shell([0.0, 0.7, -0.6], 3, &[1.1], &[1.0]),
            shell([0.2, 0.2, 0.2], 4, &[1.3], &[1.0]),
            cart_d,
        ])
        .unwrap()
    }

    /// A normalized s function: `(2a/pi)^(3/4) exp(-a r^2)`; a p_y function is `y` times
    /// `(2a/pi)^(3/4) 2 sqrt(a)` times the exponential.
    #[test]
    fn values_of_normalized_functions() {
        let a: f64 = 0.8;
        let b = BasisSet::new(&[
            shell([0.0; 3], 0, &[a], &[1.0]),
            shell([0.0; 3], 1, &[a], &[1.0]),
        ])
        .unwrap();
        assert_eq!(b.len(), 4);
        let r = [0.3, -0.4, 0.5];
        let mut v = vec![0.0; 4];
        b.values(r, &mut v);
        let r2: f64 = r.iter().map(|x| x * x).sum();
        let n = (2.0 * a / core::f64::consts::PI).powf(0.75);
        assert!((v[0] - n * (-a * r2).exp()).abs() < 1e-13);
        let np = n * 2.0 * a.sqrt();
        // p: y, z, x.
        assert!((v[1] - np * r[1] * (-a * r2).exp()).abs() < 1e-13);
        assert!((v[2] - np * r[2] * (-a * r2).exp()).abs() < 1e-13);
        assert!((v[3] - np * r[0] * (-a * r2).exp()).abs() < 1e-13);
    }

    /// The gradients equal central differences of the values, up to g functions.
    #[test]
    fn gradients_are_those_of_the_values() {
        let b = basis();
        let n = b.len();
        assert_eq!(n, 31);
        let r = [0.37, -0.21, 0.44];
        let mut v = vec![0.0; n];
        let mut g = vec![[0.0; 3]; n];
        b.values_gradients(r, &mut v, &mut g);
        let mut plain = vec![0.0; n];
        b.values(r, &mut plain);
        let h = 1e-5;
        for axis in 0..3 {
            let mut rp = r;
            rp[axis] += h;
            let mut rm = r;
            rm[axis] -= h;
            let (mut vp, mut vm) = (vec![0.0; n], vec![0.0; n]);
            b.values(rp, &mut vp);
            b.values(rm, &mut vm);
            for mu in 0..n {
                assert!((v[mu] - plain[mu]).abs() < 1e-14);
                let fd = (vp[mu] - vm[mu]) / (2.0 * h);
                assert!(
                    (g[mu][axis] - fd).abs() < 1e-7,
                    "{mu} {axis}: {} {fd}",
                    g[mu][axis]
                );
            }
        }
    }

    /// The integral of the squares of the normalized functions on a fine grid is one, and the
    /// density of an orbital with occupation 2 integrates to 2.
    #[test]
    fn functions_are_normalized_on_a_grid() {
        let b = basis();
        let grid = Grid::around(&[[0.0; 3]], 6.5, 0.15, 2_000_000).unwrap();
        let vol = grid.spacing.powi(3);
        let n = b.len();
        let mut sums = vec![0.0; n];
        let mut v = vec![0.0; n];
        for k in 0..grid.dims[2] {
            for j in 0..grid.dims[1] {
                for i in 0..grid.dims[0] {
                    b.values(grid.point(i, j, k), &mut v);
                    for mu in 0..n {
                        sums[mu] += v[mu] * v[mu] * vol;
                    }
                }
            }
        }
        for (mu, s) in sums.iter().enumerate() {
            assert!((s - 1.0).abs() < 2e-3, "{mu}: {s}");
        }
        let mut c = vec![0.0; n];
        c[0] = 1.0;
        let mut terms = DensityTerms::default();
        terms.push(2.0, c.clone());
        let rho = terms.on_layers(&b, &grid, 0..grid.dims[2]);
        let total: f64 = rho.iter().sum::<f64>() * vol;
        assert!((total - 2.0).abs() < 4e-3, "{total}");
        let psi = orbital_on_layers(&b, &c, &grid, 0..grid.dims[2]).unwrap();
        assert_eq!(psi.len(), grid.len());
        assert!(psi
            .iter()
            .zip(&rho)
            .all(|(p, r)| (2.0 * p * p - r).abs() < 1e-12));
    }

    #[test]
    fn the_grid_keeps_to_its_size() {
        let g = Grid::around(&[[0.0; 3], [4.0, 0.0, 0.0]], 2.0, 0.1, 10_000).unwrap();
        assert!(g.len() <= 10_000 && g.spacing > 0.1);
        // The box covers the atoms with their margin.
        assert!(g.origin[0] <= -2.0 + 1e-12);
        assert!(g.origin[0] + g.spacing * (g.dims[0] - 1) as f64 >= 6.0 - 1e-12);
        assert_eq!(g.index(1, 2, 3), 1 + g.dims[0] * (2 + g.dims[1] * 3));
        assert!(Grid::around(&[], 1.0, 0.1, 10).is_err());
    }
}
