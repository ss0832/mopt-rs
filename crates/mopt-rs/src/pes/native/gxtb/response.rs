//! Coupled-perturbed response of a converged SCF on a generic space of orbital rotations.
//!
//! A perturbation changes the geometry layer; `F^(x)` is the change of the Fock blocks at fixed
//! AO density, `S^x` that of the overlap. The orbitals of the perturbed structure are written
//! `C' = C (1 - X/2 + ...)`, `X = C^dagger S^x C` (which keeps them orthonormal in the changed
//! metric); in that basis the first-order change of the density matrix `n` of a channel is
//! `dG` (below), so that
//!
//! `dP = dP^S + C dG C^dagger`, `dP^S = -1/2 C (X n + n X) C^dagger`,
//!
//! and the first-order change of the Fock matrix in the basis `C'` is
//! `dF~ = C^dagger (F^(x) + K[dP]) C - 1/2 (X F~ + F~ X)` (`K` the kernel `d^2E/dPdP`,
//! [`Response::kernel`]; gxtb-rs 0.5.2 `hessian/cpscf.rs`, `cpscf_uhf.rs`,
//! `response/mrsf/hessian.rs`, `spin/generalized_ks/nuclear.rs` solve the same equations in
//! other variables).
//!
//! **R, U, G** ([`ScaledSpace`], canonical orbitals): `dG_pq = -L_pq (dF~_pq - delta_pq dmu)`
//! with `L_pq = -(f_p - f_q)/(e_p - e_q)`, the divided difference of the occupations: at 0 K
//! `1/(e_a - e_i)` for a virtual `a` and an occupied `i` and zero within the occupied and
//! within the virtual orbitals; at a finite electronic temperature the Fermi divided
//! differences, `f (1 - f)/kT` at `p = q`, with the chemical potential `mu` of the channel kept
//! by `sum_p dG_pp = 0` (gxtb-rs `hessian/metallic.rs`, `response/thermal_nuclear.rs`). The
//! unknowns are the scaled amplitudes `a_pq = sqrt(2w / L_pq) dG_pq` for `p > q`
//! (`sqrt(w / L_pp) dG_pp` on the diagonal; `w` the weight of the channel, 2 for R), in which
//! the equations are
//!
//! `(1 + L^1/2 K L^1/2) a = -L^1/2 b`,
//!
//! symmetric for the Euclidean product, positive definite at a stable minimum, with the
//! identity as the zeroth-order part (no preconditioner is needed) and without any
//! cancellation where two levels are degenerate. Zero modes are projected out of operator and
//! right-hand side: the particle number of every channel with a fractional filling, and the
//! three global spin rotations of G ([`super::spin::spin_rotation_modes`]).
//!
//! **RO** ([`RoSpace`]): the rotations `C exp(K)` over (open, closed), (virtual, closed) and
//! (virtual, open) with `dG^s = [K, n^s]`; the orbital gradient is `2 sum_s (n^s_q - n^s_p)
//! F~^s_pq`, the zeroth-order operator the exact second derivative of `E(C exp(K))` at fixed
//! Fock matrices ([`super::scf`] has it; with `A = K F`, `B = K n F` it is `B_qp - B_pq + n_p (A_qp +
//! 2 A_pq) - n_q (A_pq + 2 A_qp)`, symmetric whether or not the orbitals are stationary to the last
//! digit, unlike the change `2 sum_s (n^s_q - n^s_p) [F~^s, K]_pq` of the gradient, on which the
//! conjugate gradients would stall at the size of the SCF residual), preconditioned by its
//! diagonal.
//!
//! **The solver** ([`solve`]): one preconditioned conjugate-gradient method for all spaces,
//! one right-hand side at a time, in parallel over them (every right-hand side by itself, so
//! that the result does not depend on the number of threads). A direction of negative
//! curvature means that the solution is not a minimum in its own space: an error that names
//! the instability class of [`super::stability`].
//!
//! **Starts from an earlier solution** ([`KeptResponse`], [`Response::keep`],
//! [`Response::starts`]). The amplitudes of the Cartesian coordinates of one structure are kept (as
//! the unscaled changes `kappa` of the density matrix, `dG = kappa + kappa^dagger`; RO: the
//! generators of the rotations) and carried to the orbitals of
//! another one by the overlaps of the two sets of orbitals in the metric of the new
//! structure, `dG' = (C'^dagger S C) dG (C'^dagger S C)^dagger`: phases, rotations among the
//! orbitals and (G) turns of the spin frame that the two solutions share drop out. The start
//! only shortens the solve; its end is the same residual. CG iterations per coordinate of a
//! Hessian of caffeine, whose equations take 19.4 to 21.1 from zero: 15.7, 16.8, 17.4, 19.1 and
//! 20.6 from a structure with random displacements of every coordinate by up to 0.003, 0.01,
//! 0.03, 0.1 and 0.3 Bohr; the start itself costs one application of the operator, so that it
//! pays up to 0.1 Bohr. Along patterns of displacements at the structure of the Hessian itself
//! (the third derivatives) the solution is the linear combination of those of the coordinates,
//! and the solve only polishes it.
//!
//! The energy-weighted density `W = C' 1/2 sum_s {F~^s, n^s} C'^dagger` changes by
//! `dW = C [1/2 sum_s ({dF~^s, n^s} + {F~^s, dG^s}) - 1/2 {X, W~}] C^dagger` (RO with the
//! rotation kept in the orbitals: `1/2 sum_s {dF~^s + [F~^s, K], n^s} + [K, W~] - 1/2 {X, W~}`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over orbitals, pairs and AOs read clearer here.
#![allow(clippy::needless_range_loop)]

use std::ops::{Add, Mul, Sub};

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self, ComputeEigenvectors};
use faer::linalg::matmul::matmul;
use faer::{c64, Accum, Mat, MatRef, Par};
use rayon::prelude::*;

use super::density::{population_change, potential_fock, scf_metric, SpinDensity, SpinFock};
use super::exchange_tangent::ExchangeState;
use super::functional::{add_fock, Functional};
use super::options::Reference;
use super::scf::{fermi_filling, ScfOrbitals, ScfSolution, BOLTZMANN_HARTREE_PER_K};
use super::spin::pauli;
use super::stability::InstabilityClass;
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::{mul, par_for, symmetric_eigen};

/// Relative residual (Euclidean norm) of the CG solves. The Hessian is contracted from
/// `F^(x)` and `dP^y` (not from the stationary form), so that its asymmetry and error are first
/// order in this residual.
pub const TOLERANCE: f64 = 1e-11;
/// Iteration limit of the CG solves.
pub const MAX_ITERATIONS: usize = 400;
/// Residuals below this (Euclidean norm) end a solve whatever the right-hand side: the
/// rounding of the Fock response.
pub const ABSOLUTE_TOLERANCE: f64 = 1e-13;
/// A solve also ends where the residual is the rounding of the products, `<=` this times `|A|
/// |x|` (a backward stable solution: soft modes make `x` large and the relative residual
/// unreachable).
const BACKWARD_ERROR: f64 = 1e-14;
/// A solve that has not reached its target, because the iterations are over or a search
/// direction has no curvature left, is accepted with a relative residual up to this: the rounding
/// of a nearly singular soft mode (a degenerate open shell of RO whose orientation the SCF leaves
/// open) keeps the target out of reach, and a Hessian is first order in the residual. Larger
/// ones are an error.
const STALLED_RESIDUAL: f64 = 1e-8;
/// Divided differences of the occupations below this (1/Hartree) are zero.
const RESPONSE_FLOOR: f64 = 1e-13;
/// Levels within this many kT take the series of the second divided difference.
const SERIES_WIDTH: f64 = 0.2;
/// Terms of that series.
const SERIES_ORDER: usize = 16;
/// Occupations below this are empty orbitals.
const OCCUPATION_FLOOR: f64 = 1e-15;
/// A CG direction `p` with `<p, A p> <= -CURVATURE_TOLERANCE <p, p>` is an instability.
pub(super) const CURVATURE_TOLERANCE: f64 = 1e-7;
/// Zero modes shorter than this vanish.
const MODE_LENGTH: f64 = 1e-10;
/// The smallest entry of the preconditioner of RO (Hartree).
const DIAGONAL_FLOOR: f64 = 1e-2;

/// A space of orbital rotations of one reference.
pub trait RotationSpace: Send + Sync {
    /// Number of real amplitudes.
    fn dim(&self) -> usize;

    /// The density change of amplitudes `kappa`.
    fn density(&self, kappa: &[f64]) -> SpinDensity;

    /// The orbital gradient (in amplitude layout) of Fock-like blocks `fock`: the projection
    /// that makes `<kappa, project(F)> = Tr(F dP(kappa))`.
    fn project(&self, fock: &SpinFock) -> Vec<f64>;

    /// `Delta kappa`, the zeroth-order part of the orbital Hessian.
    fn zeroth_order(&self, kappa: &[f64]) -> Vec<f64>;

    /// The diagonal of `Delta` (the preconditioner).
    fn diagonal(&self) -> Vec<f64>;

    /// Orthonormal zero modes to project out (G: the global spin rotations).
    fn zero_modes(&self) -> &[Vec<f64>] {
        &[]
    }
}

// ---- real and complex orbitals ----

/// The numbers of the orbital coefficients: real (R, U, RO) or complex (G).
pub(super) trait Field:
    Copy + Send + Sync + Add<Output = Self> + Sub<Output = Self> + Mul<f64, Output = Self> + 'static
{
    /// Real amplitudes of an off-diagonal pair.
    const PARTS: usize;
    /// `re + i im` (the real part of it for real numbers).
    fn new(re: f64, im: f64) -> Self;
    /// The real part.
    fn re(self) -> f64;
    /// The imaginary part.
    fn im(self) -> f64;
    /// The complex conjugate.
    fn conj(self) -> Self;
    /// `a b`.
    fn product(a: MatRef<'_, Self>, b: MatRef<'_, Self>) -> Mat<Self>;
    /// Eigenvalues (ascending) and eigenvectors of a Hermitian matrix.
    fn eigen(a: &Mat<Self>) -> MoptResult<(Vec<f64>, Mat<Self>)>;
    /// The Fock matrices of the channels.
    fn fock_channels(fock: &SpinFock) -> Vec<Mat<Self>>;
    /// The density of the channel matrices.
    fn density(channels: &[Mat<Self>]) -> Option<SpinDensity>;
    /// A real AO matrix on every spin of the orbitals' rows (`rows` of them).
    fn spin_diagonal(a: &Mat<f64>, rows: usize) -> Mat<Self>;
    /// The spin trace of the real part.
    fn spin_trace(a: &Mat<Self>, n: usize) -> Mat<f64>;
}

impl Field for f64 {
    const PARTS: usize = 1;

    fn new(re: f64, _im: f64) -> Self {
        re
    }

    fn re(self) -> f64 {
        self
    }

    fn im(self) -> f64 {
        0.0
    }

    fn conj(self) -> Self {
        self
    }

    fn product(a: MatRef<'_, Self>, b: MatRef<'_, Self>) -> Mat<Self> {
        mul(a, b)
    }

    fn eigen(a: &Mat<Self>) -> MoptResult<(Vec<f64>, Mat<Self>)> {
        let (e, v) = symmetric_eigen(a)?;
        Ok((e.iter().copied().collect(), v))
    }

    fn fock_channels(fock: &SpinFock) -> Vec<Mat<Self>> {
        match fock {
            SpinFock::Restricted(f) => vec![f.clone()],
            SpinFock::Collinear { alpha, beta } => vec![alpha.clone(), beta.clone()],
            SpinFock::General { .. } => Vec::new(),
        }
    }

    fn density(channels: &[Mat<Self>]) -> Option<SpinDensity> {
        match channels {
            [p] => Some(SpinDensity::Restricted(p.clone())),
            [a, b] => Some(SpinDensity::Collinear {
                alpha: a.clone(),
                beta: b.clone(),
            }),
            _ => None,
        }
    }

    fn spin_diagonal(a: &Mat<f64>, _rows: usize) -> Mat<Self> {
        a.clone()
    }

    fn spin_trace(a: &Mat<Self>, _n: usize) -> Mat<f64> {
        a.clone()
    }
}

impl Field for c64 {
    const PARTS: usize = 2;

    fn new(re: f64, im: f64) -> Self {
        Self::new(re, im)
    }

    fn re(self) -> f64 {
        self.re
    }

    fn im(self) -> f64 {
        self.im
    }

    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    fn product(a: MatRef<'_, Self>, b: MatRef<'_, Self>) -> Mat<Self> {
        let mut out = Mat::<Self>::zeros(a.nrows(), b.ncols());
        matmul(
            out.as_mut(),
            Accum::Replace,
            a,
            b,
            Self::new(1.0, 0.0),
            par_for(4 * a.nrows() * a.ncols() * b.ncols()),
        );
        out
    }

    fn eigen(a: &Mat<Self>) -> MoptResult<(Vec<f64>, Mat<Self>)> {
        let n = a.nrows();
        if n == 0 {
            return Ok((Vec::new(), Mat::zeros(0, 0)));
        }
        let mut s = faer::diag::Diag::<Self>::zeros(n);
        let mut u = Mat::<Self>::zeros(n, n);
        let mut mem = MemBuffer::new(evd::self_adjoint_evd_scratch::<Self>(
            n,
            ComputeEigenvectors::Yes,
            Par::Seq,
            Default::default(),
        ));
        evd::self_adjoint_evd(
            a.as_ref(),
            s.as_mut(),
            Some(u.as_mut()),
            Par::Seq,
            MemStack::new(&mut mem),
            Default::default(),
        )
        .map_err(|e| MoptError::linalg(format!("Hermitian eigendecomposition failed: {e:?}")))?;
        let values: Vec<f64> = (0..n).map(|k| s[k].re).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        Ok((
            order.iter().map(|&k| values[k]).collect(),
            Mat::from_fn(n, n, |r, k| u[(r, order[k])]),
        ))
    }

    fn fock_channels(fock: &SpinFock) -> Vec<Mat<Self>> {
        match fock {
            SpinFock::General { aa, ab, bb } => {
                let n = aa.nrows();
                vec![Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
                    (true, true) => aa[(i, j)],
                    (true, false) => ab[(i, j - n)],
                    (false, true) => Field::conj(ab[(j, i - n)]),
                    (false, false) => bb[(i - n, j - n)],
                })]
            }
            _ => Vec::new(),
        }
    }

    fn density(channels: &[Mat<Self>]) -> Option<SpinDensity> {
        match channels {
            [p] => {
                let n = p.nrows() / 2;
                Some(SpinDensity::General {
                    aa: Mat::from_fn(n, n, |i, j| p[(i, j)]),
                    ab: Mat::from_fn(n, n, |i, j| p[(i, n + j)]),
                    bb: Mat::from_fn(n, n, |i, j| p[(n + i, n + j)]),
                })
            }
            _ => None,
        }
    }

    fn spin_diagonal(a: &Mat<f64>, rows: usize) -> Mat<Self> {
        let n = a.nrows();
        Mat::from_fn(rows, rows, |i, j| {
            if i / n.max(1) == j / n.max(1) {
                Self::new(a[(i % n, j % n)], 0.0)
            } else {
                Self::new(0.0, 0.0)
            }
        })
    }

    fn spin_trace(a: &Mat<Self>, n: usize) -> Mat<f64> {
        Mat::from_fn(n, n, |i, j| a[(i, j)].re + a[(n + i, n + j)].re)
    }
}

fn adjoint<E: Field>(a: &Mat<E>) -> Mat<E> {
    Mat::from_fn(a.ncols(), a.nrows(), |i, j| a[(j, i)].conj())
}

/// `z + z^dagger`.
fn paired<E: Field>(z: &Mat<E>) -> Mat<E> {
    Mat::from_fn(z.nrows(), z.ncols(), |i, j| z[(i, j)] + z[(j, i)].conj())
}

/// Columns `from..to` of `c`.
fn columns<E: Field>(c: &Mat<E>, from: usize, to: usize) -> Mat<E> {
    Mat::from_fn(c.nrows(), to - from, |i, j| c[(i, from + j)])
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// `v` without its components along the orthonormal `modes`.
fn projected(modes: &[Vec<f64>], mut v: Vec<f64>) -> Vec<f64> {
    for m in modes {
        let o = dot(m, &v);
        for (x, y) in v.iter_mut().zip(m) {
            *x -= o * y;
        }
    }
    v
}

// ---- R, U, G ----

/// One channel of canonical orbitals.
#[derive(Debug, Clone)]
struct Orbitals<E> {
    /// Coefficients (columns; occupied first).
    c: Mat<E>,
    /// The columns that can be the lower index of a pair (`0..hi`).
    cq: Mat<E>,
    /// The columns that can be the upper index (`lo..`).
    cp: Mat<E>,
    /// Orbital energies (Hartree).
    eps: Vec<f64>,
    /// Occupations (`0..1`).
    occ: Vec<f64>,
    /// `P = w C f C^dagger`.
    weight: f64,
    /// `kT` (0: integer occupations).
    kt: f64,
    /// The chemical potential (`kt > 0`).
    mu: f64,
    lo: usize,
    hi: usize,
    /// `sqrt(L_pq / 2w)` (off-diagonal) or `1/2 sqrt(L_pp / w)` per pair of `pairs`: the
    /// amplitude times this is `kappa_pq`, `dG = kappa + kappa^dagger`.
    scale: Vec<f64>,
    /// The pairs `(p - lo, q)`.
    pairs: Vec<(usize, usize)>,
    /// The first amplitude of the channel.
    offset: usize,
}

/// `-(f_p - f_q)/(e_p - e_q)` of Fermi occupations (no cancellation), or of integer ones
/// (`kt = 0`).
fn divided_difference(ep: f64, eq: f64, fp: f64, fq: f64, kt: f64) -> f64 {
    if kt <= 0.0 {
        if fp == fq {
            0.0
        } else {
            (fq - fp) / (ep - eq)
        }
    } else {
        // f_q (1 - f_p) (1 - e^-x) / (x kT), x = (e_p - e_q)/kT (symmetric in p, q).
        let x = (ep - eq) / kt;
        if x < 0.0 {
            return divided_difference(eq, ep, fq, fp, kt);
        }
        let ratio = if x < 1e-8 {
            1.0 - 0.5 * x
        } else {
            -(-x).exp_m1() / x
        };
        fq * (1.0 - fp) * ratio / kt
    }
}

/// The second divided difference `f[e0, e1, e2]` of the Fermi function `1/(1 + exp((e - mu)/kT))`
/// (no cancellation: the difference of the first divided differences over the widest pair, or,
/// where the three levels lie within [`SERIES_WIDTH`] of kT, the Taylor series about their mean,
/// `sum_k f^(k)/k! h_(k-2)` with the complete homogeneous symmetric polynomials `h`).
pub(super) fn second_difference(mut e: [f64; 3], mu: f64, kt: f64) -> f64 {
    e.sort_by(f64::total_cmp);
    let fermi = |x: f64| {
        let a = (x - mu) / kt;
        if a > 0.0 {
            let y = (-a).exp();
            y / (1.0 + y)
        } else {
            1.0 / (1.0 + a.exp())
        }
    };
    if e[2] - e[0] > SERIES_WIDTH * kt {
        let f = e.map(fermi);
        let lower = divided_difference(e[1], e[0], f[1], f[0], kt);
        let upper = divided_difference(e[2], e[1], f[2], f[1], kt);
        return (upper - lower) / (e[0] - e[2]);
    }
    let mean = (e[0] + e[1] + e[2]) / 3.0;
    let d = e.map(|x| (x - mean) / kt);
    // The derivatives as polynomials in f: d/dx P(f) = P'(f) (f^2 - f) / kT.
    let f = fermi(mean);
    let mut poly = vec![0.0, 1.0];
    let mut factorial = 1.0;
    let mut sum = 0.0;
    for k in 1..=SERIES_ORDER {
        let mut next = vec![0.0; poly.len() + 1];
        for (n, &c) in poly.iter().enumerate().skip(1) {
            next[n + 1] += n as f64 * c;
            next[n] -= n as f64 * c;
        }
        poly = next;
        factorial *= k as f64;
        if k >= 2 {
            let value = poly.iter().rev().fold(0.0, |acc, &c| acc * f + c);
            let order = k - 2;
            let mut h = 0.0;
            for a in 0..=order {
                for b in 0..=order - a {
                    h += d[0].powi(a as i32)
                        * d[1].powi(b as i32)
                        * d[2].powi((order - a - b) as i32);
                }
            }
            sum += value / factorial * h;
        }
    }
    sum / (kt * kt)
}

impl<E: Field> Orbitals<E> {
    /// The canonical orbitals of one channel from its orthonormal `c`, occupations (`0..w`)
    /// and AO Fock matrix: at 0 K canonical within the occupied and within the virtual
    /// orbitals (the density stays what it is), at `kt > 0` the eigenvectors of the Fock matrix
    /// with their Fermi occupations.
    fn new(
        c: &Mat<E>,
        occupations: &[f64],
        fock: &Mat<E>,
        weight: f64,
        kt: f64,
        offset: usize,
    ) -> MoptResult<Self> {
        let m = c.ncols();
        if occupations.len() != m || fock.nrows() != c.nrows() {
            return Err(MoptError::calc(
                "g-xTB response: orbitals, occupations and Fock blocks do not fit".to_string(),
            ));
        }
        let ct = adjoint(c);
        let f = E::product(E::product(ct.as_ref(), fock.as_ref()).as_ref(), c.as_ref());
        let f = Mat::from_fn(m, m, |i, j| (f[(i, j)] + f[(j, i)].conj()) * 0.5);
        let mut blocks: Vec<Vec<usize>> = Vec::new();
        if kt > 0.0 {
            blocks.push((0..m).collect());
        } else {
            blocks.push((0..m).filter(|&i| occupations[i] > 0.5 * weight).collect());
            blocks.push((0..m).filter(|&i| occupations[i] <= 0.5 * weight).collect());
        }
        let mut eps = Vec::with_capacity(m);
        let mut v = Mat::from_fn(m, m, |_, _| E::new(0.0, 0.0));
        for b in &blocks {
            let sub = Mat::from_fn(b.len(), b.len(), |i, j| f[(b[i], b[j])]);
            let (e, u) = E::eigen(&sub)?;
            for (k, ek) in e.into_iter().enumerate() {
                let col = eps.len();
                for (i, &bi) in b.iter().enumerate() {
                    v[(bi, col)] = u[(i, k)];
                }
                eps.push(ek);
            }
        }
        let c = E::product(c.as_ref(), v.as_ref());
        let electrons: f64 = occupations.iter().sum::<f64>() / weight;
        let (occ, mu): (Vec<f64>, f64) = if kt > 0.0 {
            let f = fermi_filling(&eps, electrons, kt, 1.0)?;
            (f.occupations, f.chemical_potential)
        } else {
            let full = blocks[0].len();
            let occ = (0..m).map(|i| if i < full { 1.0 } else { 0.0 }).collect();
            (occ, 0.0)
        };
        let mut pairs = Vec::new();
        let mut scale = Vec::new();
        let (mut lo, mut hi) = (m, 0);
        for p in 0..m {
            for q in 0..=p {
                let l = divided_difference(eps[p], eps[q], occ[p], occ[q], kt);
                if l.abs() <= RESPONSE_FLOOR {
                    continue;
                }
                if l < 0.0 {
                    return Err(MoptError::calc(format!(
                        "g-xTB response: a virtual orbital ({:.6} Eh) below an occupied one \
                         ({:.6} Eh): the SCF solution is not an Aufbau state and its orbital \
                         Hessian not positive definite at zeroth order",
                        eps[p], eps[q]
                    )));
                }
                lo = lo.min(p);
                hi = hi.max(q + 1);
                pairs.push((p, q));
                scale.push(if p == q {
                    0.5 * (l / weight).sqrt()
                } else {
                    (l / (2.0 * weight)).sqrt()
                });
            }
        }
        // The occupied columns belong to `Q` even without a partner (a channel without virtual
        // orbitals still follows the metric).
        for (i, &f) in occ.iter().enumerate() {
            if f > OCCUPATION_FLOOR {
                hi = hi.max(i + 1);
            }
        }
        for pair in &mut pairs {
            pair.0 -= lo;
        }
        Ok(Self {
            cq: columns(&c, 0, hi),
            cp: columns(&c, lo, m),
            c,
            eps,
            occ,
            weight,
            kt,
            mu,
            lo,
            hi,
            scale,
            pairs,
            offset,
        })
    }

    /// The pairs `p = q` (their amplitudes are real).
    fn is_diagonal(&self, pair: (usize, usize)) -> bool {
        pair.0 + self.lo == pair.1
    }

    /// Real amplitudes of the channel.
    fn dim(&self) -> usize {
        self.pairs.len() * E::PARTS
    }

    /// `kappa` (`P x Q`, `dG = kappa + kappa^dagger`).
    fn kappa(&self, a: &[f64]) -> Mat<E> {
        let np = self.pairs.len();
        let mut out = Mat::from_fn(self.c.ncols() - self.lo, self.hi, |_, _| E::new(0.0, 0.0));
        for (k, (&pair, &s)) in self.pairs.iter().zip(&self.scale).enumerate() {
            let im = if E::PARTS == 2 {
                a[self.offset + np + k]
            } else {
                0.0
            };
            out[pair] = E::new(s * a[self.offset + k], s * im);
        }
        out
    }

    /// The amplitude layout of the pair block `f` (`P x Q`) of a Hermitian matrix: `2 w scale f`.
    fn amplitudes(&self, f: &Mat<E>, out: &mut [f64]) {
        let np = self.pairs.len();
        for (k, (&pair, &s)) in self.pairs.iter().zip(&self.scale).enumerate() {
            let w = 2.0 * self.weight * s;
            out[self.offset + k] = w * f[pair].re();
            if E::PARTS == 2 {
                out[self.offset + np + k] = if self.is_diagonal(pair) {
                    0.0
                } else {
                    w * f[pair].im()
                };
            }
        }
    }

    /// `C_P^dagger f C_Q`.
    fn pair_block(&self, f: &Mat<E>) -> Mat<E> {
        let fq = E::product(f.as_ref(), self.cq.as_ref());
        E::product(adjoint(&self.cp).as_ref(), fq.as_ref())
    }

    /// `C^dagger f C_Q` (all rows).
    fn column_block(&self, f: &Mat<E>) -> Mat<E> {
        let fq = E::product(f.as_ref(), self.cq.as_ref());
        E::product(adjoint(&self.c).as_ref(), fq.as_ref())
    }

    /// `w (C_P kappa C_Q^dagger + h.c.)`.
    fn density(&self, kappa: &Mat<E>) -> Mat<E> {
        let t = E::product(self.cp.as_ref(), kappa.as_ref());
        let p = E::product(t.as_ref(), adjoint(&self.cq).as_ref());
        let z = paired(&p);
        Mat::from_fn(z.nrows(), z.ncols(), |i, j| z[(i, j)] * self.weight)
    }

    /// `-w/2 C (X f + f X) C^dagger` from `X_:Q`.
    fn metric_density(&self, x: &Mat<E>) -> Mat<E> {
        let xf = Mat::from_fn(x.nrows(), self.hi, |p, q| {
            x[(p, q)] * (-0.5 * self.weight * self.occ[q])
        });
        let t = E::product(self.c.as_ref(), xf.as_ref());
        paired(&E::product(t.as_ref(), adjoint(&self.cq).as_ref()))
    }

    /// `C [w/2 ({dF~, f} + {e, dG}) - 1/2 {X, W~}] C^dagger` with `dF~ = fx - 1/2 {X, e}`
    /// (`fx`, `x`: columns `Q`; `W~ = w f e`).
    fn weighted_change(&self, kappa: &Mat<E>, fx: &Mat<E>, x: &Mat<E>) -> Mat<E> {
        let m = self.c.ncols();
        let w = self.weight;
        let half = Mat::from_fn(m, self.hi, |p, q| {
            let (e, f) = (self.eps[p] + self.eps[q], self.occ[q]);
            let df = fx[(p, q)] - x[(p, q)] * (0.5 * e);
            let mut v = df * (0.5 * w * f) - x[(p, q)] * (0.5 * w * f * self.eps[q]);
            if p >= self.lo {
                v = v + kappa[(p - self.lo, q)] * (0.5 * w * e);
            }
            v
        });
        let t = E::product(self.c.as_ref(), half.as_ref());
        paired(&E::product(t.as_ref(), adjoint(&self.cq).as_ref()))
    }
}

/// The rotation space of R, U or G in scaled amplitudes (module documentation).
#[derive(Debug, Clone)]
pub struct ScaledSpace<E> {
    channels: Vec<Orbitals<E>>,
    dim: usize,
    modes: Vec<Vec<f64>>,
    density: SpinDensity,
}

#[allow(private_bounds)]
impl<E: Field> ScaledSpace<E> {
    /// The space of `channels` of `(coefficients, occupations, weight)` with the Fock blocks
    /// `fock` at their density.
    fn new(
        channels: &[(Mat<E>, Vec<f64>, f64)],
        fock: &SpinFock,
        density: &SpinDensity,
        kt: f64,
    ) -> MoptResult<Self> {
        let blocks = E::fock_channels(fock);
        if blocks.len() != channels.len() {
            return Err(MoptError::calc(
                "g-xTB response: the Fock blocks belong to another reference".to_string(),
            ));
        }
        let mut out = Self {
            channels: Vec::with_capacity(channels.len()),
            dim: 0,
            modes: Vec::new(),
            density: density.clone(),
        };
        for ((c, occ, w), f) in channels.iter().zip(&blocks) {
            let o = Orbitals::new(c, occ, f, *w, kt, out.dim)?;
            out.dim += o.dim();
            out.channels.push(o);
        }
        for o in &out.channels {
            // The particle number of a channel with a fractional filling.
            let mut v = vec![0.0; out.dim];
            for (k, (&pair, &s)) in o.pairs.iter().zip(&o.scale).enumerate() {
                if o.is_diagonal(pair) {
                    v[o.offset + k] = s;
                }
            }
            let l = norm(&v);
            if l > 0.0 {
                out.modes.push(v.iter().map(|x| x / l).collect());
            }
        }
        Ok(out)
    }

    /// Add the (orthonormalized) modes `raw` to the zero modes.
    fn add_modes(&mut self, raw: Vec<Vec<f64>>) {
        let longest = raw.iter().map(|v| norm(v)).fold(0.0_f64, f64::max);
        for mut v in raw {
            for _ in 0..2 {
                v = projected(&self.modes, v);
            }
            let l = norm(&v);
            if l > MODE_LENGTH * longest.max(1.0) {
                self.modes.push(v.iter().map(|x| x / l).collect());
            }
        }
    }

    fn metric_density(&self, ds: &Mat<f64>) -> MoptResult<SpinDensity> {
        let p: Vec<Mat<E>> = self
            .channels
            .iter()
            .map(|o| {
                let x = o.column_block(&E::spin_diagonal(ds, o.c.nrows()));
                o.metric_density(&x)
            })
            .collect();
        E::density(&p).ok_or_else(channel_error)
    }

    fn right_hand_side(&self, fock: &SpinFock, ds: &Mat<f64>) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        for (o, f) in self.channels.iter().zip(E::fock_channels(fock)) {
            let fx = o.pair_block(&f);
            let x = o.pair_block(&E::spin_diagonal(ds, o.c.nrows()));
            let b = Mat::from_fn(fx.nrows(), fx.ncols(), |p, q| {
                fx[(p, q)] - x[(p, q)] * (0.5 * (o.eps[o.lo + p] + o.eps[q]))
            });
            o.amplitudes(&b, &mut out);
        }
        out
    }

    fn weighted_change(&self, a: &[f64], fock: &SpinFock, ds: &Mat<f64>) -> Mat<f64> {
        let n = ds.nrows();
        let mut out = Mat::zeros(n, n);
        for (o, f) in self.channels.iter().zip(E::fock_channels(fock)) {
            let fx = o.column_block(&f);
            let x = o.column_block(&E::spin_diagonal(ds, o.c.nrows()));
            out += &E::spin_trace(&o.weighted_change(&o.kappa(a), &fx, &x), n);
        }
        out
    }
}

impl ScaledSpace<c64> {
    /// The global spin rotations of a G solution in amplitude layout: `dG = -i/2 [sigma_k~, f]`
    /// with `sigma_k~ = C^dagger (sigma_k (x) S') C` (at 0 K the modes of
    /// [`super::spin::spin_rotation_modes`], here with the scales of the amplitudes).
    fn spin_modes(&self, s: &Mat<f64>) -> Vec<Vec<f64>> {
        let Some(o) = self.channels.first() else {
            return Vec::new();
        };
        let n = s.nrows();
        pauli()
            .iter()
            .map(|sigma| {
                let big =
                    Mat::from_fn(2 * n, 2 * n, |i, j| sigma[i / n][j / n] * s[(i % n, j % n)]);
                let t = o.pair_block(&big);
                let np = o.pairs.len();
                let mut v = vec![0.0; self.dim];
                for (k, (&pair, &scale)) in o.pairs.iter().zip(&o.scale).enumerate() {
                    if o.is_diagonal(pair) {
                        continue;
                    }
                    let df = o.occ[pair.1] - o.occ[pair.0 + o.lo];
                    let g = t[pair] * c64::new(0.0, -0.5 * df);
                    v[o.offset + k] = g.re / scale;
                    v[o.offset + np + k] = g.im / scale;
                }
                v
            })
            .collect()
    }
}

fn channel_error() -> MoptError {
    MoptError::calc("g-xTB response: channels of another reference".to_string())
}

impl<E: Field> RotationSpace for ScaledSpace<E> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn density(&self, kappa: &[f64]) -> SpinDensity {
        let p: Vec<Mat<E>> = self
            .channels
            .iter()
            .map(|o| o.density(&o.kappa(kappa)))
            .collect();
        E::density(&p).unwrap_or_else(|| self.density.clone())
    }

    fn project(&self, fock: &SpinFock) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        for (o, f) in self.channels.iter().zip(E::fock_channels(fock)) {
            o.amplitudes(&o.pair_block(&f), &mut out);
        }
        out
    }

    fn zeroth_order(&self, kappa: &[f64]) -> Vec<f64> {
        kappa.to_vec()
    }

    fn diagonal(&self) -> Vec<f64> {
        vec![1.0; self.dim]
    }

    fn zero_modes(&self) -> &[Vec<f64>] {
        &self.modes
    }
}

// ---- RO ----

/// The rotation space of a ROKS solution (module documentation).
#[derive(Debug, Clone)]
pub struct RoSpace {
    /// Coefficients, ordered closed | open | virtual.
    c: Mat<f64>,
    closed: usize,
    open: usize,
    /// `C^T F^s C`.
    fock_mo: [Mat<f64>; 2],
    /// `1/2 sum_s {F~^s, n^s}`.
    multipliers: Mat<f64>,
    /// The pairs `(p, q)`, `p > q`.
    pairs: Vec<(usize, usize)>,
    density: SpinDensity,
}

impl RoSpace {
    fn new(
        c: &Mat<f64>,
        closed: usize,
        open: usize,
        fock: &SpinFock,
        density: &SpinDensity,
    ) -> MoptResult<Self> {
        let m = c.ncols();
        let SpinFock::Collinear { alpha, beta } = fock else {
            return Err(channel_error());
        };
        let mo = |f: &Mat<f64>| {
            let x = mul(mul(c.transpose(), f.as_ref()).as_ref(), c.as_ref());
            Mat::from_fn(m, m, |i, j| 0.5 * (x[(i, j)] + x[(j, i)]))
        };
        let fock_mo = [mo(alpha), mo(beta)];
        let mut pairs = Vec::new();
        for p in closed..m {
            for q in 0..(closed + open).min(p) {
                let class = |i: usize| usize::from(i >= closed) + usize::from(i >= closed + open);
                if class(p) != class(q) {
                    pairs.push((p, q));
                }
            }
        }
        let mut out = Self {
            c: c.clone(),
            closed,
            open,
            fock_mo,
            multipliers: Mat::zeros(m, m),
            pairs,
            density: density.clone(),
        };
        out.multipliers = Mat::from_fn(m, m, |i, j| {
            (0..2)
                .map(|s| 0.5 * out.fock_mo[s][(i, j)] * (out.n(s, i) + out.n(s, j)))
                .sum()
        });
        Ok(out)
    }

    /// The occupation of orbital `i` in spin channel `s`.
    fn n(&self, s: usize, i: usize) -> f64 {
        let top = if s == 0 {
            self.closed + self.open
        } else {
            self.closed
        };
        if i < top {
            1.0
        } else {
            0.0
        }
    }

    /// The antisymmetric generator.
    fn generator(&self, kappa: &[f64]) -> Mat<f64> {
        let m = self.c.ncols();
        let mut k = Mat::zeros(m, m);
        for (&(p, q), &x) in self.pairs.iter().zip(kappa) {
            k[(p, q)] = x;
            k[(q, p)] = -x;
        }
        k
    }

    fn to_mo(&self, f: &Mat<f64>) -> Mat<f64> {
        mul(
            mul(self.c.transpose(), f.as_ref()).as_ref(),
            self.c.as_ref(),
        )
    }

    /// `C g C^T`, symmetrized.
    fn to_ao(&self, g: &Mat<f64>) -> Mat<f64> {
        let x = mul(
            mul(self.c.as_ref(), g.as_ref()).as_ref(),
            self.c.transpose(),
        );
        Mat::from_fn(x.nrows(), x.ncols(), |i, j| 0.5 * (x[(i, j)] + x[(j, i)]))
    }

    /// `[f, k]` of a symmetric `f` and an antisymmetric `k`.
    fn commutator(f: &Mat<f64>, k: &Mat<f64>) -> Mat<f64> {
        paired(&mul(f.as_ref(), k.as_ref()))
    }

    /// `2 sum_s (n^s_q - n^s_p) f^s_pq`.
    fn pair_gradient(&self, f: [&Mat<f64>; 2]) -> Vec<f64> {
        self.pairs
            .iter()
            .map(|&(p, q)| {
                (0..2)
                    .map(|s| 2.0 * (self.n(s, q) - self.n(s, p)) * f[s][(p, q)])
                    .sum()
            })
            .collect()
    }

    fn metric_density(&self, ds: &Mat<f64>) -> SpinDensity {
        let m = self.c.ncols();
        let x = self.to_mo(ds);
        let part = |s: usize| {
            self.to_ao(&Mat::from_fn(m, m, |p, q| {
                -0.5 * x[(p, q)] * (self.n(s, p) + self.n(s, q))
            }))
        };
        SpinDensity::Collinear {
            alpha: part(0),
            beta: part(1),
        }
    }

    /// `C^T f C - 1/2 {X, F~}` per spin.
    fn fock_change(&self, fock: &SpinFock, ds: &Mat<f64>) -> MoptResult<[Mat<f64>; 2]> {
        let SpinFock::Collinear { alpha, beta } = fock else {
            return Err(channel_error());
        };
        let x = self.to_mo(ds);
        let part = |f: &Mat<f64>, s: usize| {
            let mut out = self.to_mo(f);
            let z = paired(&mul(x.as_ref(), self.fock_mo[s].as_ref()));
            for j in 0..out.ncols() {
                for i in 0..out.nrows() {
                    out[(i, j)] -= 0.5 * z[(i, j)];
                }
            }
            out
        };
        Ok([part(alpha, 0), part(beta, 1)])
    }

    fn right_hand_side(&self, fock: &SpinFock, ds: &Mat<f64>) -> MoptResult<Vec<f64>> {
        let [a, b] = self.fock_change(fock, ds)?;
        Ok(self.pair_gradient([&a, &b]))
    }

    fn weighted_change(
        &self,
        kappa: &[f64],
        fock: &SpinFock,
        ds: &Mat<f64>,
    ) -> MoptResult<Mat<f64>> {
        let m = self.c.ncols();
        let k = self.generator(kappa);
        let df = self.fock_change(fock, ds)?;
        let x = self.to_mo(ds);
        let mut g = Mat::<f64>::zeros(m, m);
        for s in 0..2 {
            let r = Self::commutator(&self.fock_mo[s], &k);
            for j in 0..m {
                for i in 0..m {
                    g[(i, j)] += 0.5 * (df[s][(i, j)] + r[(i, j)]) * (self.n(s, i) + self.n(s, j));
                }
            }
        }
        // [K, W~] - 1/2 {X, W~} = (K - X/2) W~ + transpose.
        let kx = Mat::from_fn(m, m, |i, j| k[(i, j)] - 0.5 * x[(i, j)]);
        let z = paired(&mul(kx.as_ref(), self.multipliers.as_ref()));
        g += &z;
        Ok(self.to_ao(&g))
    }
}

impl RotationSpace for RoSpace {
    fn dim(&self) -> usize {
        self.pairs.len()
    }

    fn density(&self, kappa: &[f64]) -> SpinDensity {
        let m = self.c.ncols();
        let k = self.generator(kappa);
        let part = |s: usize| {
            self.to_ao(&Mat::from_fn(m, m, |p, q| {
                k[(p, q)] * (self.n(s, q) - self.n(s, p))
            }))
        };
        SpinDensity::Collinear {
            alpha: part(0),
            beta: part(1),
        }
    }

    fn project(&self, fock: &SpinFock) -> Vec<f64> {
        match fock {
            SpinFock::Collinear { alpha, beta } => {
                let (a, b) = (self.to_mo(alpha), self.to_mo(beta));
                self.pair_gradient([&a, &b])
            }
            _ => vec![f64::NAN; self.pairs.len()],
        }
    }

    fn zeroth_order(&self, kappa: &[f64]) -> Vec<f64> {
        let m = self.c.ncols();
        let k = self.generator(kappa);
        let mut out = vec![0.0; self.pairs.len()];
        for s in 0..2 {
            let f = &self.fock_mo[s];
            let a = mul(k.as_ref(), f.as_ref());
            let nf = Mat::from_fn(m, m, |i, j| self.n(s, i) * f[(i, j)]);
            let b = mul(k.as_ref(), nf.as_ref());
            for (o, &(p, q)) in out.iter_mut().zip(&self.pairs) {
                let (np, nq) = (self.n(s, p), self.n(s, q));
                *o += b[(q, p)] - b[(p, q)] + np * (a[(q, p)] + 2.0 * a[(p, q)])
                    - nq * (a[(p, q)] + 2.0 * a[(q, p)]);
            }
        }
        out
    }

    fn diagonal(&self) -> Vec<f64> {
        self.pairs
            .iter()
            .map(|&(p, q)| {
                (0..2)
                    .map(|s| {
                        2.0 * (self.n(s, q) - self.n(s, p))
                            * (self.fock_mo[s][(p, p)] - self.fock_mo[s][(q, q)])
                    })
                    .sum()
            })
            .collect()
    }
}

// ---- the solver ----

/// The result of one solve.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseSolution {
    /// The amplitudes `kappa`.
    pub kappa: Vec<f64>,
    /// The final residual.
    pub residual: Vec<f64>,
    /// CG iterations.
    pub iterations: usize,
}

/// The words of the error of an SCF solution that is no minimum, by which the calculator knows it.
pub(super) const INDEFINITE: &str = "the orbital Hessian is indefinite";

/// Why a solve has failed.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Failure {
    /// A direction of negative curvature (its Rayleigh quotient).
    Indefinite(f64),
    /// No convergence (the relative residual reached).
    Stalled(f64),
}

/// One right-hand side: `(Delta + K) kappa = rhs`, from `start` (zero without one).
fn conjugate_gradient(
    space: &dyn RotationSpace,
    kernel: &(dyn Fn(&[f64]) -> MoptResult<Vec<f64>> + Sync),
    rhs: &[f64],
    start: Option<&[f64]>,
    diagonal: &[f64],
    tolerance: f64,
) -> MoptResult<Result<ResponseSolution, Failure>> {
    let modes = space.zero_modes();
    let precondition = |r: &[f64]| -> Vec<f64> {
        projected(
            modes,
            r.iter()
                .zip(diagonal)
                .map(|(x, d)| x / d.abs().max(DIAGONAL_FLOOR))
                .collect(),
        )
    };
    let operator = |v: &[f64]| -> MoptResult<Vec<f64>> {
        let mut out = space.zeroth_order(v);
        for (a, k) in out.iter_mut().zip(kernel(v)?) {
            *a += k;
        }
        Ok(projected(modes, out))
    };
    let mut r = projected(modes, rhs.to_vec());
    let length_rhs = norm(&r);
    let target = (tolerance * length_rhs).max(ABSOLUTE_TOLERANCE);
    let mut x = vec![0.0; r.len()];
    if let Some(s) = start {
        if s.len() != r.len() {
            return Err(MoptError::calc(format!(
                "g-xTB coupled-perturbed equations: a start of {} amplitudes for a space of {}",
                s.len(),
                r.len()
            )));
        }
        x = projected(modes, s.to_vec());
        for (a, b) in r.iter_mut().zip(operator(&x)?) {
            *a -= b;
        }
    }
    let mut z = precondition(&r);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    // The largest Rayleigh quotient met: an estimate of |A| from below.
    let mut size = 0.0_f64;
    for iteration in 0..=MAX_ITERATIONS {
        if norm(&r) <= target.max(BACKWARD_ERROR * size * norm(&x)) {
            return Ok(Ok(ResponseSolution {
                kappa: x,
                residual: r,
                iterations: iteration,
            }));
        }
        let ap = operator(&p)?;
        let curvature = dot(&p, &ap);
        let length = dot(&p, &p);
        if !curvature.is_finite() {
            return Err(MoptError::calc(
                "g-xTB coupled-perturbed equations: the Fock response is not finite".to_string(),
            ));
        }
        size = size.max(curvature / length);
        if curvature <= -CURVATURE_TOLERANCE * length {
            return Ok(Err(Failure::Indefinite(curvature / length)));
        }
        if curvature <= 0.0 {
            return Ok(stalled(x, r, length_rhs, iteration));
        }
        let alpha = rz / curvature;
        for k in 0..x.len() {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        z = precondition(&r);
        let next = dot(&r, &z);
        let beta = next / rz;
        rz = next;
        for (pk, zk) in p.iter_mut().zip(&z) {
            *pk = zk + beta * *pk;
        }
    }
    Ok(stalled(x, r, length_rhs, MAX_ITERATIONS))
}

/// The end of a solve that does not reach its target: the solution where its residual is small
/// enough ([`STALLED_RESIDUAL`]), otherwise the failure.
fn stalled(
    x: Vec<f64>,
    r: Vec<f64>,
    length_rhs: f64,
    iterations: usize,
) -> Result<ResponseSolution, Failure> {
    let relative = norm(&r) / length_rhs;
    if relative <= STALLED_RESIDUAL {
        Ok(ResponseSolution {
            kappa: x,
            residual: r,
            iterations,
        })
    } else {
        Err(Failure::Stalled(relative))
    }
}

/// The error of a failed solve for `reference`.
fn failure(reference: Reference, f: Failure) -> MoptError {
    let class = match reference {
        Reference::Restricted => InstabilityClass::RealSinglet,
        Reference::Unrestricted => InstabilityClass::SpinConservingReal,
        Reference::RestrictedOpen => InstabilityClass::RoInternal,
        Reference::Generalized => InstabilityClass::General,
    };
    match f {
        Failure::Indefinite(c) => MoptError::calc(format!(
            "g-xTB ({}): {INDEFINITE} (curvature {c:.3e} along a search \
             direction of the coupled-perturbed equations): the SCF solution has an instability \
             of the class '{}' and is a saddle point, not a minimum; the Hessian of the nuclei \
             does not exist there as that of a ground state. Follow the instability with \
             -calc_opt scf=second_order or -stability",
            reference.letter(),
            class.name(reference)
        )),
        Failure::Stalled(r) => MoptError::calc(format!(
            "g-xTB ({}): the coupled-perturbed equations did not converge in {MAX_ITERATIONS} \
             iterations (relative residual {r:.1e}); the solution is close to an instability of \
             the class '{}' (see -stability)",
            reference.letter(),
            class.name(reference)
        )),
    }
}

/// Solve `(Delta + K) kappa = rhs` for every right-hand side, `kernel` the map `kappa ->
/// project(fock_response(density(kappa)))`, in parallel over the right-hand sides; `start` an
/// initial guess of the amplitudes for every right-hand side (zero without them).
///
/// Test: for every space, the solution of a random right-hand side against the dense solve of
/// the explicitly built operator on water / O2 (1e-10); symmetry of the operator; the zero
/// modes are null vectors.
pub fn solve(
    space: &dyn RotationSpace,
    reference: Reference,
    kernel: &(dyn Fn(&[f64]) -> MoptResult<Vec<f64>> + Sync),
    rhs: &[Vec<f64>],
    start: Option<&[Vec<f64>]>,
    tolerance: f64,
) -> MoptResult<Vec<ResponseSolution>> {
    let diagonal = space.diagonal();
    rhs.par_iter()
        .enumerate()
        .map(|(k, b)| {
            let first = start.and_then(|s| s.get(k)).map(Vec::as_slice);
            conjugate_gradient(space, kernel, b, first, &diagonal, tolerance)?
                .map_err(|f| failure(reference, f))
        })
        .collect()
}

// ---- starts from an earlier solution ----

/// The orbitals of an earlier solution, per channel (RO: one), real or complex.
#[derive(Debug, Clone)]
enum KeptOrbitals {
    /// `(C_P, C_Q)` per channel.
    Real(Vec<(Mat<f64>, Mat<f64>)>),
    /// The same for spinors.
    Complex(Vec<(Mat<c64>, Mat<c64>)>),
    /// The orbitals of RO.
    Open(Mat<f64>),
}

/// The solutions of the coupled-perturbed equations of one structure along its Cartesian
/// coordinates, kept as starts of the equations of other structures.
#[derive(Debug, Clone)]
pub struct KeptResponse {
    reference: Reference,
    orbitals: KeptOrbitals,
    /// Per coordinate the elements of `kappa` (per channel by columns, `P x Q`; complex: real
    /// and imaginary parts) or of the generator (RO: the pairs of the space).
    amplitudes: Vec<Vec<f64>>,
}

impl KeptResponse {
    /// The size in memory (bytes).
    pub fn bytes(&self) -> usize {
        let dense = |m: &Mat<f64>| 8 * m.nrows() * m.ncols();
        let orbitals: usize = match &self.orbitals {
            KeptOrbitals::Real(v) => v.iter().map(|(p, q)| dense(p) + dense(q)).sum(),
            KeptOrbitals::Complex(v) => v
                .iter()
                .map(|(p, q)| 16 * (p.nrows() * p.ncols() + q.nrows() * q.ncols()))
                .sum(),
            KeptOrbitals::Open(c) => dense(c),
        };
        orbitals + 8 * self.amplitudes.iter().map(Vec::len).sum::<usize>()
    }

    /// The bytes of the amplitudes of `coordinates` coordinates of `response`.
    pub fn bytes_of(response: &Response<'_>, coordinates: usize) -> usize {
        8 * coordinates * response.space.kept_length()
    }
}

/// `C'^dagger S C` of one channel.
fn overlap<E: Field>(new: &Mat<E>, s: &Mat<E>, old: &Mat<E>) -> Mat<E> {
    E::product(
        adjoint(new).as_ref(),
        E::product(s.as_ref(), old.as_ref()).as_ref(),
    )
}

/// The overlaps of the orbitals of one channel with those of an earlier solution.
#[derive(Debug, Clone)]
struct ChannelOverlaps<E> {
    /// `C_P'^dagger S C_P`, `C_P'^dagger S C_Q`.
    pp: Mat<E>,
    pq: Mat<E>,
    /// `C_Q'^dagger S C_P`, `C_Q'^dagger S C_Q`.
    qp: Mat<E>,
    qq: Mat<E>,
}

impl<E: Field> ChannelOverlaps<E> {
    fn new(o: &Orbitals<E>, s: &Mat<E>, old: &(Mat<E>, Mat<E>)) -> Self {
        Self {
            pp: overlap(&o.cp, s, &old.0),
            pq: overlap(&o.cp, s, &old.1),
            qp: overlap(&o.cq, s, &old.0),
            qq: overlap(&o.cq, s, &old.1),
        }
    }

    /// The `P' x Q'` block of `dG = kappa + kappa^dagger`.
    fn block(&self, kappa: &Mat<E>) -> Mat<E> {
        let a = E::product(
            E::product(self.pp.as_ref(), kappa.as_ref()).as_ref(),
            adjoint(&self.qq).as_ref(),
        );
        let b = E::product(
            E::product(self.pq.as_ref(), adjoint(kappa).as_ref()).as_ref(),
            adjoint(&self.qp).as_ref(),
        );
        Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] + b[(i, j)])
    }
}

impl<E: Field> Orbitals<E> {
    /// The scaled amplitudes of the change `dg` (`P x Q` block) of the density matrix, into
    /// `out`: the inverse of [`Self::kappa`].
    fn scaled(&self, dg: &Mat<E>, out: &mut [f64]) {
        let np = self.pairs.len();
        for (k, (&pair, &s)) in self.pairs.iter().zip(&self.scale).enumerate() {
            // On the diagonal dG = kappa + kappa^dagger = 2 kappa.
            let (w, real) = if self.is_diagonal(pair) {
                (0.5 / s, true)
            } else {
                (1.0 / s, false)
            };
            out[self.offset + k] = w * dg[pair].re();
            if E::PARTS == 2 {
                out[self.offset + np + k] = if real { 0.0 } else { w * dg[pair].im() };
            }
        }
    }
}

/// The starts of the equations of one solution from those of an earlier one.
pub struct Starts<'r> {
    kept: &'r KeptResponse,
    overlaps: StartOverlaps,
}

enum StartOverlaps {
    Real(Vec<ChannelOverlaps<f64>>),
    Complex(Vec<ChannelOverlaps<c64>>),
    Open(Mat<f64>),
}

/// `kappa` of one channel from its kept elements, from `at` on.
fn kept_kappa<E: Field>(data: &[f64], at: &mut usize, rows: usize, cols: usize) -> Mat<E> {
    let start = *at;
    *at += rows * cols * E::PARTS;
    Mat::from_fn(rows, cols, |i, j| {
        let k = start + E::PARTS * (j * rows + i);
        let im = if E::PARTS == 2 { data[k + 1] } else { 0.0 };
        E::new(data[k], im)
    })
}

/// The elements of `kappa` appended to `out`.
fn keep_kappa<E: Field>(kappa: &Mat<E>, out: &mut Vec<f64>) {
    for j in 0..kappa.ncols() {
        for i in 0..kappa.nrows() {
            out.push(kappa[(i, j)].re());
            if E::PARTS == 2 {
                out.push(kappa[(i, j)].im());
            }
        }
    }
}

impl Starts<'_> {
    /// The number of coordinates.
    pub fn len(&self) -> usize {
        self.kept.amplitudes.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.kept.amplitudes.is_empty()
    }

    /// The start of the amplitudes of `response` along `sum_x u_x e_x`.
    pub fn along(&self, response: &Response<'_>, u: &[f64]) -> Vec<f64> {
        let mut data: Vec<f64> = Vec::new();
        for (x, &f) in u.iter().enumerate() {
            if f == 0.0 {
                continue;
            }
            let Some(a) = self.kept.amplitudes.get(x) else {
                continue;
            };
            if data.is_empty() {
                data = vec![0.0; a.len()];
            }
            for (d, v) in data.iter_mut().zip(a) {
                *d += f * v;
            }
        }
        let mut out = vec![0.0; response.dim()];
        if data.is_empty() {
            return out;
        }
        let mut at = 0;
        match (&self.overlaps, &response.space) {
            (StartOverlaps::Real(v), Space::Real(s)) => {
                for (t, o) in v.iter().zip(&s.channels) {
                    let kappa = kept_kappa::<f64>(&data, &mut at, t.pp.ncols(), t.qq.ncols());
                    o.scaled(&t.block(&kappa), &mut out);
                }
            }
            (StartOverlaps::Complex(v), Space::Complex(s)) => {
                for (t, o) in v.iter().zip(&s.channels) {
                    let kappa = kept_kappa::<c64>(&data, &mut at, t.pp.ncols(), t.qq.ncols());
                    o.scaled(&t.block(&kappa), &mut out);
                }
            }
            (StartOverlaps::Open(t), Space::Open(s)) => {
                let m = s.c.ncols();
                let mut k = Mat::<f64>::zeros(m, m);
                for (&(p, q), &x) in s.pairs.iter().zip(&data) {
                    k[(p, q)] = x;
                    k[(q, p)] = -x;
                }
                let z = mul(mul(t.as_ref(), k.as_ref()).as_ref(), t.transpose());
                for (o, &(p, q)) in out.iter_mut().zip(&s.pairs) {
                    *o = 0.5 * (z[(p, q)] - z[(q, p)]);
                }
            }
            _ => {}
        }
        if out.iter().all(|v| v.is_finite()) {
            out
        } else {
            vec![0.0; response.dim()]
        }
    }
}

// ---- the response of a solution ----

/// The rotation space of a solution.
#[derive(Debug, Clone)]
enum Space {
    Real(ScaledSpace<f64>),
    Complex(ScaledSpace<c64>),
    Open(Box<RoSpace>),
}

impl Space {
    fn rotations(&self) -> &dyn RotationSpace {
        match self {
            Self::Real(s) => s,
            Self::Complex(s) => s,
            Self::Open(s) => s.as_ref(),
        }
    }

    /// The numbers of one kept set of amplitudes.
    fn kept_length(&self) -> usize {
        match self {
            Self::Real(s) => s.channels.iter().map(|o| o.cp.ncols() * o.cq.ncols()).sum(),
            Self::Complex(s) => s
                .channels
                .iter()
                .map(|o| 2 * o.cp.ncols() * o.cq.ncols())
                .sum(),
            Self::Open(s) => s.pairs.len(),
        }
    }

    fn metric_density(&self, ds: &Mat<f64>) -> MoptResult<SpinDensity> {
        match self {
            Self::Real(s) => s.metric_density(ds),
            Self::Complex(s) => s.metric_density(ds),
            Self::Open(s) => Ok(s.metric_density(ds)),
        }
    }

    fn right_hand_side(&self, fock: &SpinFock, ds: &Mat<f64>) -> MoptResult<Vec<f64>> {
        match self {
            Self::Real(s) => Ok(s.right_hand_side(fock, ds)),
            Self::Complex(s) => Ok(s.right_hand_side(fock, ds)),
            Self::Open(s) => s.right_hand_side(fock, ds),
        }
    }

    fn weighted_change(&self, a: &[f64], fock: &SpinFock, ds: &Mat<f64>) -> MoptResult<Mat<f64>> {
        match self {
            Self::Real(s) => Ok(s.weighted_change(a, fock, ds)),
            Self::Complex(s) => Ok(s.weighted_change(a, fock, ds)),
            Self::Open(s) => s.weighted_change(a, fock, ds),
        }
    }
}

/// The first-order response of a solution to one perturbation.
#[derive(Debug, Clone)]
pub struct FirstOrder {
    /// `dP`.
    pub density: SpinDensity,
    /// `dW` (spin-traced, symmetric).
    pub weighted: Mat<f64>,
    /// The change of the orbital-basis density matrices (for the 2n+1 assembly): the
    /// amplitudes of the space.
    pub amplitudes: Vec<f64>,
    /// The total first-order Fock blocks `F^(x) + K[dP]` (AO basis).
    pub fock: SpinFock,
    /// CG iterations.
    pub iterations: usize,
}

/// The occupied orbitals of one channel and their first-order change (a path `C + t dC` whose
/// span is the perturbed occupied space to first order; `P = w` times the projector on it).
#[derive(Debug, Clone)]
pub struct OccupiedOrbitals<E> {
    /// Coefficients (columns).
    pub coefficients: Mat<E>,
    /// Their change.
    pub change: Mat<E>,
    /// The weight of the channel.
    pub weight: f64,
}

/// The orbitals of one channel of fractional occupations and the first-order change of its
/// density matrix `G` in the basis of the orbitals orthonormalized in the perturbed metric.
#[derive(Debug, Clone)]
pub struct ThermalOrbitals<E> {
    /// Canonical coefficients (columns).
    pub coefficients: Mat<E>,
    /// Orbital energies (Hartree).
    pub energies: Vec<f64>,
    /// Occupations (`0..1`).
    pub occupations: Vec<f64>,
    /// The weight of the channel.
    pub weight: f64,
    /// `kT` (Hartree).
    pub kt: f64,
    /// The chemical potential (Hartree).
    pub mu: f64,
    /// `dG`.
    pub change: Mat<E>,
    /// `dF~ - dmu` (`dG_pq = -L_pq` times it).
    pub slope: Mat<E>,
}

/// The first-order path of the density: the occupied orbitals of every channel (R: one, U and
/// RO: alpha, beta, G: the spinors), or the density matrices of fractional occupations.
#[derive(Debug, Clone)]
pub enum OccupiedSet {
    /// R, U, RO at integer occupations.
    Real(Vec<OccupiedOrbitals<f64>>),
    /// G at integer occupations.
    Complex(OccupiedOrbitals<c64>),
    /// R, U at a finite electronic temperature.
    ThermalReal(Vec<ThermalOrbitals<f64>>),
    /// G at a finite electronic temperature.
    ThermalComplex(ThermalOrbitals<c64>),
}

impl<E: Field> Orbitals<E> {
    /// The occupied orbitals with the change of the amplitudes `a` in the changed metric
    /// (`dC = C_virt (kappa - 1/2 X_vo)`; 0 K).
    fn occupied(&self, a: &[f64], ds: &Mat<f64>) -> OccupiedOrbitals<E> {
        let x = self.pair_block(&E::spin_diagonal(ds, self.c.nrows()));
        let kappa = self.kappa(a);
        let t = Mat::from_fn(kappa.nrows(), kappa.ncols(), |p, q| {
            kappa[(p, q)] - x[(p, q)] * 0.5
        });
        OccupiedOrbitals {
            coefficients: self.cq.clone(),
            change: E::product(self.cp.as_ref(), t.as_ref()),
            weight: self.weight,
        }
    }

    /// The path of the density matrix for the total first-order Fock matrix `fock` (AO) and
    /// the amplitudes `a` in the changed metric (`kt > 0`).
    fn thermal(&self, a: &[f64], fock: &Mat<E>, ds: &Mat<f64>) -> ThermalOrbitals<E> {
        let m = self.c.ncols();
        let ct = adjoint(&self.c);
        let to_mo = |f: &Mat<E>| {
            E::product(
                E::product(ct.as_ref(), f.as_ref()).as_ref(),
                self.c.as_ref(),
            )
        };
        let f = to_mo(fock);
        let x = to_mo(&E::spin_diagonal(ds, self.c.nrows()));
        let mut slope = Mat::from_fn(m, m, |p, q| {
            f[(p, q)] - x[(p, q)] * (0.5 * (self.eps[p] + self.eps[q]))
        });
        let (mut top, mut bottom) = (0.0, 0.0);
        for p in 0..m {
            let l = divided_difference(self.eps[p], self.eps[p], self.occ[p], self.occ[p], self.kt);
            top += l * slope[(p, p)].re();
            bottom += l;
        }
        if bottom > 0.0 {
            for p in 0..m {
                slope[(p, p)] = slope[(p, p)] - E::new(top / bottom, 0.0);
            }
        }
        let kappa = self.kappa(a);
        let mut change = Mat::from_fn(m, m, |_, _| E::new(0.0, 0.0));
        for &(p, q) in &self.pairs {
            let v = kappa[(p, q)];
            let row = p + self.lo;
            change[(row, q)] = change[(row, q)] + v;
            change[(q, row)] = change[(q, row)] + v.conj();
        }
        ThermalOrbitals {
            coefficients: self.c.clone(),
            energies: self.eps.clone(),
            occupations: self.occ.clone(),
            weight: self.weight,
            kt: self.kt,
            mu: self.mu,
            change,
            slope,
        }
    }
}

impl RoSpace {
    /// The alpha and beta occupied orbitals with their change.
    fn occupied(&self, a: &[f64], ds: &Mat<f64>) -> Vec<OccupiedOrbitals<f64>> {
        let m = self.c.ncols();
        let k = self.generator(a);
        let x = self.to_mo(ds);
        let top = self.closed + self.open;
        // Closed columns: open and virtual rows; open columns: virtual rows.
        let t = Mat::from_fn(m, top, |p, q| {
            let first = if q < self.closed { self.closed } else { top };
            if p >= first {
                k[(p, q)] - 0.5 * x[(p, q)]
            } else {
                0.0
            }
        });
        let change = mul(self.c.as_ref(), t.as_ref());
        [top, self.closed]
            .into_iter()
            .map(|n| OccupiedOrbitals {
                coefficients: columns(&self.c, 0, n),
                change: columns(&change, 0, n),
                weight: 1.0,
            })
            .collect()
    }
}

/// The coupled-perturbed equations of one converged solution.
pub struct Response<'a> {
    functional: Functional<'a>,
    solution: &'a ScfSolution,
    exchange: ExchangeState<'a>,
    metric: Mat<f64>,
    space: Space,
    /// Relative residual of the solves.
    pub tolerance: f64,
}

/// `kT` (Hartree) of an electronic temperature in kelvin.
pub fn thermal_energy(temperature: f64) -> f64 {
    BOLTZMANN_HARTREE_PER_K * temperature
}

impl<'a> Response<'a> {
    /// The equations of `solution` at the electronic temperature `temperature` (K; that of
    /// its SCF).
    pub fn new(
        functional: &Functional<'a>,
        solution: &'a ScfSolution,
        temperature: f64,
    ) -> MoptResult<Self> {
        let geom = functional.geom;
        let metric = scf_metric(&geom.integrals.overlap);
        let kt = thermal_energy(temperature);
        let fock = &solution.evaluation.fock;
        let density = &solution.density;
        let space = match &solution.orbitals {
            ScfOrbitals::Restricted {
                coefficients,
                occupations,
                ..
            } => Space::Real(ScaledSpace::new(
                &[(coefficients.clone(), occupations.clone(), 2.0)],
                fock,
                density,
                kt,
            )?),
            ScfOrbitals::Unrestricted {
                coefficients,
                occupations,
                ..
            } => {
                let channels: Vec<(Mat<f64>, Vec<f64>, f64)> = coefficients
                    .iter()
                    .zip(occupations)
                    .map(|(c, o)| (c.clone(), o.clone(), 1.0))
                    .collect();
                Space::Real(ScaledSpace::new(&channels, fock, density, kt)?)
            }
            ScfOrbitals::RestrictedOpen {
                coefficients,
                closed,
                open,
                ..
            } => {
                if kt > 0.0 {
                    return Err(MoptError::unsupported(
                        "g-xTB (RO): no response at a finite electronic temperature (the RO \
                         reference has no smearing)",
                    ));
                }
                Space::Open(Box::new(RoSpace::new(
                    coefficients,
                    *closed,
                    *open,
                    fock,
                    density,
                )?))
            }
            ScfOrbitals::General {
                coefficients,
                occupations,
                ..
            } => {
                let mut s = ScaledSpace::new(
                    &[(coefficients.clone(), occupations.clone(), 1.0)],
                    fock,
                    density,
                    kt,
                )?;
                let modes = s.spin_modes(&metric);
                s.add_modes(modes);
                Space::Complex(s)
            }
        };
        let exchange = ExchangeState::new(
            &geom.layout,
            &geom.exchange,
            &metric,
            density,
            &solution.evaluation.populations.shell_charges,
        )?;
        Ok(Self {
            functional: *functional,
            solution,
            exchange,
            metric,
            space,
            tolerance: TOLERANCE,
        })
    }

    /// The exchange terms at the density of the solution.
    pub fn exchange(&self) -> &ExchangeState<'a> {
        &self.exchange
    }

    /// The elements of `amplitudes` (of one coordinate) that [`Self::keep`] takes.
    pub fn kept(&self, amplitudes: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.space.kept_length());
        match &self.space {
            Space::Real(s) => {
                for o in &s.channels {
                    keep_kappa(&o.kappa(amplitudes), &mut out);
                }
            }
            Space::Complex(s) => {
                for o in &s.channels {
                    keep_kappa(&o.kappa(amplitudes), &mut out);
                }
            }
            Space::Open(_) => out.extend_from_slice(amplitudes),
        }
        out
    }

    /// The solutions along the Cartesian coordinates (in their order, each by [`Self::kept`]) as
    /// starts of other structures.
    pub fn keep(&self, amplitudes: Vec<Vec<f64>>) -> KeptResponse {
        KeptResponse {
            reference: self.solution.reference,
            orbitals: match &self.space {
                Space::Real(s) => KeptOrbitals::Real(
                    s.channels
                        .iter()
                        .map(|o| (o.cp.clone(), o.cq.clone()))
                        .collect(),
                ),
                Space::Complex(s) => KeptOrbitals::Complex(
                    s.channels
                        .iter()
                        .map(|o| (o.cp.clone(), o.cq.clone()))
                        .collect(),
                ),
                Space::Open(s) => KeptOrbitals::Open(s.c.clone()),
            },
            amplitudes,
        }
    }

    /// The starts of these equations from the solutions `kept` of another structure (or of this
    /// one: along any displacement); `None` where they do not fit (another reference, basis or
    /// number of electrons, occupations of another kind).
    pub fn starts<'r>(&self, kept: &'r KeptResponse) -> Option<Starts<'r>> {
        if kept.reference != self.solution.reference {
            return None;
        }
        let shapes = |new: (usize, usize, usize), old: (usize, usize, usize)| new == old;
        let overlaps = match (&self.space, &kept.orbitals) {
            (Space::Real(s), KeptOrbitals::Real(v)) if v.len() == s.channels.len() => {
                let fits = s.channels.iter().zip(v).all(|(o, (p, q))| {
                    shapes(
                        (o.cp.nrows(), o.cp.ncols(), o.cq.ncols()),
                        (p.nrows(), p.ncols(), q.ncols()),
                    )
                });
                if !fits {
                    return None;
                }
                StartOverlaps::Real(
                    s.channels
                        .iter()
                        .zip(v)
                        .map(|(o, old)| ChannelOverlaps::new(o, &self.metric, old))
                        .collect(),
                )
            }
            (Space::Complex(s), KeptOrbitals::Complex(v)) if v.len() == s.channels.len() => {
                let fits = s.channels.iter().zip(v).all(|(o, (p, q))| {
                    shapes(
                        (o.cp.nrows(), o.cp.ncols(), o.cq.ncols()),
                        (p.nrows(), p.ncols(), q.ncols()),
                    )
                });
                if !fits {
                    return None;
                }
                let rows = s.channels.first().map_or(0, |o| o.c.nrows());
                let metric = c64::spin_diagonal(&self.metric, rows);
                StartOverlaps::Complex(
                    s.channels
                        .iter()
                        .zip(v)
                        .map(|(o, old)| ChannelOverlaps::new(o, &metric, old))
                        .collect(),
                )
            }
            (Space::Open(s), KeptOrbitals::Open(c))
                if c.nrows() == s.c.nrows()
                    && c.ncols() == s.c.ncols()
                    && kept.amplitudes.iter().all(|a| a.len() == s.pairs.len()) =>
            {
                StartOverlaps::Open(overlap(&s.c, &self.metric, c))
            }
            _ => return None,
        };
        Some(Starts { kept, overlaps })
    }

    /// Number of real amplitudes.
    pub fn dim(&self) -> usize {
        self.space.rotations().dim()
    }

    /// The generator `K` of the rotation `C exp(K)` of the orbitals of RO that the amplitudes
    /// stand for (`None` for the other references).
    pub(super) fn open_shell_rotation(&self, amplitudes: &[f64]) -> Option<Mat<f64>> {
        match &self.space {
            Space::Open(s) => Some(s.generator(amplitudes)),
            _ => None,
        }
    }

    /// `K[dP]`: the first-order change of the Fock blocks for a density change (the same
    /// numbers as [`Functional::fock_response`], with the products of the reference kept).
    pub fn kernel(&self, delta: &SpinDensity) -> MoptResult<SpinFock> {
        let geom = self.functional.geom;
        let pop = &self.solution.evaluation.populations;
        let dpop = population_change(geom, delta)?;
        let mut dv = self.functional.potential_response(pop, &dpop);
        let (mut df, dvx) = self
            .exchange
            .fock_change(Some(delta), &dpop.shell_charges, None)?;
        for (v, w) in dv.shell.iter_mut().zip(&dvx) {
            *v += w;
        }
        let charge = potential_fock(
            &geom.layout,
            &self.metric,
            &geom.integrals,
            &dv,
            delta.kind(),
        )?;
        add_fock(&mut df, &charge)?;
        Ok(df)
    }

    /// The first-order path of the density of `first` (its overlap change `ds`).
    pub fn occupied(&self, first: &FirstOrder, ds: &Mat<f64>) -> MoptResult<OccupiedSet> {
        let a = &first.amplitudes;
        match &self.space {
            Space::Real(s) if s.channels.iter().any(|o| o.kt > 0.0) => {
                Ok(OccupiedSet::ThermalReal(
                    s.channels
                        .iter()
                        .zip(f64::fock_channels(&first.fock))
                        .map(|(o, f)| o.thermal(a, &f, ds))
                        .collect(),
                ))
            }
            Space::Real(s) => Ok(OccupiedSet::Real(
                s.channels.iter().map(|o| o.occupied(a, ds)).collect(),
            )),
            Space::Complex(s) => {
                let o = s.channels.first().ok_or_else(channel_error)?;
                if o.kt > 0.0 {
                    let f = c64::fock_channels(&first.fock);
                    let f = f.first().ok_or_else(channel_error)?;
                    Ok(OccupiedSet::ThermalComplex(o.thermal(a, f, ds)))
                } else {
                    Ok(OccupiedSet::Complex(o.occupied(a, ds)))
                }
            }
            Space::Open(s) => Ok(OccupiedSet::Real(s.occupied(a, ds))),
        }
    }

    /// `(Delta + K) kappa` without the projection on the zero modes (for the tests).
    pub fn operator(&self, kappa: &[f64]) -> MoptResult<Vec<f64>> {
        let space = self.space.rotations();
        let mut out = space.zeroth_order(kappa);
        for (o, k) in out
            .iter_mut()
            .zip(space.project(&self.kernel(&space.density(kappa))?))
        {
            *o += k;
        }
        Ok(out)
    }

    /// Solve `(Delta + K) kappa = rhs` for the right-hand sides, from `start` (one guess per
    /// right-hand side; zero without them).
    pub fn solve(
        &self,
        rhs: &[Vec<f64>],
        start: Option<&[Vec<f64>]>,
    ) -> MoptResult<Vec<ResponseSolution>> {
        let space = self.space.rotations();
        let kernel = |k: &[f64]| -> MoptResult<Vec<f64>> {
            Ok(space.project(&self.kernel(&space.density(k))?))
        };
        solve(
            space,
            self.solution.reference,
            &kernel,
            rhs,
            start,
            self.tolerance,
        )
    }

    /// The first-order response to a perturbation with the Fock change `fock` at fixed
    /// density (`F^(x)`) and the overlap change `ds` (`S^x`), from the amplitudes `start` (zero
    /// without them).
    pub fn first_order(
        &self,
        fock: &SpinFock,
        ds: &Mat<f64>,
        start: Option<&[f64]>,
    ) -> MoptResult<FirstOrder> {
        let space = self.space.rotations();
        let metric_part = self.space.metric_density(ds)?;
        let mut fixed = self.kernel(&metric_part)?;
        add_fock(&mut fixed, fock)?;
        let rhs: Vec<f64> = self
            .space
            .right_hand_side(&fixed, ds)?
            .iter()
            .map(|x| -x)
            .collect();
        let kernel = |k: &[f64]| -> MoptResult<Vec<f64>> {
            Ok(space.project(&self.kernel(&space.density(k))?))
        };
        let solution = conjugate_gradient(
            space,
            &kernel,
            &rhs,
            start,
            &space.diagonal(),
            self.tolerance,
        )?
        .map_err(|f| failure(self.solution.reference, f))?;
        let response = space.density(&solution.kappa);
        let mut total = self.kernel(&response)?;
        add_fock(&mut total, &fixed)?;
        let weighted = self.space.weighted_change(&solution.kappa, &total, ds)?;
        Ok(FirstOrder {
            density: add_density(&metric_part, &response).ok_or_else(channel_error)?,
            weighted,
            amplitudes: solution.kappa,
            fock: total,
            iterations: solution.iterations,
        })
    }
}

/// `a + b` of densities of the same representation.
pub(super) fn add_density(a: &SpinDensity, b: &SpinDensity) -> Option<SpinDensity> {
    let c = |x: &Mat<c64>, y: &Mat<c64>| {
        Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)] + y[(i, j)])
    };
    match (a, b) {
        (SpinDensity::Restricted(x), SpinDensity::Restricted(y)) => {
            Some(SpinDensity::Restricted(x + y))
        }
        (
            SpinDensity::Collinear { alpha, beta },
            SpinDensity::Collinear {
                alpha: ya,
                beta: yb,
            },
        ) => Some(SpinDensity::Collinear {
            alpha: alpha + ya,
            beta: beta + yb,
        }),
        (
            SpinDensity::General { aa, ab, bb },
            SpinDensity::General {
                aa: ya,
                ab: yab,
                bb: yb,
            },
        ) => Some(SpinDensity::General {
            aa: c(aa, ya),
            ab: c(ab, yab),
            bb: c(bb, yb),
        }),
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::super::density::tests::Rng;
    use super::super::functional::tests::random_change;
    use super::super::geometry::tests::{setup_of, system};
    use super::super::geometry::GeometryLayer;
    use super::super::integrals::tests::params;
    use super::super::scf::gates::{geometry_of, golden};
    use super::super::scf::{self, ElectronCount, Guess, ScfSettings};
    use super::super::spin::SpinTexture;
    use super::*;
    use crate::core_infra::json::JsonValue;
    use crate::math::linalg::DenseLu;

    fn find(file: &str, key: &str, name: &str) -> (Vec<u8>, Vec<[f64; 3]>) {
        let doc = golden(file);
        let list = doc.get(key).and_then(JsonValue::as_array).unwrap();
        geometry_of(
            list.iter()
                .find(|v| v.get("name").and_then(JsonValue::as_str) == Some(name))
                .unwrap_or_else(|| panic!("no {name}")),
        )
    }

    /// The converged solution of a molecule.
    fn solved(
        mol: &(Vec<u8>, Vec<[f64; 3]>),
        charge: i32,
        multiplicity: u32,
        reference: Reference,
        temperature: f64,
        texture: Option<SpinTexture>,
    ) -> (GeometryLayer, ScfSolution) {
        let sys = system(&mol.0, &mol.1, charge, multiplicity);
        let p = params();
        let layer = GeometryLayer::build(p, &sys, &setup_of("switching", &sys)).unwrap();
        let electrons = ElectronCount::of_structure(p, &layer.layout, sys.spin_charge).unwrap();
        let settings = ScfSettings {
            accuracy: 1e-7,
            temperature,
            ..ScfSettings::default()
        };
        let guess = texture.map_or(Guess::Eeqbc, Guess::Texture);
        let solution = scf::solve(
            &Functional { geom: &layer },
            reference,
            electrons,
            &settings,
            guess,
            false,
        )
        .unwrap();
        (layer, solution)
    }

    fn canted() -> SpinTexture {
        let mut t = SpinTexture::collinear(2);
        t.directions[1] = [0.0, -1.0, 0.0];
        t
    }

    /// The second divided difference of the Fermi function: symmetric, continuous across the
    /// border of its two forms, and equal to the recursion from well separated points.
    #[test]
    fn the_second_divided_difference_of_the_fermi_function() {
        let (mu, kt) = (-0.3, 0.02);
        let f = |e: f64| 1.0 / (1.0 + ((e - mu) / kt).exp());
        for (x, y, z) in [
            (-0.35, -0.31, -0.2),
            (-0.4, -0.3, -0.29),
            (-0.6, -0.31, 0.2),
        ] {
            let first = |a: f64, b: f64| (f(a) - f(b)) / (a - b);
            let expected = (first(x, y) - first(y, z)) / (x - z);
            for p in [[x, y, z], [z, x, y], [y, z, x]] {
                let v = second_difference(p, mu, kt);
                let scale = expected.abs().max(1.0);
                assert!((v - expected).abs() < 1e-10 * scale, "{v} {expected}");
            }
        }
        // Equal levels: f''/2.
        let e = -0.31;
        let g = f(e);
        let second = g * (1.0 - g) * (1.0 - 2.0 * g) / (kt * kt);
        assert!((second_difference([e; 3], mu, kt) - 0.5 * second).abs() < 1e-10 * second.abs());
        // Both sides of the border.
        let w = SERIES_WIDTH * kt;
        let inside = second_difference([e, e + 0.3 * w, e + w * (1.0 - 1e-9)], mu, kt);
        let outside = second_difference([e, e + 0.3 * w, e + w * (1.0 + 1e-9)], mu, kt);
        assert!(
            (inside - outside).abs() < 1e-7 * inside.abs().max(1.0),
            "{inside} {outside}"
        );
    }

    /// The kernel with the kept products equals [`Functional::fock_response`]; the operator is
    /// symmetric; its solution equals the dense solve; the zero modes are null vectors: R
    /// water, U, RO and G O2, at 0 K, and R and U with a smearing.
    #[test]
    fn the_solver_against_the_dense_operator() {
        let water = find("intermediates", "cases", "H2O");
        let o2 = find("U", "cases", "O2_triplet");
        let cases = [
            ("R water", &water, 1, Reference::Restricted, 0.0),
            (
                "R water, 20000 K",
                &water,
                1,
                Reference::Restricted,
                20000.0,
            ),
            ("U O2", &o2, 3, Reference::Unrestricted, 0.0),
            ("U O2, 8000 K", &o2, 3, Reference::Unrestricted, 8000.0),
            ("RO O2", &o2, 3, Reference::RestrictedOpen, 0.0),
            ("G O2", &o2, 3, Reference::Generalized, 0.0),
        ];
        let mut rng = Rng(77);
        for (name, mol, multiplicity, reference, t) in cases {
            let texture = (reference == Reference::Generalized).then(canted);
            let (layer, solution) = solved(mol, 0, multiplicity, reference, t, texture);
            let functional = Functional { geom: &layer };
            let mut response = Response::new(&functional, &solution, t).unwrap();
            response.tolerance = 1e-12;
            let delta = random_change(&mut rng, &solution.density);
            let a = response.kernel(&delta).unwrap();
            let b = functional
                .fock_response(&solution.density, &solution.evaluation, &delta)
                .unwrap();
            let space = response.space.rotations();
            let kernel_dev = space
                .project(&a)
                .iter()
                .zip(space.project(&b))
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            let d = response.dim();
            let mut h = Mat::<f64>::zeros(d, d);
            for j in 0..d {
                let mut e = vec![0.0; d];
                e[j] = 1.0;
                for (i, v) in response.operator(&e).unwrap().into_iter().enumerate() {
                    h[(i, j)] = v;
                }
            }
            let mut asymmetry = 0.0_f64;
            for i in 0..d {
                for j in 0..d {
                    asymmetry = asymmetry.max((h[(i, j)] - h[(j, i)]).abs());
                }
            }
            // Zero modes are null vectors (the particle number by the projection only).
            let mut null = 0.0_f64;
            if reference == Reference::Generalized {
                for m in space.zero_modes() {
                    null = null.max(norm(&response.operator(m).unwrap()));
                }
            }
            // The dense solve in the complement of the modes: shift them away.
            let modes = space.zero_modes().to_vec();
            let projector = Mat::from_fn(d, d, |i, j| {
                let mut v = if i == j { 1.0 } else { 0.0 };
                for m in &modes {
                    v -= m[i] * m[j];
                }
                v
            });
            let mut php = &projector * &h * &projector;
            for m in &modes {
                for i in 0..d {
                    for j in 0..d {
                        php[(i, j)] += m[i] * m[j];
                    }
                }
            }
            let rhs: Vec<f64> = projected(&modes, (0..d).map(|_| rng.next()).collect());
            let dense = DenseLu::new(php.as_ref())
                .unwrap()
                .solve(Mat::from_fn(d, 1, |i, _| rhs[i]).as_ref());
            let sol = response.solve(std::slice::from_ref(&rhs), None).unwrap();
            // From the solution itself nothing is left to do.
            let again = response
                .solve(std::slice::from_ref(&rhs), Some(&[sol[0].kappa.clone()]))
                .unwrap();
            assert!(again[0].iterations <= 2, "{name}: {}", again[0].iterations);
            let dev = (0..d).fold(0.0_f64, |m, i| {
                m.max((dense[(i, 0)] - sol[0].kappa[i]).abs())
            });
            let (w, _) = symmetric_eigen(&php).unwrap();
            let lowest = w.iter().copied().fold(f64::INFINITY, f64::min);
            println!(
                "{name}: dim {d}, modes {}, kernel {kernel_dev:.1e}, asymmetry {asymmetry:.1e}, \
                 null {null:.1e}, solve {dev:.1e} in {} iterations, lowest eigenvalue {lowest:.3e}",
                modes.len(),
                sol[0].iterations
            );
            assert!(kernel_dev <= 1e-10, "{name}");
            assert!(asymmetry <= 1e-8, "{name}");
            assert!(null <= 1e-6, "{name}");
            assert!(dev <= 1e-10, "{name}");
        }
    }
}
