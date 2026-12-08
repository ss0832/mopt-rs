//! The slow relaxations of a network with detailed balance and its metastable sets by PCCA+
//! (S. Röblitz, M. Weber, Adv. Data Anal. Classif. 2013, 7, 147, DOI
//! 10.1007/s11634-013-0134-6).
//!
//! **Slow modes.** The relaxation rates `mu_k` and functions `phi_k` of the generator solve
//! `L phi = mu Pi phi`, with `L` the Laplacian of the fluxes and `Pi` the stationary
//! distribution (the generator symmetrized by detailed balance). The rates of a network of an
//! exploration span many orders of magnitude, beyond what a dense eigensolver resolves next to
//! the fastest (an absolute error of `1e-16` of the largest rate), so the slowest are found by
//! inverse subspace iteration: every step solves `L x = Pi phi` with the subtraction-free
//! factor of [`super::GroundedLaplacian`] (one state, the most populated, held), keeps the
//! solutions orthogonal to the constant in the weights of `Pi`, and turns them by the
//! Rayleigh-Ritz matrix of the inverse. The rates reported are the Rayleigh quotients of the
//! final functions as Dirichlet forms, `sum_e F_e (phi_a - phi_b)^2 / sum_i pi_i phi_i^2`, sums of
//! positive terms that keep their digits whatever the other rates. The start functions come
//! from a seeded generator, so that the same network gives the same result.
//!
//! **Number of sets.** `m` metastable sets go with the `m - 1` slowest rates and a gap after
//! them: the number proposed is the `m` (2 to the most asked for) of the largest ratio
//! `mu_m / mu_(m-1)`.
//!
//! **PCCA+.** The memberships `chi = X A` are a linear transformation of the slowest functions
//! `X = [1, phi_1, ..., phi_(m-1)]` (orthonormal in the weights of `Pi`) that are not negative and
//! sum to one for every state. `A` starts from the inner simplex algorithm (the `m` states that
//! span the largest simplex in the rows of `X`, found by Gram-Schmidt, `A = X(idx)^-1`); the
//! first row and column of `A` follow from the others so that `A` is feasible (the
//! transformation of section 3.2 of Röblitz and Weber), and the others maximize the crispness
//! `trace(diag(A_1j)^-1 A^T A)` (at most `m`) by the simplex method of J. A. Nelder, R. Mead
//! (Comput. J. 1965, 7, 308, DOI 10.1093/comjnl/7.4.308) from a fixed start. The coarse-grained
//! generator is `(chi^T Pi chi)^-1 chi^T Pi Q chi` (`Q` the generator acting on functions),
//! its rows the rates from one set to the others; the occupation of a set is `sum_i pi_i
//! chi_iI`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Dense linear algebra of a few columns reads best with its indices.
#![allow(clippy::needless_range_loop)]

use faer::Mat;

use super::{FluxNetwork, GroundedLaplacian};
use crate::core_infra::rng::Rng;
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::{inverse_small, symmetric_eigen};

/// Steps of the inverse subspace iteration at most.
const MAX_STEPS: usize = 400;

/// The slowest relaxations of a network.
#[derive(Debug, Clone)]
pub struct SlowModes {
    /// The relaxation rates `mu_1 <= mu_2 <= ...` (1/s; the 0 of the stationary distribution
    /// is not among them).
    pub rates: Vec<f64>,
    /// The functions: column 0 is the constant 1, column `k` that of `rates[k - 1]`; orthonormal
    /// in the weights of [`SlowModes::pi`].
    pub vectors: Mat<f64>,
    /// The stationary distribution.
    pub pi: Vec<f64>,
    /// The steps of the iteration.
    pub steps: usize,
    /// Whether the rates asked for settled to `1e-10` of themselves.
    pub converged: bool,
}

/// Make the columns `block[from..]` orthonormal in the weights `pi`, orthogonal to the constant
/// and to the columns before them (modified Gram-Schmidt, twice); a column that vanishes is
/// replaced by a unit vector.
fn orthonormalize(block: &mut [Vec<f64>], pi: &[f64], from: usize) {
    let n = pi.len();
    for k in from..block.len() {
        for _ in 0..2 {
            let mean: f64 = (0..n).map(|i| pi[i] * block[k][i]).sum();
            for v in block[k].iter_mut() {
                *v -= mean;
            }
            for j in 0..k {
                let c: f64 = (0..n).map(|i| pi[i] * block[k][i] * block[j][i]).sum();
                for i in 0..n {
                    block[k][i] -= c * block[j][i];
                }
            }
        }
        let norm: f64 = (0..n)
            .map(|i| pi[i] * block[k][i] * block[k][i])
            .sum::<f64>()
            .sqrt();
        if norm > 1e-150 && norm.is_finite() {
            for v in block[k].iter_mut() {
                *v /= norm;
            }
        } else {
            block[k] = (0..n).map(|i| if i == k % n { 1.0 } else { 0.0 }).collect();
        }
    }
}

/// `sum_e w_e (f_a - f_b) (g_a - g_b)`.
fn dirichlet(weights: &[(usize, usize, f64)], f: &[f64], g: &[f64]) -> f64 {
    weights
        .iter()
        .map(|&(a, b, w)| w * (f[a] - f[b]) * (g[a] - g[b]))
        .sum()
}

/// The `count` slowest relaxations of the connected network `net`, from start functions of the
/// seed `seed`. The functions are locked one by one, the slowest first, when their rate has
/// settled; the others go on orthogonal to them, so that the Rayleigh-Ritz matrix of those left
/// has the scale of the slowest of them (rates many orders of magnitude apart are found each
/// to its own digits).
pub fn slow_modes(net: &FluxNetwork, count: usize, seed: u64) -> MoptResult<SlowModes> {
    let n = net.len();
    if n < 2 {
        return Err(MoptError::config(
            "slow modes need a network of two states or more",
        ));
    }
    if net.components().iter().any(|&c| c != 0) {
        return Err(MoptError::config(
            "slow modes need a connected network (one part)",
        ));
    }
    let p = count.min(n - 1).max(1);
    let q = (p + 2).min(n - 1);
    let ln_z = net.ln_total();
    let pi: Vec<f64> = net.ln_pi.iter().map(|l| (l - ln_z).exp()).collect();
    let (weights, top) = net.weights();
    let scale = (top - ln_z).exp();
    let held = (0..n)
        .max_by(|&a, &b| pi[a].total_cmp(&pi[b]).then(b.cmp(&a)))
        .unwrap_or(0);
    let grounded: Vec<bool> = (0..n).map(|i| i == held).collect();
    let laplacian = GroundedLaplacian::new(n, &weights, &grounded);
    let mut rng = Rng::from_seed(seed);
    let mut block: Vec<Vec<f64>> = (0..q)
        .map(|_| (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect())
        .collect();
    orthonormalize(&mut block, &pi, 0);
    let rate = |phi: &[f64]| scale * dirichlet(&weights, phi, phi);
    let mut previous = vec![f64::NAN; q];
    let mut locked = 0;
    let mut steps = 0;
    while steps < MAX_STEPS && locked < p {
        steps += 1;
        let mut solved: Vec<Vec<f64>> = block[locked..]
            .iter()
            .map(|phi| {
                let rhs: Vec<f64> = (0..n).map(|i| pi[i] * phi[i]).collect();
                laplacian.solve(&rhs)
            })
            .collect();
        // Orthogonal to the constant and to the functions locked.
        for x in &mut solved {
            for _ in 0..2 {
                let mean: f64 = (0..n).map(|i| pi[i] * x[i]).sum();
                for v in x.iter_mut() {
                    *v -= mean;
                }
                for phi in &block[..locked] {
                    let c: f64 = (0..n).map(|i| pi[i] * phi[i] * x[i]).sum();
                    for i in 0..n {
                        x[i] -= c * phi[i];
                    }
                }
            }
        }
        let a = q - locked;
        let h = Mat::from_fn(a, a, |k, l| {
            let (fk, fl) = (&block[locked + k], &block[locked + l]);
            let kl: f64 = (0..n).map(|i| fk[i] * pi[i] * solved[l][i]).sum();
            let lk: f64 = (0..n).map(|i| fl[i] * pi[i] * solved[k][i]).sum();
            0.5 * (kl + lk)
        });
        let (_, vectors) = symmetric_eigen(&h)?;
        // The largest Ritz values of the inverse (the slowest) first.
        for (slot, c) in (0..a).rev().enumerate() {
            let mut v = vec![0.0; n];
            for l in 0..a {
                let s = vectors[(l, c)];
                for i in 0..n {
                    v[i] += s * solved[l][i];
                }
            }
            block[locked + slot] = v;
        }
        orthonormalize(&mut block, &pi, locked);
        let rates: Vec<f64> = block.iter().map(|phi| rate(phi)).collect();
        while locked < p
            && steps > 2
            && (rates[locked] - previous[locked]).abs() <= 1e-10 * rates[locked]
        {
            locked += 1;
        }
        previous = rates;
    }
    let converged = locked >= p;
    let mut modes: Vec<(f64, Vec<f64>)> = block
        .into_iter()
        .map(|mut phi| {
            let mu = rate(&phi);
            // The sign that makes the largest entry positive.
            let peak = phi
                .iter()
                .copied()
                .fold(0.0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
            if peak < 0.0 {
                for v in &mut phi {
                    *v = -*v;
                }
            }
            (mu, phi)
        })
        .collect();
    modes.sort_by(|a, b| a.0.total_cmp(&b.0));
    modes.truncate(p);
    let mut vectors = Mat::<f64>::zeros(n, p + 1);
    for i in 0..n {
        vectors[(i, 0)] = 1.0;
        for (k, (_, phi)) in modes.iter().enumerate() {
            vectors[(i, k + 1)] = phi[i];
        }
    }
    Ok(SlowModes {
        rates: modes.iter().map(|m| m.0).collect(),
        vectors,
        pi,
        steps,
        converged,
    })
}

/// The number of metastable sets of the largest gap among the rates `rates` (ascending), at most
/// `most`, and the ratio of that gap (`mu_m / mu_(m-1)`). A network of two states has two sets.
pub fn propose_sets(rates: &[f64], most: usize) -> (usize, f64) {
    if rates.len() < 2 || most < 3 {
        return (2.min(rates.len() + 1).max(1), f64::NAN);
    }
    let mut best = (2, f64::NEG_INFINITY);
    for m in 2..=most.min(rates.len()) {
        let (slow, fast) = (rates[m - 2], rates[m - 1]);
        let ratio = if slow > 0.0 {
            fast / slow
        } else {
            f64::INFINITY
        };
        if ratio > best.1 {
            best = (m, ratio);
        }
    }
    best
}

/// The metastable sets of PCCA+.
#[derive(Debug, Clone)]
pub struct Pcca {
    /// The membership of every state in every set (rows sum to one).
    pub memberships: Mat<f64>,
    /// The crispness `trace(diag(A_1j)^-1 A^T A) / m` (1: every state wholly in one set).
    pub crispness: f64,
    /// The occupation of every set at equilibrium.
    pub occupation: Vec<f64>,
    /// The coarse-grained generator: the rate (1/s) from set `I` (row) to set `J`; the
    /// diagonal is minus the rest of its row.
    pub coarse: Mat<f64>,
    /// The most negative membership before the rounding errors were cut off (0 when none).
    pub negative: f64,
}

/// `A` made feasible from its lower right block (section 3.2 of Röblitz and Weber).
fn fill(a: &mut Mat<f64>, x: &Mat<f64>) {
    let m = a.nrows();
    let n = x.nrows();
    for i in 1..m {
        a[(i, 0)] = -(1..m).map(|j| a[(i, j)]).sum::<f64>();
    }
    for j in 0..m {
        let mut least = f64::INFINITY;
        for l in 0..n {
            let v: f64 = (1..m).map(|k| x[(l, k)] * a[(k, j)]).sum();
            least = least.min(v);
        }
        a[(0, j)] = -least;
    }
    let s: f64 = (0..m).map(|j| a[(0, j)]).sum();
    if s != 0.0 {
        for i in 0..m {
            for j in 0..m {
                a[(i, j)] /= s;
            }
        }
    }
}

/// The crispness `sum_j sum_i A_ij^2 / A_0j` (`-inf` where a column cannot be divided).
fn crispness(a: &Mat<f64>) -> f64 {
    let m = a.nrows();
    let mut f = 0.0;
    for j in 0..m {
        if a[(0, j)].is_nan() || a[(0, j)] <= 0.0 {
            return f64::NEG_INFINITY;
        }
        f += (0..m).map(|i| a[(i, j)] * a[(i, j)]).sum::<f64>() / a[(0, j)];
    }
    f
}

/// The feasible `A` of the free entries `free` (row by row, the lower right block).
fn transformation(free: &[f64], x: &Mat<f64>, m: usize) -> Mat<f64> {
    let mut a = Mat::<f64>::zeros(m, m);
    for i in 1..m {
        for j in 1..m {
            a[(i, j)] = free[(i - 1) * (m - 1) + (j - 1)];
        }
    }
    fill(&mut a, x);
    a
}

/// The minimum of `f` near `start` by the simplex method of Nelder and Mead.
fn nelder_mead(f: &dyn Fn(&[f64]) -> f64, start: &[f64], most: usize) -> Vec<f64> {
    let d = start.len();
    let mut points: Vec<Vec<f64>> = vec![start.to_vec()];
    for k in 0..d {
        let mut p = start.to_vec();
        p[k] += if p[k] != 0.0 { 0.05 * p[k] } else { 0.00025 };
        points.push(p);
    }
    let mut values: Vec<f64> = points.iter().map(|p| f(p)).collect();
    let mix = |a: &[f64], b: &[f64], t: f64| -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| x + t * (y - x)).collect()
    };
    for _ in 0..most {
        let mut order: Vec<usize> = (0..=d).collect();
        order.sort_by(|&p, &q| values[p].total_cmp(&values[q]).then(p.cmp(&q)));
        points = order.iter().map(|&k| points[k].clone()).collect();
        values = order.iter().map(|&k| values[k]).collect();
        let spread = (values[d] - values[0]).abs();
        let size = points[1..]
            .iter()
            .flat_map(|p| p.iter().zip(&points[0]).map(|(x, y)| (x - y).abs()))
            .fold(0.0_f64, f64::max);
        if spread <= 1e-12 * values[0].abs().max(1.0) && size <= 1e-10 {
            break;
        }
        let centre: Vec<f64> = (0..d)
            .map(|k| points[..d].iter().map(|p| p[k]).sum::<f64>() / d as f64)
            .collect();
        let reflected = mix(&centre, &points[d], -1.0);
        let fr = f(&reflected);
        if fr < values[0] {
            let expanded = mix(&centre, &points[d], -2.0);
            let fe = f(&expanded);
            if fe < fr {
                points[d] = expanded;
                values[d] = fe;
            } else {
                points[d] = reflected;
                values[d] = fr;
            }
        } else if fr < values[d - 1] {
            points[d] = reflected;
            values[d] = fr;
        } else {
            let (trial, ft) = if fr < values[d] {
                let c = mix(&centre, &reflected, 0.5);
                let fc = f(&c);
                (c, fc)
            } else {
                let c = mix(&centre, &points[d], 0.5);
                let fc = f(&c);
                (c, fc)
            };
            if ft < values[d].min(fr) {
                points[d] = trial;
                values[d] = ft;
            } else {
                for k in 1..=d {
                    points[k] = mix(&points[0], &points[k], 0.5);
                    values[k] = f(&points[k]);
                }
            }
        }
    }
    let best = (0..=d)
        .min_by(|&p, &q| values[p].total_cmp(&values[q]).then(p.cmp(&q)))
        .unwrap_or(0);
    points.swap_remove(best)
}

/// PCCA+ of `sets` metastable sets from the slow modes `modes` of `net`.
pub fn pcca_plus(net: &FluxNetwork, modes: &SlowModes, sets: usize) -> MoptResult<Pcca> {
    let n = net.len();
    let m = sets;
    if m < 2 || m > modes.vectors.ncols() || m > n {
        return Err(MoptError::config(format!(
            "PCCA+: {m} sets of {} slow functions and {n} states",
            modes.vectors.ncols()
        )));
    }
    let x = Mat::from_fn(n, m, |i, k| modes.vectors[(i, k)]);
    // The inner simplex: the row of the largest norm, then the farthest from the span of
    // those found.
    let norm2 = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..m).map(|k| x[(i, k)]).collect())
        .collect();
    let pick = |rows: &[Vec<f64>]| {
        (0..rows.len())
            .max_by(|&a, &b| norm2(&rows[a]).total_cmp(&norm2(&rows[b])).then(b.cmp(&a)))
            .unwrap_or(0)
    };
    let first = pick(&rows);
    let mut ortho: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().zip(&rows[first]).map(|(a, b)| a - b).collect())
        .collect();
    let mut index = vec![first];
    for _ in 1..m {
        let k = pick(&ortho);
        let size = norm2(&ortho[k]).sqrt();
        if size.is_nan() || size <= 1e-14 {
            return Err(MoptError::linalg(
                "PCCA+: the slow functions span fewer sets than asked for",
            ));
        }
        index.push(k);
        let v: Vec<f64> = ortho[k].iter().map(|a| a / size).collect();
        for r in &mut ortho {
            let c: f64 = r.iter().zip(&v).map(|(a, b)| a * b).sum();
            for (a, b) in r.iter_mut().zip(&v) {
                *a -= c * b;
            }
        }
    }
    let corners = Mat::from_fn(m, m, |a, k| x[(index[a], k)]);
    let start = inverse_small(&corners)
        .ok_or_else(|| MoptError::linalg("PCCA+: the inner simplex is singular"))?;
    let free: Vec<f64> = (1..m)
        .flat_map(|i| (1..m).map(move |j| (i, j)))
        .map(|(i, j)| start[(i, j)])
        .collect();
    let objective = |v: &[f64]| -crispness(&transformation(v, &x, m));
    let d = free.len();
    let best = nelder_mead(&objective, &free, 300 * d.max(1));
    let a = transformation(&best, &x, m);
    let f = crispness(&a);
    if !f.is_finite() {
        return Err(MoptError::linalg("PCCA+: no feasible transformation found"));
    }
    let mut chi = Mat::<f64>::zeros(n, m);
    let mut negative = 0.0_f64;
    for i in 0..n {
        let mut row: Vec<f64> = (0..m)
            .map(|j| (0..m).map(|k| x[(i, k)] * a[(k, j)]).sum::<f64>())
            .collect();
        for v in &mut row {
            negative = negative.min(*v);
            *v = v.max(0.0);
        }
        let s: f64 = row.iter().sum();
        for (j, v) in row.iter().enumerate() {
            chi[(i, j)] = if s > 0.0 { v / s } else { 1.0 / m as f64 };
        }
    }
    let pi = &modes.pi;
    let occupation: Vec<f64> = (0..m)
        .map(|j| (0..n).map(|i| pi[i] * chi[(i, j)]).sum())
        .collect();
    let overlap = Mat::from_fn(m, m, |p, r| {
        (0..n)
            .map(|i| pi[i] * chi[(i, p)] * chi[(i, r)])
            .sum::<f64>()
    });
    let (weights, top) = net.weights();
    let scale = (top - net.ln_total()).exp();
    let columns: Vec<Vec<f64>> = (0..m)
        .map(|j| (0..n).map(|i| chi[(i, j)]).collect())
        .collect();
    let dirichlet_form = Mat::from_fn(m, m, |p, r| {
        scale * dirichlet(&weights, &columns[p], &columns[r])
    });
    let inverse = inverse_small(&overlap)
        .ok_or_else(|| MoptError::linalg("PCCA+: the memberships overlap singularly"))?;
    let coarse = Mat::from_fn(m, m, |p, r| {
        -(0..m)
            .map(|k| inverse[(p, k)] * dirichlet_form[(k, r)])
            .sum::<f64>()
    });
    Ok(Pcca {
        memberships: chi,
        crispness: f / m as f64,
        occupation,
        coarse,
        negative,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::Barrier;
    use super::*;

    /// Two wells of three states each, low barriers inside, one high barrier between.
    fn two_wells(between: f64) -> FluxNetwork {
        let energies = [0.0, 0.5, 1.0, 0.2, 0.7, 1.2];
        let mut barriers = Vec::new();
        for (k, &(a, b)) in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]
            .iter()
            .enumerate()
        {
            barriers.push(Barrier {
                a,
                b,
                top: 3.0,
                link: k,
            });
        }
        barriers.push(Barrier {
            a: 2,
            b: 5,
            top: between,
            link: 6,
        });
        FluxNetwork::eyring(&energies, &barriers, 0.6, 29.0).unwrap()
    }

    #[test]
    fn the_slow_rates_are_those_of_the_symmetrized_generator() {
        // A moderate network: the dense eigenvalues of the symmetrized generator are exact
        // enough to compare with.
        let net = two_wells(8.0);
        let modes = slow_modes(&net, 4, 1).unwrap();
        assert!(modes.converged);
        let n = net.len();
        let mut s = Mat::<f64>::zeros(n, n);
        for e in &net.edges {
            let (ka, kb) = (net.ln_rate(e, true).exp(), net.ln_rate(e, false).exp());
            s[(e.a, e.a)] += ka;
            s[(e.b, e.b)] += kb;
            let off = (ka * kb).sqrt();
            s[(e.a, e.b)] -= off;
            s[(e.b, e.a)] -= off;
        }
        let (values, _) = symmetric_eigen(&s).unwrap();
        for k in 0..4 {
            let want = values[k + 1];
            assert!(
                (modes.rates[k] / want - 1.0).abs() < 1e-8,
                "{k}: {} {want}",
                modes.rates[k]
            );
        }
        // The functions are orthonormal in the weights of pi.
        for a in 0..5 {
            for b in 0..5 {
                let dot: f64 = (0..n)
                    .map(|i| modes.pi[i] * modes.vectors[(i, a)] * modes.vectors[(i, b)])
                    .sum();
                assert!((dot - if a == b { 1.0 } else { 0.0 }).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn a_rate_twenty_orders_below_the_others_keeps_its_digits() {
        // Between the wells: 26.6 kcal/mol higher at kT = 0.6, exp(-44) ~ 1e-19 of the rest.
        let net = two_wells(30.0);
        let modes = slow_modes(&net, 3, 3).unwrap();
        // The two-state limit: mu_1 = F (1 / P_A + 1 / P_B) with the flux F of the high
        // barrier and the populations of the wells, to within the ratio of the rates.
        let ln_z = net.ln_total();
        let pi: Vec<f64> = net.ln_pi.iter().map(|l| (l - ln_z).exp()).collect();
        let (pa, pb) = (pi[..3].iter().sum::<f64>(), pi[3..].iter().sum::<f64>());
        let f = (net.edges[6].ln_flux - ln_z).exp();
        let want = f * (1.0 / pa + 1.0 / pb);
        assert!(
            (modes.rates[0] / want - 1.0).abs() < 1e-8,
            "{} {want}",
            modes.rates[0]
        );
        // The gap proposes two sets; PCCA+ gives memberships of nearly 0 and 1.
        let (m, ratio) = propose_sets(&modes.rates, 3);
        assert_eq!(m, 2);
        assert!(ratio > 1e15);
        let p = pcca_plus(&net, &modes, 2).unwrap();
        for i in 0..6 {
            let mine = if i < 3 {
                p.memberships[(i, 0)]
            } else {
                p.memberships[(i, 1)]
            };
            let other = if i < 3 {
                p.memberships[(i, 1)]
            } else {
                p.memberships[(i, 0)]
            };
            // The set of the first well may be either column.
            let (big, small) = if mine > other {
                (mine, other)
            } else {
                (other, mine)
            };
            assert!(big > 1.0 - 1e-6 && small < 1e-6, "{i}: {big} {small}");
        }
        assert!(p.crispness > 1.0 - 1e-6);
        assert!((p.occupation.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // The coarse generator: rows sum to zero, and its rate is the slow one.
        for r in 0..2 {
            assert!((p.coarse[(r, 0)] + p.coarse[(r, 1)]).abs() <= 1e-9 * p.coarse[(r, r)].abs());
        }
        let k = -(p.coarse[(0, 0)] + p.coarse[(1, 1)]);
        assert!((k / want - 1.0).abs() < 1e-6, "{k} {want}");
        // The same seed, the same result.
        let again = slow_modes(&net, 3, 3).unwrap();
        assert_eq!(again.rates, modes.rates);
    }

    #[test]
    fn three_wells_give_three_sets() {
        // Three wells of two states, joined by barriers of two heights.
        let energies = [0.0, 0.3, 0.1, 0.4, 0.2, 0.5];
        let mut barriers = Vec::new();
        for (k, &(a, b, t)) in [
            (0, 1, 2.0),
            (2, 3, 2.0),
            (4, 5, 2.0),
            (1, 2, 12.0),
            (3, 4, 18.0),
        ]
        .iter()
        .enumerate()
        {
            barriers.push(Barrier {
                a,
                b,
                top: t,
                link: k,
            });
        }
        let net = FluxNetwork::eyring(&energies, &barriers, 0.6, 29.0).unwrap();
        let modes = slow_modes(&net, 4, 1).unwrap();
        let (m, _) = propose_sets(&modes.rates, 4);
        assert_eq!(m, 3);
        let p = pcca_plus(&net, &modes, 3).unwrap();
        // Each pair of states is in one set.
        for pair in [[0, 1], [2, 3], [4, 5]] {
            let set = |i: usize| {
                (0..3)
                    .max_by(|&a, &b| p.memberships[(i, a)].total_cmp(&p.memberships[(i, b)]))
                    .unwrap()
            };
            assert_eq!(set(pair[0]), set(pair[1]));
            assert!(p.memberships[(pair[0], set(pair[0]))] > 0.99);
        }
    }
}
