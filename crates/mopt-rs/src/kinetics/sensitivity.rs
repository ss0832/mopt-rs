//! Degrees of rate control of a population (Campbell, ACS Catal. 2017, 7, 2770; Stegelmann,
//! Andreasen, Campbell, J. Am. Chem. Soc. 2009, 131, 8077) for the generator in flux form:
//!
//! ```text
//! X_e = d ln p_target(t) / d(-G_ts(e) / RT)  = d ln y / d ln F_e       (every bottleneck)
//! X_j = d ln p_target(t) / d(-G_j / RT)      = d ln y / d ln pi_j      (every state; F fixed)
//! ```
//!
//! All derivatives come from one exponential of a block matrix (Van Loan, IEEE Trans. Autom.
//! Control 1978, 23, 395): with `lambda(s) = exp((t - s) G^T) c` and `q(s) = exp(s G) q0`,
//! `dy/dtheta = int_0^t lambda^T (dG/dtheta) q ds = sum_ab (dG/dtheta)[a][b] Z[a][b]` where
//! `Z = int_0^t lambda(s) q(s)^T ds` is the upper-right block of
//! `exp([[G^T, c q0^T], [0, G^T]] t)`. Two exact identities check it: scaling every
//! rate constant scales time, so `sum_e X_e = t (dy/dt) / y`; shifting every free energy
//! changes nothing, so `sum_e X_e + sum_j X_j = 0`.
//!
//! Without fast states `G = K`, `c = 1_B` and `q0 = p0`. A pre-equilibrium much faster than
//! `t` spoils that integral: `X_j y = sum_i k_ij (Z_jj - Z_ij)` multiplies by `k` a difference
//! of two entries that agree to about `1 / (k t)` of their size, each with a relative error of
//! some hundred rounding errors after the squarings of an exponential of norm `k t`, so the
//! result is noise of the order of `k t` rounding errors (two conformers that interconvert at
//! `1e8 1/s`, at `t = 2e6 s`, got `X = -1.7e4` and `+1.7e4`). The states that relax that fast
//! are first eliminated, in the greedy order of RCMC (Sumiya, Nagahata, Komatsuzaki,
//! Taketsugu, Maeda, J. Phys. Chem. A 2015, 119, 11641; Iwata, Oki, Sakaue, SIAM J. Sci.
//! Comput. 2026, 48, A261), by the elimination without subtractions of
//! [`crate::kinetics::contract`](mod@crate::kinetics::contract) (Grassmann, Taksar, Heyman, Oper. Res. 1985, 33, 1107). The
//! exponential and the integral are then those of the superstates of closure A, whose rates
//! are of the order of `1 / t` or slower:
//!
//! ```text
//! G = D diag(w)^-1,   w = 1^T M,   q0 = p0_T + B p0_S,   c_a = (1_B(a) + sum_{s in B} C_sa) / w_a
//! ```
//!
//! (the populations lumped exactly, the eliminated states in quasi-equilibrium with the kept
//! ones, `c_a` the share of the target in superstate `a`). The derivatives with respect to the
//! parameters of the whole network follow from those of `D`, `B` and `C` in closed form: a
//! change `dK = b g^T` of the generator gives, with `N = (-K_SS)^-1`, `P_B^T = [I B]` and
//! `P_C = [I; C]`,
//!
//! ```text
//! dD = (P_B^T b) (P_C^T g)^T,   dC = N b_S (P_C^T g)^T,   dB = (P_B^T b) g_S^T N,
//! dw = (1^T N b_S) P_C^T g      (1^T B = 1, 1^T P_B^T b = 0 for b = e_x - e_z)
//! ```
//!
//! For the step `e` between `x` and `z` (`dK = (e_x - e_z) (k_zx e_z - k_xz e_x)^T`, both rate
//! constants scaled), with `alpha = P_B^T (e_x - e_z)` (the difference of the distributions in
//! which the populations of `x` and `z` enter the kept states) and
//! `rho = P_C^T (k_zx e_z - k_xz e_x) = -(F_e / pi) alpha`:
//!
//! ```text
//! dy/d ln F_e = alpha^T Z (rho / w) + (tau_x - tau_z) omega . rho
//!             + (kappa_x - kappa_z) rho . (q(t) / w) + (lambda(0) . alpha) (k_zx theta_z - k_xz theta_x)
//! ```
//!
//! with `tau = N^T 1`, `kappa = N^T 1_B`, `theta = N p0_S` (zero on the kept states),
//! `Y_b = -sum_a Z_ab G_ab` and `omega_b = (Y_b - q_b(t) c_b) / w_b`. For a state `j` (with
//! `F` fixed only `w`, `C` and `c` move: `dC_jb = C_jb` for an eliminated `j`, the column
//! `-C e_j` for a kept one):
//!
//! ```text
//! dy/d ln pi_j = sum_b R_jb (Y_b + q_b(t) (1_B(j) - c_b)) / w_b,   R_jb = delta_jb (kept j), C_jb (eliminated j)
//! ```
//!
//! No difference of order `k t` is formed: `alpha` is the difference of two distributions,
//! computed with its largest entry as minus the sum of the others, and `rho` is `alpha`
//! scaled entry by entry.
//!
//! The prefix of the greedy order that is eliminated is the one with the smallest estimate of
//! the error: `eps_hat + 1 / (sigma_hat t)` for the elimination (the separation of the time
//! scales by the Gershgorin-type bounds of Iwata et al., and the relaxation time of the
//! eliminated states against `t`) plus `u0 + u (rho_hat t)^(3/2)` for the integral (`u0` =
//! [`ROUNDING_FLOOR`], `u` = [`ROUNDING_OF_THE_INTEGRAL`], measured). Without a fast state
//! nothing is eliminated and the numbers are those of the exponential of the whole network,
//! as before. For a fast pair at `k t = 1e3` to `1e14` the error of the whole exponential grows
//! from 3e-14 to 1e4 and that of the elimination falls as `1 / (k t)`; they cross near
//! `k t = 1e7`, at about 5e-8.
//!
//! With the consistent clamp a saddle point below a minimum takes the energy of that minimum,
//! so its flux moves with it: its `X_e` is also part of `X_j` of that minimum, and the second
//! identity holds with the steps that are not clamped.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Mat;

use super::contract::{greedy_order, Eliminator, GreedyOrder, TimeRule};
use super::expm::{expm_metzler, van_loan};
use super::generator::Rates;
use super::rate::RateSet;
use super::solve::mat_vec;
use crate::error::{MoptError, MoptResult};

/// The error of the degrees from the integral of Van Loan, `u (rho_hat t)^(3/2)` (`rho_hat`
/// the Gershgorin-type bound of the largest rate of the generator integrated): the degrees of
/// a pair of states that interconvert at `k` are differences of entries of the integral that
/// agree to about `1 / (k t)`. Measured for a fast pair at `k t = 1e3` to `1e14` (two times,
/// populations of the end from 1e-7 to 0.1) against central differences of an exponential of
/// 80 digits: at most `3e-18 (rho_hat t)^(3/2)`; `u` is three times that.
pub const ROUNDING_OF_THE_INTEGRAL: f64 = 1e-17;

/// The error of the degrees that remains however slow the network (some rounding errors).
pub const ROUNDING_FLOOR: f64 = 1e-15;

/// The degrees of rate control of one population.
#[derive(Debug, Clone, PartialEq)]
pub struct RateControl {
    /// The state (index of the generator).
    pub target: usize,
    /// The time.
    pub time: f64,
    /// Its population.
    pub value: f64,
    /// `X_e` of every step of the rate set, in its order.
    pub steps: Vec<f64>,
    /// `X_j` of every state.
    pub states: Vec<f64>,
    /// `t (dy/dt) / y`, which the `X_e` sum to.
    pub time_scaling: f64,
    /// The states eliminated as fast against `t` (indices of the generator, in the order of
    /// elimination); empty: the exponential of the whole network.
    pub eliminated: Vec<usize>,
    /// The estimate of the error of the degrees (see the module documentation).
    pub error_estimate: f64,
}

/// The degrees of rate control of `p_target(t)` from `p0`.
pub fn rate_control(rates: &RateSet, p0: &[f64], t: f64, target: usize) -> MoptResult<RateControl> {
    rate_control_of(rates, p0, t, &[target])
}

/// The degrees of rate control of the population of the states `targets` together,
/// `y = sum_b p_b(t)`, from `p0` (`lambda(t) = 1_B` in place of `e_target`); with one target the
/// same as [`rate_control`]. The `target` of the result is the first of `targets`. The states
/// that relax much faster than `t` are eliminated first (module documentation).
pub fn rate_control_of(
    rates: &RateSet,
    p0: &[f64],
    t: f64,
    targets: &[usize],
) -> MoptResult<RateControl> {
    let (r, chosen, target) = checked(rates, p0, t, targets)?;
    let order = greedy_order(&r, TimeRule::Gershgorin, true)?;
    let (k, estimate) = best_prefix(&r, &order, t);
    control(
        rates,
        &r,
        p0,
        t,
        &chosen,
        target,
        &order.prefix(k),
        estimate,
    )
}

/// The rates of the generator, the targets as a mask, and the first target, after the checks.
fn checked(
    rates: &RateSet,
    p0: &[f64],
    t: f64,
    targets: &[usize],
) -> MoptResult<(Rates, Vec<bool>, usize)> {
    if !rates.detailed_balance {
        return Err(MoptError::config(
            "the degrees of rate control need rate constants in flux form (detailed balance); \
             the clamp legacy breaks it",
        ));
    }
    let g = rates.generator()?;
    let n = g.n;
    let Some(&target) = targets.first() else {
        return Err(MoptError::config("rate control: no target"));
    };
    if targets.iter().any(|&b| b >= n) || p0.len() != n {
        return Err(MoptError::config(
            "rate control: the target or the initial population does not fit the model",
        ));
    }
    let mut chosen = vec![false; n];
    for &b in targets {
        chosen[b] = true;
    }
    if !(t > 0.0 && t.is_finite()) {
        return Err(MoptError::config("rate control: the time must be positive"));
    }
    Ok((g.rates(), chosen, target))
}

/// The number of leading steps of `order` to eliminate, and the estimate of the error.
fn best_prefix(r: &Rates, order: &GreedyOrder, t: f64) -> (usize, f64) {
    let integral = |rho: f64| ROUNDING_FLOOR + ROUNDING_OF_THE_INTEGRAL * (rho * t).powf(1.5);
    let mut best = (0, integral(Eliminator::new(r).rho_hat()));
    for (k, s) in order.steps.iter().enumerate() {
        let estimate = s.eps_hat + 1.0 / (s.sigma_hat * t) + integral(s.rho_hat);
        if estimate < best.1 {
            best = (k + 1, estimate);
        }
    }
    best
}

/// `u - v` of two distributions over the kept states, the entry where either is largest
/// taken as minus the sum of the others (both sum to 1): no difference of two numbers near 1.
fn difference(u: &[f64], v: &[f64]) -> Vec<f64> {
    let mut d: Vec<f64> = u.iter().zip(v).map(|(a, b)| a - b).collect();
    let mut top = (0, f64::NEG_INFINITY);
    for (a, (x, y)) in u.iter().zip(v).enumerate() {
        if x.max(*y) > top.1 {
            top = (a, x.max(*y));
        }
    }
    if !d.is_empty() {
        let rest: f64 = (0..d.len()).filter(|&a| a != top.0).map(|a| d[a]).sum();
        d[top.0] = -rest;
    }
    d
}

/// The degrees with the states `eliminated` (in that order) lumped into the kept ones;
/// nothing eliminated: the exponential of the whole network.
#[allow(clippy::too_many_arguments)]
fn control(
    rates: &RateSet,
    r: &Rates,
    p0: &[f64],
    t: f64,
    chosen: &[bool],
    target: usize,
    eliminated: &[usize],
    error_estimate: f64,
) -> MoptResult<RateControl> {
    let n = r.n;
    let mut e = Eliminator::new(r);
    for &j in eliminated {
        e.eliminate(j)?;
    }
    let c = e.snapshot();
    let (nt, ns) = (c.kept.len(), c.eliminated.len());
    let w = &c.weights;
    let mut kept_at = vec![None; n];
    let mut eliminated_at = vec![None; n];
    for (a, &i) in c.kept.iter().enumerate() {
        kept_at[i] = Some(a);
    }
    for (p, &s) in c.eliminated.iter().enumerate() {
        eliminated_at[s] = Some(p);
    }
    let g = c.generator_a();
    let q0 = c.lump(p0);
    let share: Vec<f64> = (0..nt)
        .map(|a| {
            let mut v = if chosen[c.kept[a]] { 1.0 } else { 0.0 };
            for (p, &s) in c.eliminated.iter().enumerate() {
                if chosen[s] {
                    v += c.c[p * nt + a];
                }
            }
            v / w[a]
        })
        .collect();
    let q = mat_vec(&expm_metzler(&g, t)?, &q0);
    let mut y = 0.0;
    for a in 0..nt {
        if share[a] != 0.0 {
            y += share[a] * q[a];
        }
    }
    if y.is_nan() || y <= 0.0 {
        return Err(MoptError::config(format!(
            "rate control: the population of {} at {t} s is zero",
            rates.labels[target]
        )));
    }
    let gt = Mat::from_fn(nt, nt, |a, b| g[(b, a)]);
    let source = Mat::from_fn(nt, nt, |a, b| share[a] * q0[b]);
    let z = van_loan(&gt, &source, &gt, t)?;
    // Y_b = -sum_a Z_ab G_ab, with the differences of the integral.
    let big_y: Vec<f64> = (0..nt)
        .map(|b| {
            let mut d = 0.0;
            for a in 0..nt {
                if a != b {
                    d += g[(a, b)] * (z[(b, b)] - z[(a, b)]);
                }
            }
            d
        })
        .collect();
    let omega: Vec<f64> = (0..nt)
        .map(|b| (big_y[b] - q[b] * share[b]) / w[b])
        .collect();
    // N^T 1, N^T 1_B, N p0_S of the eliminated states, and lambda(0).
    let (tau, kappa, theta, lambda0) = if ns > 0 {
        let of =
            |f: &dyn Fn(usize) -> f64| -> Vec<f64> { c.eliminated.iter().map(|&s| f(s)).collect() };
        (
            e.solve_eliminated_transposed(&of(&|_| 1.0)),
            e.solve_eliminated_transposed(&of(&|s| if chosen[s] { 1.0 } else { 0.0 })),
            e.solve_eliminated(&of(&|s| p0[s])),
            mat_vec(&expm_metzler(&gt, t)?, &share),
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };
    let on_eliminated = |v: &[f64], x: usize| eliminated_at[x].map_or(0.0, |p| v[p]);
    // The distribution in which the population of a state enters the kept states.
    let entry = |x: usize| -> Vec<f64> {
        let mut v = vec![0.0; nt];
        match (kept_at[x], eliminated_at[x]) {
            (Some(a), _) => v[a] = 1.0,
            (None, Some(p)) => {
                for (a, va) in v.iter_mut().enumerate() {
                    *va = c.b[a * ns + p];
                }
            }
            (None, None) => {}
        }
        v
    };
    let step_derivative = |s: &crate::kinetics::rate::StepRate| -> f64 {
        let [x, zz] = s.states;
        let (k_xz, k_zx) = (s.ln_k[0].exp(), s.ln_k[1].exp());
        let alpha = difference(&entry(x), &entry(zz));
        // rho = -(F_e / pi) alpha, F_e / pi_x = k_xz, F_e / pi_z = k_zx.
        let ln_f = s.ln_k[0] + rates.ln_pi[x];
        let rho: Vec<f64> = (0..nt)
            .map(|b| {
                let ab = alpha[b];
                if ab == 0.0 {
                    0.0
                } else if kept_at[x] == Some(b) {
                    -k_xz * ab
                } else if kept_at[zz] == Some(b) {
                    -k_zx * ab
                } else {
                    -ab.signum() * (ln_f - rates.ln_pi[c.kept[b]] + ab.abs().ln()).exp()
                }
            })
            .collect();
        let mut d = 0.0;
        for b in 0..nt {
            if rho[b] == 0.0 {
                continue;
            }
            let mut inner = 0.0;
            for a in 0..nt {
                if a != b && alpha[a] != 0.0 {
                    inner += alpha[a] * (z[(a, b)] - z[(b, b)]);
                }
            }
            d += rho[b] / w[b] * inner;
        }
        if ns > 0 {
            let dw = on_eliminated(&tau, x) - on_eliminated(&tau, zz);
            if dw != 0.0 {
                d += dw * (0..nt).map(|b| omega[b] * rho[b]).sum::<f64>();
            }
            let dshare = on_eliminated(&kappa, x) - on_eliminated(&kappa, zz);
            if dshare != 0.0 {
                d += dshare * (0..nt).map(|b| rho[b] * q[b] / w[b]).sum::<f64>();
            }
            let dq0 = k_zx * on_eliminated(&theta, zz) - k_xz * on_eliminated(&theta, x);
            if dq0 != 0.0 {
                d += dq0 * (0..nt).map(|a| lambda0[a] * alpha[a]).sum::<f64>();
            }
        }
        d
    };
    let derivatives: Vec<f64> = rates.steps.iter().map(&step_derivative).collect();
    let steps: Vec<f64> = derivatives.iter().map(|d| d / y).collect();
    let mut states: Vec<f64> = (0..n)
        .map(|j| {
            let in_b = if chosen[j] { 1.0 } else { 0.0 };
            match (kept_at[j], eliminated_at[j]) {
                (Some(a), _) => (big_y[a] + q[a] * (in_b - share[a])) / w[a],
                (None, Some(p)) => {
                    let mut d = 0.0;
                    for a in 0..nt {
                        let r = c.c[p * nt + a];
                        if r != 0.0 {
                            d += r * (big_y[a] + q[a] * (in_b - share[a])) / w[a];
                        }
                    }
                    d
                }
                (None, None) => 0.0,
            }
        })
        .collect();
    for (s, d) in rates.steps.iter().zip(&derivatives) {
        if !s.clamped {
            continue;
        }
        for &j in &s.states {
            if s.energy == rates.state_energies[j] {
                states[j] += d;
                break;
            }
        }
    }
    for x in &mut states {
        *x /= y;
    }
    let mut rate = 0.0;
    for a in 0..nt {
        if share[a] != 0.0 {
            rate += share[a] * (0..nt).map(|b| g[(a, b)] * q[b]).sum::<f64>();
        }
    }
    Ok(RateControl {
        target,
        time: t,
        value: y,
        steps,
        states,
        time_scaling: t * rate / y,
        eliminated: c.eliminated.clone(),
        error_estimate,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::core_infra::rng::Rng;
    use crate::domain::Units;
    use crate::kinetics::expm::expm_metzler_scalar;
    use crate::kinetics::network::{Bottleneck, KineticNetwork, KineticState};
    use crate::kinetics::rate::{Eyring, StepRate};
    use crate::kinetics::{Clamp, Conditions};
    use crate::math::ad::Dual;

    fn rt(t: f64) -> f64 {
        Units::BOLTZMANN_HARTREE_PER_K * t
    }

    /// The energy (Hartree) above a minimum of an Eyring rate constant `k` (1/s) at `t`.
    fn barrier(k: f64, t: f64) -> f64 {
        rt(t) * (Units::BOLTZMANN_J_PER_K * t / Units::PLANCK_J_S / k).ln()
    }

    /// Minima with energies `e` (Hartree) and saddle points `(a, b, E_ts)`.
    fn network(e: &[f64], edges: &[(usize, usize, f64)]) -> KineticNetwork {
        KineticNetwork {
            states: e
                .iter()
                .enumerate()
                .map(|(k, &x)| KineticState::with_energy(k, &format!("EQ{k}"), x))
                .collect(),
            bottlenecks: edges
                .iter()
                .enumerate()
                .map(|(k, &(a, b, x))| Bottleneck::saddle(k, &format!("TS{k}"), [a, b], x))
                .collect(),
            ..KineticNetwork::default()
        }
    }

    fn rates_at(net: &KineticNetwork, temperature: f64) -> RateSet {
        let c = Conditions {
            temperature,
            clamp: Clamp::Consistent,
            ..Conditions::default()
        };
        RateSet::assemble(net, &Eyring, &[], &c).unwrap()
    }

    /// The degrees as they were computed up to 2.4.0: the integral of the whole network.
    fn whole_network(rates: &RateSet, p0: &[f64], t: f64, targets: &[usize]) -> RateControl {
        let (r, chosen, target) = checked(rates, p0, t, targets).unwrap();
        control(rates, &r, p0, t, &chosen, target, &[], 0.0).unwrap()
    }

    /// The code of 2.4.0, kept here to compare with: `(y, X_e, X_j)`.
    fn as_in_2_4_0(rates: &RateSet, p0: &[f64], t: f64, targets: &[usize]) -> RateControl {
        let g = rates.generator().unwrap();
        let n = g.n;
        let mut chosen = vec![false; n];
        for &b in targets {
            chosen[b] = true;
        }
        let k = g.rates().matrix();
        let p = mat_vec(&expm_metzler(&k, t).unwrap(), p0);
        let mut y = 0.0;
        for (i, &c) in chosen.iter().enumerate() {
            if c {
                y += p[i];
            }
        }
        let kt = Mat::from_fn(n, n, |i, j| k[(j, i)]);
        let b = Mat::from_fn(n, n, |i, j| if chosen[i] { p0[j] } else { 0.0 });
        let z = van_loan(&kt, &b, &kt, t).unwrap();
        let step_derivative = |s: &StepRate| -> f64 {
            let [a, c] = s.states;
            let (k_ca, k_ac) = (s.ln_k[0].exp(), s.ln_k[1].exp());
            k_ca * (z[(c, a)] - z[(a, a)]) + k_ac * (z[(a, c)] - z[(c, c)])
        };
        let steps: Vec<f64> = rates.steps.iter().map(|s| step_derivative(s) / y).collect();
        let mut states = vec![0.0; n];
        for (j, x) in states.iter_mut().enumerate() {
            let mut d = 0.0;
            for i in 0..n {
                if i != j {
                    d += k[(i, j)] * (z[(j, j)] - z[(i, j)]);
                }
            }
            *x = d;
        }
        for s in rates.steps.iter().filter(|s| s.clamped) {
            for &j in &s.states {
                if s.energy == rates.state_energies[j] {
                    states[j] += step_derivative(s);
                    break;
                }
            }
        }
        for x in &mut states {
            *x /= y;
        }
        let mut rate = 0.0;
        for (i, &c) in chosen.iter().enumerate() {
            if c {
                rate += (0..n).map(|j| k[(i, j)] * p[j]).sum::<f64>();
            }
        }
        RateControl {
            target: targets[0],
            time: t,
            value: y,
            steps,
            states,
            time_scaling: t * rate / y,
            eliminated: Vec::new(),
            error_estimate: 0.0,
        }
    }

    /// Populations at `t` of the chain `0 <-> 1 <-> 2` with the rate constants `a` (0 -> 1),
    /// `b` (1 -> 0), `c` (1 -> 2), `d` (2 -> 1) from `p0`: `P_i(s) = N_i(s) / (s (s - l1)(s -
    /// l2))` by Cramer's rule, inverted by partial fractions, `p_i(t) = p0_i + A_1 expm1(l1 t)
    /// + A_2 expm1(l2 t)`.
    fn chain(a: f64, b: f64, c: f64, d: f64, p0: [f64; 3], t: f64) -> [f64; 3] {
        let s1 = a + b + c + d;
        let s2 = a * c + a * d + b * d;
        let l1 = -(s1 + (s1 * s1 - 4.0 * s2).sqrt()) / 2.0;
        let l2 = s2 / l1;
        let mass = p0[0] + p0[1] + p0[2];
        let numerators = [
            [p0[0], (b + c + d) * p0[0] + b * p0[1], b * d * mass],
            [p0[1], (a + d) * p0[1] + d * p0[2] + a * p0[0], a * d * mass],
            [p0[2], (a + b + c) * p0[2] + c * p0[1], a * c * mass],
        ];
        let mut p = [0.0; 3];
        for i in 0..3 {
            let [n2, n1, n0] = numerators[i];
            let at = |s: f64| n2 * s * s + n1 * s + n0;
            p[i] = p0[i]
                + at(l1) / (l1 * (l1 - l2)) * (l1 * t).exp_m1()
                + at(l2) / (l2 * (l2 - l1)) * (l2 * t).exp_m1();
        }
        p
    }

    /// A network of four states: `left` - one of `pair` = the other of `pair` - `right`, with
    /// the steps `links` = [left, pair, right] (indices of the rate set).
    struct Shape {
        left: usize,
        pair: [usize; 2],
        right: usize,
        links: [usize; 3],
    }

    /// `y` of the network with its pair at equilibrium (the limit of a fast pair), from
    /// `ln pi` of the states and `ln F` of the steps.
    fn lumped(
        m: &Shape,
        ln_pi: &[f64],
        ln_f: &[f64],
        p0: &[f64],
        targets: &[usize],
        t: f64,
    ) -> f64 {
        let pi = |i: usize| ln_pi[i].exp();
        let z = pi(m.pair[0]) + pi(m.pair[1]);
        let (fl, fr) = (ln_f[m.links[0]].exp(), ln_f[m.links[2]].exp());
        let q0 = [p0[m.left], p0[m.pair[0]] + p0[m.pair[1]], p0[m.right]];
        let p = chain(fl / pi(m.left), fl / z, fr / z, fr / pi(m.right), q0, t);
        let mut y = 0.0;
        for &b in targets {
            y += if b == m.left {
                p[0]
            } else if b == m.right {
                p[2]
            } else {
                pi(b) / z * p[1]
            };
        }
        y
    }

    /// The degrees of `lumped` by central differences (steps 1e-3 and 5e-4 in `ln`,
    /// Richardson's extrapolation): `(X_e, X_j)`.
    fn lumped_degrees(
        m: &Shape,
        rates: &RateSet,
        p0: &[f64],
        targets: &[usize],
        t: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let ln_pi = rates.ln_pi.clone();
        let ln_f: Vec<f64> = rates
            .steps
            .iter()
            .map(|s| s.ln_k[0] + ln_pi[s.states[0]])
            .collect();
        let degree = |shift: &dyn Fn(f64) -> f64| -> f64 {
            let d = |h: f64| (shift(h).ln() - shift(-h).ln()) / (2.0 * h);
            (4.0 * d(5e-4) - d(1e-3)) / 3.0
        };
        let steps = (0..ln_f.len())
            .map(|e| {
                degree(&|h: f64| {
                    let mut f = ln_f.clone();
                    f[e] += h;
                    lumped(m, &ln_pi, &f, p0, targets, t)
                })
            })
            .collect();
        let states = (0..ln_pi.len())
            .map(|j| {
                degree(&|h: f64| {
                    let mut p = ln_pi.clone();
                    p[j] += h;
                    lumped(m, &p, &ln_f, p0, targets, t)
                })
            })
            .collect();
        (steps, states)
    }

    /// The largest difference of the degrees from the reference.
    fn worst(x: &RateControl, want: &(Vec<f64>, Vec<f64>)) -> f64 {
        x.steps
            .iter()
            .zip(&want.0)
            .chain(x.states.iter().zip(&want.1))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    /// `sum_e X_e = t (dy/dt) / y`, and `sum X_e + sum_j X_j = 0` over the steps the clamp has
    /// not put at the level of a minimum (those move with it, in its `X_j`).
    fn assert_identities(x: &RateControl, rates: &RateSet, tol: f64) {
        let sum_e: f64 = x.steps.iter().sum();
        let free: f64 = x
            .steps
            .iter()
            .zip(&rates.steps)
            .filter(|(_, s)| !s.clamped)
            .map(|(v, _)| v)
            .sum();
        let sum_j: f64 = x.states.iter().sum();
        assert!(
            (sum_e - x.time_scaling).abs() < tol * (1.0 + x.time_scaling.abs()),
            "{sum_e} {}",
            x.time_scaling
        );
        assert!(
            (free + sum_j).abs() < tol * (1.0 + sum_e.abs()),
            "{free} {sum_j}"
        );
    }

    /// The network of the report of a run of the mapper on cyclooctatriene (free energies in
    /// Hartree of `nodes.csv`, 298.15 K): EQ1, EQ0, EQ4, EQ5; TS1 (EQ4-EQ5), TS2 (EQ4-EQ0),
    /// TS3 (EQ4-EQ1). EQ0 and EQ4 interconvert at 7e7 1/s; EQ4 -> EQ5 is 2e-12 1/s.
    fn cyclooctatriene() -> (RateSet, Shape) {
        let shape = Shape {
            left: 0,
            pair: [1, 2],
            right: 3,
            links: [2, 1, 0],
        };
        (rates_at(&cot_network(), 298.15), shape)
    }

    fn cot_network() -> KineticNetwork {
        network(
            &[
                -310.652_791_349_298,
                -310.650_298_464_766,
                -310.650_298_323_806,
                -310.640_900_207_470,
            ],
            &[
                (2, 3, -310.597_221_777_246),
                (2, 1, -310.639_567_236_603),
                (2, 0, -310.604_245_593_341),
            ],
        )
    }

    #[test]
    fn a_fast_pre_equilibrium_gives_the_degrees_of_its_limit() {
        // The report: start EQ1 and EQ0 in proportion to their weights, end EQ5, t = 2.09e6 s.
        let (rates, shape) = cyclooctatriene();
        let w: Vec<f64> = [0, 1].iter().map(|&i| rates.ln_pi[i].exp()).collect();
        let p0 = [w[0] / (w[0] + w[1]), w[1] / (w[0] + w[1]), 0.0, 0.0];
        let t = 2.09e6;
        let want = lumped_degrees(&shape, &rates, &p0, &[3], t);
        let ln_f: Vec<f64> = rates
            .steps
            .iter()
            .map(|s| s.ln_k[0] + rates.ln_pi[s.states[0]])
            .collect();
        let y = lumped(&shape, &rates.ln_pi, &ln_f, &p0, &[3], t);
        let x = rate_control_of(&rates, &p0, t, &[3]).unwrap();
        let old = as_in_2_4_0(&rates, &p0, t, &[3]);
        eprintln!(
            "cyclooctatriene: y {:e} X_e {:?} X_j {:?}; 2.4.0: y {:e} X_e {:?} X_j {:?}; \
             reference y {y:e} X_e {:?} X_j {:?}; eliminated {:?}, estimate {:.1e}",
            x.value,
            x.steps,
            x.states,
            old.value,
            old.steps,
            old.states,
            want.0,
            want.1,
            x.eliminated,
            x.error_estimate
        );
        // 2.4.0 gave noise of the order of 1e4 for the pair.
        assert!(worst(&old, &want) > 1.0, "{:?}", old.states);
        assert_eq!(x.eliminated.len(), 1);
        assert!(worst(&x, &want) < 1e-8, "{:?} {:?}", x.states, want.1);
        assert!(x.error_estimate < 1e-10);
        assert!((x.value / y - 1.0).abs() < 1e-12, "{} {y}", x.value);
        assert_identities(&x, &rates, 1e-12);
        // The pair: the share of each in the lumped minimum, about -1/2 each.
        assert!((x.states[1] - x.states[2]).abs() < 1e-3);
        assert!(
            x.states[1] < -0.45 && x.states[1] > -0.55,
            "{}",
            x.states[1]
        );
        assert!(x.steps[1].abs() < 1e-12, "TS2 {}", x.steps[1]);
    }

    #[test]
    fn starts_and_ends_inside_a_fast_pair() {
        // A <-> B1 <-> B2 <-> P: rate constants from 2e9 down to 4e-8 1/s, t = 1e6 s. B2 has
        // the larger rate constant out and is eliminated; its initial population and its share
        // of the end move with the pair.
        let t = 300.0;
        let r = rt(t);
        let e = [0.0, 1.0 * r, 1.7 * r, -1.5 * r];
        let net = network(
            &e,
            &[
                (0, 1, barrier(3e-6, t)),
                (1, 2, e[1] + barrier(2e9, t)),
                (2, 3, e[2] + barrier(1e-6, t)),
            ],
        );
        let rates = rates_at(&net, t);
        let shape = Shape {
            left: 0,
            pair: [1, 2],
            right: 3,
            links: [0, 1, 2],
        };
        let time = 1e6;
        for (start, ends) in [
            (0, vec![3]),
            (2, vec![3]),
            (0, vec![2]),
            (0, vec![1]),
            (3, vec![0, 1]),
            (2, vec![1, 2]),
        ] {
            let mut p0 = vec![0.0; 4];
            p0[start] = 1.0;
            let want = lumped_degrees(&shape, &rates, &p0, &ends, time);
            let x = rate_control_of(&rates, &p0, time, &ends).unwrap();
            let old = as_in_2_4_0(&rates, &p0, time, &ends);
            eprintln!(
                "{start} -> {ends:?}: worst {:.1e} (2.4.0: {:.1e}), eliminated {:?}, estimate \
                 {:.1e}",
                worst(&x, &want),
                worst(&old, &want),
                x.eliminated,
                x.error_estimate
            );
            assert_eq!(x.eliminated, vec![2]);
            assert!(worst(&x, &want) < 1e-8, "{start} {ends:?}: {x:?} {want:?}");
            assert!(worst(&old, &want) > 1.0, "{start} {ends:?}");
            assert_identities(&x, &rates, 1e-11);
        }
    }

    #[test]
    fn without_fast_states_the_numbers_are_those_of_2_4_0() {
        // Rate constants of 1e10 to 6e12 1/s (one saddle point below a minimum: the consistent
        // clamp moves it with the minimum, at k_B T / h) at 1e-11 s.
        let t = 300.0;
        for seed in [3, 5, 8] {
            let mut rng = Rng::from_seed(seed);
            let n = 6;
            let e: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 0.002)).collect();
            let mut edges = Vec::new();
            for i in 1..n {
                let j = rng.gen_range_usize(i);
                edges.push((i, j, e[i].max(e[j]) + rng.uniform(0.001, 0.004)));
            }
            edges.push((0, n - 1, e[0].max(e[n - 1]) + 0.003));
            edges.push((1, 2, e[1].min(e[2])));
            let rates = rates_at(&network(&e, &edges), t);
            assert!(rates.steps.iter().any(|s| s.clamped));
            let mut p0 = vec![0.0; n];
            p0[0] = 0.7;
            p0[3] = 0.3;
            for targets in [vec![n - 1], vec![2, 4]] {
                let x = rate_control_of(&rates, &p0, 1e-11, &targets).unwrap();
                let old = as_in_2_4_0(&rates, &p0, 1e-11, &targets);
                assert!(x.eliminated.is_empty());
                assert_eq!(x.value, old.value);
                assert_eq!(x.time_scaling, old.time_scaling);
                for (a, b) in x
                    .steps
                    .iter()
                    .chain(&x.states)
                    .zip(old.steps.iter().chain(&old.states))
                {
                    assert!((a - b).abs() <= 1e-10 * (1.0 + b.abs()), "{a} {b}");
                }
                assert_identities(&x, &rates, 1e-9);
            }
        }
    }

    /// `dy` of the contracted model in the direction `tangent` of the rates (`w[i * n + j]`:
    /// from `j` to `i`), by dual numbers through the elimination and the exponential.
    fn dual_derivative(
        r: &Rates,
        tangent: &[f64],
        eliminated: &[usize],
        p0: &[f64],
        chosen: &[bool],
        t: f64,
    ) -> f64 {
        let n = r.n;
        let w: Vec<Dual> = (0..n * n)
            .map(|k| Dual {
                re: r.w[k],
                eps: tangent[k],
            })
            .collect();
        let mut e = Eliminator::from_weights(n, w);
        for &j in eliminated {
            e.eliminate(j).unwrap();
        }
        let c = e.snapshot();
        let nt = c.kept.len();
        let g = c.generator_a_dense();
        let p: Vec<Dual> = p0.iter().map(|&v| Dual::constant(v)).collect();
        let q0 = c.lump(&p);
        let ex = expm_metzler_scalar(&g, nt, t).unwrap();
        let mut y = Dual::constant(0.0);
        for a in 0..nt {
            let mut share = Dual::constant(if chosen[c.kept[a]] { 1.0 } else { 0.0 });
            for (q, &s) in c.eliminated.iter().enumerate() {
                if chosen[s] {
                    share += c.c[q * nt + a];
                }
            }
            let mut qa = Dual::constant(0.0);
            for b in 0..nt {
                qa += ex[a * nt + b] * q0[b];
            }
            y += share / c.weights[a] * qa;
        }
        y.eps
    }

    #[test]
    fn the_closed_form_is_the_derivative_of_the_contracted_model() {
        // Any states eliminated, starts and ends anywhere: the closed form against dual
        // numbers through the elimination (rates of the order of 1/t, so that both are exact).
        let t = 300.0;
        for seed in [1, 2, 4] {
            let mut rng = Rng::from_seed(seed);
            let n = 7;
            let e: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 0.004)).collect();
            let mut edges = Vec::new();
            for i in 1..n {
                let j = rng.gen_range_usize(i);
                edges.push((i, j, e[i].max(e[j]) + barrier(rng.uniform(0.1, 10.0), t)));
                if i > 2 && rng.next_f64() < 0.5 {
                    let k = rng.gen_range_usize(i - 1);
                    edges.push((i, k, e[i].max(e[k]) + barrier(rng.uniform(0.1, 10.0), t)));
                }
            }
            let rates = rates_at(&network(&e, &edges), t);
            let r = rates.generator().unwrap().rates();
            let mut p0 = vec![0.0; n];
            p0[0] = 0.5;
            p0[3] = 0.3;
            p0[5] = 0.2;
            for (eliminated, targets) in [
                (vec![], vec![6]),
                (vec![3], vec![6]),
                (vec![2, 5], vec![5, 6]),
                (vec![6, 1, 4], vec![6, 0]),
                (vec![0, 3, 5, 2], vec![1]),
            ] {
                let (_, chosen, target) = checked(&rates, &p0, 0.4, &targets).unwrap();
                let x = control(&rates, &r, &p0, 0.4, &chosen, target, &eliminated, 0.0).unwrap();
                assert_identities(&x, &rates, 1e-11);
                let at = |i: usize, j: usize| i * n + j;
                for (m, s) in rates.steps.iter().enumerate() {
                    let [a, c] = s.states;
                    let mut tan = vec![0.0; n * n];
                    tan[at(c, a)] = s.ln_k[0].exp();
                    tan[at(a, c)] = s.ln_k[1].exp();
                    let want = dual_derivative(&r, &tan, &eliminated, &p0, &chosen, 0.4);
                    let got = x.steps[m] * x.value;
                    assert!(
                        (got - want).abs() < 1e-9 * (want.abs() + x.value),
                        "{seed} {eliminated:?} step {m}: {got} {want}"
                    );
                }
                for j in 0..n {
                    let mut tan = vec![0.0; n * n];
                    for s in &rates.steps {
                        let [a, c] = s.states;
                        if a == j {
                            tan[at(c, a)] -= s.ln_k[0].exp();
                        }
                        if c == j {
                            tan[at(a, c)] -= s.ln_k[1].exp();
                        }
                    }
                    let want = dual_derivative(&r, &tan, &eliminated, &p0, &chosen, 0.4);
                    let got = x.states[j] * x.value;
                    assert!(
                        (got - want).abs() < 1e-9 * (want.abs() + x.value),
                        "{seed} {eliminated:?} state {j}: {got} {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_elimination_and_the_whole_exponential_agree_where_both_hold() {
        // A fast pair (k = 1e5 to 1e8 1/s, slow rate constants of 0.5 to 2 1/s, t = 1 s): the
        // elimination of the faster state (error about 1 / (k t)) and the integral of the
        // whole network (error growing as (k t)^(3/2)) agree within the error of either; the
        // choice switches near k t = 1e7.
        let t = 300.0;
        let r = rt(t);
        let e = [0.0, 0.5 * r, 0.2 * r, -r];
        for fast in [1e5, 1e6, 1e7, 1e8] {
            let net = network(
                &e,
                &[
                    (0, 1, e[1] + barrier(2.0, t)),
                    (1, 2, e[1] + barrier(fast, t)),
                    (2, 3, e[2] + barrier(0.5, t)),
                ],
            );
            let rates = rates_at(&net, t);
            let p0 = [1.0, 0.0, 0.0, 0.0];
            let (r, chosen, target) = checked(&rates, &p0, 1.0, &[3]).unwrap();
            let order = greedy_order(&r, TimeRule::Gershgorin, true).unwrap();
            let lumped =
                control(&rates, &r, &p0, 1.0, &chosen, target, &order.prefix(1), 0.0).unwrap();
            let whole = whole_network(&rates, &p0, 1.0, &[3]);
            let d = lumped
                .steps
                .iter()
                .chain(&lumped.states)
                .zip(whole.steps.iter().chain(&whole.states))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            let x = rate_control_of(&rates, &p0, 1.0, &[3]).unwrap();
            eprintln!(
                "k t = {fast:.0e}: eliminated {:?} (estimate {:.1e}), the elimination against the \
                 whole exponential {d:.1e}",
                x.eliminated, x.error_estimate
            );
            assert!(d < 2e-5 * 1e5 / fast + 1e-7, "{fast}: {d}");
            assert_eq!(x.eliminated.is_empty(), fast < 1e7, "{fast}");
        }
    }
}
