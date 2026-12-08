//! The energetic span model of a reaction profile (S. Kozuch, S. Shaik, Acc. Chem. Res. 2011,
//! 44, 101, DOI 10.1021/ar1000956): the profile `I_0, T_1, I_1, ..., T_n, I_n` is one turn of a
//! cycle that ends `dG_r = I_n - I_0` below where it began, and its turnover frequency under
//! Eyring kinetics is
//!
//! ```text
//! TOF = (k_B T / h) (exp(-dG_r / kT) - 1) / sum_ij exp((T_i - I_j - d_ij) / kT)
//! ```
//!
//! with `d_ij = dG_r` when the transition state `T_i` comes after the intermediate `I_j` and 0
//! otherwise (the intermediates are `I_0` to `I_(n-1)`; `I_n` is `I_0` of the next turn). The
//! share of the term of `T_i` (summed over `j`) is its degree of TOF control, that of `I_j` (over
//! `i`) the degree of `I_j`; the TOF-determining transition state (TDTS) and intermediate (TDI)
//! are the pair of the largest term (the states of the largest degrees but where two terms are
//! nearly equal), and the energetic span is `T_TDTS - I_TDI` when the TDTS comes after the TDI
//! and `T_TDTS - I_TDI + dG_r` when it comes before. The span of the whole
//! sum, `kT ln(sum) + dG_r`, is the barrier that gives the TOF (`TOF = (k_B T / h) (1 -
//! exp(dG_r / kT)) exp(-span / kT)`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::error::{MoptError, MoptResult};
use crate::math::stable::log_sum_exp;

/// The energetic span of a profile.
#[derive(Debug, Clone, PartialEq)]
pub struct EnergeticSpan {
    /// `T_TDTS - I_TDI` (plus `dG_r` when the TDTS comes first; the unit of the energies).
    pub span: f64,
    /// The span of the whole sum, `kT ln(sum) + dG_r`.
    pub effective: f64,
    /// The TDTS (index among the transition states, from 0 for `T_1`).
    pub tdts: usize,
    /// The TDI (index among the intermediates, from 0 for `I_0`).
    pub tdi: usize,
    /// `dG_r = I_n - I_0`.
    pub reaction: f64,
    /// The degree of TOF control of every transition state.
    pub ts_control: Vec<f64>,
    /// The degree of TOF control of every intermediate `I_0` to `I_(n-1)`.
    pub intermediate_control: Vec<f64>,
    /// `ln(TOF / (k_B T / h))`; NaN for `dG_r >= 0` (no turnover forward).
    pub ln_tof: f64,
}

/// The energetic span of the profile with the intermediates `minima` (`I_0` to `I_n`) and the
/// transition states `tops` (`T_1` to `T_n`, one fewer) at `kt` (the unit of the energies).
pub fn energetic_span(minima: &[f64], tops: &[f64], kt: f64) -> MoptResult<EnergeticSpan> {
    let n = tops.len();
    if n == 0 || minima.len() != n + 1 {
        return Err(MoptError::config(
            "energetic span: a profile of n transition states and n + 1 minima",
        ));
    }
    if kt.is_nan() || kt <= 0.0 || minima.iter().chain(tops).any(|v| !v.is_finite()) {
        return Err(MoptError::config(
            "energetic span: the energies and kT must be finite",
        ));
    }
    let reaction = minima[n] - minima[0];
    // The exponent of every pair: TS i (0-based, between I_i and I_(i+1)) is after I_j when
    // j <= i.
    let term = |i: usize, j: usize| {
        let d = if j <= i { reaction } else { 0.0 };
        (tops[i] - minima[j] - d) / kt
    };
    let mut all = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            all.push(term(i, j));
        }
    }
    let ln_sum = log_sum_exp(&all);
    let ts_control: Vec<f64> = (0..n)
        .map(|i| {
            let row: Vec<f64> = (0..n).map(|j| term(i, j)).collect();
            (log_sum_exp(&row) - ln_sum).exp()
        })
        .collect();
    let intermediate_control: Vec<f64> = (0..n)
        .map(|j| {
            let col: Vec<f64> = (0..n).map(|i| term(i, j)).collect();
            (log_sum_exp(&col) - ln_sum).exp()
        })
        .collect();
    // The pair of the largest term (the first of equal ones).
    let mut best = (0, 0);
    for i in 0..n {
        for j in 0..n {
            if term(i, j) > term(best.0, best.1) {
                best = (i, j);
            }
        }
    }
    let (tdts, tdi) = best;
    let span = tops[tdts] - minima[tdi] + if tdi > tdts { reaction } else { 0.0 };
    let ln_tof = if reaction < 0.0 {
        // ln(exp(-dG / kT) - 1) - ln_sum.
        let x = -reaction / kt;
        let ln_driving = x + (-(-x).exp()).ln_1p();
        ln_driving - ln_sum
    } else {
        f64::NAN
    };
    Ok(EnergeticSpan {
        span,
        effective: kt * ln_sum + reaction,
        tdts,
        tdi,
        reaction,
        ts_control,
        intermediate_control,
        ln_tof,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// The turnover frequency of a cycle of Eyring steps from its steady state: the cycle
    /// I_0 -> T_1 -> I_1 -> ... -> T_n -> I_0 + dG_r as a ring of n states, whose stationary
    /// distribution comes from the subtraction-free elimination of the kinetics.
    fn ring_tof(minima: &[f64], tops: &[f64], kt: f64) -> f64 {
        let n = tops.len();
        // Forward i -> i + 1 over T_(i+1) (0-based tops[i]); back from i + 1 (I_n = I_0 + dG).
        let fwd: Vec<f64> = (0..n)
            .map(|i| (-(tops[i] - minima[i]) / kt).exp())
            .collect();
        let back: Vec<f64> = (0..n)
            .map(|i| (-(tops[i] - minima[i + 1]) / kt).exp())
            .collect();
        let mut k = vec![vec![0.0; n]; n];
        for i in 0..n {
            let j = (i + 1) % n;
            k[j][i] += fwd[i];
            k[i][j] += back[i];
        }
        let rates = crate::kinetics::Generator::from_matrix(&k).unwrap().rates();
        let mut p0 = vec![0.0; n];
        p0[0] = 1.0;
        let pi = crate::kinetics::stationary(&rates, &p0).unwrap();
        pi[0] * fwd[0] - pi[1 % n] * back[0]
    }

    #[test]
    fn the_span_gives_the_turnover_of_the_cycle_and_its_controls() {
        // A textbook profile: I0 0, T1 18, I1 -6, T2 12, I2 (product) -15 (kcal/mol).
        let minima = [0.0, -6.0, -15.0];
        let tops = [18.0, 12.0];
        let kt = 0.5925;
        let s = energetic_span(&minima, &tops, kt).unwrap();
        // T1 after I0 (span 18) and T2 after I1 (span 18) tie; T1 before I1: 18 + 6 - 15 = 9.
        // The controls of T1 and T2 are nearly equal, and the first pair is taken.
        assert!((s.ts_control[0] - s.ts_control[1]).abs() < 1e-3);
        assert_eq!((s.tdts, s.tdi), (0, 0));
        assert!((s.span - 18.0).abs() < 1e-12);
        // The TOF of the formula is that of the steady state of the ring.
        let tof = s.ln_tof.exp();
        let ring = ring_tof(&minima, &tops, kt);
        assert!((tof / ring - 1.0).abs() < 1e-9, "{tof} {ring}");
        // A profile with one dominant barrier late in the cycle.
        let minima = [0.0, -10.0, 2.0, -20.0];
        let tops = [8.0, 6.0, 15.0];
        let s = energetic_span(&minima, &tops, kt).unwrap();
        assert_eq!((s.tdts, s.tdi), (2, 1));
        assert!((s.span - 25.0).abs() < 1e-12);
        assert!(s.ts_control[2] > 0.99 && s.intermediate_control[1] > 0.99);
        let ring = ring_tof(&minima, &tops, kt);
        assert!((s.ln_tof.exp() / ring - 1.0).abs() < 1e-9);
        // The TDTS before the TDI (an intermediate below the product): the span gains dG_r,
        // T1 - I1 + dG_r = 20 + 40 - 30.
        let minima = [0.0, -40.0, -30.0];
        let tops = [20.0, -20.0];
        let s = energetic_span(&minima, &tops, kt).unwrap();
        assert_eq!((s.tdts, s.tdi), (0, 1));
        assert!((s.span - 30.0).abs() < 1e-9, "{}", s.span);
        assert!((s.effective - 30.0).abs() < 0.01);
        let ring = ring_tof(&minima, &tops, kt);
        assert!((s.ln_tof.exp() / ring - 1.0).abs() < 1e-9);
        assert!(energetic_span(&[0.0], &[1.0], kt).is_err());
    }
}
