//! Descriptors of the atomic charges of a calculation: statistics of the charges and the
//! charged partial surface areas.
//!
//! - **Charge statistics** (as collected by M. Karelson, V. S. Lobanov, A. R. Katritzky, Chem.
//!   Rev. 1996, 96, 1027-1044, DOI: 10.1021/cr950202r): the largest and the smallest atomic
//!   charge, the sums of the positive and of the negative charges, the sum and the mean of the
//!   absolute charges, and the polarity `q_max - q_min`.
//! - **Charged partial surface areas** (D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62,
//!   2323-2329, DOI: 10.1021/ac00220a013), from the solvent-accessible area `SA_a` of every atom
//!   (Angstrom^2), its charge `q_a`, the total area `TSA`, the total positive and negative
//!   charges `Q+`, `Q-`: `PPSA-1 = sum_+ SA_a`, `PPSA-2 = Q+ PPSA-1`, `PPSA-3 = sum_+ q_a SA_a`
//!   and `PNSA-1..3` the same over the negative atoms; `DPSA-k = PPSA-k - PNSA-k`;
//!   `FPSA-k = PPSA-k / TSA`, `FNSA-k = PNSA-k / TSA`; `WPSA-k = PPSA-k TSA / 1000`,
//!   `WNSA-k = PNSA-k TSA / 1000`; `RPCG = q_max+ / Q+`, `RNCG = q_max- / Q-` (the most positive
//!   and most negative charges over the totals) and `RPCS = SA_max+ RPCG`, `RNCS = SA_max-
//!   RNCG` with the areas of those atoms. Written from the descriptions of the descriptors in
//!   the literature; to verify against the paper.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::error::{DescriptorError, Result};

/// The names of the charge statistics, in the order of [`charge_statistics`].
pub const CHARGE_STATISTICS: [&str; 7] = [
    "max",
    "min",
    "positive",
    "negative",
    "absolute",
    "mean_absolute",
    "polarity",
];

/// The charge statistics of the charges `q` (module text).
pub fn charge_statistics(q: &[f64]) -> Result<[f64; 7]> {
    if q.is_empty() || q.iter().any(|x| !x.is_finite()) {
        return Err(DescriptorError::new("no charges"));
    }
    let max = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min = q.iter().copied().fold(f64::INFINITY, f64::min);
    let positive: f64 = q.iter().filter(|&&x| x > 0.0).sum();
    let negative: f64 = q.iter().filter(|&&x| x < 0.0).sum();
    let absolute: f64 = q.iter().map(|x| x.abs()).sum();
    Ok([
        max,
        min,
        positive,
        negative,
        absolute,
        absolute / q.len() as f64,
        max - min,
    ])
}

/// The names of the charged partial surface areas, in the order of [`cpsa`].
pub const CPSA_NAMES: [&str; 25] = [
    "ppsa1", "ppsa2", "ppsa3", "pnsa1", "pnsa2", "pnsa3", "dpsa1", "dpsa2", "dpsa3", "fpsa1",
    "fpsa2", "fpsa3", "fnsa1", "fnsa2", "fnsa3", "wpsa1", "wpsa2", "wpsa3", "wnsa1", "wnsa2",
    "wnsa3", "rpcg", "rncg", "rpcs", "rncs",
];

/// The charged partial surface areas of the charges `q` and the atomic areas `sa`
/// (Angstrom^2), in the order of [`CPSA_NAMES`].
pub fn cpsa(q: &[f64], sa: &[f64]) -> Result<[f64; 25]> {
    if q.len() != sa.len() || q.is_empty() {
        return Err(DescriptorError::new(format!(
            "{} charges and {} areas",
            q.len(),
            sa.len()
        )));
    }
    let tsa: f64 = sa.iter().sum();
    if tsa.is_nan() || tsa <= 0.0 {
        return Err(DescriptorError::new("no solvent-accessible area"));
    }
    let (mut p1, mut n1, mut qp, mut qn, mut p3, mut n3) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (&x, &a) in q.iter().zip(sa) {
        if x > 0.0 {
            p1 += a;
            qp += x;
            p3 += x * a;
        } else if x < 0.0 {
            n1 += a;
            qn += x;
            n3 += x * a;
        }
    }
    let p = [p1, qp * p1, p3];
    let n = [n1, qn * n1, n3];
    let most = |positive: bool| -> Option<usize> {
        (0..q.len())
            .filter(|&k| if positive { q[k] > 0.0 } else { q[k] < 0.0 })
            .max_by(|&a, &b| {
                let (x, y) = if positive {
                    (q[a], q[b])
                } else {
                    (-q[a], -q[b])
                };
                x.total_cmp(&y)
            })
    };
    let rpcg = most(true).map_or(f64::NAN, |k| q[k] / qp);
    let rncg = most(false).map_or(f64::NAN, |k| q[k] / qn);
    let rpcs = most(true).map_or(f64::NAN, |k| sa[k] * rpcg);
    let rncs = most(false).map_or(f64::NAN, |k| sa[k] * rncg);
    let mut out = [0.0; 25];
    for k in 0..3 {
        out[k] = p[k];
        out[3 + k] = n[k];
        out[6 + k] = p[k] - n[k];
        out[9 + k] = p[k] / tsa;
        out[12 + k] = n[k] / tsa;
        out[15 + k] = p[k] * tsa / 1000.0;
        out[18 + k] = n[k] * tsa / 1000.0;
    }
    out[21] = rpcg;
    out[22] = rncg;
    out[23] = rpcs;
    out[24] = rncs;
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn charges_and_areas_of_a_dipole() {
        let q = [0.4, -0.3, -0.1];
        let s = charge_statistics(&q).unwrap();
        assert_eq!(s[0], 0.4);
        assert_eq!(s[1], -0.3);
        assert!((s[2] - 0.4).abs() < 1e-15 && (s[3] + 0.4).abs() < 1e-15);
        assert!((s[4] - 0.8).abs() < 1e-15 && (s[6] - 0.7).abs() < 1e-15);
        let sa = [10.0, 20.0, 30.0];
        let c = cpsa(&q, &sa).unwrap();
        assert_eq!(c[0], 10.0);
        assert_eq!(c[3], 50.0);
        assert!((c[1] - 4.0).abs() < 1e-12 && (c[4] + 20.0).abs() < 1e-12);
        assert!((c[5] - (-6.0 - 3.0)).abs() < 1e-12);
        assert!((c[6] - (10.0 - 50.0)).abs() < 1e-12);
        assert!((c[9] - 10.0 / 60.0).abs() < 1e-15);
        assert!((c[21] - 1.0).abs() < 1e-15);
        assert!((c[22] - 0.75).abs() < 1e-12);
        assert!((c[24] - 20.0 * 0.75).abs() < 1e-12);
        assert!(cpsa(&q, &sa[..2]).is_err());
    }
}
