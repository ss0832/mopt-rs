//! Radial descriptors of the interatomic distances, differentiable through [`Real`]:
//!
//! - 3D-MoRSE codes (molecule representation of structures based on electron diffraction;
//!   J. H. Schuur, P. Selzer, J. Gasteiger, J. Chem. Inf. Comput. Sci. 1996, 36, 334-344, DOI:
//!   10.1021/ci950164c): `I(s) = sum_{i<j} w_i w_j sin(s r_ij) / (s r_ij)` at the scattering
//!   parameters `s = 0, 1, ..., 31` per Angstrom (32 values; `I(0) = sum_{i<j} w_i w_j`), the
//!   distances in Angstrom, the weights the atomic properties of the caller (one, the mass, the
//!   charges).
//! - The radial distribution function code (M. C. Hemmer, V. Steinhauer, J. Gasteiger, Vib.
//!   Spectrosc. 1999, 19, 151-164, DOI: 10.1016/S0924-2031(99)00014-4):
//!   `g(R) = sum_{i<j} w_i w_j exp(-B (R - r_ij)^2)` at `R = 1.0, 1.5, ..., 15.5` Angstrom
//!   (30 values) with the smoothing parameter `B` (default 100 per Angstrom^2). The grid and
//!   the default of `B` are the choice of this crate (not checked against the paper); the
//!   scaling factor of the paper is 1 here.
//!
//! Both are sums of smooth functions of the distances: smooth everywhere.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::elements::BOHR_TO_ANGSTROM;
use crate::error::{DescriptorError, Result};
use crate::real::{norm, sub, Real, V3};

/// The number of MoRSE values (`s = 0..31` per Angstrom).
pub const MORSE_POINTS: usize = 32;
/// The number of RDF values (`R = 1.0..15.5` Angstrom by 0.5).
pub const RDF_POINTS: usize = 30;
/// The default smoothing parameter of the RDF code, per Angstrom^2.
pub const RDF_B_PER_ANGSTROM2: f64 = 100.0;

/// The radius (Angstrom) of the RDF value `k`.
pub fn rdf_radius(k: usize) -> f64 {
    1.0 + 0.5 * k as f64
}

fn check(pos_len: usize, w: &[f64]) -> Result<()> {
    if pos_len != w.len() {
        return Err(DescriptorError::new(format!(
            "{pos_len} positions and {} weights",
            w.len()
        )));
    }
    if let Some(k) = w.iter().position(|x| !x.is_finite()) {
        return Err(DescriptorError::new(format!(
            "no weight for atom {}",
            k + 1
        )));
    }
    Ok(())
}

/// The 3D-MoRSE code of the positions `pos` (Bohr) with the weights `w`.
pub fn morse<R: Real>(pos: &[V3<R>], w: &[f64]) -> Result<Vec<R>> {
    check(pos.len(), w)?;
    let mut out = vec![R::zero(); MORSE_POINTS];
    let to_angstrom = R::from_f64(BOHR_TO_ANGSTROM);
    for i in 0..pos.len() {
        for j in i + 1..pos.len() {
            let r = norm(sub(pos[i], pos[j])) * to_angstrom;
            if r.val() <= 0.0 {
                return Err(DescriptorError::new(format!(
                    "atoms {} and {} are on one point",
                    i + 1,
                    j + 1
                )));
            }
            let ww = R::from_f64(w[i] * w[j]);
            out[0] += ww;
            for (k, slot) in out.iter_mut().enumerate().skip(1) {
                let x = r * R::from_f64(k as f64);
                *slot += ww * x.sin() / x;
            }
        }
    }
    Ok(out)
}

/// The RDF code of the positions `pos` (Bohr) with the weights `w` and the smoothing `b`
/// (per Bohr^2).
pub fn rdf<R: Real>(pos: &[V3<R>], w: &[f64], b: f64) -> Result<Vec<R>> {
    check(pos.len(), w)?;
    if b.is_nan() || b <= 0.0 {
        return Err(DescriptorError::new(
            "the smoothing parameter must be positive",
        ));
    }
    let b_angstrom = R::from_f64(b / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM));
    let mut out = vec![R::zero(); RDF_POINTS];
    let to_angstrom = R::from_f64(BOHR_TO_ANGSTROM);
    for i in 0..pos.len() {
        for j in i + 1..pos.len() {
            let r = norm(sub(pos[i], pos[j])) * to_angstrom;
            let ww = R::from_f64(w[i] * w[j]);
            for (k, slot) in out.iter_mut().enumerate() {
                let d = R::from_f64(rdf_radius(k)) - r;
                *slot += ww * (-(b_angstrom * d * d)).exp();
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::elements::ANGSTROM_TO_BOHR;

    /// Two atoms 1.5 Angstrom apart: I(s) = w1 w2 sin(1.5 s)/(1.5 s), I(0) = w1 w2; the RDF
    /// peaks at R = 1.5 with height w1 w2.
    #[test]
    fn morse_and_rdf_of_a_pair() {
        let pos = [[0.0; 3], [0.0, 0.0, 1.5 * ANGSTROM_TO_BOHR]];
        let m = morse(&pos, &[2.0, 3.0]).unwrap();
        assert_eq!(m.len(), 32);
        assert!((m[0] - 6.0).abs() < 1e-12);
        for (k, v) in m.iter().enumerate().skip(1) {
            let x = 1.5 * k as f64;
            assert!((v - 6.0 * x.sin() / x).abs() < 1e-12);
        }
        let b = RDF_B_PER_ANGSTROM2 * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;
        let g = rdf(&pos, &[2.0, 3.0], b).unwrap();
        assert!((g[1] - 6.0).abs() < 1e-12, "{}", g[1]);
        assert!((g[0] - 6.0 * (-25.0f64).exp()).abs() < 1e-14);
        assert!(morse(&pos, &[1.0]).is_err());
        assert!(rdf(&pos, &[1.0, 1.0], 0.0).is_err());
    }
}
