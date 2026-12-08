//! The GFN2-xTB basis, coordination numbers, zeroth-order Hamiltonian, and isotropic Coulomb
//! kernel (C. Bannwarth, S. Ehlert, S. Grimme, J. Chem. Theory Comput. 2019, 15, 1652,
//! DOI 10.1021/acs.jctc.8b01176).
//!
//! - Basis: STO-nG expansions of the Slater shells (GFN0-xTB's tables and integrals,
//!   [`crate::pes::native::gfn0::basis`]; STO-3G for H, He s and STO-4G for their p, STO-4G
//!   for the s and p shells of the other elements, STO-6G from the sixth period, STO-3G for
//!   d), one shell per angular momentum, real spherical d functions, one-centre overlaps
//!   equal to the identity.
//! - Coordination numbers: `CN_A = sum_B f(R_AB)` with the double exponential count
//!   `f = 1 / (1 + exp(-10 (R / r - 1))) / (1 + exp(-20 ((R + 2) / r - 1)))`, `R` the sum of
//!   4/3 of the D3 covalent radii (Bohr), pairs within 25 Bohr.
//! - Self energies `h_l^A = E_l^A - k_CN,l^A CN_A`.
//! - Off-diagonal elements of atoms A != B:
//!   `H_mu nu = 1/2 K_ll' (h_l^A + h_l'^B) Pi(R_AB) S_mu nu`, with
//!   `Pi = (1 + 0.01 k_poly,l^A x)(1 + 0.01 k_poly,l'^B x)`, `x = sqrt(R_AB / (R_A + R_B))`
//!   (atomic radii), and `K_ll' = k_ll' (1 + 0.02 (EN_A - EN_B)^2) Y`,
//!   `Y = (2 sqrt(zeta_l zeta_l') / (zeta_l + zeta_l'))^(1/2)` (Slater exponents), `k_ll'` the
//!   mean of `k_s = 1.85`, `k_p = k_d = 2.23`, except `k_sd = k_pd = 2`.
//! - Coulomb kernel `gamma_ab = (R_AB^2 + eta_ab^-2)^(-1/2)` with the arithmetic mean
//!   `eta_ab = (eta_a + eta_b) / 2` of the shell hardnesses `eta_a = eta_A (1 + kappa_l)`.
//!
//! xtb: `src/xtb/hamiltonian.F90` (`build_SDQH0`), `src/xtb/gfn2.f90`,
//! `src/disp/coordinationnumber.F90` (`gfnCount`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Mat;

use super::params::{
    k_scale, Gfn2Element, BOHR_ANGSTROM, CN_CUTOFF, CN_SHIFT, CN_STEEPNESS, HARTREE_EV, K_EN,
    ZETA_EXPONENT,
};
use crate::error::{MoptError, MoptResult};
use crate::pes::native::gfn0::basis::{components, Basis, BasisShell};
use crate::pes::native::gfn0::sto::slater_to_gauss;

/// Angstrom to Bohr with tblite's constant.
pub fn bohr(angstrom: f64) -> f64 {
    angstrom / BOHR_ANGSTROM
}

/// The basis of atoms with parameters `el`.
pub fn basis(el: &[&Gfn2Element]) -> MoptResult<Basis> {
    let mut shells = Vec::new();
    let mut comps = Vec::new();
    for (atom, e) in el.iter().enumerate() {
        for sh in e.shells {
            let prims = slater_to_gauss(sh.nprim, sh.n, sh.l, sh.zeta)?;
            let ao = components(sh.l)?;
            let first_ao = comps.len();
            let nao = ao.len();
            comps.extend(ao);
            let min_exponent = prims
                .iter()
                .map(|p| p.exponent)
                .fold(f64::INFINITY, f64::min);
            shells.push(BasisShell {
                atom,
                z: e.z,
                l: sh.l,
                valence: true,
                first_ao,
                nao,
                level: sh.self_energy_ev / HARTREE_EV,
                exponent: sh.zeta,
                kcn: sh.kcn_ev / HARTREE_EV,
                kq: 0.0,
                poly: 0.01 * sh.kpoly,
                en: e.en,
                kqat2: 0.0,
                atomic_radius: bohr(e.atomic_rad),
                primitives: prims,
                min_exponent,
            });
        }
    }
    Ok(Basis {
        shells,
        components: comps,
    })
}

/// `1 / (1 + exp(-k (r0 / r - 1)))` and its derivative in `r`.
fn count(k: f64, r: f64, r0: f64) -> (f64, f64) {
    // The exponent is at most k: no overflow.
    let e = (-k * (r0 / r - 1.0)).exp();
    let f = 1.0 / (1.0 + e);
    (f, -k * r0 * e / (r * r * (1.0 + e) * (1.0 + e)))
}

/// Coordination numbers and the derivatives of every pair's count.
#[derive(Debug, Clone)]
pub struct Coordination {
    /// `CN_A`.
    pub cn: Vec<f64>,
    /// `(A, B, d f_AB / d R_A)` for the pairs that count (`d/dR_B` is the negative).
    pub pairs: Vec<(usize, usize, [f64; 3])>,
}

impl Coordination {
    /// The coordination numbers of the structure (the double exponential count of GFN2-xTB).
    pub fn new(el: &[&Gfn2Element], x: &[[f64; 3]]) -> Self {
        let n = x.len();
        let rcov: Vec<f64> = el.iter().map(|e| 4.0 / 3.0 * bohr(e.cov_rad_d3)).collect();
        let mut cn = vec![0.0; n];
        let mut pairs = Vec::new();
        for i in 0..n {
            for j in 0..i {
                let d = diff(x, i, j);
                let r2 = dot(d, d);
                if !(1e-12..=CN_CUTOFF * CN_CUTOFF).contains(&r2) {
                    continue;
                }
                let r = r2.sqrt();
                let rc = rcov[i] + rcov[j];
                let (f1, d1) = count(CN_STEEPNESS, r, rc);
                let (f2, d2) = count(2.0 * CN_STEEPNESS, r, rc + CN_SHIFT);
                let f = f1 * f2;
                let df = d1 * f2 + f1 * d2;
                cn[i] += f;
                cn[j] += f;
                pairs.push((i, j, d.map(|v| df * v / r)));
            }
        }
        Self { cn, pairs }
    }

    /// Add `sum_A dE/dCN_A dCN_A/dR` to `grad` (flat, 3N).
    pub fn contract(&self, de_dcn: &[f64], grad: &mut [f64]) {
        for &(i, j, g) in &self.pairs {
            let w = de_dcn[i] + de_dcn[j];
            for k in 0..3 {
                grad[3 * i + k] += w * g[k];
                grad[3 * j + k] -= w * g[k];
            }
        }
    }
}

/// `x_a - x_b`.
pub fn diff(x: &[[f64; 3]], a: usize, b: usize) -> [f64; 3] {
    [x[a][0] - x[b][0], x[a][1] - x[b][1], x[a][2] - x[b][2]]
}

/// Dot product.
pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// What scales the overlap of a shell pair on different atoms.
pub struct PairScale {
    /// `K_ll'` with the electronegativity and Slater-exponent factors.
    pub km: f64,
    /// `Pi(R_AB)`.
    pub poly: f64,
    /// `d Pi / d R_A`.
    pub dpoly: [f64; 3],
}

/// The scaling of shells `sa` (atom A) and `sb` (atom B != A) at `d = R_A - R_B`.
pub fn pair_scale(sa: &BasisShell, sb: &BasisShell, d: [f64; 3]) -> PairScale {
    let den = (sa.en - sb.en) * (sa.en - sb.en);
    let y = (2.0 * (sa.exponent * sb.exponent).sqrt() / (sa.exponent + sb.exponent))
        .powf(ZETA_EXPONENT);
    let km = k_scale(sa.l, sb.l) * (1.0 + K_EN * den) * y;
    let r2 = dot(d, d);
    let r = r2.sqrt();
    let x = (r / (sa.atomic_radius + sb.atomic_radius)).sqrt();
    let (ka, kb) = (sa.poly, sb.poly);
    let poly = (1.0 + ka * x) * (1.0 + kb * x);
    // dx/dR_A = x / (2 r^2) d.
    let slope = (ka * (1.0 + kb * x) + kb * (1.0 + ka * x)) * x / (2.0 * r2);
    PairScale {
        km,
        poly,
        dpoly: d.map(|v| slope * v),
    }
}

/// The self energies of the shells at the coordination numbers `cn` (Hartree).
pub fn levels(basis: &Basis, cn: &[f64]) -> Vec<f64> {
    basis
        .shells
        .iter()
        .map(|s| s.level - s.kcn * cn[s.atom])
        .collect()
}

/// The zeroth-order Hamiltonian from the overlap `s` and the shell levels `h`.
pub fn hamiltonian(basis: &Basis, x: &[[f64; 3]], s: &Mat<f64>, h: &[f64]) -> Mat<f64> {
    let n = basis.len();
    let mut out = Mat::<f64>::zeros(n, n);
    for (a, sa) in basis.shells.iter().enumerate() {
        for mu in sa.first_ao..sa.first_ao + sa.nao {
            out[(mu, mu)] = h[a];
        }
    }
    let ns = basis.shells.len();
    for a in 0..ns {
        for b in a + 1..ns {
            let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
            if sa.atom == sb.atom {
                continue;
            }
            let d = diff(x, sa.atom, sb.atom);
            if basis.negligible(a, b, dot(d, d)) {
                continue;
            }
            let ps = pair_scale(sa, sb, d);
            let scale = 0.5 * ps.km * (h[a] + h[b]) * ps.poly;
            for mu in sa.first_ao..sa.first_ao + sa.nao {
                for nu in sb.first_ao..sb.first_ao + sb.nao {
                    let v = scale * s[(mu, nu)];
                    out[(mu, nu)] = v;
                    out[(nu, mu)] = v;
                }
            }
        }
    }
    out
}

/// The shell hardnesses `eta_A (1 + kappa_l)`.
pub fn shell_hardness(el: &[&Gfn2Element], basis: &Basis) -> MoptResult<Vec<f64>> {
    basis
        .shells
        .iter()
        .map(|s| {
            let e = el[s.atom];
            let shell = e
                .shells
                .iter()
                .find(|p| p.l == s.l)
                .ok_or_else(|| MoptError::config("GFN2-xTB: a shell without parameters"))?;
            Ok(e.eta * (1.0 + shell.kappa))
        })
        .collect()
}

/// The Coulomb kernel of the shells.
pub fn gamma(basis: &Basis, x: &[[f64; 3]], eta: &[f64]) -> Mat<f64> {
    let ns = basis.shells.len();
    Mat::from_fn(ns, ns, |a, b| {
        let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
        let g = 0.5 * (eta[a] + eta[b]);
        if sa.atom == sb.atom {
            g
        } else {
            let d = diff(x, sa.atom, sb.atom);
            1.0 / (dot(d, d) + 1.0 / (g * g)).sqrt()
        }
    })
}

/// `d gamma_ab / d R_A` for shells on atoms A != B (`d = R_A - R_B`).
pub fn gamma_derivative(eta_a: f64, eta_b: f64, d: [f64; 3]) -> [f64; 3] {
    let g = 0.5 * (eta_a + eta_b);
    let t = dot(d, d) + 1.0 / (g * g);
    let f = -1.0 / (t * t.sqrt());
    d.map(|v| f * v)
}
