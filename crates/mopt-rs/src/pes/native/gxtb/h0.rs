//! The one-electron matrix `H = H0 + Delta H_aniso + H_ACP` (spec §4.5, §4.5.1, §4.6).
//!
//! Formulas and conventions of gxtb-rs 0.5.2 (`formula/h0.rs` `build_eht_hamiltonian`,
//! `shell_polynomial`, `wolfsberg_pair`, `eht_prefactor`; `formula/diatomic.rs`
//! `diatomic_frame_scaled_spherical_overlap`; `integrals/basis.rs` `build_shell_basis`,
//! `pair_diatomic_scales`; `integrals/h0_anisotropy.rs`; `integrals/term_parameters.rs`
//! `build_h0_anisotropy_atom_fields`; `formula/acp.rs` `acp_hamiltonian_weighted`).
//!
//! **Self-energies** per shell: `se_l,A = ps_h0_selfenergy - ps_h0_selfenergy_cn CN_A` (raw
//! g-xTB CN, [`super::cn::CnKind::Gxtb`]).
//!
//! **Off-diagonal** (`mu in A`, `nu in B`, `A != B`):
//! `H0_mu,nu = K(l, l')/2 (se_mu + se_nu) pi_A,l pi_B,l' S~_mu,nu`, with
//!
//! - `K(l, l') = 1/2 (k_l + k_l')`, `k` = [`KSHELL`]; d-f pairs times [`KSHELL_DF`]
//!   ([`shell_pair_factor`]);
//! - `x = R / (rad_A + rad_B)` (`rad` of [`super::params::GxtbParams::h0_radius`]),
//!   `pi_A,l = 1 + 2 kp_A F_l x + 0.0804696812 kp_A F_l R x`, `kp` = `pa_h0_shpoly2`,
//!   `F` = [`SHPOLY`] ([`distance_polynomial`]);
//! - `S~` the H0-basis overlap block in the diatomic frame (bond along z) with its sigma
//!   (`m = 0`), pi (`|m| = 1`) and delta (`|m| = 2`) parts scaled by the harmonic means
//!   `2 k_A k_B / (k_A + k_B)` of `ps_h0_diat_scale` (0 if the sum is 0); blocks with f
//!   functions unscaled (tblite `max_diat_l = 2`, spec §8.1). The overlap of two real
//!   harmonics in the bond frame conserves `m`, so gxtb-rs's rotate-scale-rotate back equals
//!   `S~ = sum_c k_c P^A_c(u) S P^B_c(u)` with the bond-frame channel projectors
//!   ([`channel_projectors`]) of the unit bond vector `u`: polynomials in `u`, free of the
//!   azimuth gauge of an explicit frame, written over [`GxtbScalar`] for their derivatives.
//!   gxtb-rs's extra atom-pair factor (`hamiltonian_pair_scale`) is 1.
//!
//! **Onsite**: `H0_mu,nu = se_mu delta_mu,nu`.
//!
//! **Anisotropy** (geometry only, part of `H`, SCF basis):
//! `Delta H_mu,nu = -1/2 [a_B . D^B_mu,nu + a_A . D^A_mu,nu]`, `mu in A`, `nu in B` (`A = B`
//! included), `D^A_mu,nu = <mu|r - R_A|nu>` ([`super::integrals`]: `D^A_mu,nu =
//! dipole[mu][nu]`, `D^B_mu,nu = dipole[nu][mu]`), and
//! `a_A = sum_{B != A} s_AB 1/2 [1 + erf(-1.5 (R_AB - Rbar_AB))] (R_B - R_A)`,
//! `s_AB = 1/2 (pa_h0_dip_scale_A + pa_h0_dip_scale_B)`, `Rbar` the shared vdW pair radius
//! (spec §3.2: `Rbar_AB = 1/2 (s_A + s_B) R^D3_AB`, Bohr).
//!
//! **ACP**: `H_ACP = S_pv diag(w) S_pv^T`, `w` = `ps_acp_level`, projectors from `pa_nacp`,
//! `pa_l_acp`, `ps_acp_exp` (no CN factor), over the SCF basis.
//!
//! The density `p` of the gradient weights is symmetric (`E = sum P_mu,nu H_mu,nu`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over Cartesian components, AOs and channels read clearer here.
#![allow(clippy::needless_range_loop)]

use faer::Mat;
use rayon::prelude::*;

use super::basis::{aos_of, BasisLayout, QvszpBasis};
use super::integrals::{self, projector_columns, Projector};
use super::params::GxtbParams;
use super::scalar::GxtbScalar;
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{Dual, HyperDual};

/// `pg_h0_kshell`: the shell factors `k_l` of `K(l, l')`.
pub const KSHELL: [f64; 4] = [0.7129720394, 0.7981384369, 1.425, 2.85];

/// Factor of `K` for d-f pairs (spec §4.5, \[D\]).
pub const KSHELL_DF: f64 = 1.5;

/// `pg_h0_shpoly2`: the factors `F_l` of the distance polynomial.
pub const SHPOLY: [f64; 4] = [1.0, 1.5, 2.0, 2.5];

/// Coefficient of the `x` term of the distance polynomial (gxtb-rs `H0_SHPOLY2_SCALE`).
pub const SHPOLY_R1: f64 = 2.0;

/// Coefficient of the `R x` term of the distance polynomial (gxtb-rs `H0_SHPOLY4_SCALE`).
pub const SHPOLY_R2: f64 = 0.0804696812;

/// Steepness of the damping of the anisotropy vectors.
pub const ANISOTROPY_STEEPNESS: f64 = 1.5;

/// Shell pairs per parallel chunk (results are merged in pair order).
const PAIR_CHUNK: usize = 1024;

/// The parts of the one-electron matrix, kept apart for the per-term tests.
#[derive(Debug, Clone, PartialEq)]
pub struct OneElectron {
    /// Self-energies per shell (Hartree).
    pub self_energies: Vec<f64>,
    /// `H0` (`n_ao x n_ao`, symmetric).
    pub h0: Mat<f64>,
    /// The anisotropy vectors `a_A` (Bohr; per atom).
    pub anisotropy_vectors: Vec<[f64; 3]>,
    /// `Delta H_aniso`.
    pub anisotropy: Mat<f64>,
    /// The ACP projectors.
    pub projectors: Vec<Projector>,
    /// `S_pv` (`n_ao x n_projector_components`).
    pub projector_overlap: Mat<f64>,
    /// `H_ACP`.
    pub acp: Mat<f64>,
    /// `H = H0 + Delta H_aniso + H_ACP`.
    pub total: Mat<f64>,
}

/// `K(l, l')`: the mean of the shell factors, times [`KSHELL_DF`] for a d-f pair (gxtb-rs
/// `wolfsberg_pair`).
pub fn shell_pair_factor(la: usize, lb: usize) -> f64 {
    let mean = 0.5 * (KSHELL[la.min(3)] + KSHELL[lb.min(3)]);
    if (la.min(lb), la.max(lb)) == (2, 3) {
        KSHELL_DF * mean
    } else {
        mean
    }
}

/// The self-energies of every shell (`cn`: g-xTB CN per atom).
pub fn self_energies(params: &GxtbParams, layout: &BasisLayout, cn: &[f64]) -> Vec<f64> {
    layout
        .shells
        .iter()
        .map(|s| {
            let z = layout.numbers[s.atom];
            params.h0_selfenergy(z, s.local) - params.h0_selfenergy_cn(z, s.local) * cn[s.atom]
        })
        .collect()
}

/// The distance polynomial `pi_A,l` of a pair at distance `r` with `rad_sum = rad_A + rad_B`
/// (gxtb-rs `shell_polynomial`, its order of operations; 1 for a vanishing radius sum).
pub fn distance_polynomial<T: GxtbScalar>(r: T, rad_sum: f64, kp: f64, f_l: f64) -> T {
    if rad_sum.abs() <= 1e-14 {
        return T::one();
    }
    let base = kp * f_l;
    let x = r / T::from_f64(rad_sum);
    T::one() + T::from_f64(SHPOLY_R1 * base) * x + T::from_f64(SHPOLY_R2 * base) * x * r
}

/// The damped pair vector `s_AB 1/2 [1 + erf(-1.5 (R - Rbar))] (R_B - R_A)` of the
/// anisotropy (`delta = R_B - R_A`), generic for its derivatives (gxtb-rs
/// `h0_anisotropy_dipole_field`).
pub fn anisotropy_pair<T: GxtbScalar>(delta: [T; 3], s_ab: f64, rbar: f64) -> [T; 3] {
    let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    let arg = T::from_f64(-ANISOTROPY_STEEPNESS) * (r - T::from_f64(rbar));
    let pref = T::from_f64(s_ab) * (T::from_f64(0.5) * (T::one() + arg.erf()));
    [pref * delta[0], pref * delta[1], pref * delta[2]]
}

/// `(s_AB, Rbar_AB)` of the anisotropy pair of elements `za`, `zb` (gxtb-rs
/// `h0_anisotropy_dipole_scale_pair`, `aes_multipole_pair_radius`).
pub fn anisotropy_pair_parameters(params: &GxtbParams, za: u8, zb: u8) -> (f64, f64) {
    let s = 0.5 * (params.h0_dipole_scale(za) + params.h0_dipole_scale(zb));
    let rbar =
        0.5 * (params.rvdw_scale(za) + params.rvdw_scale(zb)) * params.d3_pair_radius(za, zb);
    (s, rbar)
}

pub(super) fn delta(coords: &[[f64; 3]], a: usize, b: usize) -> [f64; 3] {
    [
        coords[b][0] - coords[a][0],
        coords[b][1] - coords[a][1],
        coords[b][2] - coords[a][2],
    ]
}

/// The anisotropy vectors of all atoms (no cutoff, as gxtb-rs for molecules).
///
/// Test: through `Tr(P (H0 + Delta H_aniso))` against gxtb-rs's `eht_h0` energy.
pub fn anisotropy_vectors(
    params: &GxtbParams,
    numbers: &[u8],
    coords: &[[f64; 3]],
) -> MoptResult<Vec<[f64; 3]>> {
    if coords.len() != numbers.len() {
        return Err(MoptError::calc(format!(
            "g-xTB anisotropy: {} positions for {} atoms",
            coords.len(),
            numbers.len()
        )));
    }
    let mut out = vec![[0.0; 3]; numbers.len()];
    for (a, out_a) in out.iter_mut().enumerate() {
        for b in 0..numbers.len() {
            if a == b {
                continue;
            }
            let (s, rbar) = anisotropy_pair_parameters(params, numbers[a], numbers[b]);
            let v = anisotropy_pair(delta(coords, a, b), s, rbar);
            for (x, y) in out_a.iter_mut().zip(v) {
                *x += y;
            }
        }
    }
    Ok(out)
}

/// The diatomic-frame scales `(sigma, pi, delta)` of a pair of elements: harmonic means of
/// `ps_h0_diat_scale` (gxtb-rs `pair_diatomic_combine`).
pub fn diatomic_scales(params: &GxtbParams, za: u8, zb: u8) -> [f64; 3] {
    let (ka, kb) = (params.h0_diatomic_scales(za), params.h0_diatomic_scales(zb));
    std::array::from_fn(|c| {
        let sum = ka[c] + kb[c];
        if sum.abs() < 1e-300 {
            0.0
        } else {
            2.0 * ka[c] * kb[c] / sum
        }
    })
}

/// The bond-frame channel projectors `(sigma, pi, delta)` of a shell of angular momentum
/// `l <= 2` in the AO order of [`super::basis`] for the unit bond vector `u` (upper-left
/// `(2l+1) x (2l+1)` used). p: `P_sigma = v v^T` with `v = (u_y, u_z, u_x)`; d: with the
/// orthonormal traceless tensors `T_m` of the five d functions, `a_m = u^T T_m u`,
/// `P_sigma = 3/2 a a^T`, `P_pi = 2 (u^T T_m T_n u - a_m a_n)`, `P_delta = 1 - P_sigma -
/// P_pi`. Channels beyond `l` are zero.
pub fn channel_projectors<T: GxtbScalar>(l: usize, u: [T; 3]) -> [[[T; 5]; 5]; 3] {
    let zero = T::zero();
    let mut p = [[[zero; 5]; 5]; 3];
    match l {
        0 => p[0][0][0] = T::one(),
        1 => {
            let v = [u[1], u[2], u[0]];
            for m in 0..3 {
                for n in 0..3 {
                    let s = v[m] * v[n];
                    p[0][m][n] = s;
                    p[1][m][n] = if m == n { T::one() - s } else { -s };
                }
            }
        }
        _ => {
            let (x, y, z) = (u[0], u[1], u[2]);
            let s2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
            let s6 = T::from_f64(1.0 / 6.0_f64.sqrt());
            let two = T::from_f64(2.0);
            // T_m u for xy, yz, z2, xz, x2-y2.
            let t = [
                [y * s2, x * s2, zero],
                [zero, z * s2, y * s2],
                [-x * s6, -y * s6, two * z * s6],
                [z * s2, zero, x * s2],
                [x * s2, -y * s2, zero],
            ];
            let a: [T; 5] = std::array::from_fn(|m| x * t[m][0] + y * t[m][1] + z * t[m][2]);
            for m in 0..5 {
                for n in 0..5 {
                    let aa = a[m] * a[n];
                    let b = t[m][0] * t[n][0] + t[m][1] * t[n][1] + t[m][2] * t[n][2];
                    let sigma = T::from_f64(1.5) * aa;
                    let pi = two * (b - aa);
                    p[0][m][n] = sigma;
                    p[1][m][n] = pi;
                    let one = if m == n { T::one() } else { zero };
                    p[2][m][n] = one - sigma - pi;
                }
            }
        }
    }
    p
}

/// `S~ = sum_c k_c P^a_c S P^b_c` of one shell block `s` (`(2la+1) x (2lb+1)`, row-major);
/// blocks with an f shell are returned unscaled.
pub fn scaled_overlap_block<T: GxtbScalar>(
    la: usize,
    lb: usize,
    u: [T; 3],
    k: [f64; 3],
    s: &[T],
) -> Vec<T> {
    if la > 2 || lb > 2 {
        return s.to_vec();
    }
    let (na, nb) = (aos_of(la), aos_of(lb));
    let (pa, pb) = (channel_projectors(la, u), channel_projectors(lb, u));
    let mut out = vec![T::zero(); na * nb];
    let mut tmp = vec![T::zero(); na * nb];
    for c in 0..=la.min(lb) {
        for m in 0..na {
            for n in 0..nb {
                let mut v = T::zero();
                for q in 0..na {
                    v += pa[c][m][q] * s[q * nb + n];
                }
                tmp[m * nb + n] = v;
            }
        }
        let kc = T::from_f64(k[c]);
        for m in 0..na {
            for n in 0..nb {
                let mut v = T::zero();
                for q in 0..nb {
                    v += tmp[m * nb + q] * pb[c][q][n];
                }
                out[m * nb + n] += kc * v;
            }
        }
    }
    out
}

/// The constants of one off-site shell block of H0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H0Pair {
    /// Angular momentum of the row shell.
    pub la: usize,
    /// Angular momentum of the column shell.
    pub lb: usize,
    /// `K(la, lb)`.
    pub k_ab: f64,
    /// `kp F_la` of the row atom.
    pub poly_a: f64,
    /// `kp F_lb` of the column atom.
    pub poly_b: f64,
    /// `rad_A + rad_B` (Bohr).
    pub rad_sum: f64,
    /// Diatomic-frame scales `(sigma, pi, delta)`.
    pub scales: [f64; 3],
}

impl H0Pair {
    /// The constants of shells `a` (row) and `b` (column) of `layout`.
    pub fn new(params: &GxtbParams, layout: &BasisLayout, a: usize, b: usize) -> Self {
        let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
        let (za, zb) = (layout.numbers[sa.atom], layout.numbers[sb.atom]);
        Self {
            la: sa.l,
            lb: sb.l,
            k_ab: shell_pair_factor(sa.l, sb.l),
            poly_a: params.h0_shpoly(za),
            poly_b: params.h0_shpoly(zb),
            rad_sum: params.h0_radius(za) + params.h0_radius(zb),
            scales: diatomic_scales(params, za, zb),
        }
    }

    /// `K/2 (se_a + se_b) pi_a(r) pi_b(r)` (gxtb-rs `eht_prefactor`).
    pub fn prefactor<T: GxtbScalar>(&self, r: T, se_a: T, se_b: T) -> T {
        let pa = distance_polynomial(r, self.rad_sum, self.poly_a, SHPOLY[self.la.min(3)]);
        let pb = distance_polynomial(r, self.rad_sum, self.poly_b, SHPOLY[self.lb.min(3)]);
        T::from_f64(self.k_ab * 0.5) * (se_a + se_b) * pa * pb
    }

    /// The H0 block for `d = R_B - R_A` and the plain H0-basis overlap block `s`.
    pub fn block<T: GxtbScalar>(&self, d: [T; 3], se_a: T, se_b: T, s: &[T]) -> Vec<T> {
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let u = [d[0] / r, d[1] / r, d[2] / r];
        let f = self.prefactor(r, se_a, se_b);
        scaled_overlap_block(self.la, self.lb, u, self.scales, s)
            .into_iter()
            .map(|x| f * x)
            .collect()
    }
}

/// The shell pairs `(a, b)` of different atoms with `atom(a) < atom(b)`.
pub(super) fn offsite_pairs(layout: &BasisLayout) -> Vec<(usize, usize)> {
    let shells = &layout.shells;
    (0..shells.len())
        .flat_map(|a| {
            (a + 1..shells.len())
                .filter(move |&b| shells[a].atom != shells[b].atom)
                .map(move |b| (a, b))
        })
        .collect()
}

pub(super) fn block_of(m: &Mat<f64>, layout: &BasisLayout, a: usize, b: usize) -> Vec<f64> {
    let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
    let mut out = Vec::with_capacity(aos_of(sa.l) * aos_of(sb.l));
    for mu in sa.aos() {
        for nu in sb.aos() {
            out.push(m[(mu, nu)]);
        }
    }
    out
}

fn check(what: &str, m: &Mat<f64>, rows: usize, cols: usize) -> MoptResult<()> {
    if m.nrows() != rows || m.ncols() != cols {
        return Err(MoptError::calc(format!(
            "g-xTB H: {what} is {}x{}, expected {rows}x{cols}",
            m.nrows(),
            m.ncols()
        )));
    }
    Ok(())
}

fn check_inputs(
    layout: &BasisLayout,
    coords: &[[f64; 3]],
    cn: &[f64],
    h0_overlap: &Mat<f64>,
    dipole: &[Mat<f64>; 3],
) -> MoptResult<()> {
    let (n, n_atoms) = (layout.n_ao(), layout.n_atoms());
    if coords.len() != n_atoms || cn.len() != n_atoms {
        return Err(MoptError::calc(format!(
            "g-xTB H: {} positions and {} CNs for {n_atoms} atoms",
            coords.len(),
            cn.len()
        )));
    }
    check("the H0-basis overlap", h0_overlap, n, n)?;
    for d in dipole {
        check("a dipole matrix", d, n, n)?;
    }
    Ok(())
}

/// A symmetric `n x n` matrix from `f(mu, nu)` (rows in parallel); `f` must be symmetric.
fn symmetric_from(n: usize, f: impl Fn(usize, usize) -> f64 + Sync) -> Mat<f64> {
    let mut data = vec![0.0; n * n];
    data.par_chunks_mut(n.max(1))
        .enumerate()
        .for_each(|(mu, row)| {
            for (nu, x) in row.iter_mut().enumerate() {
                *x = f(mu, nu);
            }
        });
    Mat::from_fn(n, n, |i, j| data[i * n + j])
}

/// The weight of every projector column.
fn column_weights(projectors: &[Projector]) -> Vec<f64> {
    let mut w = vec![0.0; projector_columns(projectors)];
    for p in projectors {
        for x in &mut w[p.first..p.first + aos_of(p.l)] {
            *x = p.weight;
        }
    }
    w
}

/// The whole one-electron matrix from the g-xTB CN, the H0-basis overlap, the SCF-basis
/// dipole integrals and the projector overlap.
///
/// Tests: `H0` against gxtb-rs's core Hamiltonian (`matrices.core_hamiltonian` of
/// `tests/golden/gxtb_intermediates.json`, nine molecules up to f shells, 1e-8);
/// `H0 + Delta H_aniso` against gxtb-rs's dumped `h_core` (1e-11) and `H_ACP` against its
/// dumped ACP Fock term (1.5e-10, printed to 10 decimals).
#[allow(clippy::too_many_arguments)]
pub fn one_electron(
    params: &GxtbParams,
    layout: &BasisLayout,
    coords: &[[f64; 3]],
    cn: &[f64],
    h0_overlap: &Mat<f64>,
    dipole: &[Mat<f64>; 3],
    projector_overlap: Mat<f64>,
    projectors: Vec<Projector>,
) -> MoptResult<OneElectron> {
    check_inputs(layout, coords, cn, h0_overlap, dipole)?;
    let n = layout.n_ao();
    check(
        "the projector overlap",
        &projector_overlap,
        n,
        projector_columns(&projectors),
    )?;
    let se = self_energies(params, layout, cn);
    let mut h0 = Mat::zeros(n, n);
    for mu in 0..n {
        h0[(mu, mu)] = se[layout.ao_shell[mu]];
    }
    let pairs = offsite_pairs(layout);
    for chunk in pairs.chunks(PAIR_CHUNK) {
        let blocks: Vec<Vec<f64>> = chunk
            .par_iter()
            .map(|&(a, b)| {
                let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
                H0Pair::new(params, layout, a, b).block(
                    delta(coords, sa.atom, sb.atom),
                    se[a],
                    se[b],
                    &block_of(h0_overlap, layout, a, b),
                )
            })
            .collect();
        for (&(a, b), blk) in chunk.iter().zip(blocks) {
            let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
            let mut it = blk.into_iter();
            for mu in sa.aos() {
                for nu in sb.aos() {
                    let v = it.next().unwrap_or(0.0);
                    h0[(mu, nu)] = v;
                    h0[(nu, mu)] = v;
                }
            }
        }
    }
    let anisotropy_vectors = anisotropy_vectors(params, &layout.numbers, coords)?;
    let t = |mu: usize, nu: usize| {
        let a = anisotropy_vectors[layout.ao_atom(mu)];
        a[0] * dipole[0][(mu, nu)] + a[1] * dipole[1][(mu, nu)] + a[2] * dipole[2][(mu, nu)]
    };
    let anisotropy = symmetric_from(n, |mu, nu| -0.5 * (t(mu, nu) + t(nu, mu)));
    let w = column_weights(&projectors);
    let spv = &projector_overlap;
    let acp = symmetric_from(n, |mu, nu| {
        w.iter()
            .enumerate()
            .map(|(c, wc)| wc * (spv[(mu, c)] * spv[(nu, c)]))
            .sum()
    });
    let total = Mat::from_fn(n, n, |i, j| h0[(i, j)] + anisotropy[(i, j)] + acp[(i, j)]);
    Ok(OneElectron {
        self_energies: se,
        h0,
        anisotropy_vectors,
        anisotropy,
        projectors,
        projector_overlap,
        acp,
        total,
    })
}

/// The weights of the gradient of `Tr(H P)` with the spin-summed density `p`: the weight of
/// the H0-basis overlap, of the dipole integrals (anisotropy), of `S_pv`, `dE/dCN` (self
/// energies) and `dE/dR` of the explicit pair factors.
#[derive(Debug, Clone, PartialEq)]
pub struct OneElectronWeights {
    /// Weight of the H0-basis overlap (blocks of different atoms, row atom before column
    /// atom).
    pub h0_overlap: Mat<f64>,
    /// Weights of the dipole integrals.
    pub dipole: [Mat<f64>; 3],
    /// Weight of `S_pv` (`2 P S_pv diag(w)`).
    pub projector_overlap: Mat<f64>,
    /// `dE/dCN_A` (g-xTB CN).
    pub de_dcn: Vec<f64>,
    /// `dE/dR_A` of the explicit pair factors (polynomial, frame) and of the anisotropy
    /// vectors through their pair functions.
    pub positions: Vec<[f64; 3]>,
}

/// One off-site block's part of the weights.
pub(super) struct PairWeight {
    /// The row shell.
    pub(super) a: usize,
    /// The column shell.
    pub(super) b: usize,
    /// The weight of the block of the overlap.
    pub(super) block: Vec<f64>,
    /// `dE/dse_a = dE/dse_b`.
    pub(super) dse: f64,
    /// `dE/dd` at fixed overlap and self-energies.
    pub(super) grad: [f64; 3],
}

/// The weights of the block of the shells `ab` with the constants `pair` and the self-energies
/// `se` (of the two shells).
pub(super) fn pair_weight(
    pair: &H0Pair,
    layout: &BasisLayout,
    coords: &[[f64; 3]],
    se: [f64; 2],
    h0_overlap: &Mat<f64>,
    p: &Mat<f64>,
    (a, b): (usize, usize),
) -> PairWeight {
    let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
    let s = block_of(h0_overlap, layout, a, b);
    // Both blocks of the symmetric H: E = sum (P_ab + P_ba^T) . H_ab.
    let mut g = Vec::with_capacity(s.len());
    for mu in sa.aos() {
        for nu in sb.aos() {
            g.push(p[(mu, nu)] + p[(nu, mu)]);
        }
    }
    let d = delta(coords, sa.atom, sb.atom);
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let u = [d[0] / r, d[1] / r, d[2] / r];
    let f = pair.prefactor(r, se[0], se[1]);
    let scaled = scaled_overlap_block(pair.la, pair.lb, u, pair.scales, &s);
    let x: f64 = g.iter().zip(&scaled).map(|(gi, si)| gi * si).sum();
    let pa = distance_polynomial(r, pair.rad_sum, pair.poly_a, SHPOLY[pair.la.min(3)]);
    let pb = distance_polynomial(r, pair.rad_sum, pair.poly_b, SHPOLY[pair.lb.min(3)]);
    // The map S -> sum_c k_c P_c S P'_c is self-adjoint (symmetric projectors).
    let block = scaled_overlap_block(pair.la, pair.lb, u, pair.scales, &g)
        .into_iter()
        .map(|v| f * v)
        .collect();
    let sd: Vec<Dual> = s.iter().map(|&v| Dual::constant(v)).collect();
    let grad = std::array::from_fn(|k| {
        let dd: [Dual; 3] = std::array::from_fn(|j| {
            if j == k {
                Dual::variable(d[j])
            } else {
                Dual::constant(d[j])
            }
        });
        let blk = pair.block(dd, Dual::constant(se[0]), Dual::constant(se[1]), &sd);
        g.iter().zip(&blk).map(|(gi, hi)| gi * hi.eps).sum()
    });
    PairWeight {
        a,
        b,
        block,
        dse: pair.k_ab * 0.5 * pa * pb * x,
        grad,
    }
}

/// The weights of the gradient of `Tr(H P)` (`p` symmetric; `dipole` the SCF-basis dipole
/// integrals of `one`). `dE/dR` = `positions` + [`super::integrals::contract_first`] with
/// these weights (and the chains of `q_eff`) + the g-xTB CN chain of `de_dcn`.
///
/// Test: with [`super::integrals::contract_first`] and the CN chains, against central
/// differences of `Tr(H(R) P)` at fixed `P` and EEQ-BC charges (1e-7 relative).
#[allow(clippy::too_many_arguments)]
pub fn one_electron_weights(
    params: &GxtbParams,
    layout: &BasisLayout,
    coords: &[[f64; 3]],
    cn: &[f64],
    one: &OneElectron,
    h0_overlap: &Mat<f64>,
    dipole: &[Mat<f64>; 3],
    p: &Mat<f64>,
) -> MoptResult<OneElectronWeights> {
    check_inputs(layout, coords, cn, h0_overlap, dipole)?;
    let (n, n_atoms) = (layout.n_ao(), layout.n_atoms());
    check("the density", p, n, n)?;
    let ncols = projector_columns(&one.projectors);
    check("the projector overlap", &one.projector_overlap, n, ncols)?;
    if one.self_energies.len() != layout.n_shells() || one.anisotropy_vectors.len() != n_atoms {
        return Err(MoptError::calc(
            "g-xTB H: the one-electron matrix does not belong to this layout",
        ));
    }
    let se = &one.self_energies;
    let shift = |shell: usize| {
        let s = &layout.shells[shell];
        params.h0_selfenergy_cn(layout.numbers[s.atom], s.local)
    };
    let mut h0w = Mat::zeros(n, n);
    let mut de_dcn = vec![0.0; n_atoms];
    let mut positions = vec![[0.0; 3]; n_atoms];
    for mu in 0..n {
        de_dcn[layout.ao_atom(mu)] -= p[(mu, mu)] * shift(layout.ao_shell[mu]);
    }
    let pairs = offsite_pairs(layout);
    for chunk in pairs.chunks(PAIR_CHUNK) {
        let parts: Vec<PairWeight> = chunk
            .par_iter()
            .map(|&(a, b)| {
                let pair = H0Pair::new(params, layout, a, b);
                pair_weight(&pair, layout, coords, [se[a], se[b]], h0_overlap, p, (a, b))
            })
            .collect();
        for part in parts {
            let (sa, sb) = (&layout.shells[part.a], &layout.shells[part.b]);
            let mut it = part.block.iter();
            for mu in sa.aos() {
                for nu in sb.aos() {
                    h0w[(mu, nu)] = it.next().copied().unwrap_or(0.0);
                }
            }
            de_dcn[sa.atom] -= part.dse * shift(part.a);
            de_dcn[sb.atom] -= part.dse * shift(part.b);
            for k in 0..3 {
                positions[sb.atom][k] += part.grad[k];
                positions[sa.atom][k] -= part.grad[k];
            }
        }
    }
    // Anisotropy: weights of the dipole integrals and dE/da_A.
    let a = &one.anisotropy_vectors;
    let c = |mu: usize, nu: usize| -0.5 * (p[(mu, nu)] + p[(nu, mu)]);
    let dip_w: [Mat<f64>; 3] =
        std::array::from_fn(|k| Mat::from_fn(n, n, |mu, nu| a[layout.ao_atom(mu)][k] * c(mu, nu)));
    let mut de_da = vec![[0.0; 3]; n_atoms];
    for mu in 0..n {
        let atom = layout.ao_atom(mu);
        for nu in 0..n {
            let cm = c(mu, nu);
            for (k, g) in de_da[atom].iter_mut().enumerate() {
                *g += cm * dipole[k][(mu, nu)];
            }
        }
    }
    for x in 0..n_atoms {
        for y in 0..n_atoms {
            if x == y {
                continue;
            }
            let (s, rbar) =
                anisotropy_pair_parameters(params, layout.numbers[x], layout.numbers[y]);
            let d = delta(coords, x, y);
            for j in 0..3 {
                let dd: [Dual; 3] = std::array::from_fn(|i| {
                    if i == j {
                        Dual::variable(d[i])
                    } else {
                        Dual::constant(d[i])
                    }
                });
                let v = anisotropy_pair(dd, s, rbar);
                let cj: f64 = (0..3).map(|k| de_da[x][k] * v[k].eps).sum();
                positions[y][j] += cj;
                positions[x][j] -= cj;
            }
        }
    }
    // ACP: dE/dS_pv = (P + P^T) S_pv diag(w).
    let w = column_weights(&one.projectors);
    let spv = &one.projector_overlap;
    let mut data = vec![0.0; n * ncols];
    data.par_chunks_mut(ncols.max(1))
        .enumerate()
        .for_each(|(mu, row)| {
            for (col, x) in row.iter_mut().enumerate() {
                let mut v = 0.0;
                for nu in 0..n {
                    v += (p[(mu, nu)] + p[(nu, mu)]) * spv[(nu, col)];
                }
                *x = v * w[col];
            }
        });
    let projector_overlap = Mat::from_fn(n, ncols, |i, j| data[i * ncols + j]);
    Ok(OneElectronWeights {
        h0_overlap: h0w,
        dipole: dip_w,
        projector_overlap,
        de_dcn,
        positions,
    })
}

// ---- tangents and second derivatives (the Hessian) ----

/// Local variables of [`one_electron_tangent`] and [`one_electron_hessian`] per atom:
/// position (x, y, z), g-xTB CN, `q_eff` of the SCF basis, `q_eff` of the H0 basis; atom `A`
/// has the variables `6A..6A + 6`. The Hessian chains them with the Jacobians of the CN and of
/// `q_eff` ([`super::geometry`]).
pub const ONE_ELECTRON_VARIABLES: usize = 6;
const VAR_CN: usize = 3;
const VAR_Q_SCF: usize = 4;
const VAR_Q_H0: usize = 5;

/// `d` with a unit derivative along component `c`.
fn seeded(d: [f64; 3], c: usize) -> [Dual; 3] {
    std::array::from_fn(|i| {
        if i == c {
            Dual::variable(d[i])
        } else {
            Dual::constant(d[i])
        }
    })
}

/// `J[k][j] = d a_k / d delta_j` of one anisotropy pair.
fn anisotropy_jacobian(d: [f64; 3], s: f64, rbar: f64) -> [[f64; 3]; 3] {
    let mut j = [[0.0; 3]; 3];
    for c in 0..3 {
        let v = anisotropy_pair(seeded(d, c), s, rbar);
        for k in 0..3 {
            j[k][c] = v[k].eps;
        }
    }
    j
}

/// `dE/da_A` of `E = Tr(Delta H_aniso P)` (`p` symmetric).
fn anisotropy_gradient(
    layout: &BasisLayout,
    p: &Mat<f64>,
    dipole: &[Mat<f64>; 3],
) -> Vec<[f64; 3]> {
    let n = layout.n_ao();
    let mut out = vec![[0.0; 3]; layout.n_atoms()];
    for mu in 0..n {
        let atom = layout.ao_atom(mu);
        for nu in 0..n {
            let cm = -0.5 * (p[(mu, nu)] + p[(nu, mu)]);
            for (k, g) in out[atom].iter_mut().enumerate() {
                *g += cm * dipole[k][(mu, nu)];
            }
        }
    }
    out
}

fn check_one(layout: &BasisLayout, one: &OneElectron) -> MoptResult<()> {
    let n = layout.n_ao();
    check(
        "the projector overlap",
        &one.projector_overlap,
        n,
        projector_columns(&one.projectors),
    )?;
    if one.self_energies.len() != layout.n_shells()
        || one.anisotropy_vectors.len() != layout.n_atoms()
    {
        return Err(MoptError::calc(
            "g-xTB H: the one-electron matrix does not belong to this layout",
        ));
    }
    Ok(())
}

/// The derivative `dH/du` of the whole one-electron matrix along local variable `variable`
/// ([`ONE_ELECTRON_VARIABLES`]) of atom `atom`, at fixed values of the other local variables
/// (`scf`, `h0`: the bases of `one`; `h0_overlap`, `dipole`: its integrals).
///
/// Test: against central differences of [`one_electron`] (1e-7 relative).
#[allow(clippy::too_many_arguments)]
pub fn one_electron_tangent(
    params: &GxtbParams,
    layout: &BasisLayout,
    coords: &[[f64; 3]],
    scf: &QvszpBasis,
    h0: &QvszpBasis,
    one: &OneElectron,
    h0_overlap: &Mat<f64>,
    dipole: &[Mat<f64>; 3],
    atom: usize,
    variable: usize,
) -> MoptResult<Mat<f64>> {
    let (n, n_atoms) = (layout.n_ao(), layout.n_atoms());
    if atom >= n_atoms || variable >= ONE_ELECTRON_VARIABLES {
        return Err(MoptError::calc(format!(
            "g-xTB H tangent: atom {atom} variable {variable} of {n_atoms} atoms"
        )));
    }
    check_one(layout, one)?;
    let cn_dummy = vec![0.0; n_atoms];
    check_inputs(layout, coords, &cn_dummy, h0_overlap, dipole)?;
    let shift = |shell: usize| {
        let s = &layout.shells[shell];
        params.h0_selfenergy_cn(layout.numbers[s.atom], s.local)
    };
    let local = match variable {
        0..=2 => Some(variable),
        VAR_Q_SCF => Some(3),
        VAR_Q_H0 => Some(4),
        _ => None,
    };
    let it = match local {
        Some(v) => Some(integrals::tangent(
            layout,
            scf,
            h0,
            &one.projectors,
            coords,
            atom,
            v,
        )?),
        None => None,
    };
    let mut dh = Mat::<f64>::zeros(n, n);
    if variable == VAR_CN {
        for mu in layout.atom_aos[atom].clone() {
            dh[(mu, mu)] = -shift(layout.ao_shell[mu]);
        }
    }
    let se = &one.self_energies;
    for (a, b) in offsite_pairs(layout) {
        let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
        if sa.atom != atom && sb.atom != atom {
            continue;
        }
        let pair = H0Pair::new(params, layout, a, b);
        let d = delta(coords, sa.atom, sb.atom);
        let dd: [Dual; 3] = std::array::from_fn(|k| Dual {
            re: d[k],
            eps: if variable == k {
                if sb.atom == atom {
                    1.0
                } else {
                    -1.0
                }
            } else {
                0.0
            },
        });
        let side = |s: usize, on: bool| Dual {
            re: se[s],
            eps: if variable == VAR_CN && on {
                -shift(s)
            } else {
                0.0
            },
        };
        let mut s = Vec::new();
        for mu in sa.aos() {
            for nu in sb.aos() {
                let eps = it.as_ref().map_or(0.0, |t| t.h0_overlap[(mu, nu)]);
                s.push(Dual {
                    re: h0_overlap[(mu, nu)],
                    eps,
                });
            }
        }
        let blk = pair.block(dd, side(a, sa.atom == atom), side(b, sb.atom == atom), &s);
        let mut vals = blk.iter();
        for mu in sa.aos() {
            for nu in sb.aos() {
                let v = vals.next().map_or(0.0, |x| x.eps);
                dh[(mu, nu)] = v;
                dh[(nu, mu)] = v;
            }
        }
    }
    // Anisotropy: d a_A along a position, and the dipole tangent.
    let mut da = vec![[0.0; 3]; n_atoms];
    if variable < 3 {
        for x in 0..n_atoms {
            for y in 0..n_atoms {
                if x == y || (x != atom && y != atom) {
                    continue;
                }
                let (s, rbar) =
                    anisotropy_pair_parameters(params, layout.numbers[x], layout.numbers[y]);
                let j = anisotropy_jacobian(delta(coords, x, y), s, rbar);
                let sign = if y == atom { 1.0 } else { -1.0 };
                for k in 0..3 {
                    da[x][k] += sign * j[k][variable];
                }
            }
        }
    }
    let a = &one.anisotropy_vectors;
    let dt = |mu: usize, nu: usize| {
        let at = layout.ao_atom(mu);
        let mut v = 0.0;
        for k in 0..3 {
            v += da[at][k] * dipole[k][(mu, nu)];
            if let Some(t) = &it {
                v += a[at][k] * t.dipole[k][(mu, nu)];
            }
        }
        v
    };
    let w = column_weights(&one.projectors);
    let spv = &one.projector_overlap;
    let rest = symmetric_from(n, |mu, nu| {
        let mut v = -0.5 * (dt(mu, nu) + dt(nu, mu));
        if let Some(t) = &it {
            let ds = &t.projector_overlap;
            v += w
                .iter()
                .enumerate()
                .map(|(c, wc)| wc * (ds[(mu, c)] * spv[(nu, c)] + spv[(mu, c)] * ds[(nu, c)]))
                .sum::<f64>();
        }
        v
    });
    Ok(Mat::from_fn(n, n, |i, j| dh[(i, j)] + rest[(i, j)]))
}

/// Each local variable of a pair as `(global variable, sign)` terms, added into `out` with
/// the local symmetric matrix `h`.
fn scatter(out: &mut Mat<f64>, map: &[Vec<(usize, f64)>], h: &[Vec<f64>]) {
    for (k, mk) in map.iter().enumerate() {
        for (l, ml) in map.iter().enumerate() {
            let v = h[k][l];
            if v == 0.0 {
                continue;
            }
            for &(g1, s1) in mk {
                for &(g2, s2) in ml {
                    out[(g1, g2)] += s1 * s2 * v;
                }
            }
        }
    }
}

/// The local second derivatives of `<G, H_ab>` of one off-site H0 block over
/// `(d_x, d_y, d_z, CN_A, CN_B, q0_A, q0_B)` (hyper-dual passes; the overlap's own jet
/// included).
fn h0_pair_hessian(
    pair: &H0Pair,
    d: [f64; 3],
    se: (f64, f64),
    shifts: (f64, f64),
    jet: &integrals::PairJet,
    g: &[f64],
) -> Vec<Vec<f64>> {
    // The jet variable of each local variable: d -> 0..3, CN -> none, q0_A -> 3, q0_B -> 4.
    let jv = [Some(0), Some(1), Some(2), None, None, Some(3), Some(4)];
    let mut h = vec![vec![0.0; 7]; 7];
    for v1 in 0..7 {
        for v2 in v1..7 {
            let unit = |v: usize, i: usize| if v == i { 1.0 } else { 0.0 };
            let dd: [HyperDual; 3] = std::array::from_fn(|k| HyperDual {
                f0: d[k],
                f1: unit(v1, k),
                f2: unit(v2, k),
                f12: 0.0,
            });
            let se_a = HyperDual {
                f0: se.0,
                f1: -shifts.0 * unit(v1, 3),
                f2: -shifts.0 * unit(v2, 3),
                f12: 0.0,
            };
            let se_b = HyperDual {
                f0: se.1,
                f1: -shifts.1 * unit(v1, 4),
                f2: -shifts.1 * unit(v2, 4),
                f12: 0.0,
            };
            let s: Vec<HyperDual> = (0..jet.value.len())
                .map(|i| HyperDual {
                    f0: jet.value[i],
                    f1: jv[v1].map_or(0.0, |u| jet.first[u][i]),
                    f2: jv[v2].map_or(0.0, |u| jet.first[u][i]),
                    f12: match (jv[v1], jv[v2]) {
                        (Some(u), Some(w)) => jet.second[u][w][i],
                        _ => 0.0,
                    },
                })
                .collect();
            let blk = pair.block(dd, se_a, se_b, &s);
            let e: f64 = g.iter().zip(&blk).map(|(gi, x)| gi * x.f12).sum();
            h[v1][v2] = e;
            h[v2][v1] = e;
        }
    }
    h
}

/// The explicit second derivatives of `E = Tr(H P)` at fixed (symmetric) `P`: the
/// `6N x 6N` matrix over the local variables ([`ONE_ELECTRON_VARIABLES`]) of every atom,
/// all terms included (H0 with its overlap, distance polynomials, diatomic frame and
/// self-energies; the anisotropy vectors and the dipole integrals; the projector overlaps).
/// The first derivatives over the same variables are [`one_electron_weights`] with
/// [`super::integrals::contract_first`].
///
/// Memory: `(6N)^2` plus, for the anisotropy, `3N x 6N`.
///
/// Test: against central differences of those first derivatives (1e-6 relative).
#[allow(clippy::too_many_arguments)]
pub fn one_electron_hessian(
    params: &GxtbParams,
    layout: &BasisLayout,
    coords: &[[f64; 3]],
    cn: &[f64],
    scf: &QvszpBasis,
    h0: &QvszpBasis,
    one: &OneElectron,
    h0_overlap: &Mat<f64>,
    dipole: &[Mat<f64>; 3],
    p: &Mat<f64>,
) -> MoptResult<Mat<f64>> {
    const NV: usize = ONE_ELECTRON_VARIABLES;
    let w = one_electron_weights(params, layout, coords, cn, one, h0_overlap, dipole, p)?;
    let (n, n_atoms) = (layout.n_ao(), layout.n_atoms());
    let nv = NV * n_atoms;
    let mut out = Mat::<f64>::zeros(nv, nv);
    let shift = |shell: usize| {
        let s = &layout.shells[shell];
        params.h0_selfenergy_cn(layout.numbers[s.atom], s.local)
    };
    // (1) The second derivatives of the dipole integrals (anisotropy) and of S_pv (ACP) with
    // their first-derivative weights.
    let mut iw = integrals::IntegralWeights::zeros(n, w.projector_overlap.ncols());
    iw.dipole = w.dipole.clone();
    iw.projector_overlap = w.projector_overlap.clone();
    let second = integrals::contract_second(layout, scf, h0, &one.projectors, coords, &iw)?;
    let to_local = [0, 1, 2, VAR_Q_SCF, VAR_Q_H0];
    let lv = integrals::LOCAL_VARIABLES;
    for x in 0..n_atoms {
        for (u, &lu) in to_local.iter().enumerate() {
            for y in 0..n_atoms {
                for (v, &lw) in to_local.iter().enumerate() {
                    out[(NV * x + lu, NV * y + lw)] += second[(lv * x + u, lv * y + v)];
                }
            }
        }
    }
    // (2) H0 blocks: everything (overlap jets of order 2 in hyper-dual passes).
    let se = &one.self_energies;
    let pairs = offsite_pairs(layout);
    for chunk in pairs.chunks(PAIR_CHUNK) {
        let jets = integrals::shell_pair_jets(
            layout,
            h0,
            coords,
            chunk,
            integrals::PairOperators::Overlap,
            2,
        )?;
        let parts: Vec<Vec<Vec<f64>>> = chunk
            .par_iter()
            .zip(&jets)
            .map(|(&(a, b), jet)| {
                let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
                let mut g = Vec::new();
                for mu in sa.aos() {
                    for nu in sb.aos() {
                        g.push(p[(mu, nu)] + p[(nu, mu)]);
                    }
                }
                h0_pair_hessian(
                    &H0Pair::new(params, layout, a, b),
                    delta(coords, sa.atom, sb.atom),
                    (se[a], se[b]),
                    (shift(a), shift(b)),
                    jet,
                    &g,
                )
            })
            .collect();
        for (&(a, b), h) in chunk.iter().zip(parts) {
            let (ka, kb) = (layout.shells[a].atom, layout.shells[b].atom);
            let mut map: Vec<Vec<(usize, f64)>> = (0..3)
                .map(|k| vec![(NV * kb + k, 1.0), (NV * ka + k, -1.0)])
                .collect();
            map.push(vec![(NV * ka + VAR_CN, 1.0)]);
            map.push(vec![(NV * kb + VAR_CN, 1.0)]);
            map.push(vec![(NV * ka + VAR_Q_H0, 1.0)]);
            map.push(vec![(NV * kb + VAR_Q_H0, 1.0)]);
            scatter(&mut out, &map, &h);
        }
    }
    // (3) Anisotropy: a'' . g and the cross terms a' g'.
    let g = anisotropy_gradient(layout, p, dipole);
    // da_A,k / dR (positions only, 3N) per atom.
    let mut ja = vec![vec![[0.0; 3]; 3 * n_atoms]; n_atoms];
    for x in 0..n_atoms {
        for y in 0..n_atoms {
            if x == y {
                continue;
            }
            let (s, rbar) =
                anisotropy_pair_parameters(params, layout.numbers[x], layout.numbers[y]);
            let d = delta(coords, x, y);
            let j = anisotropy_jacobian(d, s, rbar);
            for c in 0..3 {
                for k in 0..3 {
                    ja[x][3 * y + c][k] += j[k][c];
                    ja[x][3 * x + c][k] -= j[k][c];
                }
            }
            let mut h = vec![vec![0.0; 3]; 3];
            for c1 in 0..3 {
                for c2 in c1..3 {
                    let dd: [HyperDual; 3] = std::array::from_fn(|i| HyperDual {
                        f0: d[i],
                        f1: if i == c1 { 1.0 } else { 0.0 },
                        f2: if i == c2 { 1.0 } else { 0.0 },
                        f12: 0.0,
                    });
                    let v = anisotropy_pair(dd, s, rbar);
                    let e: f64 = (0..3).map(|k| g[x][k] * v[k].f12).sum();
                    h[c1][c2] = e;
                    h[c2][c1] = e;
                }
            }
            let map: Vec<Vec<(usize, f64)>> = (0..3)
                .map(|k| vec![(NV * y + k, 1.0), (NV * x + k, -1.0)])
                .collect();
            scatter(&mut out, &map, &h);
        }
    }
    // dg_A,k / du over all local variables, from the first derivatives of the dipoles.
    let mut dg = vec![vec![[0.0; 3]; nv]; n_atoms];
    let ns = layout.n_shells();
    let ordered: Vec<(usize, usize)> = (0..ns).flat_map(|i| (0..ns).map(move |j| (i, j))).collect();
    for chunk in ordered.chunks(PAIR_CHUNK) {
        let jets = integrals::shell_pair_jets(
            layout,
            scf,
            coords,
            chunk,
            integrals::PairOperators::Moments,
            1,
        )?;
        for (&(a, b), jet) in chunk.iter().zip(&jets) {
            let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
            let (na, nb) = (aos_of(sa.l), aos_of(sb.l));
            let size = na * nb;
            let mut c = Vec::with_capacity(size);
            for mu in sa.aos() {
                for nu in sb.aos() {
                    c.push(-0.5 * (p[(mu, nu)] + p[(nu, mu)]));
                }
            }
            for k in 0..3 {
                let op = (1 + k) * size;
                let dot = |u: usize| -> f64 {
                    c.iter()
                        .zip(&jet.first[u][op..op + size])
                        .map(|(x, y)| x * y)
                        .sum()
                };
                if sa.atom != sb.atom {
                    for l in 0..3 {
                        let v = dot(l);
                        dg[sa.atom][NV * sb.atom + l][k] += v;
                        dg[sa.atom][NV * sa.atom + l][k] -= v;
                    }
                }
                dg[sa.atom][NV * sa.atom + VAR_Q_SCF][k] += dot(3);
                dg[sa.atom][NV * sb.atom + VAR_Q_SCF][k] += dot(4);
            }
        }
    }
    for x in 0..n_atoms {
        for (pos, jx) in ja[x].iter().enumerate() {
            let row = NV * (pos / 3) + pos % 3;
            for (col, gx) in dg[x].iter().enumerate() {
                let v: f64 = (0..3).map(|k| jx[k] * gx[k]).sum();
                if v != 0.0 {
                    out[(row, col)] += v;
                    out[(col, row)] += v;
                }
            }
        }
    }
    // (4) ACP: 2 sum_c w_c (ds_c/du)^T P (ds_c/dv).
    let shells = &layout.shells;
    for (pi, proj) in one.projectors.iter().enumerate() {
        let jobs: Vec<(usize, usize)> = (0..ns).map(|j| (pi, j)).collect();
        let jets = integrals::projector_pair_jets(layout, scf, &one.projectors, coords, &jobs, 1)?;
        let np = aos_of(proj.l);
        let parts: Vec<Vec<f64>> = (0..np)
            .into_par_iter()
            .map(|m| {
                // v[mu][s]: d S_mu,c / d (R_B(mu) x, y, z, q_B(mu)).
                let mut v = vec![[0.0; 4]; n];
                for (j, jet) in jets.iter().enumerate() {
                    let nb = aos_of(shells[j].l);
                    for (mb, mu) in shells[j].aos().enumerate() {
                        for s in 0..4 {
                            v[mu][s] = jet.first[if s < 3 { s } else { 4 }][m * nb + mb];
                        }
                    }
                }
                // x[(B, B')][s][t] = sum_{mu in B, nu in B'} v[mu][s] P v[nu][t].
                let mut x = vec![0.0; n_atoms * n_atoms * 16];
                let mut t = vec![[0.0; 4]; n];
                for bp in 0..n_atoms {
                    for (mu, tm) in t.iter_mut().enumerate() {
                        *tm = [0.0; 4];
                        for nu in layout.atom_aos[bp].clone() {
                            for q in 0..4 {
                                tm[q] += p[(mu, nu)] * v[nu][q];
                            }
                        }
                    }
                    for b in 0..n_atoms {
                        let at = (b * n_atoms + bp) * 16;
                        for mu in layout.atom_aos[b].clone() {
                            for s in 0..4 {
                                for q in 0..4 {
                                    x[at + 4 * s + q] += v[mu][s] * t[mu][q];
                                }
                            }
                        }
                    }
                }
                x
            })
            .collect();
        let pa = proj.atom;
        let var_map = |b: usize| -> Vec<Vec<(usize, f64)>> {
            let mut m: Vec<Vec<(usize, f64)>> = (0..3)
                .map(|k| {
                    if b == pa {
                        Vec::new()
                    } else {
                        vec![(NV * b + k, 1.0), (NV * pa + k, -1.0)]
                    }
                })
                .collect();
            m.push(vec![(NV * b + VAR_Q_SCF, 1.0)]);
            m
        };
        for x in parts {
            for b in 0..n_atoms {
                let mb = var_map(b);
                for bp in 0..n_atoms {
                    let mbp = var_map(bp);
                    let at = (b * n_atoms + bp) * 16;
                    for s in 0..4 {
                        for q in 0..4 {
                            let v = 2.0 * proj.weight * x[at + 4 * s + q];
                            if v == 0.0 {
                                continue;
                            }
                            for &(g1, s1) in &mb[s] {
                                for &(g2, s2) in &mbp[q] {
                                    out[(g1, g2)] += s1 * s2 * v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for i in 0..nv {
        for j in 0..i {
            let v = 0.5 * (out[(i, j)] + out[(j, i)]);
            out[(i, j)] = v;
            out[(j, i)] = v;
        }
    }
    Ok(out)
}

/// The ACP projectors of the structure, in atom order (`first` counts the columns of
/// `S_pv`).
pub fn projectors(params: &GxtbParams, numbers: &[u8]) -> Vec<Projector> {
    let mut out = Vec::new();
    let mut first = 0;
    for (atom, &z) in numbers.iter().enumerate() {
        for k in 0..params.acp_count(z) {
            let l = params.acp_l(z, k);
            out.push(Projector {
                atom,
                l,
                exponent: params.acp_exponent(z, k),
                weight: params.acp_level(z, k),
                first,
            });
            first += 2 * l + 1;
        }
    }
    out
}

/// The local variables of [`OneElectronSlopes::h0`]: `d = R_B - R_A` (x, y, z), the g-xTB CN
/// of the row's and of the column's atom, the H0 `q_eff` of the row's and of the column's
/// atom.
pub const H0_SLOPES: usize = 7;

/// The first derivatives of the one-electron matrix over its local variables, kept as
/// matrices: the tangent along any displacement and its adjoint (the contraction with a
/// density) are then elementwise sums ([`super::tangent`]).
#[derive(Debug, Clone)]
pub struct OneElectronSlopes {
    /// `dH0_mu,nu` per local variable ([`H0_SLOPES`]) of the blocks of different atoms (row
    /// atom `A`, column atom `B`; both triangles).
    pub h0: [Mat<f64>; H0_SLOPES],
    /// `dH0_mu,mu / dCN_A` per AO.
    pub shift: Vec<f64>,
    /// `(x, y, J)`: `J[k][c] = d a_x,k / d delta_c`, `delta = R_y - R_x`, of the anisotropy
    /// vectors.
    pub anisotropy: Vec<(usize, usize, [[f64; 3]; 3])>,
    /// The ACP weight of every projector column.
    pub column_weights: Vec<f64>,
}

/// The [`OneElectronSlopes`] of `one` (bases and integrals as in [`one_electron_tangent`]).
///
/// Test: through [`super::tangent`], against central differences of [`one_electron`].
pub fn one_electron_slopes(
    params: &GxtbParams,
    layout: &BasisLayout,
    coords: &[[f64; 3]],
    h0: &QvszpBasis,
    one: &OneElectron,
) -> MoptResult<OneElectronSlopes> {
    check_one(layout, one)?;
    let (n, n_atoms) = (layout.n_ao(), layout.n_atoms());
    let shift_of = |shell: usize| {
        let s = &layout.shells[shell];
        params.h0_selfenergy_cn(layout.numbers[s.atom], s.local)
    };
    let se = &one.self_energies;
    let mut out: [Mat<f64>; H0_SLOPES] = std::array::from_fn(|_| Mat::zeros(n, n));
    let pairs = offsite_pairs(layout);
    for chunk in pairs.chunks(PAIR_CHUNK) {
        let jets = integrals::shell_pair_jets(
            layout,
            h0,
            coords,
            chunk,
            integrals::PairOperators::Overlap,
            1,
        )?;
        let blocks: Vec<Vec<Vec<f64>>> = chunk
            .par_iter()
            .zip(&jets)
            .map(|(&(a, b), jet)| {
                let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
                let pair = H0Pair::new(params, layout, a, b);
                let d = delta(coords, sa.atom, sb.atom);
                // The jet variable of each local variable.
                let jv = [Some(0), Some(1), Some(2), None, None, Some(3), Some(4)];
                (0..H0_SLOPES)
                    .map(|v| {
                        let dd = std::array::from_fn(|k| Dual {
                            re: d[k],
                            eps: if v == k { 1.0 } else { 0.0 },
                        });
                        let se_a = Dual {
                            re: se[a],
                            eps: if v == 3 { -shift_of(a) } else { 0.0 },
                        };
                        let se_b = Dual {
                            re: se[b],
                            eps: if v == 4 { -shift_of(b) } else { 0.0 },
                        };
                        let s: Vec<Dual> = (0..jet.value.len())
                            .map(|i| Dual {
                                re: jet.value[i],
                                eps: jv[v].map_or(0.0, |u| jet.first[u][i]),
                            })
                            .collect();
                        pair.block(dd, se_a, se_b, &s)
                            .into_iter()
                            .map(|x| x.eps)
                            .collect()
                    })
                    .collect()
            })
            .collect();
        for (&(a, b), blk) in chunk.iter().zip(blocks) {
            let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
            // The transposed block has d -> -d and the roles of the atoms exchanged.
            let partner = [0, 1, 2, 4, 3, 6, 5];
            for (v, values) in blk.iter().enumerate() {
                let sign = if v < 3 { -1.0 } else { 1.0 };
                let mut it = values.iter();
                for mu in sa.aos() {
                    for nu in sb.aos() {
                        let x = it.next().copied().unwrap_or(0.0);
                        out[v][(mu, nu)] = x;
                        out[partner[v]][(nu, mu)] = sign * x;
                    }
                }
            }
        }
    }
    let mut anisotropy = Vec::new();
    for x in 0..n_atoms {
        for y in 0..n_atoms {
            if x != y {
                let (s, rbar) =
                    anisotropy_pair_parameters(params, layout.numbers[x], layout.numbers[y]);
                anisotropy.push((x, y, anisotropy_jacobian(delta(coords, x, y), s, rbar)));
            }
        }
    }
    Ok(OneElectronSlopes {
        h0: out,
        shift: layout.ao_shell.iter().map(|&s| -shift_of(s)).collect(),
        anisotropy,
        column_weights: column_weights(&one.projectors),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::needless_range_loop)]
mod tests {
    use super::super::basis::QvszpBasis;
    use super::super::cn::{coordination_numbers, with_jacobian, CnKind};
    use super::super::integrals::tests::{
        asymmetry, at_qeff, bases_at, cases, dot, max_abs_diff, params, reference, Setup,
    };
    use super::super::integrals::{
        contract_first, multipole_integrals, overlap, projector_overlap, IntegralWeights,
    };
    use super::*;
    use crate::core_infra::json::JsonValue;

    struct Built {
        one: OneElectron,
        s0: Mat<f64>,
        dipole: [Mat<f64>; 3],
        cn: Vec<f64>,
        scf: QvszpBasis,
        h0: QvszpBasis,
    }

    fn build_at(s: &Setup, coords: &[[f64; 3]]) -> Built {
        let p = params();
        let (scf, h0) = bases_at(&s.layout, &s.charges, coords);
        let ints = multipole_integrals(&s.layout, &scf, coords).unwrap();
        let s0 = overlap(&s.layout, &h0, coords).unwrap();
        let spv = projector_overlap(&s.layout, &scf, &s.projectors, coords).unwrap();
        let cn = coordination_numbers(CnKind::Gxtb, p, &s.numbers, coords).unwrap();
        let one = one_electron(
            p,
            &s.layout,
            coords,
            &cn,
            &s0,
            &ints.dipole,
            spv,
            s.projectors.clone(),
        )
        .unwrap();
        Built {
            one,
            s0,
            dipole: ints.dipole,
            cn,
            scf,
            h0,
        }
    }

    #[test]
    fn the_channel_projectors_resolve_the_identity() {
        let raw: [f64; 3] = [0.3, -0.7, 0.45];
        let norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
        let u: [f64; 3] = std::array::from_fn(|k| raw[k] / norm);
        for l in 0..=2 {
            let p = channel_projectors(l, u);
            let n = aos_of(l);
            for c in 0..3 {
                let trace: f64 = (0..n).map(|m| p[c][m][m]).sum();
                let expected = if c > l {
                    0.0
                } else if c == 0 {
                    1.0
                } else {
                    2.0
                };
                assert!((trace - expected).abs() < 1e-14, "{l} {c} {trace}");
                for c2 in 0..3 {
                    for m in 0..n {
                        for k in 0..n {
                            let pp: f64 = (0..n).map(|q| p[c][m][q] * p[c2][q][k]).sum();
                            let e = if c == c2 { p[c][m][k] } else { 0.0 };
                            assert!((pp - e).abs() < 1e-14, "{l} {c} {c2}");
                        }
                    }
                }
            }
            for m in 0..n {
                for k in 0..n {
                    let sum: f64 = (0..3).map(|c| p[c][m][k]).sum();
                    assert!((sum - if m == k { 1.0 } else { 0.0 }).abs() < 1e-14);
                }
            }
        }
        // Along z, sigma is m = 0 (p_z, d_z2).
        let pz = channel_projectors(1, [0.0, 0.0, 1.0]);
        assert!((pz[0][1][1] - 1.0).abs() < 1e-15);
        let dz = channel_projectors(2, [0.0, 0.0, 1.0]);
        assert!((dz[0][2][2] - 1.0).abs() < 1e-15 && (dz[2][4][4] - 1.0).abs() < 1e-15);
    }

    /// H0 against gxtb-rs's core Hamiltonian, `H0 + Delta H_aniso` against
    /// its dumped `h_core` (12 decimals) and `H_ACP` against its dumped ACP Fock term (10
    /// decimals, entries below 1e-10 not printed) for all nine molecules; the energies of its
    /// own run for information (its last-cycle density is not exactly the reported one).
    #[test]
    fn h0_is_that_of_gxtb_rs() {
        for s in cases(&[]) {
            let b = build_at(&s, &s.coords);
            let dev = max_abs_diff(&b.one.h0, &reference(&s, "core_hamiltonian"));
            assert!(asymmetry(&b.one.h0) <= 1e-13 && asymmetry(&b.one.total) <= 1e-13);
            let n = s.layout.n_ao();
            let core = Mat::from_fn(n, n, |i, j| b.one.h0[(i, j)] + b.one.anisotropy[(i, j)]);
            let daniso = max_abs_diff(&core, &reference(&s, "core_hamiltonian_anisotropic"));
            let dacpm = max_abs_diff(&b.one.acp, &reference(&s, "acp_hamiltonian"));
            eprintln!("gate {}: H0+aniso {daniso:.2e} H_ACP {dacpm:.2e}", s.name);
            assert!(daniso <= 1e-11, "{}: H0 + aniso {daniso:e}", s.name);
            assert!(dacpm <= 1.5e-10, "{}: ACP {dacpm:e}", s.name);
            let p = reference(&s, "energy_density");
            let breakdown = s
                .case
                .get("matrices")
                .and_then(|m| m.get("energy_breakdown"))
                .unwrap();
            let e = |k: &str| breakdown.get(k).and_then(JsonValue::as_f64).unwrap();
            let eht = dot(&p, &b.one.h0) + dot(&p, &b.one.anisotropy);
            let acp = dot(&p, &b.one.acp);
            let (deht, dacp) = ((eht - e("eht_h0")).abs(), (acp - e("acp")).abs());
            eprintln!(
                "gate {}: H0 {dev:.2e} Tr(P(H0+aniso)) {deht:.2e} Tr(P H_ACP) {dacp:.2e} \
                 (aniso {:.3e} Eh)",
                s.name,
                dot(&p, &b.one.anisotropy)
            );
            assert!(dev <= 1e-8, "{}: H0 {dev:e}", s.name);
            // No tolerance on the energies: the orbitals `single_point` reports are not exactly
            // the density its energies were evaluated at (up to 2e-5 Eh for CeF4, 1e-16 for
            // H2); the matrices above are the gate.
            assert!(deht.is_finite() && dacp.is_finite());
        }
    }

    /// The state displaced along local variable `v` of atom `a` (the other local variables
    /// fixed): coordinates, SCF basis, H0 basis, g-xTB CN.
    fn displaced(
        s: &Setup,
        b: &Built,
        a: usize,
        v: usize,
        h: f64,
    ) -> (Vec<[f64; 3]>, QvszpBasis, QvszpBasis, Vec<f64>) {
        let (mut coords, mut scf, mut h0, mut cn) =
            (s.coords.clone(), b.scf.clone(), b.h0.clone(), b.cn.clone());
        match v {
            0..=2 => coords[a][v] += h,
            3 => cn[a] += h,
            4 => {
                let mut q = b.scf.q_eff.clone();
                q[a] += h;
                scf = at_qeff(&s.layout, &b.scf, &q);
            }
            _ => {
                let mut q = b.h0.q_eff.clone();
                q[a] += h;
                h0 = at_qeff(&s.layout, &b.h0, &q);
            }
        }
        (coords, scf, h0, cn)
    }

    fn assemble(
        s: &Setup,
        coords: &[[f64; 3]],
        scf: &QvszpBasis,
        h0: &QvszpBasis,
        cn: &[f64],
    ) -> (OneElectron, Mat<f64>, [Mat<f64>; 3]) {
        let ints = multipole_integrals(&s.layout, scf, coords).unwrap();
        let s0 = overlap(&s.layout, h0, coords).unwrap();
        let spv = projector_overlap(&s.layout, scf, &s.projectors, coords).unwrap();
        let one = one_electron(
            params(),
            &s.layout,
            coords,
            cn,
            &s0,
            &ints.dipole,
            spv,
            s.projectors.clone(),
        )
        .unwrap();
        (one, s0, ints.dipole)
    }

    /// `dE/du` of `Tr(H P)` over the local variables (x, y, z, CN, q_eff, q_eff_h0).
    fn local_gradient(
        s: &Setup,
        state: &(Vec<[f64; 3]>, QvszpBasis, QvszpBasis, Vec<f64>),
        p: &Mat<f64>,
    ) -> Vec<f64> {
        let (coords, scf, h0, cn) = state;
        let (one, s0, dipole) = assemble(s, coords, scf, h0, cn);
        let w =
            one_electron_weights(params(), &s.layout, coords, cn, &one, &s0, &dipole, p).unwrap();
        let n = s.layout.n_ao();
        let mut iw = IntegralWeights::zeros(n, w.projector_overlap.ncols());
        iw.dipole = w.dipole.clone();
        iw.h0_overlap = w.h0_overlap.clone();
        iw.projector_overlap = w.projector_overlap.clone();
        let g = contract_first(&s.layout, scf, h0, &s.projectors, coords, &iw).unwrap();
        let mut out = Vec::new();
        for a in 0..s.numbers.len() {
            for k in 0..3 {
                out.push(w.positions[a][k] + g.positions[a][k]);
            }
            out.push(w.de_dcn[a]);
            out.push(g.q_eff[a]);
            out.push(g.q_eff_h0[a]);
        }
        out
    }

    #[test]
    fn the_tangents_and_second_derivatives_of_tr_hp_match_differences() {
        let pr = params();
        let h = 1e-4;
        for s in cases(&["H2O", "PH3", "Ni(CO)4", "CeF4"]) {
            let p = reference(&s, "density");
            let b = build_at(&s, &s.coords);
            let hess = one_electron_hessian(
                pr, &s.layout, &s.coords, &b.cn, &b.scf, &b.h0, &b.one, &b.s0, &b.dipole, &p,
            )
            .unwrap();
            assert!(asymmetry(&hess) == 0.0);
            let nv = hess.nrows();
            let mut scale = 1.0_f64;
            for i in 0..nv {
                for j in 0..nv {
                    scale = scale.max(hess[(i, j)].abs());
                }
            }
            let (mut worst_h, mut worst_t) = (0.0_f64, 0.0_f64);
            for a in 0..s.numbers.len() {
                for v in 0..ONE_ELECTRON_VARIABLES {
                    let (sp, sm) = (displaced(&s, &b, a, v, h), displaced(&s, &b, a, v, -h));
                    let (gp, gm) = (local_gradient(&s, &sp, &p), local_gradient(&s, &sm, &p));
                    let col = ONE_ELECTRON_VARIABLES * a + v;
                    for row in 0..nv {
                        let fd = (gp[row] - gm[row]) / (2.0 * h);
                        worst_h = worst_h.max((fd - hess[(row, col)]).abs() / scale);
                    }
                    let t = one_electron_tangent(
                        pr, &s.layout, &s.coords, &b.scf, &b.h0, &b.one, &b.s0, &b.dipole, a, v,
                    )
                    .unwrap();
                    let (hp, hm) = (
                        assemble(&s, &sp.0, &sp.1, &sp.2, &sp.3).0.total,
                        assemble(&s, &sm.0, &sm.1, &sm.2, &sm.3).0.total,
                    );
                    let n = hp.nrows();
                    let fd = Mat::from_fn(n, n, |i, j| (hp[(i, j)] - hm[(i, j)]) / (2.0 * h));
                    worst_t = worst_t.max(max_abs_diff(&fd, &t));
                }
            }
            eprintln!(
                "one-electron {}: tangents {worst_t:.2e} second derivatives {worst_h:.2e}",
                s.name
            );
            assert!(worst_t <= 1e-7, "{}: tangent {worst_t:e}", s.name);
            assert!(
                worst_h <= 1e-6,
                "{}: second derivatives {worst_h:e}",
                s.name
            );
        }
    }

    #[test]
    fn the_weights_give_the_gradient_of_tr_hp() {
        let pr = params();
        let h = 1e-4;
        for s in cases(&["H2O", "PH3", "Ni(CO)4", "CeF4"]) {
            let p = reference(&s, "density");
            let b = build_at(&s, &s.coords);
            let w = one_electron_weights(
                pr, &s.layout, &s.coords, &b.cn, &b.one, &b.s0, &b.dipole, &p,
            )
            .unwrap();
            let n = s.layout.n_ao();
            let mut iw = IntegralWeights::zeros(n, w.projector_overlap.ncols());
            iw.dipole = w.dipole.clone();
            iw.h0_overlap = w.h0_overlap.clone();
            iw.projector_overlap = w.projector_overlap.clone();
            let g =
                contract_first(&s.layout, &b.scf, &b.h0, &s.projectors, &s.coords, &iw).unwrap();
            let mut grad = w.positions.clone();
            for (x, y) in grad.iter_mut().zip(&g.positions) {
                for k in 0..3 {
                    x[k] += y[k];
                }
            }
            let (_, jac) = with_jacobian(CnKind::Gxtb, pr, &s.numbers, &s.coords).unwrap();
            jac.contract(&w.de_dcn, &mut grad);
            let de_dcnb: Vec<f64> = (0..s.numbers.len())
                .map(|a| g.q_eff[a] * b.scf.dqeff_dcn[a] + g.q_eff_h0[a] * b.h0.dqeff_dcn[a])
                .collect();
            let (_, jacb) = with_jacobian(CnKind::Basis, pr, &s.numbers, &s.coords).unwrap();
            jacb.contract(&de_dcnb, &mut grad);
            let scale = grad.iter().flatten().fold(1.0_f64, |m, x| m.max(x.abs()));
            let mut worst = 0.0_f64;
            for a in 0..s.numbers.len() {
                for k in 0..3 {
                    let e = |sign: f64| {
                        let mut c = s.coords.clone();
                        c[a][k] += sign * h;
                        dot(&p, &build_at(&s, &c).one.total)
                    };
                    let fd = (e(1.0) - e(-1.0)) / (2.0 * h);
                    worst = worst.max((fd - grad[a][k]).abs() / scale);
                }
            }
            eprintln!("dTr(HP)/dR {}: {worst:.2e}", s.name);
            assert!(worst <= 1e-7, "{}: {worst:e}", s.name);
        }
    }
}
