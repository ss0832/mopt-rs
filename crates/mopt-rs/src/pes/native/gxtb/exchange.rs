//! The exchange terms of g-xTB 2.0.1: Mulliken-approximated range-separated exchange (MFX),
//! the bond-order correction and the charge-dependent onsite exchange (spec §4.13, §4.13.1,
//! §4.14), as gxtb-rs 0.5.2 evaluates them: one "unified" staged operator
//! (`formula/fock/kfock.rs` `kfock_stage_with_metrics`, `kfock_unified_parts`; kernels in
//! `integrals/charge_kernels.rs` `build_mfx_gamma_into`, `build_bocorr_kernel_into`,
//! `formula/fock/mod.rs` `mfx_offsite_gamma`, `formula/fock/ofx_bocorr.rs` `gbocorr_kernel`,
//! the charge dependence in `build_dynamic_ofx_lambda`). The metric is the overlap (gxtb-rs
//! shifts its diagonal by 1e-8, [`super::density::OVERLAP_SHIFT`]).
//!
//! **The operator.** For a real AO matrix `X` let `M = S X`, `N = X S`, `D = S X S` and
//! `H0[Y] = G o Y + H_lambda[Y]`, `H1[Y] = H0[Y] - 4 K o Y` (off-atom blocks only), with
//! `G` the MFX shell-pair kernel expanded to AOs, `K` the bond-order atom-pair kernel and the
//! onsite operator (AOs `u`, `v` of one atom, shells `a`, `b`, `f_a = l_a (l_a + 1)/2`):
//! `H_lambda[Y]_uv = RI_a [(f_a + 2) Y_vu - 2 Y_uv]` for `u != v` of one shell,
//! `1/2 lambda_ab Y_vu` otherwise, plus on the diagonal `-2 RI_a Y_uu + 1/2 sum_{w in A}
//! lambda_{a,s(w)} Y_ww`. gxtb-rs's stage is `L[X] = H0[D/2] + H1[M] S + 1/2 S H0[X] S`, and
//! the closed-shell energy
//!
//! `E[X] = -1/8 <X, L[X]> = -1/8 (<H0[X], S X S> + <X S, H1[S X]>)`
//!
//! (`<A, B> = sum A_uv B_uv`; `H0`, `H1` are self-adjoint), with the exact gradient
//! `dE/dX = -1/8 (H0[D] + H1[M] S + S H1[N] + S H0[X] S)` (for symmetric `X` this is gxtb-rs's
//! `finalize_ktrue(kstage) = -1/8 (kstage + kstage^T)`). Its three parts:
//!
//! - **MFX**: `-1/8 sum_uv G_uv (X_uv D_uv + N_uv M_uv)`; `G_aa = 0.15 x 1.3826597204 U_a` for
//!   the AOs of one shell, `G_ab = 0.15 w_ab` for two shells of one atom, and
//!   `G_ab = (0.15 + 0.85 erf(0.2 R)) / (R + exp(-(k0 + k1 r0) R) / w_ab)` between atoms, with
//!   `U_a = pa_hubbard_parameter ps_fock_shell_hubbard` (`pa_hubbard_parameter` where the
//!   product is not positive), `w_ab = eta(U_a, U_b; xi) sqrt(F_a F_b)`, `xi = max(xi_a, xi_b)`
//!   (`ps_fock_avg_exp`), `eta = 2^(xi-1) (U_a U_b)^(xi/2) / (U_a + U_b)^(xi-1)` (the harmonic
//!   mean at `xi = 2`, the geometric at `xi = 1`), `F_l` = `pg_fock_offdiag_l`, `k0` =
//!   [`MFX_KX1`], `k1` = [`MFX_KX2`], `r0 = 1/2 (s_A + s_B) R^D3_AB` x [`BOHR_PER_ANGSTROM`]
//!   (gxtb-rs `mfx_hubbard_exp_reference_distance`: the AES radius times the conversion once
//!   more, as the program does).
//! - **Bond order** (inside the `M`, `N` product only): `1/2 sum_{A(u) != B(v)} K_AB N_uv M_uv`,
//!   `K_AB = 1/2 cbar erfc(s (R - rbar) / d_AB)`, `cbar = 1/2 (cscale_A + cscale_B)`,
//!   `rbar = sqrt(crad_A crad_B)`, `s` = [`BOND_ORDER_STEEPNESS`], `d_AB` the MFX `r0`
//!   (`pa_fock_cscale`, `pa_fock_crad`).
//! - **Onsite**: the `H_lambda` part, with the charge-dependent integrals `lambda_ab(q) =
//!   0.15 Lambda0_ab (1 - 1/2 (kq_a q_a + kq_b q_b))` (`onecxints`, `kq` = `pg_fock_kq`, `q` the
//!   total Mulliken shell charges) and `RI_a = lambda_aa / (2 (2 l_a + 1))`. The energy is
//!   linear in `lambda` and `RI`, which gives the shell potential `v_c = dE/dq_c`.
//!
//! **Spin blocks** (gxtb-rs `integrals/potential.rs` `UnrestrictedScfPotential`,
//! `spin/generalized_ks/exchange.rs` `spinor_density_terms`):
//!
//! - closed shell (R, total `P`): `E = E[P]`;
//! - collinear (U, RO): `E = 2 (E[P^aa] + E[P^bb])` (`lambda` from the total charges);
//! - general (G): `E = 2 sum_{st} (E[Re P^st] + E[Im P^st])` over all four blocks (`P^ba =
//!   (P^ab)^dagger`), which is the collinear form at `P^ab = 0` and invariant under global spin
//!   rotations (`L` acts on the AO indices only). The skeleton's QUESTION (whether the onsite
//!   "Coulomb-like" diagonal products follow the same spin-block rule): they do, as every part
//!   of the one operator `L`; checked by G = U at a collinear state and by the invariance under
//!   global rotations (1e-12).
//!
//! **Fock blocks** (`F^{st} = dE/dP^{ts}`, pairing `dE = Re sum_st Tr(F^st dP^ts)`): R
//! `F = dE/dX(P)`; U `F^s = 2 dE/dX(P^ss)`; G `F^aa = 2 (g(Re P^aa) - i g(Im P^aa))^T`,
//! `F^ab = g(Re P^ab) + g(Re P^ab^T)^T + i [g(Im P^ab) + g(Im P^ab^T)^T]` (`g = dE/dX`). The
//! shell potential `v` goes through [`super::density::fock_of_potentials`].
//!
//! Gradient: the weight `dE/dS` of the overlap at fixed `P` and `q` ([`weights`]), `dE/dG` and
//! `dE/dK` of the kernels and their geometry derivatives ([`kernel_gradient`]). Response: the
//! exact linearization [`fock_response`] (the Fock blocks are linear in `P` at fixed `q` and
//! linear in `lambda(q)`; the shell potential is quadratic in `P`).
//!
//! Reference key: `fock_mfx` of gxtb-rs (MFX + bond order + onsite together; its `onsite_ofx`
//! and `onsite_vsh` keys are zero on this route); the CLI's `unified_kfock`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over AOs, shells and atoms read clearer here.
#![allow(clippy::needless_range_loop)]

use faer::{c64, Mat};

use super::basis::BasisLayout;
use super::coulomb::{aes_radius, pair_vector};
use super::density::{scf_metric, SpinDensity, SpinFock};
use super::geometry::GeometryLayer;
use super::params::GxtbParams;
use super::scalar::GxtbScalar;
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{Dual, HyperDual};

/// Short-range admixture `alpha`.
pub const MFX_ALPHA: f64 = 0.15;
/// Range separation `omega` (1/Bohr).
pub const MFX_OMEGA: f64 = 0.2;
/// `k^x1`.
pub const MFX_KX1: f64 = -0.2960502355;
/// `k^x2` as stored by the program (times `autoaa`).
pub const MFX_KX2: f64 = 0.018511538388678535;
/// The factor `g` of the same shell of the same atom.
pub const MFX_SAME_SHELL: f64 = 1.3826597204;
/// The scale of the onsite integrals (`0.15 Lambda0`).
pub const ONSITE_SCALE: f64 = 0.15;
/// gxtb-rs `molecule::BOHR_PER_ANGSTROM` (the factor of the MFX and bond-order radius; not
/// the `AATOAU` of the parameter tables).
pub const BOHR_PER_ANGSTROM: f64 = 1.8897261246257702;
/// The steepness `s` of the bond-order damping (gxtb-rs `exchange_literal_5`).
pub const BOND_ORDER_STEEPNESS: f64 = 1.8897261246204404;

/// The geometry-dependent kernels of the exchange terms.
#[derive(Debug, Clone, PartialEq)]
pub struct ExchangeKernels {
    /// The MFX shell-pair kernel `gx` (`n_shells x n_shells`), expanded to AO blocks on use.
    pub mfx: Mat<f64>,
    /// The bond-order kernel `K_AB` (`N x N`, zero diagonal).
    pub bond_order: Mat<f64>,
    /// `0.15 Lambda0_ll'` per atom (`n_shells(A) x n_shells(A)`).
    pub onsite: Vec<Mat<f64>>,
    /// `kq_l` per shell.
    pub charge_scaling: Vec<f64>,
}

/// The MFX shell data `(U_a, F_a, xi_a)`.
fn mfx_shell(params: &GxtbParams, z: u8, shell: usize, l: usize) -> (f64, f64, f64) {
    let u = params.hubbard(z) * params.exchange_shell_hubbard(z, shell);
    let u = if u > 1e-10 { u } else { params.hubbard(z) };
    (
        u,
        params.exchange_offdiagonal(l),
        params.exchange_average_exponent(z, shell),
    )
}

/// `w_ab = eta(U_a, U_b; xi) sqrt(F_a F_b)`.
fn mfx_pair_weight(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    let xi = a.2.max(b.2);
    let (ua, ub) = (a.0, b.0);
    let eta = if (xi - 2.0).abs() < 1e-12 {
        2.0 * ua * ub / (ua + ub)
    } else if (xi - 1.0).abs() < 1e-12 {
        (ua * ub).sqrt()
    } else {
        2f64.powf(xi - 1.0) * (ua * ub).powf(0.5 * xi) / (ua + ub).powf(xi - 1.0)
    };
    eta * (a.1 * b.1).sqrt()
}

/// The MFX kernel of two shells on different atoms at distance `r` (`w` the pair weight,
/// `r0` the pair radius in Bohr).
pub fn mfx_offsite<T: GxtbScalar>(r: T, w: f64, r0: f64) -> T {
    let c = T::from_f64;
    let num = c(MFX_ALPHA) + c(1.0 - MFX_ALPHA) * (c(MFX_OMEGA) * r).erf();
    num / (r + (-(c(MFX_KX1 + MFX_KX2 * r0) * r)).exp() / c(w))
}

/// The bond-order kernel at distance `r` (`cbar`, `rbar`, `d` of the pair).
pub fn bond_order_kernel<T: GxtbScalar>(r: T, cbar: f64, rbar: f64, d: f64) -> T {
    let c = T::from_f64;
    c(0.5 * cbar) * (T::one() - (c(BOND_ORDER_STEEPNESS) * (r - c(rbar)) / c(d)).erf())
}

/// The pair constants of the bond-order kernel: `(cbar, rbar, d)`.
fn bond_order_constants(params: &GxtbParams, za: u8, zb: u8) -> (f64, f64, f64) {
    let (a, b) = (params.bond_order(za), params.bond_order(zb));
    (
        0.5 * (a[0] + b[0]),
        (a[1] * b[1]).sqrt(),
        aes_radius(params, za, zb) * BOHR_PER_ANGSTROM,
    )
}

impl ExchangeKernels {
    /// Build for `layout` at `coords`.
    ///
    /// Test: the exchange energies against gxtb-rs's at its densities (nine molecules, 1e-9).
    pub fn new(params: &GxtbParams, layout: &BasisLayout, coords: &[[f64; 3]]) -> MoptResult<Self> {
        if coords.len() != layout.n_atoms() {
            return Err(MoptError::calc(format!(
                "g-xTB exchange: {} positions for {} atoms",
                coords.len(),
                layout.n_atoms()
            )));
        }
        let sh: Vec<(f64, f64, f64)> = layout
            .shells
            .iter()
            .map(|s| mfx_shell(params, layout.numbers[s.atom], s.local, s.l))
            .collect();
        let ns = layout.n_shells();
        let mfx = Mat::from_fn(ns, ns, |i, j| {
            let (si, sj) = (&layout.shells[i], &layout.shells[j]);
            if i == j {
                MFX_ALPHA * MFX_SAME_SHELL * sh[i].0
            } else if si.atom == sj.atom {
                MFX_ALPHA * mfx_pair_weight(sh[i], sh[j])
            } else {
                let r = pair_vector(coords, si.atom, sj.atom).1;
                let (za, zb) = (layout.numbers[si.atom], layout.numbers[sj.atom]);
                let r0 = aes_radius(params, za, zb) * BOHR_PER_ANGSTROM;
                mfx_offsite(r, mfx_pair_weight(sh[i], sh[j]), r0)
            }
        });
        let n = layout.n_atoms();
        let bond_order = Mat::from_fn(n, n, |a, b| {
            if a == b {
                0.0
            } else {
                let (cbar, rbar, d) =
                    bond_order_constants(params, layout.numbers[a], layout.numbers[b]);
                bond_order_kernel(pair_vector(coords, a, b).1, cbar, rbar, d)
            }
        });
        let onsite = layout
            .atom_shells
            .iter()
            .map(|r| {
                let ss: Vec<_> = r.clone().map(|s| layout.shells[s]).collect();
                Mat::from_fn(ss.len(), ss.len(), |i, j| {
                    let z = layout.numbers[ss[i].atom];
                    ONSITE_SCALE * params.onsite_exchange(z, ss[i].l, ss[j].l)
                })
            })
            .collect();
        Ok(Self {
            mfx,
            bond_order,
            onsite,
            charge_scaling: layout
                .shells
                .iter()
                .map(|s| params.exchange_charge_scaling(s.l))
                .collect(),
        })
    }
}

/// The three exchange energies (Hartree).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ExchangeEnergies {
    /// MFX.
    pub mfx: f64,
    /// Bond-order correction.
    pub bond_order: f64,
    /// Onsite exchange.
    pub onsite: f64,
}

impl ExchangeEnergies {
    /// Their sum (the reference key `exchange`).
    pub fn total(&self) -> f64 {
        self.mfx + self.bond_order + self.onsite
    }
}

/// The onsite parameters at given shell charges: `lambda` per atom and `RI` per shell.
#[derive(Debug, Clone)]
pub(super) struct Onsite {
    pub(super) lambda: Vec<Mat<f64>>,
    pub(super) ri: Vec<f64>,
}

impl Onsite {
    /// `lambda(q)` (or, with `linear`, its change `dlambda/dq . q` for a charge change `q`).
    pub(super) fn new(layout: &BasisLayout, k: &ExchangeKernels, q: &[f64], linear: bool) -> Self {
        let lambda: Vec<Mat<f64>> = layout
            .atom_shells
            .iter()
            .zip(&k.onsite)
            .map(|(r, l0)| {
                let s0 = r.start;
                Mat::from_fn(l0.nrows(), l0.ncols(), |i, j| {
                    let (a, b) = (s0 + i, s0 + j);
                    let d = -0.5 * (k.charge_scaling[a] * q[a] + k.charge_scaling[b] * q[b]);
                    l0[(i, j)] * if linear { d } else { 1.0 + d }
                })
            })
            .collect();
        let ri = layout
            .shells
            .iter()
            .enumerate()
            .map(|(s, sh)| {
                let i = s - layout.atom_shells[sh.atom].start;
                lambda[sh.atom][(i, i)] / (2.0 * (2 * sh.l + 1) as f64)
            })
            .collect();
        Self { lambda, ri }
    }
}

/// The operator `H0` / `H1` of one set of kernels.
struct Operator<'a> {
    layout: &'a BasisLayout,
    mfx: Option<&'a Mat<f64>>,
    bond_order: Option<&'a Mat<f64>>,
    onsite: &'a Onsite,
    ao_atom: Vec<usize>,
}

impl<'a> Operator<'a> {
    fn new(
        layout: &'a BasisLayout,
        mfx: Option<&'a Mat<f64>>,
        bond_order: Option<&'a Mat<f64>>,
        onsite: &'a Onsite,
    ) -> Self {
        Self {
            ao_atom: (0..layout.n_ao()).map(|u| layout.ao_atom(u)).collect(),
            layout,
            mfx,
            bond_order,
            onsite,
        }
    }

    /// `H0[Y]` (`bond`: `H1[Y]`).
    fn apply(&self, y: &Mat<f64>, bond: bool) -> Mat<f64> {
        let l = self.layout;
        let n = l.n_ao();
        let mut out = match self.mfx {
            Some(g) => Mat::from_fn(n, n, |u, v| g[(l.ao_shell[u], l.ao_shell[v])] * y[(u, v)]),
            None => Mat::zeros(n, n),
        };
        if bond {
            if let Some(k) = self.bond_order {
                for u in 0..n {
                    for v in 0..n {
                        let (a, b) = (self.ao_atom[u], self.ao_atom[v]);
                        if a != b {
                            out[(u, v)] -= 4.0 * k[(a, b)] * y[(u, v)];
                        }
                    }
                }
            }
        }
        for (atom, aos) in l.atom_aos.iter().enumerate() {
            let s0 = l.atom_shells[atom].start;
            let lam = &self.onsite.lambda[atom];
            for u in aos.clone() {
                let a = l.ao_shell[u];
                for v in aos.clone() {
                    let b = l.ao_shell[v];
                    if a == b && u != v {
                        let f = 0.5 * (l.shells[a].l * (l.shells[a].l + 1)) as f64;
                        out[(u, v)] +=
                            self.onsite.ri[a] * ((f + 2.0) * y[(v, u)] - 2.0 * y[(u, v)]);
                    } else {
                        out[(u, v)] += 0.5 * lam[(a - s0, b - s0)] * y[(v, u)];
                    }
                }
                let mut diag = -2.0 * self.onsite.ri[a] * y[(u, u)];
                for w in aos.clone() {
                    diag += 0.5 * lam[(a - s0, l.ao_shell[w] - s0)] * y[(w, w)];
                }
                out[(u, u)] += diag;
            }
        }
        out
    }
}

/// `<A, B> = sum A_uv B_uv`.
fn frob(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let mut s = 0.0;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            s += a[(i, j)] * b[(i, j)];
        }
    }
    s
}

/// `X`, `M = S X`, `N = X S`, `D = S X S`.
struct Products {
    x: Mat<f64>,
    m: Mat<f64>,
    n: Mat<f64>,
    d: Mat<f64>,
}

impl Products {
    fn new(x: Mat<f64>, s: &Mat<f64>) -> Self {
        let m = s * &x;
        let n = &x * s;
        let d = &m * s;
        Self { x, m, n, d }
    }
}

/// `dE/dX` of the closed-shell form at `X`.
fn gradient(op: &Operator<'_>, p: &Products, s: &Mat<f64>) -> Mat<f64> {
    let mut g = op.apply(&p.d, false);
    g += op.apply(&p.m, true) * s;
    g += s * op.apply(&p.n, true);
    g += s * (op.apply(&p.x, false) * s);
    g * faer::Scale(-0.125)
}

/// The coefficients of `lambda_ab` (per atom) and `RI_a` (per shell) in
/// `-1/8 sum_pairs <Y, H_lambda[Z]>`.
pub(super) fn onsite_coefficients(
    layout: &BasisLayout,
    pairs: &[(&Mat<f64>, &Mat<f64>)],
) -> (Vec<Mat<f64>>, Vec<f64>) {
    let mut lam: Vec<Mat<f64>> = layout
        .atom_shells
        .iter()
        .map(|r| Mat::zeros(r.len(), r.len()))
        .collect();
    let mut ri = vec![0.0; layout.n_shells()];
    for &(y, z) in pairs {
        for (atom, aos) in layout.atom_aos.iter().enumerate() {
            let s0 = layout.atom_shells[atom].start;
            for u in aos.clone() {
                let a = layout.ao_shell[u];
                for v in aos.clone() {
                    let b = layout.ao_shell[v];
                    if a == b && u != v {
                        let f = 0.5 * (layout.shells[a].l * (layout.shells[a].l + 1)) as f64;
                        ri[a] += -0.125
                            * ((f + 2.0) * y[(u, v)] * z[(v, u)] - 2.0 * y[(u, v)] * z[(u, v)]);
                    } else {
                        lam[atom][(a - s0, b - s0)] += -0.125 * 0.5 * y[(u, v)] * z[(v, u)];
                    }
                    lam[atom][(a - s0, b - s0)] += -0.125 * 0.5 * y[(u, u)] * z[(v, v)];
                }
                ri[a] += -0.125 * (-2.0) * y[(u, u)] * z[(u, u)];
            }
        }
    }
    (lam, ri)
}

/// The real components `(weight, X)` of a density: `E = sum weight E[X]`.
fn components(density: &SpinDensity) -> Vec<(f64, Mat<f64>)> {
    match density {
        SpinDensity::Restricted(p) => vec![(1.0, p.clone())],
        SpinDensity::Collinear { alpha, beta } => vec![(2.0, alpha.clone()), (2.0, beta.clone())],
        SpinDensity::General { aa, ab, bb } => {
            let n = aa.nrows();
            let re = |m: &Mat<c64>| Mat::from_fn(n, n, |i, j| m[(i, j)].re);
            let im = |m: &Mat<c64>| Mat::from_fn(n, n, |i, j| m[(i, j)].im);
            let t = |m: Mat<f64>| m.transpose().to_owned();
            vec![
                (2.0, re(aa)),
                (2.0, im(aa)),
                (2.0, re(bb)),
                (2.0, im(bb)),
                (2.0, re(ab)),
                (2.0, t(re(ab))),
                (2.0, im(ab)),
                (2.0, t(im(ab))),
            ]
        }
    }
}

/// Assemble the Fock blocks from the gradients `g` of the components of [`components`] (same
/// order; without the weights).
fn assemble(kind: &SpinDensity, g: &[Mat<f64>]) -> SpinFock {
    match kind {
        SpinDensity::Restricted(_) => SpinFock::Restricted(g[0].clone()),
        SpinDensity::Collinear { .. } => SpinFock::Collinear {
            alpha: &g[0] * faer::Scale(2.0),
            beta: &g[1] * faer::Scale(2.0),
        },
        SpinDensity::General { aa, .. } => {
            let n = aa.nrows();
            let diag = |re: &Mat<f64>, im: &Mat<f64>| {
                Mat::from_fn(n, n, |i, j| c64::new(2.0 * re[(j, i)], -2.0 * im[(j, i)]))
            };
            SpinFock::General {
                aa: diag(&g[0], &g[1]),
                bb: diag(&g[2], &g[3]),
                ab: Mat::from_fn(n, n, |i, j| {
                    c64::new(g[4][(i, j)] + g[5][(j, i)], g[6][(i, j)] + g[7][(j, i)])
                }),
            }
        }
    }
}

/// The shell potential of the coefficients of `lambda` and `RI`.
pub(super) fn shell_potential(
    layout: &BasisLayout,
    k: &ExchangeKernels,
    lam: &[Mat<f64>],
    ri: &[f64],
) -> Vec<f64> {
    layout
        .shells
        .iter()
        .enumerate()
        .map(|(s, sh)| {
            let r = &layout.atom_shells[sh.atom];
            let i = s - r.start;
            let l0 = &k.onsite[sh.atom];
            let mut v = 0.0;
            for j in 0..r.len() {
                v += -0.5
                    * k.charge_scaling[s]
                    * l0[(i, j)]
                    * (lam[sh.atom][(i, j)] + lam[sh.atom][(j, i)]);
            }
            v - k.charge_scaling[s] * l0[(i, i)] * ri[s] / (2.0 * (2 * sh.l + 1) as f64)
        })
        .collect()
}

fn check_inputs(layout: &BasisLayout, density: &SpinDensity, q: &[f64]) -> MoptResult<()> {
    if density.n_ao() != layout.n_ao() || q.len() != layout.n_shells() {
        return Err(MoptError::calc(format!(
            "g-xTB exchange: a density of {} AOs and {} shell charges for {} AOs, {} shells",
            density.n_ao(),
            q.len(),
            layout.n_ao(),
            layout.n_shells()
        )));
    }
    Ok(())
}

/// The exchange energies, Fock blocks at fixed `q` and shell potential with explicit kernels
/// and metric `s` (the workhorse of [`exchange`]).
pub fn evaluate(
    layout: &BasisLayout,
    kernels: &ExchangeKernels,
    s: &Mat<f64>,
    density: &SpinDensity,
    shell_charges: &[f64],
) -> MoptResult<(ExchangeEnergies, SpinFock, Vec<f64>)> {
    check_inputs(layout, density, shell_charges)?;
    let onsite = Onsite::new(layout, kernels, shell_charges, false);
    let op = Operator::new(
        layout,
        Some(&kernels.mfx),
        Some(&kernels.bond_order),
        &onsite,
    );
    let mut e = ExchangeEnergies::default();
    let mut grads = Vec::new();
    let nsh = layout.n_shells();
    let mut lam_total: Vec<Mat<f64>> = kernels
        .onsite
        .iter()
        .map(|m| Mat::zeros(m.nrows(), m.ncols()))
        .collect();
    let mut ri_total = vec![0.0; nsh];
    let ao_atom: Vec<usize> = (0..layout.n_ao()).map(|u| layout.ao_atom(u)).collect();
    for (w, x) in components(density) {
        let p = Products::new(x, s);
        // MFX and bond order.
        let n = layout.n_ao();
        let (mut em, mut eb) = (0.0, 0.0);
        for v in 0..n {
            for u in 0..n {
                let g = kernels.mfx[(layout.ao_shell[u], layout.ao_shell[v])];
                em += g * (p.x[(u, v)] * p.d[(u, v)] + p.n[(u, v)] * p.m[(u, v)]);
                let (a, b) = (ao_atom[u], ao_atom[v]);
                if a != b {
                    eb += kernels.bond_order[(a, b)] * p.n[(u, v)] * p.m[(u, v)];
                }
            }
        }
        e.mfx += w * -0.125 * em;
        e.bond_order += w * 0.5 * eb;
        let (lam, ri) = onsite_coefficients(layout, &[(&p.x, &p.d), (&p.n, &p.m)]);
        for (atom, m) in lam.iter().enumerate() {
            e.onsite += w * frob(m, &onsite.lambda[atom]);
            lam_total[atom] += m * faer::Scale(w);
        }
        for a in 0..nsh {
            e.onsite += w * ri[a] * onsite.ri[a];
            ri_total[a] += w * ri[a];
        }
        grads.push(gradient(&op, &p, s));
    }
    let v = shell_potential(layout, kernels, &lam_total, &ri_total);
    Ok((e, assemble(density, &grads), v))
}

/// The exchange energies, the Fock blocks at fixed shell charges and the shell potential
/// `dE/dq_l`, at `density` with total shell charges `shell_charges` (metric
/// [`scf_metric`]).
///
/// Test: energies at gxtb-rs's densities (closed shell: its `unified_kfock` at
/// `energy_density`, nine molecules; U: its `fock_mfx` of O2, OH, CH3); Fock blocks and shell
/// potential against central differences of the energy (exact for a quadratic, 1e-11); G at
/// a collinear density equals U; G at a globally rotated density unchanged (1e-12).
pub fn exchange(
    geom: &GeometryLayer,
    density: &SpinDensity,
    shell_charges: &[f64],
) -> MoptResult<(ExchangeEnergies, SpinFock, Vec<f64>)> {
    let s = scf_metric(&geom.integrals.overlap);
    evaluate(&geom.layout, &geom.exchange, &s, density, shell_charges)
}

/// The response with explicit kernels and metric (the workhorse of [`fock_response`]).
pub fn response(
    layout: &BasisLayout,
    kernels: &ExchangeKernels,
    s: &Mat<f64>,
    density: &SpinDensity,
    shell_charges: &[f64],
    delta: &SpinDensity,
    delta_q: &[f64],
) -> MoptResult<(SpinFock, Vec<f64>)> {
    check_inputs(layout, density, shell_charges)?;
    check_inputs(layout, delta, delta_q)?;
    if density.kind() != delta.kind() {
        return Err(MoptError::calc(
            "g-xTB exchange response: density and change of different references".to_string(),
        ));
    }
    let onsite = Onsite::new(layout, kernels, shell_charges, false);
    let donsite = Onsite::new(layout, kernels, delta_q, true);
    let op = Operator::new(
        layout,
        Some(&kernels.mfx),
        Some(&kernels.bond_order),
        &onsite,
    );
    let dop = Operator::new(layout, None, None, &donsite);
    let nsh = layout.n_shells();
    let mut lam_total: Vec<Mat<f64>> = kernels
        .onsite
        .iter()
        .map(|m| Mat::zeros(m.nrows(), m.ncols()))
        .collect();
    let mut ri_total = vec![0.0; nsh];
    let mut grads = Vec::new();
    for ((w, x), (_, dx)) in components(density).into_iter().zip(components(delta)) {
        let p = Products::new(x, s);
        let dp = Products::new(dx, s);
        let mut g = gradient(&op, &dp, s);
        g += gradient(&dop, &p, s);
        grads.push(g);
        let (lam, ri) = onsite_coefficients(
            layout,
            &[(&dp.x, &p.d), (&dp.n, &p.m), (&p.x, &dp.d), (&p.n, &dp.m)],
        );
        for (atom, m) in lam.iter().enumerate() {
            lam_total[atom] += m * faer::Scale(w);
        }
        for a in 0..nsh {
            ri_total[a] += w * ri[a];
        }
    }
    let v = shell_potential(layout, kernels, &lam_total, &ri_total);
    Ok((assemble(density, &grads), v))
}

/// The exact first-order change of the exchange Fock blocks and shell potential for the
/// density change `delta` with shell-charge change `delta_q`, at the reference `density`.
///
/// Test: against central differences of [`evaluate`] along `(delta, delta_q)` (exact for the
/// quadratic dependence, 1e-10), every reference.
pub fn fock_response(
    geom: &GeometryLayer,
    density: &SpinDensity,
    shell_charges: &[f64],
    delta: &SpinDensity,
    delta_q: &[f64],
) -> MoptResult<(SpinFock, Vec<f64>)> {
    let s = scf_metric(&geom.integrals.overlap);
    response(
        &geom.layout,
        &geom.exchange,
        &s,
        density,
        shell_charges,
        delta,
        delta_q,
    )
}

/// The gradient weights of the exchange terms at a fixed density.
#[derive(Debug, Clone, PartialEq)]
pub struct ExchangeWeights {
    /// `dE/dS` (`n_ao x n_ao`).
    pub overlap: Mat<f64>,
    /// `dE/dgx` per shell pair.
    pub mfx_kernel: Mat<f64>,
    /// `dE/dK^bo` per atom pair.
    pub bond_order_kernel: Mat<f64>,
}

/// The weights with explicit kernels and metric (the workhorse of [`weights`]).
pub fn kernel_weights(
    layout: &BasisLayout,
    kernels: &ExchangeKernels,
    s: &Mat<f64>,
    density: &SpinDensity,
    shell_charges: &[f64],
) -> MoptResult<ExchangeWeights> {
    check_inputs(layout, density, shell_charges)?;
    let onsite = Onsite::new(layout, kernels, shell_charges, false);
    let op = Operator::new(
        layout,
        Some(&kernels.mfx),
        Some(&kernels.bond_order),
        &onsite,
    );
    let n = layout.n_ao();
    let mut ws = Mat::<f64>::zeros(n, n);
    let mut wg = Mat::<f64>::zeros(layout.n_shells(), layout.n_shells());
    let mut wk = Mat::<f64>::zeros(layout.n_atoms(), layout.n_atoms());
    for (w, x) in components(density) {
        let p = Products::new(x, s);
        let h0 = op.apply(&p.x, false);
        let xt = p.x.transpose().to_owned();
        // E = -1/8 (<H0[X], S X S> + <X S, H1[S X]>).
        let mut d = &h0 * p.n.transpose() + p.m.transpose() * &h0;
        d += &xt * op.apply(&p.m, true);
        d += op.apply(&p.n, true) * &xt;
        ws += d * faer::Scale(-0.125 * w);
        for v in 0..n {
            for u in 0..n {
                let (a, b) = (layout.ao_shell[u], layout.ao_shell[v]);
                wg[(a, b)] += -0.125 * w * (p.x[(u, v)] * p.d[(u, v)] + p.n[(u, v)] * p.m[(u, v)]);
                let (aa, bb) = (layout.ao_atom(u), layout.ao_atom(v));
                if aa != bb {
                    wk[(aa, bb)] += 0.5 * w * p.n[(u, v)] * p.m[(u, v)];
                }
            }
        }
    }
    let overlap = Mat::from_fn(n, n, |i, j| 0.5 * (ws[(i, j)] + ws[(j, i)]));
    Ok(ExchangeWeights {
        overlap,
        mfx_kernel: wg,
        bond_order_kernel: wk,
    })
}

/// The gradient weights at `density`.
///
/// Test: `dE/dS`, `dE/dgx`, `dE/dK` against central differences of the energy with the
/// metric and kernels perturbed (1e-9), and with
/// [`kernel_gradient`] the energy at displaced geometries (kernels rebuilt, `S`, `P`, `q`
/// fixed; 1e-7).
pub fn weights(
    geom: &GeometryLayer,
    density: &SpinDensity,
    shell_charges: &[f64],
) -> MoptResult<ExchangeWeights> {
    let s = scf_metric(&geom.integrals.overlap);
    kernel_weights(&geom.layout, &geom.exchange, &s, density, shell_charges)
}

/// `dE/dR` of the kernels at fixed weights (closed-form pair Hessians are available for the
/// Hessian: `G'' u u^T + G'/R (1 - u u^T)`, spec §11.3). The MFX kernel of a shell pair on
/// two atoms and the bond-order kernel of an atom pair depend on the distance only; their
/// derivatives by one [`Dual`] pass each.
pub fn kernel_gradient(
    params: &GxtbParams,
    layout: &BasisLayout,
    coords: &[[f64; 3]],
    weights: &ExchangeWeights,
) -> MoptResult<Vec<[f64; 3]>> {
    let n = layout.n_atoms();
    if coords.len() != n || weights.bond_order_kernel.nrows() != n {
        return Err(MoptError::calc(
            "g-xTB exchange kernel gradient: weights of another structure".to_string(),
        ));
    }
    let sh: Vec<(f64, f64, f64)> = layout
        .shells
        .iter()
        .map(|s| mfx_shell(params, layout.numbers[s.atom], s.local, s.l))
        .collect();
    let mut grad = vec![[0.0; 3]; n];
    let mut add = |a: usize, b: usize, de_dr: f64| {
        let (d, r) = pair_vector(coords, a, b);
        for k in 0..3 {
            grad[a][k] += de_dr * d[k] / r;
            grad[b][k] -= de_dr * d[k] / r;
        }
    };
    for (i, si) in layout.shells.iter().enumerate() {
        for (j, sj) in layout.shells.iter().enumerate() {
            if si.atom == sj.atom || weights.mfx_kernel[(i, j)] == 0.0 {
                continue;
            }
            let r = pair_vector(coords, si.atom, sj.atom).1;
            let (za, zb) = (layout.numbers[si.atom], layout.numbers[sj.atom]);
            let r0 = aes_radius(params, za, zb) * BOHR_PER_ANGSTROM;
            let d = mfx_offsite(Dual::variable(r), mfx_pair_weight(sh[i], sh[j]), r0).eps;
            add(si.atom, sj.atom, weights.mfx_kernel[(i, j)] * d);
        }
    }
    for a in 0..n {
        for b in 0..n {
            if a == b || weights.bond_order_kernel[(a, b)] == 0.0 {
                continue;
            }
            let (cbar, rbar, dd) =
                bond_order_constants(params, layout.numbers[a], layout.numbers[b]);
            let r = pair_vector(coords, a, b).1;
            let d = bond_order_kernel(Dual::variable(r), cbar, rbar, dd).eps;
            add(a, b, weights.bond_order_kernel[(a, b)] * d);
        }
    }
    Ok(grad)
}

/// The first and second derivatives of the exchange kernels with respect to the distance of
/// their atoms (zero within an atom).
#[derive(Debug, Clone)]
pub struct KernelSlopes {
    /// `dG/dR`, `d^2G/dR^2` per shell pair.
    pub mfx: [Mat<f64>; 2],
    /// `dK/dR`, `d^2K/dR^2` per atom pair.
    pub bond_order: [Mat<f64>; 2],
}

/// The [`KernelSlopes`] at `coords` (one hyper-dual pass per pair).
pub fn kernel_slopes(
    params: &GxtbParams,
    layout: &BasisLayout,
    coords: &[[f64; 3]],
) -> KernelSlopes {
    let variable = |r: f64| HyperDual {
        f0: r,
        f1: 1.0,
        f2: 1.0,
        f12: 0.0,
    };
    let sh: Vec<(f64, f64, f64)> = layout
        .shells
        .iter()
        .map(|s| mfx_shell(params, layout.numbers[s.atom], s.local, s.l))
        .collect();
    let (ns, n) = (layout.n_shells(), layout.n_atoms());
    let mut out = KernelSlopes {
        mfx: std::array::from_fn(|_| Mat::zeros(ns, ns)),
        bond_order: std::array::from_fn(|_| Mat::zeros(n, n)),
    };
    for (i, si) in layout.shells.iter().enumerate() {
        for (j, sj) in layout.shells.iter().enumerate() {
            if si.atom == sj.atom {
                continue;
            }
            let r = pair_vector(coords, si.atom, sj.atom).1;
            let (za, zb) = (layout.numbers[si.atom], layout.numbers[sj.atom]);
            let r0 = aes_radius(params, za, zb) * BOHR_PER_ANGSTROM;
            let y = mfx_offsite(variable(r), mfx_pair_weight(sh[i], sh[j]), r0);
            out.mfx[0][(i, j)] = y.f1;
            out.mfx[1][(i, j)] = y.f12;
        }
    }
    for a in 0..n {
        for b in 0..n {
            if a == b {
                continue;
            }
            let (cbar, rbar, d) =
                bond_order_constants(params, layout.numbers[a], layout.numbers[b]);
            let y = bond_order_kernel(variable(pair_vector(coords, a, b).1), cbar, rbar, d);
            out.bond_order[0][(a, b)] = y.f1;
            out.bond_order[1][(a, b)] = y.f12;
        }
    }
    out
}

/// The kernels `(G per shell pair, K per atom pair)` at variable positions (generic over the
/// scalar; the third derivatives push jets of order three through), column by column.
#[allow(clippy::type_complexity)]
pub fn kernels_of<T: GxtbScalar>(
    params: &GxtbParams,
    layout: &BasisLayout,
    kernels: &ExchangeKernels,
    coords: &[[T; 3]],
) -> (Vec<Vec<T>>, Vec<Vec<T>>) {
    let sh: Vec<(f64, f64, f64)> = layout
        .shells
        .iter()
        .map(|s| mfx_shell(params, layout.numbers[s.atom], s.local, s.l))
        .collect();
    let distance = |a: usize, b: usize| {
        let d: [T; 3] = std::array::from_fn(|k| coords[a][k] - coords[b][k]);
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    };
    let mfx = (0..layout.n_shells())
        .map(|j| {
            (0..layout.n_shells())
                .map(|i| {
                    let (a, b) = (layout.shells[i].atom, layout.shells[j].atom);
                    if a == b {
                        return T::from_f64(kernels.mfx[(i, j)]);
                    }
                    let r0 = aes_radius(params, layout.numbers[a], layout.numbers[b])
                        * BOHR_PER_ANGSTROM;
                    mfx_offsite(distance(a, b), mfx_pair_weight(sh[i], sh[j]), r0)
                })
                .collect()
        })
        .collect();
    let bond = (0..layout.n_atoms())
        .map(|b| {
            (0..layout.n_atoms())
                .map(|a| {
                    if a == b {
                        return T::zero();
                    }
                    let (cbar, rbar, d) =
                        bond_order_constants(params, layout.numbers[a], layout.numbers[b]);
                    bond_order_kernel(distance(a, b), cbar, rbar, d)
                })
                .collect()
        })
        .collect();
    (mfx, bond)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::density::tests::{
        closed_shell_fixtures, open_shell_fixtures, rotate_density, su2, Fixture, Rng,
    };
    use super::super::density::{pairing, DensityKind as DensityKindAlias};
    use super::*;

    fn params() -> &'static GxtbParams {
        GxtbParams::get().unwrap()
    }

    fn kernels(f: &Fixture) -> ExchangeKernels {
        ExchangeKernels::new(params(), &f.s.layout, &f.s.coords).unwrap()
    }

    fn energy(f: &Fixture, k: &ExchangeKernels, s: &Mat<f64>, p: &SpinDensity, q: &[f64]) -> f64 {
        evaluate(&f.s.layout, k, s, p, q).unwrap().0.total()
    }

    fn add(p: &SpinDensity, d: &SpinDensity, h: f64) -> SpinDensity {
        match (p, d) {
            (SpinDensity::Restricted(a), SpinDensity::Restricted(b)) => {
                SpinDensity::Restricted(a + b * faer::Scale(h))
            }
            (
                SpinDensity::Collinear { alpha, beta },
                SpinDensity::Collinear {
                    alpha: da,
                    beta: db,
                },
            ) => SpinDensity::Collinear {
                alpha: alpha + da * faer::Scale(h),
                beta: beta + db * faer::Scale(h),
            },
            (
                SpinDensity::General { aa, ab, bb },
                SpinDensity::General {
                    aa: da,
                    ab: dab,
                    bb: db,
                },
            ) => {
                let f = |x: &Mat<c64>, y: &Mat<c64>| {
                    Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
                        x[(i, j)] + y[(i, j)] * c64::new(h, 0.0)
                    })
                };
                SpinDensity::General {
                    aa: f(aa, da),
                    ab: f(ab, dab),
                    bb: f(bb, db),
                }
            }
            _ => panic!("mixed references"),
        }
    }

    fn fock_diff(a: &SpinFock, b: &SpinFock, scale: f64) -> Vec<(f64, f64)> {
        let pairs = |x: &Mat<f64>, y: &Mat<f64>| -> Vec<(f64, f64)> {
            (0..x.nrows())
                .flat_map(|i| (0..x.ncols()).map(move |j| (i, j)))
                .map(|(i, j)| (x[(i, j)] * scale, y[(i, j)] * scale))
                .collect()
        };
        let cpairs = |x: &Mat<c64>, y: &Mat<c64>| -> Vec<(f64, f64)> {
            let re = Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)].re);
            let im = Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)].im);
            let re2 = Mat::from_fn(x.nrows(), x.ncols(), |i, j| y[(i, j)].re);
            let im2 = Mat::from_fn(x.nrows(), x.ncols(), |i, j| y[(i, j)].im);
            let mut v = pairs(&re, &re2);
            v.extend(pairs(&im, &im2));
            v
        };
        match (a, b) {
            (SpinFock::Restricted(x), SpinFock::Restricted(y)) => pairs(x, y),
            (
                SpinFock::Collinear { alpha, beta },
                SpinFock::Collinear {
                    alpha: a2,
                    beta: b2,
                },
            ) => {
                let mut v = pairs(alpha, a2);
                v.extend(pairs(beta, b2));
                v
            }
            (
                SpinFock::General { aa, ab, bb },
                SpinFock::General {
                    aa: a2,
                    ab: ab2,
                    bb: b2,
                },
            ) => {
                let mut v = cpairs(aa, a2);
                v.extend(cpairs(ab, ab2));
                v.extend(cpairs(bb, b2));
                v
            }
            _ => panic!("mixed references"),
        }
    }

    fn sub(a: &SpinFock, b: &SpinFock) -> Vec<f64> {
        fock_diff(a, b, 1.0)
            .into_iter()
            .map(|(x, y)| x - y)
            .collect()
    }

    /// The closed-shell energies at gxtb-rs's densities against its `unified_kfock` at exactly
    /// those densities; the U energies against its `fock_mfx` (tightly converged SCF) and the
    /// closed-shell form at the total density of the open shells against `unified_kfock` there.
    #[test]
    fn the_exchange_energies_are_those_of_gxtb_rs() {
        let mut worst = [0.0_f64; 3];
        for f in closed_shell_fixtures(&[]) {
            let pop = f.populations("energy_density");
            let e = energy(
                &f,
                &kernels(&f),
                &f.metric,
                &f.density("energy_density"),
                &pop.shell_charges,
            );
            let dev = (e - f.step_term("unified_kfock")).abs();
            println!("{}: exchange {e:.12} {dev:.1e}", f.name());
            worst[0] = worst[0].max(dev);
        }
        for f in open_shell_fixtures() {
            let k = kernels(&f);
            let pop = f.populations("spin");
            let e = energy(&f, &k, &f.metric, &f.density("spin"), &pop.shell_charges);
            let dev = (e - f.breakdown("fock_mfx")).abs();
            let total = SpinDensity::Restricted(f.density("spin").total());
            let et = energy(&f, &k, &f.metric, &total, &pop.shell_charges);
            let theirs =
                f.s.case
                    .get("matrices")
                    .and_then(|m| m.get("step_from_total_density"))
                    .and_then(|m| m.get("unified_kfock"))
                    .and_then(crate::core_infra::json::JsonValue::as_f64)
                    .unwrap();
            let devt = (et - theirs).abs();
            println!(
                "{}: U exchange {e:.12} {dev:.1e}; total-density form {devt:.1e}",
                f.name()
            );
            worst[1] = worst[1].max(dev);
            worst[2] = worst[2].max(devt);
        }
        println!("largest deviations (R, U, R at the U total density): {worst:?}");
        for w in worst {
            assert!(w <= 1e-9, "{worst:?}");
        }
    }

    fn densities(rng: &mut Rng, f: &Fixture) -> Vec<SpinDensity> {
        let n = f.s.layout.n_ao();
        let p = f.matrix("energy_density");
        let half =
            |m: &Mat<f64>, r: &mut Rng| m * faer::Scale(0.5) + r.symmetric(n) * faer::Scale(0.02);
        let (a, b) = (half(&p, rng), half(&p, rng));
        let mut g = rng.general(n);
        if let SpinDensity::General { aa, bb, ab } = &mut g {
            for i in 0..n {
                for j in 0..n {
                    aa[(i, j)] = aa[(i, j)] * c64::new(0.02, 0.0) + c64::new(a[(i, j)], 0.0);
                    bb[(i, j)] = bb[(i, j)] * c64::new(0.02, 0.0) + c64::new(b[(i, j)], 0.0);
                    ab[(i, j)] *= c64::new(0.05, 0.0);
                }
            }
        }
        vec![
            SpinDensity::Restricted(&p + rng.symmetric(n) * faer::Scale(0.02)),
            SpinDensity::Collinear { alpha: a, beta: b },
            g,
        ]
    }

    fn change(rng: &mut Rng, p: &SpinDensity) -> SpinDensity {
        let n = p.n_ao();
        match p {
            SpinDensity::Restricted(_) => SpinDensity::Restricted(rng.symmetric(n)),
            SpinDensity::Collinear { .. } => SpinDensity::Collinear {
                alpha: rng.symmetric(n),
                beta: rng.symmetric(n),
            },
            SpinDensity::General { .. } => rng.general(n),
        }
    }

    /// Fock blocks and shell potential against central differences of the energy (exact for a
    /// quadratic), the response against central differences of the Fock blocks and potential
    /// (exact likewise), every reference.
    #[test]
    fn the_fock_blocks_potential_and_response_are_exact() {
        let mut rng = Rng(3);
        for f in closed_shell_fixtures(&["H2O", "Ni(CO)4", "CeF4"]) {
            let k = kernels(&f);
            let l = &f.s.layout;
            let q0 = f.populations("energy_density").shell_charges;
            for p in densities(&mut rng, &f) {
                let q: Vec<f64> = q0.iter().map(|x| x + 0.05 * rng.next()).collect();
                let (_, fock, v) = evaluate(l, &k, &f.metric, &p, &q).unwrap();
                let d = change(&mut rng, &p);
                let dq: Vec<f64> = q.iter().map(|_| rng.next()).collect();
                let h = 1e-3;
                let fd = (energy(&f, &k, &f.metric, &add(&p, &d, h), &q)
                    - energy(&f, &k, &f.metric, &add(&p, &d, -h), &q))
                    / (2.0 * h);
                let an = pairing(&fock, &d).unwrap();
                let dev_f = (fd - an).abs() / an.abs().max(1.0);
                let qp: Vec<f64> = q.iter().zip(&dq).map(|(a, b)| a + h * b).collect();
                let qm: Vec<f64> = q.iter().zip(&dq).map(|(a, b)| a - h * b).collect();
                let fdq = (energy(&f, &k, &f.metric, &p, &qp) - energy(&f, &k, &f.metric, &p, &qm))
                    / (2.0 * h);
                let anq: f64 = v.iter().zip(&dq).map(|(a, b)| a * b).sum();
                let dev_v = (fdq - anq).abs() / anq.abs().max(1.0);
                // Response.
                let (df, dv) = response(l, &k, &f.metric, &p, &q, &d, &dq).unwrap();
                let (_, fp, vp) = evaluate(l, &k, &f.metric, &add(&p, &d, h), &qp).unwrap();
                let (_, fm, vm) = evaluate(l, &k, &f.metric, &add(&p, &d, -h), &qm).unwrap();
                let fdf = sub(&fp, &fm);
                let mut dev_r = 0.0_f64;
                for ((x, _), y) in fock_diff(&df, &df, 1.0).iter().zip(&fdf) {
                    dev_r = dev_r.max((x - y / (2.0 * h)).abs());
                }
                for ((a, b), c) in vp.iter().zip(&vm).zip(&dv) {
                    dev_r = dev_r.max(((a - b) / (2.0 * h) - c).abs());
                }
                println!(
                    "{} {:?}: Fock {dev_f:.1e} potential {dev_v:.1e} response {dev_r:.1e}",
                    f.name(),
                    p.kind()
                );
                assert!(
                    dev_f <= 1e-11 && dev_v <= 1e-11 && dev_r <= 1e-9,
                    "{}",
                    f.name()
                );
            }
        }
    }

    /// G at a collinear density equals U (energy, Fock blocks, potential); G is invariant under
    /// a global spin rotation (energy, potential) and its Fock blocks rotate with it.
    #[test]
    fn the_general_exchange_is_the_rotation_invariant_extension_of_u() {
        let mut rng = Rng(9);
        for f in closed_shell_fixtures(&["H2O", "Ni(CO)4"]) {
            let k = kernels(&f);
            let l = &f.s.layout;
            let q = f.populations("energy_density").shell_charges;
            let ds = densities(&mut rng, &f);
            let u = ds[1].clone();
            let g = u.widened(DensityKindAlias::General).unwrap();
            let (eu, fu, vu) = evaluate(l, &k, &f.metric, &u, &q).unwrap();
            let (eg, fg, vg) = evaluate(l, &k, &f.metric, &g, &q).unwrap();
            assert!((eu.total() - eg.total()).abs() <= 1e-12 * eu.total().abs().max(1.0));
            let (SpinFock::Collinear { alpha, beta }, SpinFock::General { aa, ab, bb }) =
                (&fu, &fg)
            else {
                panic!()
            };
            for i in 0..l.n_ao() {
                for j in 0..l.n_ao() {
                    assert!(
                        (alpha[(i, j)] - aa[(i, j)].re).abs() <= 1e-12
                            && aa[(i, j)].im.abs() <= 1e-12
                    );
                    assert!(
                        (beta[(i, j)] - bb[(i, j)].re).abs() <= 1e-12
                            && bb[(i, j)].im.abs() <= 1e-12
                    );
                    assert!(ab[(i, j)].norm() <= 1e-12);
                }
            }
            for (a, b) in vu.iter().zip(&vg) {
                assert!((a - b).abs() <= 1e-12);
            }
            let p = ds[2].clone();
            let (rot, _) = su2([0.36, 0.48, 0.8], 0.77);
            let (e1, f1, v1) = evaluate(l, &k, &f.metric, &p, &q).unwrap();
            let (e2, f2, v2) = evaluate(l, &k, &f.metric, &rotate_density(&p, &rot), &q).unwrap();
            let dev = (e1.total() - e2.total()).abs();
            println!(
                "{}: G vs U {:.1e}, rotation {dev:.1e}",
                f.name(),
                (eu.total() - eg.total()).abs()
            );
            assert!(dev <= 1e-12 * e1.total().abs().max(1.0), "{dev:e}");
            for (a, b) in v1.iter().zip(&v2) {
                assert!((a - b).abs() <= 1e-12);
            }
            // The Fock blocks rotate like the density: F' = U F U^dagger in spin space.
            let SpinFock::General { aa, ab, bb } = f1 else {
                panic!()
            };
            let rotated = rotate_density(&SpinDensity::General { aa, ab, bb }, &rot);
            let SpinFock::General { aa, ab, bb } = f2 else {
                panic!()
            };
            let mut worst = 0.0_f64;
            if let SpinDensity::General {
                aa: ra,
                ab: rab,
                bb: rb,
            } = rotated
            {
                for i in 0..l.n_ao() {
                    for j in 0..l.n_ao() {
                        worst = worst
                            .max((ra[(i, j)] - aa[(i, j)]).norm())
                            .max((rab[(i, j)] - ab[(i, j)]).norm())
                            .max((rb[(i, j)] - bb[(i, j)]).norm());
                    }
                }
            }
            assert!(worst <= 1e-12, "{worst:e}");
        }
    }

    /// `dE/dS`, `dE/dG`, `dE/dK` against differences of the energy; the kernel gradient against
    /// differences with the kernels rebuilt at displaced geometries (`S`, `P`, `q` fixed).
    #[test]
    fn the_exchange_weights_and_kernel_gradient_are_those_of_the_energy() {
        let mut rng = Rng(21);
        for f in closed_shell_fixtures(&["H2O", "HCN", "Ni(CO)4"]) {
            let k = kernels(&f);
            let l = &f.s.layout;
            let q = f.populations("energy_density").shell_charges;
            for p in densities(&mut rng, &f).into_iter().take(2) {
                let w = kernel_weights(l, &k, &f.metric, &p, &q).unwrap();
                let h = 1e-4;
                let ds = rng.symmetric(l.n_ao());
                let sp = &f.metric + &ds * faer::Scale(h);
                let sm = &f.metric - &ds * faer::Scale(h);
                let fd = (energy(&f, &k, &sp, &p, &q) - energy(&f, &k, &sm, &p, &q)) / (2.0 * h);
                let an = frob(&w.overlap, &ds);
                let dev_s = (fd - an).abs() / an.abs().max(1.0);
                let dg = rng.symmetric(l.n_shells());
                let mut kp = k.clone();
                let mut km = k.clone();
                kp.mfx += &dg * faer::Scale(h);
                km.mfx -= &dg * faer::Scale(h);
                let fd = (energy(&f, &kp, &f.metric, &p, &q) - energy(&f, &km, &f.metric, &p, &q))
                    / (2.0 * h);
                let dev_g = (fd - frob(&w.mfx_kernel, &dg)).abs();
                let dk = Mat::from_fn(l.n_atoms(), l.n_atoms(), |a, b| {
                    if a == b {
                        0.0
                    } else {
                        1.0 + (a + b) as f64
                    }
                });
                let mut kp = k.clone();
                let mut km = k.clone();
                kp.bond_order += &dk * faer::Scale(h);
                km.bond_order -= &dk * faer::Scale(h);
                let fd = (energy(&f, &kp, &f.metric, &p, &q) - energy(&f, &km, &f.metric, &p, &q))
                    / (2.0 * h);
                let dev_k = (fd - frob(&w.bond_order_kernel, &dk)).abs();
                // The kernel gradient.
                let g = kernel_gradient(params(), l, &f.s.coords, &w).unwrap();
                let mut dev_r = 0.0_f64;
                for a in 0..l.n_atoms() {
                    for x in 0..3 {
                        let e = |s: f64| {
                            let mut c = f.s.coords.clone();
                            c[a][x] += s;
                            let kk = ExchangeKernels::new(params(), l, &c).unwrap();
                            energy(&f, &kk, &f.metric, &p, &q)
                        };
                        let fd = (e(h) - e(-h)) / (2.0 * h);
                        dev_r = dev_r.max((fd - g[a][x]).abs());
                    }
                }
                println!(
                    "{} {:?}: dE/dS {dev_s:.1e} dE/dG {dev_g:.1e} dE/dK {dev_k:.1e} kernel gradient {dev_r:.1e}",
                    f.name(),
                    p.kind()
                );
                assert!(dev_s <= 1e-9 && dev_g <= 1e-9 && dev_k <= 1e-9 && dev_r <= 1e-7);
            }
        }
    }

    /// The result does not depend on the number of threads (no parallel reductions here; the
    /// matrix products of faer are deterministic for a fixed size).
    #[test]
    fn the_exchange_is_independent_of_the_thread_count() {
        let f = closed_shell_fixtures(&["Ni(CO)4"]).pop().unwrap();
        let k = kernels(&f);
        let q = f.populations("energy_density").shell_charges;
        let p = f.density("energy_density");
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let a = one.install(|| evaluate(&f.s.layout, &k, &f.metric, &p, &q).unwrap());
        let b = four.install(|| evaluate(&f.s.layout, &k, &f.metric, &p, &q).unwrap());
        assert_eq!(a.0, b.0);
        assert_eq!(a.2, b.2);
        assert!(sub(&a.1, &b.1).iter().all(|x| *x == 0.0));
    }
}
