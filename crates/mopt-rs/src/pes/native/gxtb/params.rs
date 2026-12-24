//! Typed view of the g-xTB 2.0.1 parameters.
//!
//! The tables live in `crate::parameters::gxtb` (generated from axtb 0.2.0's
//! `crates/gxtb/tests/reference_v2/params/*.json`; spec §3). This module is the only place
//! that knows their array names: every accessor names the array it reads. Element arguments
//! are atomic numbers `z` (1 to 103; the revD4 accessors also take 104 to 118; from
//! [`super::caps::FIRST_KIND`] on the kinds of model substituents); `shell` is
//! the index of the shell within its atom in q-vSZP order (0-based, [`super::basis`]); arrays
//! `ps_*` are `[z - 1][shell]`, `pa_*` are `[z - 1]`, `pg_*` are `[l]`. Every table equals the
//! corresponding array of gxtb-rs 0.5.2 (`data/parameters/*.tsv`) bit for bit, except
//! `vdw_pair_radii_packed`, which gxtb-rs stores in Bohr (`VDW_RAD_PACKED * AATOAU`, also bit
//! for bit). In every element the shell index equals the angular momentum
//! (`qvszp.ang_shell[z][s] = s`), so the `pg_*` arrays read by `l` (here) and by shell
//! (gxtb-rs `tb3_kshell(shell0)`, `h0_kshell(shell0)`) agree.
//!
//! Accessors index the tables directly: they assume an element checked by
//! [`GxtbParams::check_element`] and a shell below [`GxtbParams::n_shells`].
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::OnceLock;

use super::caps::{kind_of, CapParameter, Caps};
use crate::error::{MoptError, MoptResult};
use crate::parameters::gxtb as t;

/// Highest atomic number with parameters.
pub const MAX_Z: u8 = 103;

/// Number of points of the revD4 imaginary-frequency grid (dftd4's 23-point trapezoid grid).
pub const D4_FREQUENCIES: usize = 23;

/// Highest atomic number of the revD4 reference tables.
pub const D4_MAX_Z: u8 = 118;

/// The g-xTB 2.0.1 parameter set.
#[derive(Debug, Clone)]
pub struct GxtbParams {
    /// Trapezoid weights of the revD4 frequency grid.
    d4_weights: [f64; D4_FREQUENCIES],
    /// The model substituents ([`super::caps`]).
    pub(super) caps: Caps,
}

/// The q-vSZP primitives of one shell (`tblite_basis_qvszp_mp_{exponents,coefficients,
/// coefficients_env,n_prim}_`, axtb `hamiltonian.json` `qvszp.{exponents,c0,c1,n_prim}`):
/// the contraction coefficient of primitive `i` is `c0[i] + c1[i] q_eff` (v1.1 §3.2).
#[derive(Debug, Clone, Copy)]
pub struct QvszpPrimitives<'a> {
    /// Exponents `alpha_i` (Bohr^-2).
    pub exponents: &'a [f64],
    /// Constant parts `c0_i` of the coefficients.
    pub c0: &'a [f64],
    /// Charge parts `c1_i` of the coefficients.
    pub c1: &'a [f64],
}

/// Index of element `z` in the `[z - 1]` tables.
#[inline]
fn e(z: u8) -> usize {
    usize::from(z).saturating_sub(1)
}

/// Packed index of the unordered pair `(l, l')` in a 10-entry table, from a 1-based `lidx`.
#[inline]
fn packed_l(lidx: &[[u8; 4]; 4], l: usize, lp: usize) -> usize {
    usize::from(lidx[l][lp]).saturating_sub(1)
}

/// The trapezoid weights of a grid: `w_i = (x_{i+1} - x_{i-1}) / 2`, half intervals at the ends.
fn trapezoid_weights(x: &[f64; D4_FREQUENCIES]) -> [f64; D4_FREQUENCIES] {
    let mut w = [0.0; D4_FREQUENCIES];
    for i in 0..D4_FREQUENCIES - 1 {
        let half = 0.5 * (x[i + 1] - x[i]);
        w[i] += half;
        w[i + 1] += half;
    }
    w
}

/// The first inconsistency of the tables, if any.
fn table_error() -> Option<String> {
    for z in 1..=MAX_Z {
        let i = e(z);
        let n = usize::from(t::PA_NSHELL[i]);
        if n == 0 || n > 4 || n > usize::from(t::QVSZP_NSHELL[i]) {
            return Some(format!("Z = {z}: {n} shells"));
        }
        for s in 0..n {
            let l = usize::from(t::QVSZP_ANG_SHELL[i][s]);
            let n_prim = usize::from(t::QVSZP_N_PRIM[i][s]);
            if l > 3 || n_prim == 0 || n_prim > 12 {
                return Some(format!("Z = {z}, shell {s}: l = {l}, {n_prim} primitives"));
            }
            if t::QVSZP_EXPONENTS[i][s][..n_prim].iter().any(|&a| a <= 0.0)
                || t::PS_H0_QVSZP_EXP_SCAL[i][s] <= 0.0
            {
                return Some(format!(
                    "Z = {z}, shell {s}: exponent or exponent scale <= 0"
                ));
            }
        }
        if usize::from(t::PA_NACP[i]) > 4 {
            return Some(format!("Z = {z}: {} ACP projectors", t::PA_NACP[i]));
        }
    }
    for z in 1..=D4_MAX_Z {
        if usize::from(t::D4SREV_REFN[e(z)]) > 7 {
            return Some(format!(
                "Z = {z}: {} revD4 references",
                t::D4SREV_REFN[e(z)]
            ));
        }
    }
    None
}

impl GxtbParams {
    /// The parameter set, after checking that the tables are complete.
    pub fn get() -> MoptResult<&'static GxtbParams> {
        static CHECK: OnceLock<Option<String>> = OnceLock::new();
        static PARAMS: OnceLock<GxtbParams> = OnceLock::new();
        if let Some(msg) = CHECK.get_or_init(table_error) {
            return Err(MoptError::calc(format!("g-xTB parameter tables: {msg}")));
        }
        Ok(PARAMS.get_or_init(|| GxtbParams {
            d4_weights: trapezoid_weights(&t::D4_FREQ),
            caps: Caps::none(),
        }))
    }

    /// Refuse elements without parameters. (The numbers of model substituents, [`super::caps`],
    /// are made by [`Caps::numbers`] alone, for kinds there are.)
    pub fn check_element(z: u8) -> MoptResult<()> {
        if (1..=MAX_Z).contains(&z) || kind_of(z).is_some() {
            Ok(())
        } else {
            Err(MoptError::unsupported(format!(
                "g-xTB has parameters for Z = 1 to {MAX_Z}, not Z = {z}"
            )))
        }
    }

    /// Index of an atom of the number `z` in the `[z - 1]` tables: that of its element.
    #[inline]
    fn at(&self, z: u8) -> usize {
        e(self.element(z))
    }

    // ---- basis (spec §3.3, v1.1 §3.2) ----

    /// Shells of the element: `pa_nshell`. They are the first `pa_nshell` q-vSZP shells, which
    /// are exactly the q-vSZP shells with `ps_reference_occ > 1e-12` that gxtb-rs keeps
    /// (`integrals/basis.rs` `build_shell_basis`; checked for every element by a test).
    pub fn n_shells(&self, z: u8) -> usize {
        usize::from(t::PA_NSHELL[self.at(z)])
    }

    /// Angular momentum of a shell: `qvszp.ang_shell`.
    pub fn shell_l(&self, z: u8, shell: usize) -> usize {
        usize::from(t::QVSZP_ANG_SHELL[self.at(z)][shell])
    }

    /// Primitives of a shell: `qvszp.exponents`, `qvszp.c0`, `qvszp.c1` (`qvszp.n_prim`).
    pub fn qvszp_primitives(&self, z: u8, shell: usize) -> QvszpPrimitives<'_> {
        let i = self.at(z);
        let n = usize::from(t::QVSZP_N_PRIM[i][shell]);
        QvszpPrimitives {
            exponents: &t::QVSZP_EXPONENTS[i][shell][..n],
            c0: &t::QVSZP_C0[i][shell][..n],
            c1: &t::QVSZP_C1[i][shell][..n],
        }
    }

    /// Weights `(k0, k1, k2, k3)` of the effective charge of the SCF basis:
    /// `qvszp.k0` (= 1), `qvszp.k1` (= k_q2), `qvszp.k2` (= k_cn), `qvszp.k3` (= k_qcn).
    pub fn qvszp_qeff_weights(&self, z: u8) -> [f64; 4] {
        let i = self.at(z);
        [
            t::QVSZP_K0[i],
            t::QVSZP_K1[i],
            t::QVSZP_K2[i],
            t::QVSZP_K3[i],
        ]
    }

    /// Radius of the basis CN (Bohr): `qvszp.cov_radii` (`qvszp_cov_radii`).
    pub fn basis_cn_radius(&self, z: u8) -> f64 {
        t::QVSZP_COV_RADII[self.at(z)]
    }

    /// Reference shell occupation `n0_l`: `ps_reference_occ`.
    pub fn reference_occupation(&self, z: u8, shell: usize) -> f64 {
        t::PS_REFERENCE_OCC[self.at(z)][shell]
    }

    /// Aufbau valence electrons of a shell `Z_l`: `ps_tb1_zeffsh` (integers stored as real).
    pub fn shell_valence_electrons(&self, z: u8, shell: usize) -> f64 {
        t::PS_TB1_ZEFFSH[self.at(z)][shell]
    }

    // ---- coordination numbers (spec §2) ----

    /// Radius of the g-xTB CN (Bohr): `pa_cn_rcov`.
    pub fn cn_radius(&self, z: u8) -> f64 {
        t::PA_CN_RCOV[self.at(z)]
    }

    /// Radius of the revD4 CN (Bohr): `d4_covalent_rad_d3` (4/3 Pyykko radius, CODATA 2018;
    /// gxtb-rs `mctc_covrad_d3`). Z = 1 to 118.
    pub fn d4_cn_radius(&self, z: u8) -> f64 {
        t::D4_COVALENT_RAD_D3[self.at(z)]
    }

    // ---- shared vdW pair radius (spec §3.2) ----

    /// Scale `s_A` of the shared vdW pair radius: `pa_rvdw_scale`.
    pub fn rvdw_scale(&self, z: u8) -> f64 {
        t::PA_RVDW_SCALE[self.at(z)]
    }

    /// The D3 pair radius `R^D3_AB` (Bohr): mctc-lib `vdwrad` (`VDW_RAD_PACKED`, Angstrom,
    /// packed lower triangle `hi (hi - 1) / 2 + lo - 1`) times `AATOAU`; symmetric. Bit for bit
    /// gxtb-rs `vdw_pair_radii_packed`.
    pub fn d3_pair_radius(&self, za: u8, zb: u8) -> f64 {
        let (za, zb) = (self.element(za), self.element(zb));
        let (hi, lo) = (usize::from(za.max(zb)), usize::from(za.min(zb)));
        t::VDW_RAD_PACKED[(hi * (hi.saturating_sub(1)) / 2 + lo).saturating_sub(1)] * t::AATOAU
    }

    // ---- H0 (spec §4.5, §4.5.1) ----

    /// Self-energy `se_l` (Hartree): `ps_h0_selfenergy`.
    pub fn h0_selfenergy(&self, z: u8, shell: usize) -> f64 {
        t::PS_H0_SELFENERGY[self.at(z)][shell] + self.cap_value(z, CapParameter::Level)
    }

    /// CN slope of the self-energy (Hartree): `ps_h0_selfenergy_cn`.
    pub fn h0_selfenergy_cn(&self, z: u8, shell: usize) -> f64 {
        t::PS_H0_SELFENERGY_CN[self.at(z)][shell]
    }

    /// Exponent scale of the H0 basis: `ps_h0_qvszp_exp_scal`.
    pub fn h0_exponent_scale(&self, z: u8, shell: usize) -> f64 {
        t::PS_H0_QVSZP_EXP_SCAL[self.at(z)][shell]
    }

    /// Scales `(k0, k2, k3)` of the effective charge of the H0 basis:
    /// `pa_h0_qvszp_k0_scal`, `pa_h0_qvszp_k2_scal`, `pa_h0_qvszp_k3_scal` (k1 unscaled).
    pub fn h0_qeff_scales(&self, z: u8) -> [f64; 3] {
        let i = self.at(z);
        [
            t::PA_H0_QVSZP_K0_SCAL[i],
            t::PA_H0_QVSZP_K2_SCAL[i],
            t::PA_H0_QVSZP_K3_SCAL[i],
        ]
    }

    /// Distance-polynomial strength `kp_A`: `pa_h0_shpoly2`.
    pub fn h0_shpoly(&self, z: u8) -> f64 {
        t::PA_H0_SHPOLY2[self.at(z)]
    }

    /// Diatomic-frame scales `(sigma, pi, delta)`: `ps_h0_diat_scale` (3 x 103).
    pub fn h0_diatomic_scales(&self, z: u8) -> [f64; 3] {
        let [sigma, pi, delta] = t::PS_H0_DIAT_SCALE[self.at(z)];
        [
            sigma * self.cap_value(z, CapParameter::Sigma),
            pi * self.cap_value(z, CapParameter::Pi),
            delta,
        ]
    }

    /// Anisotropy strength: `pa_h0_dip_scale`.
    pub fn h0_dipole_scale(&self, z: u8) -> f64 {
        t::PA_H0_DIP_SCALE[self.at(z)]
    }

    /// Radius of the distance polynomial (Bohr), tblite `get_rad`: `d4_covalent_rad_d3 * 0.75
    /// / aatoau * 1.889725949` (in that order; `constants.h0_rad_factor`) with the overrides
    /// H 0.7615595574470001, F 0.9448629745, Ne 1.15273282889. Bit for bit gxtb-rs
    /// `pa_h0_anisotropy_radius` (another order of the factors is not).
    pub fn h0_radius(&self, z: u8) -> f64 {
        let z = self.element(z);
        if let Some(&(_, r)) = t::H0_RAD_OVERRIDES.iter().find(|(zo, _)| *zo == z) {
            return r;
        }
        let [scale, aatoau, factor] = t::H0_RAD_FACTOR;
        t::D4_COVALENT_RAD_D3[self.at(z)] * scale / aatoau * factor
    }

    // ---- ACP (spec §4.6) ----

    /// Number of ACP projectors: `pa_nacp`.
    pub fn acp_count(&self, z: u8) -> usize {
        usize::from(t::PA_NACP[self.at(z)])
    }

    /// Angular momentum of projector `k`: `pa_l_acp`.
    pub fn acp_l(&self, z: u8, k: usize) -> usize {
        usize::from(t::PA_L_ACP[self.at(z)][k])
    }

    /// Weight of projector `k` (Hartree, signed): `ps_acp_level`.
    pub fn acp_level(&self, z: u8, k: usize) -> f64 {
        t::PS_ACP_LEVEL[self.at(z)][k] + self.cap_value(z, CapParameter::Acp(k))
    }

    /// Exponent of projector `k` (Bohr^-2): `ps_acp_exp`.
    pub fn acp_exponent(&self, z: u8, k: usize) -> f64 {
        t::PS_ACP_EXP[self.at(z)][k]
    }

    // ---- classical terms (spec §4.3, §4.4) ----

    /// Atomic increment (Hartree): `pa_increment`.
    pub fn increment(&self, z: u8) -> f64 {
        t::PA_INCREMENT[self.at(z)]
    }

    /// Repulsion parameters `(alpha, roffset, zeff, cn, q, k1)`: `pa_rep_alpha`,
    /// `pa_rep_roffset`, `pa_rep_zeff`, `pa_rep_cn`, `pa_rep_q`, `pa_rep_k1`.
    pub fn repulsion(&self, z: u8) -> [f64; 6] {
        let i = self.at(z);
        [
            t::PA_REP_ALPHA[i],
            t::PA_REP_ROFFSET[i],
            t::PA_REP_ZEFF[i] * self.cap_value(z, CapParameter::Repulsion),
            t::PA_REP_CN[i],
            t::PA_REP_Q[i],
            t::PA_REP_K1[i],
        ]
    }

    // ---- Coulomb and spin (spec §4.7-§4.12) ----

    /// First-order chemical potential `mu0_l`: `ps_tb1_ipea`.
    pub fn ipea(&self, z: u8, shell: usize) -> f64 {
        t::PS_TB1_IPEA[self.at(z)][shell] + self.cap_value(z, CapParameter::Potential)
    }

    /// CN factor of the first order: `pa_tb1_ipea_cn`.
    pub fn ipea_cn(&self, z: u8) -> f64 {
        t::PA_TB1_IPEA_CN[self.at(z)]
    }

    /// Shell factor of the second-order Hubbard parameter: `ps_tb2_shell_hubbard`.
    pub fn shell_hubbard(&self, z: u8, shell: usize) -> f64 {
        t::PS_TB2_SHELL_HUBBARD[self.at(z)][shell]
    }

    /// Element hardness (factor of `U^(2)` and `U^x`): `pa_hubbard_parameter`.
    pub fn hubbard(&self, z: u8) -> f64 {
        t::PA_HUBBARD_PARAMETER[self.at(z)]
    }

    /// CN factor of the second-order Hubbard parameter: `pa_tb2_hubbard_cn`.
    pub fn hubbard_cn(&self, z: u8) -> f64 {
        t::PA_TB2_HUBBARD_CN[self.at(z)]
    }

    /// Third-order Hubbard derivative `Gamma_A`: `pa_tb3_hubbard_derivs`.
    pub fn hubbard_derivative(&self, z: u8) -> f64 {
        t::PA_TB3_HUBBARD_DERIVS[self.at(z)]
    }

    /// Third-order shell factors by `l`: `pg_tb3_kshell` = (1, 1.15, 1.3, 1.45).
    pub fn third_order_kshell(&self, l: usize) -> f64 {
        t::PG_TB3_KSHELL[l]
    }

    /// Fourth-order shell factors by `l`: `pg_tb4_kshell` = (1, 1.15, 1.3, 1.45).
    pub fn fourth_order_kshell(&self, l: usize) -> f64 {
        t::PG_TB4_KSHELL[l]
    }

    /// CN scale of the AES dipoles: `pa_aes_dip_scale`.
    pub fn aes_dipole_scale(&self, z: u8) -> f64 {
        t::PA_AES_DIP_SCALE[self.at(z)]
    }

    /// Spin scale `k^W_A`: `pa_wll_scale`.
    pub fn spin_scale(&self, z: u8) -> f64 {
        t::PA_WLL_SCALE[self.at(z)]
    }

    /// Spin constant `W0_{l l'}` (Hartree) by angular momenta: `spin_constants_wb97mv`
    /// (packed ss, sp, sd, sf, pp, pd, pf, dd, df, ff; `spin_lidx`); unscaled (gxtb-rs
    /// `spin_coupling_value` multiplies by `pa_wll_scale`).
    pub fn spin_constant(&self, z: u8, l: usize, lp: usize) -> f64 {
        t::SPIN_CONSTANTS_WB97MV[self.at(z)][packed_l(&t::SPIN_LIDX, l, lp)]
    }

    // ---- exchange (spec §4.13, §4.13.1, §4.14) ----

    /// Shell factor of the exchange Hubbard parameter: `ps_fock_shell_hubbard`.
    pub fn exchange_shell_hubbard(&self, z: u8, shell: usize) -> f64 {
        t::PS_FOCK_SHELL_HUBBARD[self.at(z)][shell]
    }

    /// Averaging exponent `xi_l`: `ps_fock_avg_exp`.
    pub fn exchange_average_exponent(&self, z: u8, shell: usize) -> f64 {
        t::PS_FOCK_AVG_EXP[self.at(z)][shell]
    }

    /// Off-diagonal factors `G_l`: `pg_fock_offdiag_l` = (0.05, 2.5, 2.5, 2.5).
    pub fn exchange_offdiagonal(&self, l: usize) -> f64 {
        t::PG_FOCK_OFFDIAG_L[l]
    }

    /// Charge scaling `kq_l` of the onsite integrals: `pg_fock_kq` = (1.1, 0.55, 0.275, 0.1375).
    pub fn exchange_charge_scaling(&self, l: usize) -> f64 {
        t::PG_FOCK_KQ[l]
    }

    /// Onsite exchange integral `Lambda0_{l l'}` (Hartree): `onecxints` (103 x 10, packed with
    /// `onecxints_lidx`, `ss` = 0).
    pub fn onsite_exchange(&self, z: u8, l: usize, lp: usize) -> f64 {
        t::ONECXINTS[self.at(z)][packed_l(&t::ONECXINTS_LIDX, l, lp)]
    }

    /// Bond-order correction `(cscale, crad)`: `pa_fock_cscale`, `pa_fock_crad`.
    pub fn bond_order(&self, z: u8) -> [f64; 2] {
        let i = self.at(z);
        [t::PA_FOCK_CSCALE[i], t::PA_FOCK_CRAD[i]]
    }

    // ---- EEQ-BC (spec §4.1) ----

    /// EEQ-BC element parameters `(chi, eta, rad, kcnchi, kqchi, cap, cov_radius, avg_cn,
    /// rvdw_scale)`: `eeqbc.{chi, eta, rad, kcnchi, kqchi, cap, cov_radii, avg_cn,
    /// rvdw_scale}`.
    pub fn eeqbc(&self, z: u8) -> [f64; 9] {
        let i = self.at(z);
        [
            t::EEQBC_CHI[i],
            t::EEQBC_ETA[i],
            t::EEQBC_RAD[i],
            t::EEQBC_KCNCHI[i],
            t::EEQBC_KQCHI[i],
            t::EEQBC_CAP[i],
            t::EEQBC_COV_RADII[i],
            t::EEQBC_AVG_CN[i],
            t::EEQBC_RVDW_SCALE[i],
        ]
    }

    /// Pauling electronegativity of the local charge (`com::pen` of v1.1 §3.4): `PAULING_EN`,
    /// multicharge's values with the actinide overrides already applied (Fr 0.8, Ac 1.0, Th,
    /// Pa, U, Am 1.1, Np, Pu, Bk, Lr 1.2, the other actinides 1.3). For every Z = 1 to 103 the
    /// same values as gxtb-rs `eeqbc_en_normalized` before its division by 3.98; gxtb-rs's raw
    /// `PAULING_EN` differs for Fr and the actinides only because it applies these overrides
    /// in code.
    pub fn eeqbc_electronegativity(&self, z: u8) -> f64 {
        t::PAULING_EN[self.at(z)]
    }

    // ---- revD4 (spec §4.15, v1.1 §4.15); Z = 1 to 118 ----

    /// `sqrt(Z) <r4>/<r2>` of dftd4: `d4_sqrt_z_r4_over_r2` (gxtb-rs `r4r2`).
    pub fn d4_r4r2(&self, z: u8) -> f64 {
        t::D4_SQRT_Z_R4_OVER_R2[self.at(z)]
    }

    /// Charge function `a + b tanh(c q + d)`: `d4_tanh_params`.
    pub fn d4_tanh(&self, z: u8) -> [f64; 4] {
        t::D4_TANH_PARAMS[self.at(z)]
    }

    /// Pair weighting factor of the Gaussian CN weights: `d4_weight_factors` (symmetric).
    pub fn d4_weight_factor(&self, za: u8, zb: u8) -> f64 {
        t::D4_WEIGHT_FACTORS[self.at(zb)][self.at(za)]
    }

    /// Reference systems of an element: `d4srev_refn`.
    pub fn d4_reference_count(&self, z: u8) -> usize {
        usize::from(t::D4SREV_REFN[self.at(z)])
    }

    /// Reference `r`: `(refcovcn, refcn, gxtbq, gxtbh, hcount, ascale, refsys)` from
    /// `d4srev_refcovcn`, `d4srev_refcn`, `d4srev_gxtbq`, `d4srev_gxtbh`, `d4srev_hcount`,
    /// `d4srev_ascale`, `d4srev_refsys` (the 1-based secondary system, 0 for none, as a real).
    pub fn d4_reference(&self, z: u8, r: usize) -> [f64; 7] {
        let i = self.at(z);
        [
            t::D4SREV_REFCOVCN[i][r],
            t::D4SREV_REFCN[i][r],
            t::D4SREV_GXTBQ[i][r],
            t::D4SREV_GXTBH[i][r],
            t::D4SREV_HCOUNT[i][r],
            t::D4SREV_ASCALE[i][r],
            f64::from(t::D4SREV_REFSYS[i][r]),
        ]
    }

    /// Polarizability of reference `r` on the frequency grid: `d4srev_alphaiw`.
    pub fn d4_alpha(&self, z: u8, r: usize) -> &[f64] {
        &t::D4SREV_ALPHAIW[self.at(z)][r]
    }

    /// Polarizability of secondary system `system` (1-based, the `refsys` of a reference) and
    /// its scale: `d4srev_secaiw`, `d4srev_sscale`; empty and 0 for `system` 0 (none).
    pub fn d4_secondary(&self, system: usize) -> (&[f64], f64) {
        match system.checked_sub(1) {
            Some(s) => (&t::D4SREV_SECAIW[s], t::D4SREV_SSCALE[s]),
            None => (&[], 0.0),
        }
    }

    /// The trapezoid weights of the frequency grid `d4_freq`: `w_i = (x_{i+1} - x_{i-1}) / 2`
    /// with half intervals at the ends, so that `sum_i w_i f_i` is gxtb-rs's
    /// `d4_dynamic_polarizability_integral` without its `3/pi`.
    pub fn d4_frequency_weights(&self) -> &[f64] {
        &self.d4_weights
    }

    /// The frequency grid itself: `d4_freq`.
    pub fn d4_frequencies(&self) -> &[f64] {
        &t::D4_FREQ
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> MoptResult<&'static GxtbParams> {
        GxtbParams::get()
    }

    /// Spot values (bit for bit) against gxtb-rs 0.5.2 `data/parameters/*.tsv`: radii
    /// (`pa_cn_rcov`, `qvszp_cov_radii`, `mctc_covrad_d3`, `pa_h0_anisotropy_radius`),
    /// `pa_increment`, `pa_rvdw_scale`, `p_k0..3`, `pa_h0_qvszp_k{0,2,3}_scal`, the first
    /// primitive of shell 0, `ps_h0_selfenergy`, `ps_h0_qvszp_exp_scal`, `ps_reference_occ`
    /// of shell 0, the EEQ-BC element parameters, `pa_nshell`, `n_prim` of shell 0.
    #[allow(clippy::type_complexity)]
    const SPOTS: [(
        u8,
        [f64; 6],
        [f64; 4],
        [f64; 3],
        [f64; 6],
        [f64; 9],
        usize,
        usize,
    ); 5] = [
        (
            1,
            [
                0.48233654155,
                0.54802052521,
                0.8062831465047213,
                0.7615595574470001,
                0.0,
                0.5291772109044924,
            ],
            [1.0, 0.2272460655, 0.4237989919, -0.1482235383],
            [0.7401773802, 0.6129511778, -0.001937087],
            [
                337.0050122185,
                0.00087979514,
                0.000529639723,
                -0.2089753705,
                1.0620846674,
                1.0,
            ],
            [
                1.5191499066,
                9.0582061511,
                0.9839410084,
                4.4968302538,
                1.3303531125,
                2.5216276196,
                0.5436839451,
                0.39211,
                1.0,
            ],
            1,
            8,
        ),
        (
            6,
            [
                0.923476885,
                1.41729446175,
                1.8897261246204402,
                1.41729446175,
                -34.8674300187,
                0.5291772109044924,
            ],
            [1.0, -0.0173073504, 0.9021610088, 0.0462480322],
            [0.8045707711, 0.7905355159, -0.0597381241],
            [
                2.2086276291,
                -0.627873064073,
                0.0005347158,
                -0.2965405682,
                1.1130996849,
                1.03539398945965,
            ],
            [
                1.4041145025,
                -3.2271175403,
                0.1365739315,
                0.8208173413,
                2.9350024757,
                6.1415957539,
                1.27782321495,
                1.66914,
                1.0,
            ],
            2,
            6,
        ),
        (
            8,
            [
                0.8398755159,
                1.19052734787,
                1.5873699446811698,
                1.19052734787,
                -69.4274172207,
                0.5715113877768518,
            ],
            [1.0, 0.0118176989, 0.3137107221, 0.1795566137],
            [0.776861648, 0.5528879874, -0.7374267949],
            [
                3.4835949431,
                -0.61204972225,
                -0.0011087352,
                -0.5112963121,
                1.0279753385,
                1.67303036949422,
            ],
            [
                1.968035346,
                -0.5638967716,
                0.2531042155,
                1.6642055948,
                1.7424233175,
                7.3478606982,
                1.2735583239,
                0.87181,
                1.08,
            ],
            2,
            6,
        ),
        (
            26,
            [
                1.34323314995,
                1.9653149869600002,
                2.620420226140344,
                1.9653149869600002,
                -1260.5405924092,
                0.5820949319949418,
            ],
            [1.0, 0.3426408669, 0.3765445274, -0.2086478372],
            [1.161107489, 0.9707348786, 1.2392829398],
            [
                1.6572154176,
                0.04894009129,
                0.001340051783,
                -0.2331003677,
                1.1042352123,
                0.69728345857713,
            ],
            [
                0.0315198954,
                -1.2361272649,
                0.2690020498,
                -1.2595036774,
                3.1846380268,
                2.6587878078,
                1.51077061275,
                1.51284,
                1.1,
            ],
            3,
            5,
        ),
        (
            92,
            [
                1.28023801125,
                2.89128070197,
                3.8550412942256984,
                2.89128070197,
                -474.8470340116,
                0.5291772109044924,
            ],
            [1.0, 0.1694553742, 1.32913621, -0.0609937959],
            [0.3054776986, 1.150451477, 1.6879558084],
            [
                6.5230465662,
                -0.115444939446,
                0.0,
                -0.1904251875,
                0.9381961758,
                0.755434050788275,
            ],
            [
                -0.7509765459,
                0.0575588392,
                0.4151244844,
                -2.7965359657,
                5.2292772742,
                2.4653267014,
                1.92571043985,
                1.75498,
                1.0,
            ],
            4,
            7,
        ),
    ];

    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits()
    }

    #[test]
    fn the_accessors_return_the_gxtb_rs_values_bit_for_bit() -> MoptResult<()> {
        let p = params()?;
        for (z, radii, k, ks, shell0, eeq, nshell, nprim) in SPOTS {
            let got = [
                p.cn_radius(z),
                p.basis_cn_radius(z),
                p.d4_cn_radius(z),
                p.h0_radius(z),
                p.increment(z),
                p.rvdw_scale(z),
            ];
            assert!(radii.iter().zip(got).all(|(&a, b)| same(a, b)), "Z {z}");
            assert!(k
                .iter()
                .zip(p.qvszp_qeff_weights(z))
                .all(|(&a, b)| same(a, b)));
            assert!(ks.iter().zip(p.h0_qeff_scales(z)).all(|(&a, b)| same(a, b)));
            let prim = p.qvszp_primitives(z, 0);
            let got = [
                prim.exponents[0],
                prim.c0[0],
                prim.c1[0],
                p.h0_selfenergy(z, 0),
                p.h0_exponent_scale(z, 0),
                p.reference_occupation(z, 0),
            ];
            assert!(shell0.iter().zip(got).all(|(&a, b)| same(a, b)), "Z {z}");
            assert!(
                eeq.iter().zip(p.eeqbc(z)).all(|(&a, b)| same(a, b)),
                "Z {z}"
            );
            assert_eq!(p.n_shells(z), nshell);
            assert_eq!(prim.exponents.len(), nprim);
            assert_eq!(prim.c0.len(), nprim);
            assert_eq!(prim.c1.len(), nprim);
        }
        // Packed tables (gxtb-rs `spin_constants_wb97mv`, `onecxints`, `weight_factors`).
        assert!(same(p.spin_constant(8, 0, 1), -0.038212));
        assert!(same(p.spin_constant(8, 1, 0), -0.038212));
        assert!(same(p.onsite_exchange(26, 1, 2), 0.0080952));
        assert!(same(p.onsite_exchange(26, 2, 1), 0.0080952));
        assert!(same(p.d4_weight_factor(6, 8), 3.245669643));
        assert!(same(p.d4_weight_factor(8, 6), 3.245669643));
        Ok(())
    }

    #[test]
    fn shell_counts_and_angular_momenta() -> MoptResult<()> {
        let p = params()?;
        // s, sp, sp, spd, spdf.
        for (z, n) in [(1, 1), (6, 2), (8, 2), (26, 3), (92, 4)] {
            assert_eq!(p.n_shells(z), n);
            for s in 0..n {
                assert_eq!(p.shell_l(z, s), s);
            }
        }
        // Every element: the shell index is its angular momentum, and the shells are those
        // gxtb-rs keeps (q-vSZP shells with a reference occupation above 1e-12).
        for z in 1..=MAX_Z {
            let kept: Vec<usize> = (0..usize::from(t::QVSZP_NSHELL[e(z)]).min(4))
                .filter(|&s| p.reference_occupation(z, s) > 1e-12)
                .collect();
            assert_eq!(kept, (0..p.n_shells(z)).collect::<Vec<_>>(), "Z {z}");
            for s in 0..p.n_shells(z) {
                assert_eq!(p.shell_l(z, s), s);
                assert!(p.h0_exponent_scale(z, s) > 0.0);
            }
        }
        Ok(())
    }

    #[test]
    fn the_pair_radius_is_symmetric_and_in_bohr() -> MoptResult<()> {
        let p = params()?;
        // gxtb-rs `vdw_pair_radii_packed` (Bohr).
        for (za, zb, r) in [
            (6, 8, 4.8560292224371455),
            (26, 1, 4.71033133822891),
            (92, 92, 8.260748781165795),
            (1, 1, 4.123949321759188),
        ] {
            assert!(same(p.d3_pair_radius(za, zb), r), "{za} {zb}");
            assert!(same(p.d3_pair_radius(zb, za), r), "{zb} {za}");
        }
        // The Angstrom value of the table times AATOAU: H-H 2.1823 A, the first entry.
        assert!(same(p.d3_pair_radius(1, 1), 2.1823 * t::AATOAU));
        for za in 1..=MAX_Z {
            for zb in 1..=MAX_Z {
                assert!(same(p.d3_pair_radius(za, zb), p.d3_pair_radius(zb, za)));
            }
        }
        assert!(same(
            p.d3_pair_radius(MAX_Z, MAX_Z),
            t::VDW_RAD_PACKED[5355] * t::AATOAU
        ));
        Ok(())
    }

    #[test]
    fn the_h0_radius_has_its_overrides() -> MoptResult<()> {
        let p = params()?;
        assert!(same(p.h0_radius(1), 0.7615595574470001));
        assert!(same(p.h0_radius(9), 0.9448629745));
        assert!(same(p.h0_radius(10), 1.15273282889));
        // Without an override: the formula, in its order (gxtb-rs `pa_h0_anisotropy_radius`).
        assert!(same(p.h0_radius(6), 1.41729446175));
        assert!(same(p.h0_radius(26), 1.9653149869600002));
        assert!(same(
            p.h0_radius(2),
            t::D4_COVALENT_RAD_D3[1] * 0.75 / t::AATOAU * 1.889725949
        ));
        Ok(())
    }

    #[test]
    fn the_d4_tables() -> MoptResult<()> {
        let p = params()?;
        let w = p.d4_frequency_weights();
        let x = p.d4_frequencies();
        assert_eq!(w.len(), D4_FREQUENCIES);
        // The weights integrate a linear function exactly.
        let exact = 0.5 * (x[22] * x[22] - x[0] * x[0]);
        let sum: f64 = w.iter().zip(x).map(|(w, x)| w * x).sum();
        assert!((sum - exact).abs() < 1e-12 * exact);
        assert_eq!(p.d4_reference_count(1), 2);
        assert_eq!(p.d4_alpha(1, 0).len(), D4_FREQUENCIES);
        let sys = p.d4_reference(1, 0)[6] as usize;
        assert_eq!(sys, 1);
        let (alpha, scale) = p.d4_secondary(sys);
        assert_eq!(alpha.len(), D4_FREQUENCIES);
        assert!(same(scale, 0.5));
        assert!(p.d4_secondary(0).0.is_empty());
        assert!(p.d4_cn_radius(118) > 0.0);
        Ok(())
    }

    #[test]
    fn the_pauling_values_carry_the_actinide_overrides() -> MoptResult<()> {
        let p = params()?;
        // gxtb-rs `eeqbc_en_normalized` before its division: its raw table (which still has
        // Fr 0.79 and the unmodified actinides) with the overrides applied in code. Every
        // element from Fr on; below Fr the raw tables agree.
        let actinides = [
            0.8, 0.9, 1.0, 1.1, 1.1, 1.1, 1.2, 1.2, 1.1, 1.3, 1.2, 1.3, 1.3, 1.3, 1.3, 1.3, 1.2,
        ];
        for (z, en) in (87..=MAX_Z).zip(actinides) {
            assert!(same(p.eeqbc_electronegativity(z), en), "Z {z}");
        }
        assert!(same(p.eeqbc_electronegativity(9), 3.98));
        assert!(same(p.eeqbc_electronegativity(86), 2.2));
        Ok(())
    }

    #[test]
    fn elements_outside_the_tables_are_refused() {
        assert!(GxtbParams::check_element(0).is_err());
        assert!(GxtbParams::check_element(104).is_err());
        assert!(GxtbParams::check_element(1).is_ok());
        assert!(GxtbParams::check_element(103).is_ok());
    }
}
