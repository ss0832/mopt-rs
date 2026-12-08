//! The four coordination numbers of g-xTB 2.0.1 (spec §2) and their derivatives.
//!
//! `CN_A = sum_{B != A} count(R_AB) * cut(R_AB)`, `count = 1/2 [1 + erf(-k (R - Rc) / Rc^p)]`:
//!
//! | kind | `k` | `Rc` | `p` | radii | cutoff here | gxtb-rs 0.5.2 |
//! |---|---|---|---|---|---|---|
//! | [`CnKind::Gxtb`] | 2.068 | `rcov_A + rcov_B` | 1 | `pa_cn_rcov` | 25 Bohr | hard 25 (`coordination.rs` `gxtb_erf_coordination_numbers`) |
//! | [`CnKind::Basis`] | 3.75 | `R_A + R_B` | 1 | `qvszp_cov_radii` | 25 Bohr | none (`integrals/state_generation.rs` `qvszp_mctc_erf_coordination_numbers`) |
//! | [`CnKind::Eeqbc`] | 2 | `cov_A + cov_B` | 0.75 | `eeqbc_cov_radii` | 25 Bohr | none (`formula/eeqbc.rs` `eeqbc_cn_qloc`) |
//! | [`CnKind::RevD4`] | 7.5 | `R_A + R_B` | 1 | `d4_covalent_rad_d3` | 40 Bohr | hard 40 (`calculator/assembly.rs`, `d4_erf_coordination_numbers(.., 7.5, 40.0)`) |
//!
//! All radii in Bohr. The revD4 count is the plain erf count (no electronegativity factor) and
//! is not cut at the largest reference CN, as in gxtb-rs. Its cutoff follows gxtb-rs (40 Bohr),
//! not the 30 Bohr of the 2.0.1 program (`D4SREV_CUTOFF_CN`, spec §2).
//!
//! The program's hard cutoffs make the energy discontinuous; here `cut` is the infinitely
//! smooth switch of [`crate::pes::native::switching::switch_off`] from the cutoff to
//! [`CUTOFF_WIDTH`] beyond it (not axtb's quintic smoothstep, spec §10). At the cutoff the
//! count of every pair of elements is below `1e-20` (a test checks it), so the switch, a hard
//! cutoff and no cutoff (gxtb-rs's basis and EEQ-BC CNs) agree to far below the precision of
//! the energy.
//!
//! Every count is a function of the distance written over [`GxtbScalar`]: the Jacobian and
//! the second derivatives come from AD of the count in `R` (hyper-dual numbers) and the
//! derivatives of `R = |R_A - R_B|` in closed form.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Mat;

use super::params::GxtbParams;
use super::scalar::GxtbScalar;
use crate::error::{MoptError, MoptResult};
use crate::math::ad::HyperDual;
use crate::pes::native::switching::switch_off;

/// Width (Bohr) of the switch that replaces the program's hard cutoffs.
pub const CUTOFF_WIDTH: f64 = 1.0;

/// Distances below this (Bohr) are coincident atoms and skipped (gxtb-rs `r <= 1e-12`).
const MIN_DISTANCE: f64 = 1e-12;

/// Which coordination number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CnKind {
    /// The g-xTB CN: H0 self-energies (raw), repulsion, `mu^(1)`, `U^(2)`, AES dipole scale
    /// (smoothed square root).
    Gxtb,
    /// The basis CN of the effective charges.
    Basis,
    /// The CN of EEQ-BC.
    Eeqbc,
    /// The revD4 CN.
    RevD4,
}

impl CnKind {
    /// `(k, p, cutoff in Bohr)` of the counting function.
    pub const fn constants(self) -> (f64, f64, f64) {
        match self {
            Self::Gxtb => (2.068, 1.0, 25.0),
            Self::Basis => (3.75, 1.0, 25.0),
            Self::Eeqbc => (2.0, 0.75, 25.0),
            Self::RevD4 => (7.5, 1.0, 40.0),
        }
    }

    /// The radius of element `z` of this CN (Bohr).
    pub fn radius(self, params: &GxtbParams, z: u8) -> f64 {
        match self {
            Self::Gxtb => params.cn_radius(z),
            Self::Basis => params.basis_cn_radius(z),
            Self::Eeqbc => params.eeqbc(z)[6],
            Self::RevD4 => params.d4_cn_radius(z),
        }
    }

    /// The distance from which the count is exactly zero (cutoff plus switch).
    pub const fn range(self) -> f64 {
        self.constants().2 + CUTOFF_WIDTH
    }
}

/// The counting function of one pair at distance `r` with `rc = R_A + R_B`, including the
/// smooth cutoff. In the order of operations of gxtb-rs (`d4_erf_count`, `erf_count`):
/// `s = k (r - rc) / rc^p`, `count = 0.5 (1 + erf(-s))`.
///
/// Test: against the closed form and its AD derivatives; continuity of the value and two
/// derivatives across the switch.
pub fn count<T: GxtbScalar>(kind: CnKind, r: T, rc: f64) -> T {
    let (k, p, cutoff) = kind.constants();
    if r.val() >= cutoff + CUTOFF_WIDTH {
        return T::zero();
    }
    let s = T::from_f64(k) * (r - T::from_f64(rc)) / T::from_f64(rc.powf(p));
    let raw = T::from_f64(0.5) * (T::one() + (-s).erf());
    raw * switch_off(r, cutoff, cutoff + CUTOFF_WIDTH)
}

/// `(count, d count/dr, d^2 count/dr^2)` at distance `r` (hyper-dual numbers in `r`).
pub fn count_derivatives(kind: CnKind, r: f64, rc: f64) -> (f64, f64, f64) {
    let y = count(
        kind,
        HyperDual {
            f0: r,
            f1: 1.0,
            f2: 1.0,
            f12: 0.0,
        },
        rc,
    );
    (y.f0, y.f1, y.f12)
}

/// Check the input and give the radii of the atoms.
fn radii(
    kind: CnKind,
    params: &GxtbParams,
    numbers: &[u8],
    coords: &[[f64; 3]],
) -> MoptResult<Vec<f64>> {
    if numbers.len() != coords.len() {
        return Err(MoptError::calc(format!(
            "g-xTB CN: {} atomic numbers for {} positions",
            numbers.len(),
            coords.len()
        )));
    }
    numbers
        .iter()
        .map(|&z| {
            GxtbParams::check_element(z)?;
            Ok(kind.radius(params, z))
        })
        .collect()
}

/// The pairs `A < B` within the range of the count: `(A, B, R_A - R_B, R)`.
fn pairs(kind: CnKind, coords: &[[f64; 3]]) -> Vec<(usize, usize, [f64; 3], f64)> {
    let range = kind.range();
    let mut out = Vec::new();
    for a in 0..coords.len() {
        for b in a + 1..coords.len() {
            let d = [
                coords[a][0] - coords[b][0],
                coords[a][1] - coords[b][1],
                coords[a][2] - coords[b][2],
            ];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r > MIN_DISTANCE && r < range {
                out.push((a, b, d, r));
            }
        }
    }
    out
}

/// The coordination numbers of `kind` for atoms `numbers` at `coords` (Bohr).
///
/// Test: hand-checkable diatomics; the g-xTB, basis and revD4 CNs against gxtb-rs
/// (`tests/golden/gxtb_intermediates.json`).
pub fn coordination_numbers(
    kind: CnKind,
    params: &GxtbParams,
    numbers: &[u8],
    coords: &[[f64; 3]],
) -> MoptResult<Vec<f64>> {
    let rad = radii(kind, params, numbers, coords)?;
    let mut cn = vec![0.0; numbers.len()];
    for (a, b, _, r) in pairs(kind, coords) {
        let c = count(kind, r, rad[a] + rad[b]);
        cn[a] += c;
        cn[b] += c;
    }
    Ok(cn)
}

/// The Jacobian of a CN as a list of pairs: for the pair `(A, B)`, `A < B`, the vector
/// `g = d count(R_AB) / d R_A` (`= -d/d R_B`), which enters `dCN_A` and `dCN_B` alike.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CnJacobian {
    /// `(A, B, d count / d R_A)`.
    pub pairs: Vec<(usize, usize, [f64; 3])>,
}

impl CnJacobian {
    /// Add `sum_A de_dcn[A] dCN_A/dR` to `grad`.
    pub fn contract(&self, de_dcn: &[f64], grad: &mut [[f64; 3]]) {
        for &(a, b, g) in &self.pairs {
            let w = de_dcn[a] + de_dcn[b];
            for k in 0..3 {
                grad[a][k] += w * g[k];
                grad[b][k] -= w * g[k];
            }
        }
    }

    /// `dCN` (`m x n_atoms`) along the displacements `u` (`m x 3 n_atoms`, one per row).
    pub fn along(&self, u: &Mat<f64>) -> Mat<f64> {
        let mut out = Mat::<f64>::zeros(u.nrows(), u.ncols() / 3);
        let mut d = vec![0.0; u.nrows()];
        for &(a, b, g) in &self.pairs {
            d.fill(0.0);
            for (k, f) in g.iter().enumerate() {
                let (ua, ub) = (u.col_as_slice(3 * a + k), u.col_as_slice(3 * b + k));
                for (o, (x, y)) in d.iter_mut().zip(ua.iter().zip(ub)) {
                    *o += f * (x - y);
                }
            }
            for c in [a, b] {
                for (o, x) in out.col_as_slice_mut(c).iter_mut().zip(&d) {
                    *o += x;
                }
            }
        }
        out
    }

    /// The adjoint of [`Self::along`]: `sum_A w_A dCN_A/dR` for every row of `w` (`m x
    /// n_atoms`), added to `out` (`m x 3 n_atoms`).
    pub fn contract_rows(&self, w: &Mat<f64>, out: &mut Mat<f64>) {
        let mut f = vec![0.0; w.nrows()];
        for &(a, b, g) in &self.pairs {
            for (o, (x, y)) in f
                .iter_mut()
                .zip(w.col_as_slice(a).iter().zip(w.col_as_slice(b)))
            {
                *o = x + y;
            }
            for (k, e) in g.iter().enumerate() {
                for (o, x) in out.col_as_slice_mut(3 * a + k).iter_mut().zip(&f) {
                    *o += e * x;
                }
                for (o, x) in out.col_as_slice_mut(3 * b + k).iter_mut().zip(&f) {
                    *o -= e * x;
                }
            }
        }
    }

    /// `dCN/dx` along Cartesian coordinate `3 atom + axis` (one value per atom).
    pub fn column(&self, atom: usize, axis: usize, n_atoms: usize) -> Vec<f64> {
        let mut out = vec![0.0; n_atoms];
        for &(a, b, g) in &self.pairs {
            let sign = if a == atom {
                1.0
            } else if b == atom {
                -1.0
            } else {
                continue;
            };
            out[a] += sign * g[axis];
            out[b] += sign * g[axis];
        }
        out
    }
}

/// The CNs and their Jacobian.
pub fn with_jacobian(
    kind: CnKind,
    params: &GxtbParams,
    numbers: &[u8],
    coords: &[[f64; 3]],
) -> MoptResult<(Vec<f64>, CnJacobian)> {
    let rad = radii(kind, params, numbers, coords)?;
    let mut cn = vec![0.0; numbers.len()];
    let mut jac = CnJacobian::default();
    for (a, b, d, r) in pairs(kind, coords) {
        // The value in f64 (hyper-dual division rounds differently), so that the CNs are
        // those of `coordination_numbers` bit for bit.
        let c = count(kind, r, rad[a] + rad[b]);
        let (_, dc, _) = count_derivatives(kind, r, rad[a] + rad[b]);
        cn[a] += c;
        cn[b] += c;
        if dc != 0.0 {
            let f = dc / r;
            jac.pairs.push((a, b, [f * d[0], f * d[1], f * d[2]]));
        }
    }
    Ok((cn, jac))
}

/// `sum_A de_dcn[A] d^2 CN_A / dR dR`, the `3N x 3N` second-derivative contraction. Per pair,
/// with `u = (R_A - R_B) / R`, the `3 x 3` block `h = f'' u u^T + f'/R (1 - u u^T)` enters
/// `(A, A)` and `(B, B)` with weight `w = de_dcn[A] + de_dcn[B]` and `(A, B)`, `(B, A)` with
/// `-w` (`f'`, `f''` by hyper-dual numbers in `R`).
///
/// Test: against central differences of [`CnJacobian::contract`].
pub fn contract_second(
    kind: CnKind,
    params: &GxtbParams,
    numbers: &[u8],
    coords: &[[f64; 3]],
    de_dcn: &[f64],
) -> MoptResult<Mat<f64>> {
    let rad = radii(kind, params, numbers, coords)?;
    if de_dcn.len() != numbers.len() {
        return Err(MoptError::calc(format!(
            "g-xTB CN: {} weights for {} atoms",
            de_dcn.len(),
            numbers.len()
        )));
    }
    let n = 3 * numbers.len();
    let mut out = Mat::<f64>::zeros(n, n);
    for (a, b, d, r) in pairs(kind, coords) {
        let w = de_dcn[a] + de_dcn[b];
        if w == 0.0 {
            continue;
        }
        let (_, d1, d2) = count_derivatives(kind, r, rad[a] + rad[b]);
        let u = [d[0] / r, d[1] / r, d[2] / r];
        for i in 0..3 {
            for j in 0..3 {
                let delta = if i == j { 1.0 } else { 0.0 };
                // `u_i u_j` in one order, so that the block is symmetric bit for bit.
                let uu = u[i.min(j)] * u[i.max(j)];
                let h = w * (d2 * uu + d1 / r * (delta - uu));
                out[(3 * a + i, 3 * a + j)] += h;
                out[(3 * b + i, 3 * b + j)] += h;
                out[(3 * a + i, 3 * b + j)] -= h;
                out[(3 * b + i, 3 * a + j)] -= h;
            }
        }
    }
    Ok(out)
}

/// The coordination numbers of `kind` at variable positions (generic over the scalar; the
/// third derivatives push jets of order three through).
pub fn coordination_numbers_of<T: GxtbScalar>(
    kind: CnKind,
    params: &GxtbParams,
    numbers: &[u8],
    coords: &[[T; 3]],
) -> MoptResult<Vec<T>> {
    let real: Vec<[f64; 3]> = coords.iter().map(|x| x.map(|v| v.val())).collect();
    let rad = radii(kind, params, numbers, &real)?;
    let mut cn = vec![T::zero(); numbers.len()];
    for (a, b, _, _) in pairs(kind, &real) {
        let d: [T; 3] = std::array::from_fn(|k| coords[a][k] - coords[b][k]);
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let c = count(kind, r, rad[a] + rad[b]);
        cn[a] += c;
        cn[b] += c;
    }
    Ok(cn)
}

impl CnJacobian {
    /// The dense Jacobian `dCN/dR` (`N x 3N`).
    pub fn dense(&self, n_atoms: usize) -> Mat<f64> {
        let mut out = Mat::<f64>::zeros(n_atoms, 3 * n_atoms);
        for &(a, b, g) in &self.pairs {
            for k in 0..3 {
                for row in [a, b] {
                    out[(row, 3 * a + k)] += g[k];
                    out[(row, 3 * b + k)] -= g[k];
                }
            }
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) mod tests {
    use super::*;
    use crate::core_infra::json::JsonValue;
    use crate::math::ad::Dual;

    const KINDS: [CnKind; 4] = [CnKind::Gxtb, CnKind::Basis, CnKind::Eeqbc, CnKind::RevD4];

    fn params() -> &'static GxtbParams {
        GxtbParams::get().unwrap()
    }

    /// A small distorted molecule: C, N, O, H, H, Fe (Bohr).
    pub(crate) fn test_molecule() -> (Vec<u8>, Vec<[f64; 3]>) {
        (
            vec![6, 7, 8, 1, 1, 26],
            vec![
                [0.0, 0.0, 0.0],
                [2.6, 0.3, -0.1],
                [-1.2, 2.2, 0.4],
                [-1.1, -1.7, 0.6],
                [3.9, 1.6, 0.9],
                [1.4, -1.0, 3.6],
            ],
        )
    }

    #[test]
    fn a_diatomic_at_the_radius_sum_has_one_half_per_atom() {
        let p = params();
        for kind in KINDS {
            for (za, zb) in [(1, 1), (6, 8), (26, 17), (92, 9)] {
                let rc = kind.radius(p, za) + kind.radius(p, zb);
                let cn = coordination_numbers(
                    kind,
                    p,
                    &[za, zb],
                    &[[0.1, -0.2, 0.3], [0.1, -0.2, 0.3 + rc]],
                )
                .unwrap();
                assert!((cn[0] - 0.5).abs() < 1e-15, "{kind:?} {za} {zb}: {}", cn[0]);
                assert!((cn[1] - 0.5).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn atoms_far_apart_do_not_count() {
        let p = params();
        for kind in KINDS {
            let far = kind.range() + 0.5;
            let cn = coordination_numbers(kind, p, &[6, 1], &[[0.0; 3], [far, 0.0, 0.0]]).unwrap();
            assert_eq!(cn, vec![0.0, 0.0]);
            let (_, jac) = with_jacobian(kind, p, &[6, 1], &[[0.0; 3], [far, 0.0, 0.0]]).unwrap();
            assert!(jac.pairs.is_empty());
        }
    }

    /// The count at the cutoff is negligible for every pair of elements, so the switch (and
    /// the hard cutoff or none of gxtb-rs) does not change any CN.
    #[test]
    fn the_count_is_negligible_at_the_cutoff() {
        let p = params();
        for kind in KINDS {
            let cutoff = kind.constants().2;
            let max = (1..=103).map(|z| kind.radius(p, z)).fold(0.0, f64::max);
            let (k, pw, _) = kind.constants();
            let raw = 0.5 * libm::erfc(k * (cutoff - 2.0 * max) / (2.0 * max).powf(pw));
            assert!(raw < 1e-20, "{kind:?}: {raw}");
        }
    }

    #[test]
    fn the_count_is_the_closed_form_and_smooth_across_the_switch() {
        for kind in KINDS {
            let (k, pw, cutoff) = kind.constants();
            let rc = 3.1;
            for r in [0.7, 2.0, 3.1, 4.4, 9.0] {
                let s: f64 = k * (r - rc) / rc.powf(pw);
                let exact = 0.5 * (1.0 + libm::erf(-s));
                let d1 = -k / rc.powf(pw) * std::f64::consts::FRAC_2_SQRT_PI * (-s * s).exp() * 0.5;
                let d2 = -2.0 * s * k / rc.powf(pw) * d1;
                let (c, dc, ddc) = count_derivatives(kind, r, rc);
                // Relative 1e-12: one rounding of s, amplified by 2 s^2 in the erf tail.
                assert!((c - exact).abs() <= 1e-12 * exact, "{kind:?} {r}");
                assert!((dc - d1).abs() <= 1e-12 * d1.abs(), "{kind:?} {r}");
                assert!((ddc - d2).abs() <= 1e-12 * d2.abs() + 1e-15, "{kind:?} {r}");
                let dual = count(kind, Dual::variable(r), rc);
                assert!((dual.eps - dc).abs() <= 1e-12 * dc.abs());
                assert!((dual.re - c).abs() <= 1e-12 * c);
                assert!((count(kind, r, rc) - exact).abs() <= 1e-12 * exact);
            }
            // A steep count (rc large, so the value at the switch is visible): value and two
            // derivatives continuous at both ends of the switch.
            let rc = 0.9 * cutoff;
            for edge in [cutoff, cutoff + CUTOFF_WIDTH] {
                let lo = count_derivatives(kind, edge - 1e-9, rc);
                let hi = count_derivatives(kind, edge + 1e-9, rc);
                assert!((lo.0 - hi.0).abs() < 1e-8, "{kind:?}");
                assert!((lo.1 - hi.1).abs() < 1e-6, "{kind:?}");
                assert!((lo.2 - hi.2).abs() < 1e-4, "{kind:?}");
            }
        }
    }

    fn energy(kind: CnKind, w: &[f64], numbers: &[u8], coords: &[[f64; 3]]) -> f64 {
        let cn = coordination_numbers(kind, params(), numbers, coords).unwrap();
        cn.iter().zip(w).map(|(c, w)| c * w).sum()
    }

    #[test]
    fn the_gradient_contraction_is_the_derivative() {
        let (numbers, coords) = test_molecule();
        let w = [0.3, -1.1, 0.7, 2.0, -0.4, 0.9];
        let h = 1e-5;
        for kind in KINDS {
            let (cn, jac) = with_jacobian(kind, params(), &numbers, &coords).unwrap();
            assert_eq!(
                cn,
                coordination_numbers(kind, params(), &numbers, &coords).unwrap()
            );
            let mut grad = vec![[0.0; 3]; numbers.len()];
            jac.contract(&w, &mut grad);
            for a in 0..numbers.len() {
                for k in 0..3 {
                    let mut xp = coords.clone();
                    let mut xm = coords.clone();
                    xp[a][k] += h;
                    xm[a][k] -= h;
                    let fd = (energy(kind, &w, &numbers, &xp) - energy(kind, &w, &numbers, &xm))
                        / (2.0 * h);
                    assert!(
                        (fd - grad[a][k]).abs() < 1e-9,
                        "{kind:?} {a} {k}: {fd} {}",
                        grad[a][k]
                    );
                    // The column of the Jacobian is the derivative of every CN.
                    let col = jac.column(a, k, numbers.len());
                    let cp = coordination_numbers(kind, params(), &numbers, &xp).unwrap();
                    let cm = coordination_numbers(kind, params(), &numbers, &xm).unwrap();
                    for b in 0..numbers.len() {
                        assert!(((cp[b] - cm[b]) / (2.0 * h) - col[b]).abs() < 1e-9);
                    }
                }
            }
        }
    }

    #[test]
    fn the_second_derivative_contraction_is_the_derivative_of_the_first() {
        let (numbers, coords) = test_molecule();
        let w = [0.3, -1.1, 0.7, 2.0, -0.4, 0.9];
        let h = 1e-5;
        let n = numbers.len();
        for kind in KINDS {
            let hess = contract_second(kind, params(), &numbers, &coords, &w).unwrap();
            let grad_at = |x: &[[f64; 3]]| {
                let (_, jac) = with_jacobian(kind, params(), &numbers, x).unwrap();
                let mut g = vec![[0.0; 3]; n];
                jac.contract(&w, &mut g);
                g
            };
            for a in 0..n {
                for k in 0..3 {
                    let mut xp = coords.clone();
                    let mut xm = coords.clone();
                    xp[a][k] += h;
                    xm[a][k] -= h;
                    let (gp, gm) = (grad_at(&xp), grad_at(&xm));
                    for b in 0..n {
                        for l in 0..3 {
                            let fd = (gp[b][l] - gm[b][l]) / (2.0 * h);
                            let an = hess[(3 * b + l, 3 * a + k)];
                            assert!((fd - an).abs() < 1e-7, "{kind:?} {a}{k} {b}{l}: {fd} {an}");
                            assert_eq!(an, hess[(3 * a + k, 3 * b + l)]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_jacobian_is_translation_invariant() {
        let (numbers, coords) = test_molecule();
        let n = numbers.len();
        for kind in KINDS {
            let (_, jac) = with_jacobian(kind, params(), &numbers, &coords).unwrap();
            for k in 0..3 {
                let mut sum = vec![0.0; n];
                for a in 0..n {
                    for (s, c) in sum.iter_mut().zip(jac.column(a, k, n)) {
                        *s += c;
                    }
                }
                assert!(sum.iter().all(|s| s.abs() < 1e-15), "{kind:?}: {sum:?}");
            }
        }
    }

    #[test]
    fn mismatched_input_is_refused() {
        let p = params();
        assert!(coordination_numbers(CnKind::Gxtb, p, &[1, 1], &[[0.0; 3]]).is_err());
        assert!(coordination_numbers(CnKind::Gxtb, p, &[104], &[[0.0; 3]]).is_err());
        assert!(contract_second(
            CnKind::Gxtb,
            p,
            &[1, 1],
            &[[0.0; 3], [1.0, 0.0, 0.0]],
            &[1.0]
        )
        .is_err());
    }

    /// The cases of `tests/golden/gxtb_intermediates.json`.
    pub(crate) fn intermediates() -> Vec<JsonValue> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/golden/gxtb_intermediates.json"
        );
        let text = std::fs::read_to_string(path).unwrap();
        let doc = JsonValue::parse(&text).unwrap();
        doc.get("cases")
            .and_then(JsonValue::as_array)
            .unwrap()
            .to_vec()
    }

    pub(crate) fn numbers_of(v: &JsonValue, key: &str) -> Vec<f64> {
        v.get(key)
            .and_then(JsonValue::as_array)
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    }

    pub(crate) fn geometry(case: &JsonValue) -> (Vec<u8>, Vec<[f64; 3]>) {
        let z: Vec<u8> = numbers_of(case, "numbers")
            .iter()
            .map(|&z| z as u8)
            .collect();
        let x = numbers_of(case, "positions_bohr");
        let coords = (0..z.len())
            .map(|a| [x[3 * a], x[3 * a + 1], x[3 * a + 2]])
            .collect();
        (z, coords)
    }

    /// The basis CN against gxtb-rs's own (`basis_cn_input` of the CLI, all digits); the
    /// g-xTB and revD4 CNs against gxtb-rs's printed values (4 and 6 decimals); all four
    /// against the generator's implementation of the formula of gxtb-rs.
    #[test]
    fn the_coordination_numbers_are_those_of_gxtb_rs() {
        let p = params();
        for case in intermediates() {
            let name = case
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap()
                .to_string();
            let (z, x) = geometry(&case);
            let basis = coordination_numbers(CnKind::Basis, p, &z, &x).unwrap();
            for (a, b) in basis.iter().zip(numbers_of(&case, "basis_cn")) {
                assert!((a - b).abs() <= 1e-14 * b.abs().max(1.0), "{name}: {a} {b}");
            }
            let gxtb = coordination_numbers(CnKind::Gxtb, p, &z, &x).unwrap();
            for (a, b) in gxtb.iter().zip(numbers_of(&case, "gxtb_cn_printed")) {
                assert!((a - b).abs() <= 0.5e-4 + 1e-12, "{name}: {a} {b}");
            }
            let d4 = coordination_numbers(CnKind::RevD4, p, &z, &x).unwrap();
            for (a, b) in d4.iter().zip(numbers_of(&case, "revd4_cn_printed")) {
                assert!((a - b).abs() <= 0.5e-6 + 1e-12, "{name}: {a} {b}");
            }
            let formula = case.get("formula").unwrap();
            for (kind, key) in [
                (CnKind::Gxtb, "cn_gxtb"),
                (CnKind::Basis, "cn_basis"),
                (CnKind::Eeqbc, "cn_eeqbc"),
                (CnKind::RevD4, "cn_revd4"),
            ] {
                let cn = coordination_numbers(kind, p, &z, &x).unwrap();
                for (a, b) in cn.iter().zip(numbers_of(formula, key)) {
                    assert!(
                        (a - b).abs() <= 1e-14 * b.abs().max(1.0),
                        "{name} {key}: {a} {b}"
                    );
                }
            }
        }
    }
}
