//! Spin-block densities of the four references, their Mulliken populations, and the Fock
//! matrices of population potentials.
//!
//! **Spin blocks.** `P^{st}_mu,nu = sum_i n_i c^s_mu,i conj(c^t_nu,i)` (`s, t` in alpha,
//! beta); `P^{ts} = (P^{st})^dagger`. The four references hold
//!
//! - [`SpinDensity::Restricted`]: the total `P = 2 P^aa` (`P^aa = P^bb`, `P^ab = 0`);
//! - [`SpinDensity::Collinear`]: `P^aa`, `P^bb` real (U, and RO at its ROKS densities);
//! - [`SpinDensity::General`]: `P^aa`, `P^bb`, `P^ab` complex (G; `P^aa`, `P^bb` Hermitian).
//!
//! **Fock blocks** ([`SpinFock`]) are the derivatives `F^{st}_mu,nu = dE / dP^{ts}_nu,mu` in the
//! same representation; R holds `F = dE/dP` of the total density (`= F^aa` at `P^aa = P^bb`).
//!
//! **Populations** (Mulliken, spec §1.2, v1.1 §4.9; gxtb-rs `scf.rs`
//! `mulliken_shell_charges`, `integrals/aes_build.rs` `build_aes_atomic_multipoles_with_parity`),
//! with `S` the overlap (without gxtb-rs's shift of its diagonal, [`OVERLAP_SHIFT`]) and sums
//! over the AOs `mu` of a shell or atom:
//!
//! - shell charges `q_s = n0_s - sum_{mu in s} Re[(P^aa S + P^bb S)_mu,mu]`, atomic charges
//!   `q_A = sum_{s in A} q_s`;
//! - shell magnetization vectors `m_s,k = sum_{mu in s} Re (rho_k S)_mu,mu` of the Hermitian
//!   magnetization densities `rho_k = sum_st sigma_k^{ts} P^{st}` (`m = Tr(rho sigma)` with
//!   `rho^{st} = P^{st}` read as `<s|rho|t>`): `rho_x = P^ab + P^ba`, `rho_y = i (P^ab - P^ba)`,
//!   `rho_z = P^aa - P^bb` (R: 0; collinear: z only). For a pair-symmetric `P^ab` these are
//!   `(2 Re (P^ab S), -2 Im (P^ab S), Re (P^aa S - P^bb S))`. (The skeleton's QUESTION on the
//!   sign of `m_y`: it follows from this convention; the spin term and exchange are invariant
//!   under global rotations, so only covariance matters, which the tests check.)
//! - atomic dipoles `d_A = -sum_{mu in A, nu} Re P_mu,nu D^k_mu,nu` and traceless quadrupoles
//!   `Q_A = -sum_{mu in A, nu} Re P_mu,nu Q^kl_mu,nu` of the total density (operators about the
//!   row atom: gxtb-rs splits an off-atom pair half and half between the two atoms with the
//!   gauge at each, which for a symmetric `P` is the same sum).
//!
//! **Potentials** ([`Potentials`]) are the derivatives of the population terms with respect to
//! these populations; [`fock_of_potentials`] turns them into Fock blocks: charge channel
//! `F^aa = F^bb += -1/2 (v_mu + v_nu) S_mu,nu - 1/2 (u_A . D_mu,nu + u_B . D_nu,mu) - ...`
//! (`v` the shell potential of the AO's shell, `u` the dipole potential of the row atom,
//! quadrupole alike), magnetization channel `F^{st} += 1/2 (w_mu + w_nu) . sigma^{st} S_mu,nu`
//! with the Pauli matrices (collinear: `F^aa += 1/2 (w^z_mu + w^z_nu) S`, `F^bb -=` the same).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt::Write as _;

use faer::{c64, Mat};

use super::basis::BasisLayout;
use super::geometry::GeometryLayer;
use super::integrals::MultipoleIntegrals;
use super::scalar::GxtbScalar;
use crate::error::{MoptError, MoptResult};

/// Atomic magnetizations below this size (e) are printed as `-` (no direction).
pub const MAGNETIZATION_PRINT_THRESHOLD: f64 = 1e-4;

/// A spin-block density (AO basis).
#[derive(Debug, Clone, PartialEq)]
pub enum SpinDensity {
    /// The total density of a closed shell.
    Restricted(Mat<f64>),
    /// Two real spin blocks.
    Collinear {
        /// `P^aa`.
        alpha: Mat<f64>,
        /// `P^bb`.
        beta: Mat<f64>,
    },
    /// All spin blocks of a two-component density.
    General {
        /// `P^aa` (Hermitian).
        aa: Mat<c64>,
        /// `P^ab` (`P^ba = (P^ab)^dagger`).
        ab: Mat<c64>,
        /// `P^bb` (Hermitian).
        bb: Mat<c64>,
    },
}

impl SpinDensity {
    /// Number of AOs.
    pub fn n_ao(&self) -> usize {
        match self {
            Self::Restricted(p) => p.nrows(),
            Self::Collinear { alpha, .. } => alpha.nrows(),
            Self::General { aa, .. } => aa.nrows(),
        }
    }

    /// The spin-summed real density `Re(P^aa + P^bb)` (the charge channel).
    pub fn total(&self) -> Mat<f64> {
        match self {
            Self::Restricted(p) => p.clone(),
            Self::Collinear { alpha, beta } => alpha + beta,
            Self::General { aa, bb, .. } => {
                Mat::from_fn(aa.nrows(), aa.ncols(), |i, j| aa[(i, j)].re + bb[(i, j)].re)
            }
        }
    }

    /// The same density in the representation of `kind` where it is one: R as collinear
    /// (`P/2` twice), R and collinear as general (real blocks, `P^ab = 0`). `None` for a
    /// narrowing.
    pub fn widened(&self, kind: DensityKind) -> Option<Self> {
        let n = self.n_ao();
        let complex = |m: &Mat<f64>| Mat::from_fn(n, n, |i, j| c64::new(m[(i, j)], 0.0));
        match (self, kind) {
            (Self::Restricted(_), DensityKind::Restricted)
            | (Self::Collinear { .. }, DensityKind::Collinear)
            | (Self::General { .. }, DensityKind::General) => Some(self.clone()),
            (Self::Restricted(p), DensityKind::Collinear) => {
                let half = Mat::from_fn(n, n, |i, j| 0.5 * p[(i, j)]);
                Some(Self::Collinear {
                    alpha: half.clone(),
                    beta: half,
                })
            }
            (Self::Restricted(p), DensityKind::General) => {
                let half = Mat::from_fn(n, n, |i, j| 0.5 * p[(i, j)]);
                Some(Self::General {
                    aa: complex(&half),
                    ab: Mat::zeros(n, n),
                    bb: complex(&half),
                })
            }
            (Self::Collinear { alpha, beta }, DensityKind::General) => Some(Self::General {
                aa: complex(alpha),
                ab: Mat::zeros(n, n),
                bb: complex(beta),
            }),
            _ => None,
        }
    }

    /// The representation.
    pub fn kind(&self) -> DensityKind {
        match self {
            Self::Restricted(_) => DensityKind::Restricted,
            Self::Collinear { .. } => DensityKind::Collinear,
            Self::General { .. } => DensityKind::General,
        }
    }
}

/// The representation of a density or Fock matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityKind {
    /// Total density only.
    Restricted,
    /// Two real spin blocks.
    Collinear,
    /// All spin blocks, complex.
    General,
}

/// Fock blocks in the representation of the density they belong to.
#[derive(Debug, Clone, PartialEq)]
pub enum SpinFock {
    /// `F = dE/dP` of a closed shell.
    Restricted(Mat<f64>),
    /// `F^aa`, `F^bb`.
    Collinear {
        /// `F^aa`.
        alpha: Mat<f64>,
        /// `F^bb`.
        beta: Mat<f64>,
    },
    /// `F^aa`, `F^ab`, `F^bb` (`F^ba = (F^ab)^dagger`).
    General {
        /// `F^aa`.
        aa: Mat<c64>,
        /// `F^ab`.
        ab: Mat<c64>,
        /// `F^bb`.
        bb: Mat<c64>,
    },
}

impl SpinFock {
    /// Zero blocks of `n` AOs in representation `kind`.
    pub fn zeros(kind: DensityKind, n: usize) -> Self {
        match kind {
            DensityKind::Restricted => Self::Restricted(Mat::zeros(n, n)),
            DensityKind::Collinear => Self::Collinear {
                alpha: Mat::zeros(n, n),
                beta: Mat::zeros(n, n),
            },
            DensityKind::General => Self::General {
                aa: Mat::zeros(n, n),
                ab: Mat::zeros(n, n),
                bb: Mat::zeros(n, n),
            },
        }
    }

    /// Add the spin-independent `m` to every diagonal spin block.
    pub fn add_charge_channel(&mut self, m: &Mat<f64>) {
        match self {
            Self::Restricted(f) => *f += m,
            Self::Collinear { alpha, beta } => {
                *alpha += m;
                *beta += m;
            }
            Self::General { aa, bb, .. } => {
                for j in 0..m.ncols() {
                    for i in 0..m.nrows() {
                        aa[(i, j)].re += m[(i, j)];
                        bb[(i, j)].re += m[(i, j)];
                    }
                }
            }
        }
    }
}

/// The Mulliken populations of a density, generic so that the population terms can be
/// differentiated by pushing dual numbers through them.
#[derive(Debug, Clone, PartialEq)]
pub struct Populations<T> {
    /// Shell charges `q_s` (e), per shell.
    pub shell_charges: Vec<T>,
    /// Atomic charges `q_A`, per atom (sums of the shell charges).
    pub atomic_charges: Vec<T>,
    /// Shell magnetization vectors `m_s` (e), per shell.
    pub shell_magnetization: Vec<[T; 3]>,
    /// Atomic dipoles `d_A` (e Bohr), per atom.
    pub dipoles: Vec<[T; 3]>,
    /// Atomic traceless quadrupoles `Q_A` (e Bohr^2), per atom.
    pub quadrupoles: Vec<[T; 6]>,
}

/// Derivatives of the population terms with respect to the [`Populations`] (same layout;
/// the atomic-charge potential is folded into the shell potential by the terms that use
/// atomic charges).
#[derive(Debug, Clone, PartialEq)]
pub struct Potentials<T> {
    /// `dE/dq_s`.
    pub shell: Vec<T>,
    /// `dE/dm_s`.
    pub magnetization: Vec<[T; 3]>,
    /// `dE/dd_A`.
    pub dipole: Vec<[T; 3]>,
    /// `dE/dQ_A`.
    pub quadrupole: Vec<[T; 6]>,
}

impl<T: GxtbScalar> Potentials<T> {
    /// Zero potentials of `layout`.
    pub fn zeros(layout: &BasisLayout) -> Self {
        let z = T::zero();
        Self {
            shell: vec![z; layout.n_shells()],
            magnetization: vec![[z; 3]; layout.n_shells()],
            dipole: vec![[z; 3]; layout.n_atoms()],
            quadrupole: vec![[z; 6]; layout.n_atoms()],
        }
    }
}

/// What the SCF adds to the diagonal of the overlap: nothing. The metric of g-xTB is the
/// overlap itself.
///
/// gxtb-rs adds 1e-8 to it (`integrals/mod.rs` `DEFAULT_OVERLAP_SHIFT`, applied in
/// `integrals/cycle_build.rs`; populations, shell-potential Fock map, exchange and
/// orthonormality), and mopt-rs did so until the gradients were compared with the official
/// program. The program does not: without the shift the energies of its reference molecules
/// agree to 2e-12 to 3e-10 Eh and their gradients to 2e-12 to 1e-9 Eh/Bohr (a few to 5e-9,
/// where its own SCF is converged no further); with it every energy is off by `1e-8 |Tr W|`
/// (5.2e-8 Eh for water, 4.2e-7 for caffeine, `W` the energy-weighted density) and every
/// gradient by about 2e-9. Against gxtb-rs the same difference appears with the other sign: the
/// tests against its reference data put its shift onto the overlap of their layer
/// (`functional::tests::gxtb_rs_layer`). The shift also kept the metric of a linearly
/// dependent basis regular; that is now the task of [`super::metric_floor`], which leaves every
/// ordinary structure alone.
pub const OVERLAP_SHIFT: f64 = 0.0;

/// The SCF metric of the overlap `overlap` (`S + OVERLAP_SHIFT I`, the overlap itself).
pub fn scf_metric(overlap: &Mat<f64>) -> Mat<f64> {
    let mut s = overlap.clone();
    for i in 0..s.nrows().min(s.ncols()) {
        s[(i, i)] += OVERLAP_SHIFT;
    }
    s
}

/// The real parts `(Re rho_x, Re rho_y, Re rho_z)` of the magnetization densities
/// `rho_k = sum_st sigma_k^{ts} P^{st}` (Hermitian: `rho_x = P^ab + P^ba`,
/// `rho_y = i (P^ab - P^ba)`, `rho_z = P^aa - P^bb`); `None` for R.
pub(super) fn magnetization_densities(density: &SpinDensity) -> Option<[Mat<f64>; 3]> {
    let n = density.n_ao();
    match density {
        SpinDensity::Restricted(_) => None,
        SpinDensity::Collinear { alpha, beta } => Some([
            Mat::zeros(n, n),
            Mat::zeros(n, n),
            Mat::from_fn(n, n, |i, j| alpha[(i, j)] - beta[(i, j)]),
        ]),
        SpinDensity::General { aa, ab, bb } => Some([
            Mat::from_fn(n, n, |i, j| ab[(i, j)].re + ab[(j, i)].re),
            Mat::from_fn(n, n, |i, j| -ab[(i, j)].im - ab[(j, i)].im),
            Mat::from_fn(n, n, |i, j| aa[(i, j)].re - bb[(i, j)].re),
        ]),
    }
}

/// `sum_{mu in s} (X M)_mu,mu` per shell `s` of `layout` (`M` symmetric).
fn shell_traces(layout: &BasisLayout, x: &Mat<f64>, m: &Mat<f64>) -> Vec<f64> {
    let n = x.nrows();
    let mut out = vec![0.0; layout.n_shells()];
    for (mu, &s) in layout.ao_shell.iter().enumerate() {
        let mut acc = 0.0;
        for nu in 0..n {
            acc += x[(mu, nu)] * m[(nu, mu)];
        }
        out[s] += acc;
    }
    out
}

/// `-sum_{mu in A, nu} X_mu,nu O_mu,nu` per atom `A`.
fn atom_moments(layout: &BasisLayout, x: &Mat<f64>, op: &Mat<f64>) -> Vec<f64> {
    let n = x.nrows();
    layout
        .atom_aos
        .iter()
        .map(|aos| {
            let mut acc = 0.0;
            for mu in aos.clone() {
                for nu in 0..n {
                    acc += x[(mu, nu)] * op[(mu, nu)];
                }
            }
            -acc
        })
        .collect()
}

/// The Mulliken populations of `density` with the metric `metric` (the SCF overlap with its
/// shift, [`scf_metric`]) and the moment integrals of `ints`; `n0` the reference shell
/// occupations, `None` for a density change (no `n0`). The workhorse of [`populations`] and
/// [`population_change`].
///
/// The magnetization is that of the Hermitian magnetization densities: `m_s,k = sum_{mu in s}
/// Re (rho_k S)_mu,mu` with `rho_k = sum_st sigma_k^{ts} P^{st}`, i.e. `m_x = sum Re (P^ab +
/// P^ba) S`, `m_y = -sum Im (P^ab + (P^ab)^T) S` (the module documentation's `2 Re (P^ab S)` and
/// `-2 Im (P^ab S)` symmetrized over the two AOs of a pair, which makes the Fock map
/// `1/2 (w_mu + w_nu) sigma^{st} S_mu,nu` its exact adjoint); collinear `m_z = sum ((P^aa -
/// P^bb) S)`, the program's spin population (gxtb-rs `DIAG_PRINT_SPIN_POP`).
pub fn mulliken(
    layout: &BasisLayout,
    metric: &Mat<f64>,
    ints: &MultipoleIntegrals,
    density: &SpinDensity,
    n0: Option<&[f64]>,
) -> MoptResult<Populations<f64>> {
    let n = layout.n_ao();
    if density.n_ao() != n || metric.nrows() != n || ints.overlap.nrows() != n {
        return Err(MoptError::calc(format!(
            "g-xTB populations: a density of {} AOs for a basis of {n}",
            density.n_ao()
        )));
    }
    let total = density.total();
    let pop = shell_traces(layout, &total, metric);
    let shell_charges: Vec<f64> = match n0 {
        Some(n0) => n0.iter().zip(&pop).map(|(r, p)| r - p).collect(),
        None => pop.iter().map(|p| -p).collect(),
    };
    let atomic_charges = layout
        .atom_shells
        .iter()
        .map(|r| r.clone().map(|s| shell_charges[s]).sum())
        .collect();
    let shell_magnetization = match magnetization_densities(density) {
        None => vec![[0.0; 3]; layout.n_shells()],
        Some(rho) => {
            let t: Vec<Vec<f64>> = rho
                .iter()
                .map(|r| shell_traces(layout, r, metric))
                .collect();
            (0..layout.n_shells())
                .map(|s| [t[0][s], t[1][s], t[2][s]])
                .collect()
        }
    };
    let d: Vec<Vec<f64>> = ints
        .dipole
        .iter()
        .map(|op| atom_moments(layout, &total, op))
        .collect();
    let q: Vec<Vec<f64>> = ints
        .quadrupole
        .iter()
        .map(|op| atom_moments(layout, &total, op))
        .collect();
    Ok(Populations {
        shell_charges,
        atomic_charges,
        shell_magnetization,
        dipoles: (0..layout.n_atoms())
            .map(|a| [d[0][a], d[1][a], d[2][a]])
            .collect(),
        quadrupoles: (0..layout.n_atoms())
            .map(|a| std::array::from_fn(|c| q[c][a]))
            .collect(),
    })
}

/// The Fock blocks of `potentials` in representation `kind` with the metric `metric` and the
/// moment integrals of `ints`: the exact adjoint of [`mulliken`] under the pairing
/// `dE = Re sum_st Tr(F^{st} dP^{ts})` (R: `Tr(F dP)` of the total density). The workhorse of
/// [`fock_of_potentials`].
pub fn potential_fock(
    layout: &BasisLayout,
    metric: &Mat<f64>,
    ints: &MultipoleIntegrals,
    potentials: &Potentials<f64>,
    kind: DensityKind,
) -> MoptResult<SpinFock> {
    let n = layout.n_ao();
    if potentials.shell.len() != layout.n_shells()
        || potentials.dipole.len() != layout.n_atoms()
        || metric.nrows() != n
    {
        return Err(MoptError::calc(
            "g-xTB Fock of potentials: potentials of another basis".to_string(),
        ));
    }
    let v: Vec<f64> = layout
        .ao_shell
        .iter()
        .map(|&s| potentials.shell[s])
        .collect();
    let atom: Vec<usize> = (0..n).map(|mu| layout.ao_atom(mu)).collect();
    // `u_A(mu) . D_mu,nu + U_A(mu) . Q_mu,nu` (row operator of the row atom).
    let moment = |mu: usize, nu: usize| -> f64 {
        let a = atom[mu];
        let mut acc = 0.0;
        for k in 0..3 {
            acc += potentials.dipole[a][k] * ints.dipole[k][(mu, nu)];
        }
        for c in 0..6 {
            acc += potentials.quadrupole[a][c] * ints.quadrupole[c][(mu, nu)];
        }
        acc
    };
    let charge = Mat::from_fn(n, n, |mu, nu| {
        -0.5 * (v[mu] + v[nu]) * metric[(mu, nu)] - 0.5 * (moment(mu, nu) + moment(nu, mu))
    });
    let spin = |k: usize| -> Mat<f64> {
        let w: Vec<f64> = layout
            .ao_shell
            .iter()
            .map(|&s| potentials.magnetization[s][k])
            .collect();
        Mat::from_fn(n, n, |mu, nu| 0.5 * (w[mu] + w[nu]) * metric[(mu, nu)])
    };
    Ok(match kind {
        DensityKind::Restricted => SpinFock::Restricted(charge),
        DensityKind::Collinear => {
            let z = spin(2);
            SpinFock::Collinear {
                alpha: &charge + &z,
                beta: &charge - &z,
            }
        }
        DensityKind::General => {
            let (x, y, z) = (spin(0), spin(1), spin(2));
            SpinFock::General {
                aa: Mat::from_fn(n, n, |i, j| c64::new(charge[(i, j)] + z[(i, j)], 0.0)),
                ab: Mat::from_fn(n, n, |i, j| c64::new(x[(i, j)], -y[(i, j)])),
                bb: Mat::from_fn(n, n, |i, j| c64::new(charge[(i, j)] - z[(i, j)], 0.0)),
            }
        }
    })
}

/// The populations of `density` (metric [`scf_metric`]).
///
/// Test: shell charges of gxtb-rs's converged densities against its Mulliken charges
/// (`matrices.shell_charges`); the moments against the molecular moments; magnetization of a
/// G density rotated by a global SU(2) rotation is the rotated vector.
pub fn populations(geom: &GeometryLayer, density: &SpinDensity) -> MoptResult<Populations<f64>> {
    let metric = scf_metric(&geom.integrals.overlap);
    mulliken(
        &geom.layout,
        &metric,
        &geom.integrals,
        density,
        Some(&geom.reference_occupations),
    )
}

/// The populations of a density change `delta` (linear: no `n0`), for the response.
pub fn population_change(
    geom: &GeometryLayer,
    delta: &SpinDensity,
) -> MoptResult<Populations<f64>> {
    let metric = scf_metric(&geom.integrals.overlap);
    mulliken(&geom.layout, &metric, &geom.integrals, delta, None)
}

/// The Fock blocks of `potentials` in representation `kind` (see the module documentation).
///
/// Test: `Re sum_st Tr(F^st dP^ts)` equals `potentials . population_change(dP)` for random
/// `dP` of every representation (1e-12).
pub fn fock_of_potentials(
    geom: &GeometryLayer,
    potentials: &Potentials<f64>,
    kind: DensityKind,
) -> MoptResult<SpinFock> {
    let metric = scf_metric(&geom.integrals.overlap);
    potential_fock(&geom.layout, &metric, &geom.integrals, potentials, kind)
}

/// `Re sum_st Tr(F^{st} dP^{ts})`, the pairing of Fock blocks and a density change in the
/// same representation (`None` for different representations).
pub fn pairing(fock: &SpinFock, delta: &SpinDensity) -> Option<f64> {
    let tr = |f: &Mat<f64>, p: &Mat<f64>| -> f64 {
        let mut s = 0.0;
        for i in 0..f.nrows() {
            for j in 0..f.ncols() {
                s += f[(i, j)] * p[(j, i)];
            }
        }
        s
    };
    // Re Tr(F P) of complex blocks.
    let trc = |f: &Mat<c64>, p: &Mat<c64>| -> f64 {
        let mut s = 0.0;
        for i in 0..f.nrows() {
            for j in 0..f.ncols() {
                s += f[(i, j)].re * p[(j, i)].re - f[(i, j)].im * p[(j, i)].im;
            }
        }
        s
    };
    match (fock, delta) {
        (SpinFock::Restricted(f), SpinDensity::Restricted(p)) => Some(tr(f, p)),
        (
            SpinFock::Collinear { alpha, beta },
            SpinDensity::Collinear {
                alpha: pa,
                beta: pb,
            },
        ) => Some(tr(alpha, pa) + tr(beta, pb)),
        (
            SpinFock::General { aa, ab, bb },
            SpinDensity::General {
                aa: pa,
                ab: pab,
                bb: pb,
            },
        ) => {
            // Tr(F^ab P^ba) + Tr(F^ba P^ab) = 2 Re sum conj(F^ab) o P^ab.
            let mut cross = 0.0;
            for i in 0..ab.nrows() {
                for j in 0..ab.ncols() {
                    cross += ab[(i, j)].re * pab[(i, j)].re + ab[(i, j)].im * pab[(i, j)].im;
                }
            }
            Some(trc(aa, pa) + trc(bb, pb) + 2.0 * cross)
        }
        _ => None,
    }
}

/// `potentials . dpop` (charges, magnetizations, dipoles, quadrupoles).
pub fn potential_dot(potentials: &Potentials<f64>, dpop: &Populations<f64>) -> f64 {
    let mut s = 0.0;
    for (v, q) in potentials.shell.iter().zip(&dpop.shell_charges) {
        s += v * q;
    }
    for (w, m) in potentials
        .magnetization
        .iter()
        .zip(&dpop.shell_magnetization)
    {
        s += w[0] * m[0] + w[1] * m[1] + w[2] * m[2];
    }
    for (u, d) in potentials.dipole.iter().zip(&dpop.dipoles) {
        s += u[0] * d[0] + u[1] * d[1] + u[2] * d[2];
    }
    for (u, d) in potentials.quadrupole.iter().zip(&dpop.quadrupoles) {
        for c in 0..6 {
            s += u[c] * d[c];
        }
    }
    s
}

/// The atomic magnetization vectors `m_A = sum_{s in A} m_s` of shell vectors `shell` over
/// `layout`.
pub fn atomic_magnetization(layout: &BasisLayout, shell: &[[f64; 3]]) -> Vec<[f64; 3]> {
    layout
        .atom_shells
        .iter()
        .map(|shells| {
            let mut m = [0.0; 3];
            for s in shells.clone() {
                for k in 0..3 {
                    m[k] += shell[s][k];
                }
            }
            m
        })
        .collect()
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn scaled(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

/// The longest of `vectors`; of vectors equally long to 1e-9 (relative) the first, so that
/// the choice does not depend on round-off.
fn largest(vectors: impl Iterator<Item = [f64; 3]>) -> Option<[f64; 3]> {
    let mut best: Option<[f64; 3]> = None;
    for v in vectors {
        match best {
            Some(b) if norm(v) <= norm(b) * (1.0 + 1e-9) => {}
            _ => best = Some(v),
        }
    }
    best
}

/// A printed direction cosine without round-off noise (no `-0.00000`).
fn clean(x: f64) -> f64 {
    if x.abs() < 5e-7 {
        0.0
    } else {
        x
    }
}

/// The canonical spin frame of atomic magnetizations `m` (e): `z` along the total
/// magnetization (along the largest atomic moment where the total is below the print
/// threshold, as for an antiferromagnetic singlet), `x` along the largest component of an
/// atomic moment perpendicular to `z` (any perpendicular axis where all are collinear),
/// `y = z x x`. Only the relative orientation of the moments is physical (no spin-orbit
/// coupling): this frame makes the printout of equivalent solutions identical.
pub fn canonical_spin_frame(m: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let total = m.iter().fold([0.0; 3], |acc, v| {
        [acc[0] + v[0], acc[1] + v[1], acc[2] + v[2]]
    });
    let z = if norm(total) >= MAGNETIZATION_PRINT_THRESHOLD {
        scaled(total, 1.0 / norm(total))
    } else {
        match largest(m.iter().copied()) {
            Some(v) if norm(v) > 0.0 => scaled(v, 1.0 / norm(v)),
            _ => [0.0, 0.0, 1.0],
        }
    };
    let transverse = |v: [f64; 3]| {
        let along = dot(v, z);
        [
            v[0] - along * z[0],
            v[1] - along * z[1],
            v[2] - along * z[2],
        ]
    };
    let x = match largest(m.iter().map(|v| transverse(*v))) {
        Some(t) if norm(t) >= MAGNETIZATION_PRINT_THRESHOLD => scaled(t, 1.0 / norm(t)),
        _ => {
            // Any axis perpendicular to z: the coordinate axis least parallel to it.
            let axis = if z[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let t = transverse(axis);
            scaled(t, 1.0 / norm(t))
        }
    };
    let y = cross(z, x);
    [x, y, z]
}

/// The note of a converged G solution: per atom `|m_A|` and its unit direction in the
/// canonical frame ([`canonical_spin_frame`]), `-` below [`MAGNETIZATION_PRINT_THRESHOLD`].
/// `symbols` are the element symbols of the atoms.
pub fn magnetization_report(symbols: &[&str], m: &[[f64; 3]]) -> String {
    let frame = canonical_spin_frame(m);
    let total = m.iter().fold([0.0; 3], |acc, v| {
        [acc[0] + v[0], acc[1] + v[1], acc[2] + v[2]]
    });
    let mut s = format!(
        "g-xTB (G) atomic magnetization (e; |M| = {:.6}, canonical frame: M along z, the \
         largest transverse moment in the xz plane)\n   atom      |m|        x         y         z",
        norm(total)
    );
    for (k, (sym, v)) in symbols.iter().zip(m).enumerate() {
        let size = norm(*v);
        if size < MAGNETIZATION_PRINT_THRESHOLD {
            let _ = write!(s, "\n{:>5} {:<3} {:>9.6}  -", k + 1, sym, size);
        } else {
            let u = [
                clean(dot(*v, frame[0]) / size),
                clean(dot(*v, frame[1]) / size),
                clean(dot(*v, frame[2]) / size),
            ];
            let _ = write!(
                s,
                "\n{:>5} {:<3} {:>9.6} {:>9.5} {:>9.5} {:>9.5}",
                k + 1,
                sym,
                size,
                u[0],
                u[1],
                u[2]
            );
        }
    }
    s
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::needless_range_loop)]
pub(crate) mod tests {
    use super::super::cn::tests::numbers_of;
    use super::super::cn::{coordination_numbers, CnKind};
    use super::super::coulomb::PopulationTerm;
    use super::super::integrals::multipole_integrals;
    use super::super::integrals::tests::{cases, params, setup, Setup, GXTB_RS_OVERLAP_SHIFT};
    use super::*;
    use crate::core_infra::json::JsonValue;
    use crate::math::ad::Dual;

    /// gxtb-rs's SCF metric of the overlap `overlap`: its shift added to the diagonal
    /// ([`OVERLAP_SHIFT`]).
    pub(crate) fn gxtb_rs_metric(overlap: &Mat<f64>) -> Mat<f64> {
        let mut s = overlap.clone();
        for i in 0..s.nrows() {
            s[(i, i)] += GXTB_RS_OVERLAP_SHIFT;
        }
        s
    }

    /// One molecule of `gxtb_intermediates.json` with its SCF-basis integrals, gxtb-rs's
    /// metric `S + 1e-8 I` ([`gxtb_rs_metric`]), `n0` and the g-xTB CN.
    pub(crate) struct Fixture {
        pub(crate) s: Setup,
        pub(crate) ints: MultipoleIntegrals,
        pub(crate) metric: Mat<f64>,
        pub(crate) n0: Vec<f64>,
        pub(crate) cn: Vec<f64>,
    }

    impl Fixture {
        pub(crate) fn new(s: Setup) -> Self {
            let p = params();
            let ints = multipole_integrals(&s.layout, &s.scf, &s.coords).unwrap();
            let n0 = s
                .layout
                .shells
                .iter()
                .map(|sh| p.reference_occupation(s.layout.numbers[sh.atom], sh.local))
                .collect();
            let cn = coordination_numbers(CnKind::Gxtb, p, &s.numbers, &s.coords).unwrap();
            Self {
                metric: gxtb_rs_metric(&ints.overlap),
                ints,
                n0,
                cn,
                s,
            }
        }

        pub(crate) fn name(&self) -> &str {
            &self.s.name
        }

        pub(crate) fn layout(&self) -> BasisLayout {
            self.s.layout.clone()
        }

        pub(crate) fn coords(&self) -> Vec<[f64; 3]> {
            self.s.coords.clone()
        }

        fn matrices(&self) -> &JsonValue {
            self.s.case.get("matrices").unwrap()
        }

        /// `matrices.<key>` as an `n x n` matrix.
        pub(crate) fn matrix(&self, key: &str) -> Mat<f64> {
            let n = self.s.layout.n_ao();
            let v = numbers_of(self.matrices(), key);
            assert_eq!(v.len(), n * n, "{} {key}", self.name());
            Mat::from_fn(n, n, |i, j| v[i * n + j])
        }

        /// The closed-shell density `matrices.<key>`, or the U density of an open-shell case
        /// (`key` = "spin").
        pub(crate) fn density(&self, key: &str) -> SpinDensity {
            if key == "spin" {
                SpinDensity::Collinear {
                    alpha: self.matrix("alpha_density"),
                    beta: self.matrix("beta_density"),
                }
            } else {
                SpinDensity::Restricted(self.matrix(key))
            }
        }

        pub(crate) fn populations(&self, key: &str) -> Populations<f64> {
            mulliken(
                &self.s.layout,
                &self.metric,
                &self.ints,
                &self.density(key),
                Some(&self.n0),
            )
            .unwrap()
        }

        /// gxtb-rs's energy of `term` at `matrices.energy_density`.
        pub(crate) fn step_term(&self, term: &str) -> f64 {
            self.matrices()
                .get("step_from_energy_density")
                .and_then(|v| v.get(term))
                .and_then(JsonValue::as_f64)
                .unwrap_or_else(|| panic!("{}: no step term {term}", self.name()))
        }

        /// `matrices.energy_breakdown.<key>`.
        pub(crate) fn breakdown(&self, key: &str) -> f64 {
            self.matrices()
                .get("energy_breakdown")
                .and_then(|v| v.get(key))
                .and_then(JsonValue::as_f64)
                .unwrap()
        }
    }

    pub(crate) fn closed_shell_fixtures(names: &[&str]) -> Vec<Fixture> {
        cases(names).into_iter().map(Fixture::new).collect()
    }

    /// The U cases (`open_shell_cases`: O2 triplet, OH and CH3 doublets).
    pub(crate) fn open_shell_fixtures() -> Vec<Fixture> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/golden/gxtb_intermediates.json"
        );
        let doc = JsonValue::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
        doc.get("open_shell_cases")
            .and_then(JsonValue::as_array)
            .unwrap()
            .iter()
            .map(|c| Fixture::new(setup(c)))
            .collect()
    }

    /// A deterministic pseudo-random number in `[-1, 1)`.
    pub(crate) struct Rng(pub(crate) u64);

    impl Rng {
        pub(crate) fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }

        pub(crate) fn symmetric(&mut self, n: usize) -> Mat<f64> {
            let mut m = Mat::zeros(n, n);
            for i in 0..n {
                for j in 0..=i {
                    let v = self.next();
                    m[(i, j)] = v;
                    m[(j, i)] = v;
                }
            }
            m
        }

        pub(crate) fn hermitian(&mut self, n: usize) -> Mat<c64> {
            let mut m = Mat::zeros(n, n);
            for i in 0..n {
                m[(i, i)] = c64::new(self.next(), 0.0);
                for j in 0..i {
                    let v = c64::new(self.next(), self.next());
                    m[(i, j)] = v;
                    m[(j, i)] = v.conj();
                }
            }
            m
        }

        pub(crate) fn complex(&mut self, n: usize) -> Mat<c64> {
            Mat::from_fn(n, n, |_, _| c64::new(self.next(), self.next()))
        }

        pub(crate) fn general(&mut self, n: usize) -> SpinDensity {
            SpinDensity::General {
                aa: self.hermitian(n),
                ab: self.complex(n),
                bb: self.hermitian(n),
            }
        }
    }

    /// The largest deviation between the hand-written potentials of `term` at `pop` and the
    /// AD gradient of its energy (one [`Dual`] pass per population entry; a shell charge
    /// moves its atomic charge with it).
    pub(crate) fn check_potentials<P: PopulationTerm>(
        term: &P,
        layout: &BasisLayout,
        pop: &Populations<f64>,
    ) -> f64 {
        let mut pot = Potentials::<f64>::zeros(layout);
        term.add_potentials(pop, &mut pot);
        let lift = |pop: &Populations<f64>| Populations {
            shell_charges: pop
                .shell_charges
                .iter()
                .map(|&x| Dual::constant(x))
                .collect(),
            atomic_charges: pop
                .atomic_charges
                .iter()
                .map(|&x| Dual::constant(x))
                .collect(),
            shell_magnetization: pop
                .shell_magnetization
                .iter()
                .map(|v| v.map(Dual::constant))
                .collect(),
            dipoles: pop.dipoles.iter().map(|v| v.map(Dual::constant)).collect(),
            quadrupoles: pop
                .quadrupoles
                .iter()
                .map(|v| v.map(Dual::constant))
                .collect(),
        };
        let mut worst = 0.0_f64;
        let mut check = |p: Populations<Dual>, expect: f64| {
            let d = term.energy(&p).eps;
            worst = worst.max((d - expect).abs());
        };
        for s in 0..layout.n_shells() {
            let mut p = lift(pop);
            p.shell_charges[s].eps = 1.0;
            p.atomic_charges[layout.shells[s].atom].eps = 1.0;
            check(p, pot.shell[s]);
            for k in 0..3 {
                let mut p = lift(pop);
                p.shell_magnetization[s][k].eps = 1.0;
                check(p, pot.magnetization[s][k]);
            }
        }
        for a in 0..layout.n_atoms() {
            for k in 0..3 {
                let mut p = lift(pop);
                p.dipoles[a][k].eps = 1.0;
                check(p, pot.dipole[a][k]);
            }
            for k in 0..6 {
                let mut p = lift(pop);
                p.quadrupoles[a][k].eps = 1.0;
                check(p, pot.quadrupole[a][k]);
            }
        }
        worst
    }

    /// Mulliken shell charges of gxtb-rs's converged densities against its own (with its
    /// metric `S + 1e-8 I`), and the atomic dipoles against its molecular electronic dipole
    /// about the origin (`sum_A d_A - R_A pop_A` with the raw overlap).
    #[test]
    fn the_populations_are_those_of_gxtb_rs() {
        let mut worst = [0.0_f64; 2];
        for f in closed_shell_fixtures(&[]) {
            let pop = f.populations("density");
            for (a, b) in pop
                .shell_charges
                .iter()
                .zip(numbers_of(f.matrices(), "shell_charges"))
            {
                worst[0] = worst[0].max((a - b).abs());
            }
            let raw = mulliken(
                &f.s.layout,
                &f.ints.overlap,
                &f.ints,
                &f.density("density"),
                None,
            )
            .unwrap();
            let reference = numbers_of(f.matrices(), "dipole_electronic");
            for k in 0..3 {
                let mut d = 0.0;
                for a in 0..f.s.layout.n_atoms() {
                    // `-pop_A` is the electronic charge of the atom (no n0).
                    d += raw.dipoles[a][k] + raw.atomic_charges[a] * f.s.coords[a][k];
                }
                worst[1] = worst[1].max((d - reference[k]).abs());
            }
        }
        println!("shell charges {:.1e}, dipole {:.1e}", worst[0], worst[1]);
        assert!(worst[0] <= 1e-12 && worst[1] <= 1e-10, "{worst:?}");
    }

    /// `Re sum_st Tr(F^st dP^ts) = V . dpop(dP)` for random potentials and density changes of
    /// all three representations.
    #[test]
    fn the_fock_of_potentials_is_the_adjoint_of_the_populations() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for f in closed_shell_fixtures(&["H2O", "Ni(CO)4", "CeF4"]) {
            let l = &f.s.layout;
            let n = l.n_ao();
            let mut v = Potentials::<f64>::zeros(l);
            v.shell.iter_mut().for_each(|x| *x = rng.next());
            v.magnetization
                .iter_mut()
                .for_each(|x| *x = [rng.next(), rng.next(), rng.next()]);
            v.dipole
                .iter_mut()
                .for_each(|x| *x = [rng.next(), rng.next(), rng.next()]);
            v.quadrupole
                .iter_mut()
                .for_each(|x| *x = std::array::from_fn(|_| rng.next()));
            let deltas = [
                SpinDensity::Restricted(rng.symmetric(n)),
                SpinDensity::Collinear {
                    alpha: rng.symmetric(n),
                    beta: rng.symmetric(n),
                },
                rng.general(n),
            ];
            for delta in deltas {
                let fock = potential_fock(l, &f.metric, &f.ints, &v, delta.kind()).unwrap();
                let dpop = mulliken(l, &f.metric, &f.ints, &delta, None).unwrap();
                let lhs = pairing(&fock, &delta).unwrap();
                let rhs = potential_dot(&v, &dpop);
                let dev = (lhs - rhs).abs() / rhs.abs().max(1.0);
                println!(
                    "{} {:?}: adjoint deviation {dev:.1e}",
                    f.name(),
                    delta.kind()
                );
                assert!(dev <= 1e-12, "{} {:?}: {lhs} {rhs}", f.name(), delta.kind());
            }
        }
    }

    /// The SU(2) rotation `U = exp(-i theta/2 n.sigma)` and its SO(3) rotation
    /// `R_kl = 1/2 Tr(U^dagger sigma_k U sigma_l)`.
    pub(crate) fn su2(n: [f64; 3], theta: f64) -> ([[c64; 2]; 2], [[f64; 3]; 3]) {
        let (s, co) = (0.5 * theta).sin_cos();
        let u = [
            [c64::new(co, -s * n[2]), c64::new(-s * n[1], -s * n[0])],
            [c64::new(s * n[1], -s * n[0]), c64::new(co, s * n[2])],
        ];
        let sigma = super::super::spin::pauli();
        let mul = |a: &[[c64; 2]; 2], b: &[[c64; 2]; 2]| -> [[c64; 2]; 2] {
            std::array::from_fn(|i| std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j]))
        };
        let dag = |a: &[[c64; 2]; 2]| -> [[c64; 2]; 2] {
            std::array::from_fn(|i| std::array::from_fn(|j| a[j][i].conj()))
        };
        let r = std::array::from_fn(|k| {
            std::array::from_fn(|l| {
                let m = mul(&mul(&mul(&dag(&u), &sigma[k]), &u), &sigma[l]);
                0.5 * (m[0][0] + m[1][1]).re
            })
        });
        (u, r)
    }

    /// `P'^{st} = sum U_ss' P^{s't'} conj(U_tt')` of a G density.
    pub(crate) fn rotate_density(p: &SpinDensity, u: &[[c64; 2]; 2]) -> SpinDensity {
        let SpinDensity::General { aa, ab, bb } = p else {
            panic!("not a G density")
        };
        let n = aa.nrows();
        let ba = Mat::from_fn(n, n, |i, j| ab[(j, i)].conj());
        let blocks = [[aa, ab], [&ba, bb]];
        let block = |s: usize, t: usize| {
            Mat::from_fn(n, n, |i, j| {
                let mut acc = c64::new(0.0, 0.0);
                for s2 in 0..2 {
                    for t2 in 0..2 {
                        acc += u[s][s2] * blocks[s2][t2][(i, j)] * u[t][t2].conj();
                    }
                }
                acc
            })
        };
        SpinDensity::General {
            aa: block(0, 0),
            ab: block(0, 1),
            bb: block(1, 1),
        }
    }

    #[test]
    fn the_magnetization_rotates_with_the_spin_frame() {
        let mut rng = Rng(77);
        for f in closed_shell_fixtures(&["H2O", "Ni(CO)4"]) {
            let l = &f.s.layout;
            let p = rng.general(l.n_ao());
            let (u, r) = su2([0.48, -0.6, 0.64], 1.234);
            let a = mulliken(l, &f.metric, &f.ints, &p, Some(&f.n0)).unwrap();
            let b = mulliken(l, &f.metric, &f.ints, &rotate_density(&p, &u), Some(&f.n0)).unwrap();
            for s in 0..l.n_shells() {
                assert!((a.shell_charges[s] - b.shell_charges[s]).abs() < 1e-12);
                for k in 0..3 {
                    let expect: f64 = (0..3).map(|j| r[k][j] * a.shell_magnetization[s][j]).sum();
                    assert!(
                        (expect - b.shell_magnetization[s][k]).abs() < 1e-12,
                        "{}: {s} {k}",
                        f.name()
                    );
                }
            }
            for (x, y) in a.dipoles.iter().zip(&b.dipoles) {
                assert!((x[0] - y[0]).abs() < 1e-12);
            }
        }
    }

    /// Rotate `v` about the axis `n` (unit) by `angle`.
    fn rotate(v: [f64; 3], n: [f64; 3], angle: f64) -> [f64; 3] {
        let (s, c) = angle.sin_cos();
        let k = cross(n, v);
        let d = dot(n, v) * (1.0 - c);
        [
            v[0] * c + k[0] * s + n[0] * d,
            v[1] * c + k[1] * s + n[1] * d,
            v[2] * c + k[2] * s + n[2] * d,
        ]
    }

    #[test]
    fn the_magnetization_report_does_not_depend_on_the_global_spin_frame() {
        // A canted pair and a small moment on a third atom.
        let m = [[0.0, 0.3, 0.9], [0.0, -0.3, 0.9], [0.0, 0.0, 0.00001]];
        let symbols = ["Fe", "Fe", "O"];
        let plain = magnetization_report(&symbols, &m);
        let n = [0.48, -0.6, 0.64];
        let rotated: Vec<[f64; 3]> = m.iter().map(|v| rotate(*v, n, 1.234)).collect();
        assert_eq!(plain, magnetization_report(&symbols, &rotated));
        // M along z, the transverse parts in the xz plane, the first atom's along +x.
        let frame = canonical_spin_frame(&m);
        assert!((frame[2][2] - 1.0).abs() < 1e-12);
        let lines: Vec<&str> = plain.lines().collect();
        assert!(
            lines[2].ends_with("  0.31623   0.00000   0.94868"),
            "{plain}"
        );
        assert!(
            lines[3].ends_with(" -0.31623   0.00000   0.94868"),
            "{plain}"
        );
        assert!(
            plain.lines().last().unwrap().trim_end().ends_with('-'),
            "{plain}"
        );
    }

    #[test]
    fn an_antiferromagnetic_pair_takes_its_largest_moment_as_z() {
        let m = [[0.7, 0.0, 0.0], [-0.7, 0.0, 0.0]];
        let frame = canonical_spin_frame(&m);
        assert!((dot(frame[2], [1.0, 0.0, 0.0]) - 1.0).abs() < 1e-12);
        let report = magnetization_report(&["Cr", "Cr"], &m);
        assert!(report.contains("  0.00000   0.00000   1.00000"), "{report}");
        assert!(report.contains("  0.00000   0.00000  -1.00000"), "{report}");
    }
}
