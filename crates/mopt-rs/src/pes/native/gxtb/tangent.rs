//! The first derivatives of the geometry layer, kept: its tangent along any displacement and
//! the adjoint of that map.
//!
//! Every intermediate of [`super::geometry::GeometryLayer`] is a function of few local variables
//! of one pair of atoms: an integral block of `d = R_B - R_A` and the effective charges of its
//! two atoms, an H0 block also of the two g-xTB CNs, a kernel of the distance. The first
//! derivatives over the local variables are formed once ([`LayerDerivatives::new`]: 50 `n x n`
//! matrices for `S`, `D`, `Q`, 7 for H0, 4 for the ACP projector overlap) together with the
//! derivatives of the EEQ-BC charges, the CNs and the effective charges in one of two forms
//! ([`ChargeForm`], [`Charges`]): the Jacobians `dq/dR` (EEQ-BC,
//! [`super::eeqbc::EeqbcSolution::jacobian`]), `dCN/dR`, `dq_eff/dR` (`N x 3N`), or nothing of that
//! size, the changes along a displacement and the adjoint of that map coming from the charge
//! equations and the pair lists of the CNs ([`ChargeTangent`]: one solve of the charge equations
//! each). Then
//!
//! - [`LayerDerivatives::along`] is the tangent along a displacement `u` (`3N`): elementwise
//!   sums over the local variables (no integral is evaluated again, no `3N x n x n` array is
//!   stored);
//! - [`LayerDerivatives::contract`] is its adjoint: for weights of the intermediates the gradient
//!   `sum W . dI/dR` (what [`super::geometry::GeometryLayer::gradient`] gives for the energy),
//!   used by the Hessian with the first-order changes of the weights.
//!
//! The second derivatives at fixed weights are
//! [`super::geometry::GeometryLayer::explicit_hessian`].
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over AOs, atoms and local variables read clearer here.
#![allow(clippy::needless_range_loop)]

use faer::Mat;

use super::basis::{aos_of, BasisLayout, QvszpBasis};
use super::cn::{self, CnJacobian, CnKind};
use super::coulomb::pair_vector;
use super::dispersion::PairSlopes;
use super::eeqbc::{EeqbcAlong, EeqbcDerivatives, EeqbcJacobian, EeqbcSetup};
use super::exchange::{self, KernelSlopes};
use super::exchange_tangent::KernelChange;
use super::geometry::GeometryLayer;
use super::h0::{self, OneElectronSlopes};
use super::integrals::{self, projector_columns, MultipoleIntegrals, PairOperators};
use super::metric_tangent::MetricTangent;
use super::params::GxtbParams;
use crate::error::MoptResult;
use crate::math::linalg::mul;

/// Shell pairs per chunk of jets.
const PAIR_CHUNK: usize = 1024;
/// The operators of the SCF-basis integrals: `S`, `D` (3), `Q` (6).
const OPERATORS: usize = 10;

/// The change of the geometry layer along one displacement.
#[derive(Debug, Clone)]
pub struct GeometryTangent {
    /// The displacement (`3N`).
    pub displacement: Vec<f64>,
    /// `dS'` (of the SCF metric: `dS` where no floor acts), `dD`, `dQ`.
    pub integrals: MultipoleIntegrals,
    /// `dH` (`H = H0 + Delta H_aniso + H_ACP`).
    pub one_electron: Mat<f64>,
    /// `dCN` (g-xTB), per atom.
    pub cn: Vec<f64>,
    /// `dq` (EEQ-BC), per atom.
    pub charges: Vec<f64>,
    /// `dq_eff` of the SCF basis, per atom.
    pub q_eff: Vec<f64>,
    /// `dq_eff` of the H0 basis, per atom.
    pub q_eff_h0: Vec<f64>,
    /// The change of the metric and of the exchange kernels.
    pub exchange: KernelChange,
    /// The change of the revD4 pair factors.
    pub dispersion: Vec<(usize, usize, f64)>,
}

/// Weights of the intermediates, for [`LayerDerivatives::contract`].
#[derive(Debug, Clone)]
pub struct LayerWeights {
    /// Weight of the SCF metric (the overlap where no floor acts).
    pub overlap: Mat<f64>,
    /// Weights of the dipole integrals (the anisotropy's part is added by
    /// [`LayerDerivatives::contract`] from `one_electron`).
    pub dipole: [Mat<f64>; 3],
    /// Weights of the quadrupole integrals.
    pub quadrupole: [Mat<f64>; 6],
    /// The symmetric weight of the one-electron matrix (a density).
    pub one_electron: Mat<f64>,
    /// Weights of the g-xTB CNs.
    pub de_dcn: Vec<f64>,
    /// Explicit position derivatives (`3N`).
    pub positions: Vec<f64>,
    /// Weights of the MFX kernel (shell pairs).
    pub mfx: Mat<f64>,
    /// Weights of the bond-order kernel (atom pairs).
    pub bond_order: Mat<f64>,
}

impl LayerWeights {
    /// All weights zero.
    pub fn zeros(layout: &BasisLayout) -> Self {
        let (n, na, ns) = (layout.n_ao(), layout.n_atoms(), layout.n_shells());
        Self {
            overlap: Mat::zeros(n, n),
            dipole: std::array::from_fn(|_| Mat::zeros(n, n)),
            quadrupole: std::array::from_fn(|_| Mat::zeros(n, n)),
            one_electron: Mat::zeros(n, n),
            de_dcn: vec![0.0; na],
            positions: vec![0.0; 3 * na],
            mfx: Mat::zeros(ns, ns),
            bond_order: Mat::zeros(na, na),
        }
    }
}

/// The tangents of the charges, CNs and effective charges of one layer, and their adjoint.
/// Blocks of `m` displacements are `m x 3N` matrices (a displacement per row).
pub struct ChargeTangent<'a> {
    geom: &'a GeometryLayer,
    /// The charge equations.
    pub eeqbc: EeqbcDerivatives<'a>,
    /// The g-xTB CNs.
    cn: CnJacobian,
    /// The CNs of the basis.
    cn_basis: CnJacobian,
}

/// The changes along a block of displacements (`m x N` each).
#[derive(Debug, Clone)]
pub struct ChargesAlong {
    /// Of the charge equations (the first `N` columns of `eeqbc.z` are the charges).
    pub eeqbc: EeqbcAlong,
    /// Of the g-xTB CNs.
    pub cn: Mat<f64>,
    /// Of the CNs of the basis.
    pub cn_basis: Mat<f64>,
    /// Of the effective charges of the SCF basis.
    pub q_eff: Mat<f64>,
    /// Of the effective charges of the H0 basis.
    pub q_eff_h0: Mat<f64>,
}

impl<'a> ChargeTangent<'a> {
    /// The tangents of `geom` (charge model `setup`).
    pub fn new(
        params: &'a GxtbParams,
        setup: &EeqbcSetup,
        geom: &'a GeometryLayer,
    ) -> MoptResult<Self> {
        let jacobian = |kind: CnKind| -> MoptResult<CnJacobian> {
            Ok(cn::with_jacobian(kind, params, &geom.numbers, &geom.coords)?.1)
        };
        Ok(Self {
            eeqbc: geom
                .eeqbc
                .derivatives(params, setup, &geom.numbers, &geom.coords)?,
            cn: jacobian(CnKind::Gxtb)?,
            cn_basis: jacobian(CnKind::Basis)?,
            geom,
        })
    }

    /// The changes along the displacements `u` (`m x 3N`).
    pub fn along(&self, u: &Mat<f64>) -> MoptResult<ChargesAlong> {
        let eeqbc = self.eeqbc.along(u)?;
        let cn_basis = self.cn_basis.along(u);
        let q_eff = |b: &QvszpBasis| {
            Mat::from_fn(u.nrows(), self.geom.n_atoms(), |j, a| {
                b.dqeff_dq[a] * eeqbc.z[(j, a)] + b.dqeff_dcn[a] * cn_basis[(j, a)]
            })
        };
        Ok(ChargesAlong {
            q_eff: q_eff(&self.geom.scf_basis),
            q_eff_h0: q_eff(&self.geom.h0_basis),
            cn: self.cn.along(u),
            cn_basis,
            eeqbc,
        })
    }

    /// The adjoint of [`Self::along`] added to `out` (`m x 3N`), for the weights (`m x N`) of the
    /// g-xTB CNs, of the CNs of the basis, and (`m x len(z)`, right-hand sides of the charge
    /// equations) of the charges.
    pub fn contract(
        &self,
        cn: &Mat<f64>,
        cn_basis: &Mat<f64>,
        charges: &Mat<f64>,
        out: &mut Mat<f64>,
    ) -> MoptResult<()> {
        self.cn.contract_rows(cn, out);
        self.cn_basis.contract_rows(cn_basis, out);
        *out += self.eeqbc.contract(&self.eeqbc.solve(charges)?);
        Ok(())
    }

    /// The weights of the effective charges (SCF and H0 basis) as weights of the charges (a right-
    /// hand side of the charge equations) and of the CNs of the basis.
    pub fn weights(&self, q_eff: &Mat<f64>, q_eff_h0: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
        let (s, h) = (&self.geom.scf_basis, &self.geom.h0_basis);
        let (m, na) = (q_eff.nrows(), self.geom.n_atoms());
        let mut charges = Mat::<f64>::zeros(m, self.geom.eeqbc.z.len());
        let mut cn = Mat::<f64>::zeros(m, na);
        for a in 0..na {
            for j in 0..m {
                charges[(j, a)] = s.dqeff_dq[a] * q_eff[(j, a)] + h.dqeff_dq[a] * q_eff_h0[(j, a)];
                cn[(j, a)] = s.dqeff_dcn[a] * q_eff[(j, a)] + h.dqeff_dcn[a] * q_eff_h0[(j, a)];
            }
        }
        (charges, cn)
    }
}

/// How a Hessian has the first derivatives of the charges and CNs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChargeForm {
    /// The Jacobians over all coordinates (`18 N^2` numbers) and dense products with them.
    Stored,
    /// One solve of the charge equations per displacement and per adjoint, no Jacobian.
    Adjoint,
}

/// The number of atoms from which on a Hessian takes [`ChargeForm::Adjoint`] (unless
/// `eeqbc_hessian` says which).
pub const EEQBC_ADJOINT_FROM: usize = 500;

impl ChargeForm {
    /// The form for `n_atoms` atoms.
    pub fn of(n_atoms: usize) -> Self {
        if n_atoms >= EEQBC_ADJOINT_FROM {
            Self::Adjoint
        } else {
            Self::Stored
        }
    }

    /// Its name in the settings and notes.
    pub fn name(self) -> &'static str {
        match self {
            Self::Stored => "stored",
            Self::Adjoint => "adjoint",
        }
    }
}

/// The Jacobians of the charges, CNs and effective charges of one layer.
pub struct StoredCharges {
    /// `dq/dR` with the multipliers.
    pub eeqbc: EeqbcJacobian,
    /// `dCN/dR` (g-xTB CN, `N x 3N`).
    pub cn: Mat<f64>,
    /// `dCN/dR` of the basis CN.
    pub cn_basis: Mat<f64>,
    /// `dq_eff/dR` of the SCF basis.
    pub q_eff: Mat<f64>,
    /// `dq_eff/dR` of the H0 basis.
    pub q_eff_h0: Mat<f64>,
}

impl StoredCharges {
    /// The Jacobians of `geom` (charge model `setup`).
    pub fn new(params: &GxtbParams, setup: &EeqbcSetup, geom: &GeometryLayer) -> MoptResult<Self> {
        let na = geom.n_atoms();
        let eeqbc = geom
            .eeqbc
            .jacobian(params, setup, &geom.numbers, &geom.coords)?;
        let jacobian = |kind: CnKind| -> MoptResult<Mat<f64>> {
            Ok(
                cn::with_jacobian(kind, params, &geom.numbers, &geom.coords)?
                    .1
                    .dense(na),
            )
        };
        let cn_basis = jacobian(CnKind::Basis)?;
        let q_eff = |b: &QvszpBasis| {
            let dq = eeqbc.charges();
            Mat::from_fn(na, 3 * na, |a, x| {
                b.dqeff_dq[a] * dq[(a, x)] + b.dqeff_dcn[a] * cn_basis[(a, x)]
            })
        };
        Ok(Self {
            cn: jacobian(CnKind::Gxtb)?,
            q_eff: q_eff(&geom.scf_basis),
            q_eff_h0: q_eff(&geom.h0_basis),
            cn_basis,
            eeqbc,
        })
    }
}

/// The derivatives of the charges, CNs and effective charges of one layer in one of the forms.
pub enum Charges<'a> {
    /// [`ChargeForm::Stored`].
    Stored(StoredCharges),
    /// [`ChargeForm::Adjoint`].
    Adjoint(ChargeTangent<'a>),
}

/// The changes of the atoms' variables along one displacement.
struct AtomChange {
    charges: Vec<f64>,
    cn: Vec<f64>,
    q_eff: Vec<f64>,
    q_eff_h0: Vec<f64>,
}

impl<'a> Charges<'a> {
    /// The derivatives of `geom` (charge model `setup`) in the form `form`.
    pub fn new(
        params: &'a GxtbParams,
        setup: &EeqbcSetup,
        geom: &'a GeometryLayer,
        form: ChargeForm,
    ) -> MoptResult<Self> {
        Ok(match form {
            ChargeForm::Stored => Self::Stored(StoredCharges::new(params, setup, geom)?),
            ChargeForm::Adjoint => Self::Adjoint(ChargeTangent::new(params, setup, geom)?),
        })
    }

    /// The changes along the displacement `u` (`3N`).
    fn along(&self, u: &[f64]) -> MoptResult<AtomChange> {
        let na = u.len() / 3;
        Ok(match self {
            Self::Stored(s) => {
                let dq = s.eeqbc.charges();
                AtomChange {
                    charges: (0..na)
                        .map(|a| (0..3 * na).map(|x| dq[(a, x)] * u[x]).sum())
                        .collect(),
                    cn: apply(&s.cn, u),
                    q_eff: apply(&s.q_eff, u),
                    q_eff_h0: apply(&s.q_eff_h0, u),
                }
            }
            Self::Adjoint(t) => {
                let c = t.along(&row(u))?;
                AtomChange {
                    charges: of_row(&c.eeqbc.z, na),
                    cn: of_row(&c.cn, na),
                    q_eff: of_row(&c.q_eff, na),
                    q_eff_h0: of_row(&c.q_eff_h0, na),
                }
            }
        })
    }

    /// The change of the effective charges of the SCF basis along `u`.
    fn q_eff_along(&self, u: &[f64]) -> MoptResult<Vec<f64>> {
        Ok(match self {
            Self::Stored(s) => apply(&s.q_eff, u),
            Self::Adjoint(t) => of_row(&t.along(&row(u))?.q_eff, u.len() / 3),
        })
    }

    /// Add the adjoint of the changes of the g-xTB CNs (weights `dcn`) and of the effective charges
    /// of the two bases (`dq`, `dq0`) to `pos`.
    fn adjoint(&self, dcn: &[f64], dq: &[f64], dq0: &[f64], pos: &mut [f64]) -> MoptResult<()> {
        match self {
            Self::Stored(s) => {
                apply_transposed(&s.cn, dcn, pos);
                apply_transposed(&s.q_eff, dq, pos);
                apply_transposed(&s.q_eff_h0, dq0, pos);
            }
            Self::Adjoint(t) => {
                let (charges, cn_basis) = t.weights(&row(dq), &row(dq0));
                let mut out = Mat::<f64>::zeros(1, pos.len());
                t.contract(&row(dcn), &cn_basis, &charges, &mut out)?;
                for (x, p) in pos.iter_mut().enumerate() {
                    *p += out[(0, x)];
                }
            }
        }
        Ok(())
    }
}

fn apply(m: &Mat<f64>, u: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; m.nrows()];
    for (x, &ux) in u.iter().enumerate() {
        if ux != 0.0 {
            for (o, v) in out.iter_mut().zip(m.col_as_slice(x)) {
                *o += v * ux;
            }
        }
    }
    out
}

/// `out += m^T w`.
fn apply_transposed(m: &Mat<f64>, w: &[f64], out: &mut [f64]) {
    for (x, o) in out.iter_mut().enumerate() {
        *o += m
            .col_as_slice(x)
            .iter()
            .zip(w)
            .map(|(a, b)| a * b)
            .sum::<f64>();
    }
}

/// `v` as a block of one row.
fn row(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(1, v.len(), |_, i| v[i])
}

/// The only row of `m`.
fn of_row(m: &Mat<f64>, len: usize) -> Vec<f64> {
    (0..len).map(|i| m[(0, i)]).collect()
}

/// The kept first derivatives of one geometry layer.
pub struct LayerDerivatives<'a> {
    geom: &'a GeometryLayer,
    ao_atom: Vec<usize>,
    /// `[operator][variable]`: `d/dd` (x, y, z), `d/dq_eff` of the row's and the column's atom.
    moments: Vec<[Mat<f64>; 5]>,
    one: OneElectronSlopes,
    /// The floor of the metric, where it acts.
    floor: Option<MetricTangent>,
    /// `dS_pv/dd` (`d` from the projector's to the AO's atom), `dS_pv/dq_eff` of the AO's atom.
    projector: [Mat<f64>; 4],
    column_atom: Vec<usize>,
    /// The charges, CNs and effective charges.
    pub charges: Charges<'a>,
    /// Distance derivatives of the exchange kernels.
    pub exchange: KernelSlopes,
    /// First derivatives of the revD4 pair factors.
    pub dispersion: PairSlopes,
}

fn unit(coords: &[[f64; 3]], a: usize, b: usize) -> [f64; 3] {
    let (d, r) = pair_vector(coords, a, b);
    [d[0] / r, d[1] / r, d[2] / r]
}

impl<'a> LayerDerivatives<'a> {
    /// Form the derivatives of `geom` (charge model `setup`), those of the charges in the form
    /// `form`.
    pub fn new(
        params: &'a GxtbParams,
        setup: &EeqbcSetup,
        geom: &'a GeometryLayer,
        form: ChargeForm,
    ) -> MoptResult<Self> {
        Self::with_charges(params, geom, Charges::new(params, setup, geom, form)?)
    }

    /// [`Self::new`] with the derivatives of the charges.
    pub fn with_charges(
        params: &'a GxtbParams,
        geom: &'a GeometryLayer,
        charges: Charges<'a>,
    ) -> MoptResult<Self> {
        let layout = &geom.layout;
        let n = layout.n_ao();
        let mut moments: Vec<[Mat<f64>; 5]> = (0..OPERATORS)
            .map(|_| std::array::from_fn(|_| Mat::zeros(n, n)))
            .collect();
        let ns = layout.n_shells();
        let pairs: Vec<(usize, usize)> =
            (0..ns).flat_map(|i| (0..ns).map(move |j| (i, j))).collect();
        for chunk in pairs.chunks(PAIR_CHUNK) {
            let jets = integrals::shell_pair_jets(
                layout,
                &geom.scf_basis,
                &geom.coords,
                chunk,
                PairOperators::Moments,
                1,
            )?;
            for (&(a, b), jet) in chunk.iter().zip(&jets) {
                let (sa, sb) = (&layout.shells[a], &layout.shells[b]);
                let (la, lb) = (aos_of(sa.l), aos_of(sb.l));
                for (v, block) in jet.first.iter().enumerate() {
                    for ma in 0..la {
                        for mb in 0..lb {
                            let at = |o: usize| block[(o * la + ma) * lb + mb];
                            let (mu, nu) = (sa.first_ao + ma, sb.first_ao + mb);
                            for o in 0..4 {
                                moments[o][v][(mu, nu)] = at(o);
                            }
                            let half = 0.5 * (at(4) + at(6) + at(9));
                            let q = [
                                1.5 * at(4) - half,
                                1.5 * at(5),
                                1.5 * at(6) - half,
                                1.5 * at(7),
                                1.5 * at(8),
                                1.5 * at(9) - half,
                            ];
                            for (c, x) in q.into_iter().enumerate() {
                                moments[4 + c][v][(mu, nu)] = x;
                            }
                        }
                    }
                }
            }
        }
        // The overlap is symmetric: its derivatives exactly so as well.
        for mu in 0..n {
            for nu in 0..mu {
                for (v, w, sign) in [
                    (0, 0, -1.0),
                    (1, 1, -1.0),
                    (2, 2, -1.0),
                    (3, 4, 1.0),
                    (4, 3, 1.0),
                ] {
                    let x = moments[0][v][(mu, nu)];
                    moments[0][w][(nu, mu)] = sign * x;
                }
            }
        }
        let projectors = &geom.one_electron.projectors;
        let ncols = projector_columns(projectors);
        let mut projector: [Mat<f64>; 4] = std::array::from_fn(|_| Mat::zeros(n, ncols));
        let mut column_atom = vec![0; ncols];
        for p in projectors {
            for c in p.first..p.first + aos_of(p.l) {
                column_atom[c] = p.atom;
            }
        }
        let pairs: Vec<(usize, usize)> = (0..projectors.len())
            .flat_map(|p| (0..ns).map(move |j| (p, j)))
            .collect();
        for chunk in pairs.chunks(PAIR_CHUNK) {
            let jets = integrals::projector_pair_jets(
                layout,
                &geom.scf_basis,
                projectors,
                &geom.coords,
                chunk,
                1,
            )?;
            for (&(p, j), jet) in chunk.iter().zip(&jets) {
                let sh = &layout.shells[j];
                let lb = aos_of(sh.l);
                for (v, source) in [0, 1, 2, 4].into_iter().enumerate() {
                    for ma in 0..aos_of(projectors[p].l) {
                        for mb in 0..lb {
                            projector[v][(sh.first_ao + mb, projectors[p].first + ma)] =
                                jet.first[source][ma * lb + mb];
                        }
                    }
                }
            }
        }
        Ok(Self {
            geom,
            ao_atom: (0..n).map(|mu| layout.ao_atom(mu)).collect(),
            moments,
            one: h0::one_electron_slopes(
                params,
                layout,
                &geom.coords,
                &geom.h0_basis,
                &geom.one_electron,
            )?,
            floor: geom.metric_floor.as_ref().map(MetricTangent::new),
            projector,
            column_atom,
            charges,
            exchange: exchange::kernel_slopes(params, layout, &geom.coords),
            dispersion: PairSlopes::new(params, &geom.numbers, &geom.coords)?,
        })
    }

    /// The geometry layer.
    pub fn geometry(&self) -> &'a GeometryLayer {
        self.geom
    }

    /// The derivatives of the floor of the metric, where it acts.
    pub fn floor(&self) -> Option<&MetricTangent> {
        self.floor.as_ref()
    }

    /// `sum_v D_v(mu, nu) x_v(A, B)` over the blocks of the atoms: `first` the matrices of `d`,
    /// `row`, `col` those of a per-atom variable of the row's and of the column's atom.
    fn combine(
        &self,
        d: &[Mat<f64>],
        atom_variables: &[(&Mat<f64>, &Mat<f64>, &[f64])],
        u: &[f64],
    ) -> Mat<f64> {
        let layout = &self.geom.layout;
        let n = layout.n_ao();
        let mut out = Mat::<f64>::zeros(n, n);
        for nu in 0..n {
            let b = self.ao_atom[nu];
            let dst = out.col_as_slice_mut(nu);
            for (a, aos) in layout.atom_aos.iter().enumerate() {
                if a != b {
                    for (k, m) in d.iter().enumerate() {
                        let f = u[3 * b + k] - u[3 * a + k];
                        if f != 0.0 {
                            let src = &m.col_as_slice(nu)[aos.clone()];
                            for (o, x) in dst[aos.clone()].iter_mut().zip(src) {
                                *o += f * x;
                            }
                        }
                    }
                }
                for &(row, col, values) in atom_variables {
                    let (ra, cb) = (values[a], values[b]);
                    let r = &row.col_as_slice(nu)[aos.clone()];
                    let c = &col.col_as_slice(nu)[aos.clone()];
                    for (o, (x, y)) in dst[aos.clone()].iter_mut().zip(r.iter().zip(c)) {
                        *o += ra * x + cb * y;
                    }
                }
            }
        }
        out
    }

    /// The tangent along the displacement `u` (`3N`).
    ///
    /// Test: against central differences of the rebuilt layer (1e-8).
    pub fn along(&self, u: &[f64]) -> MoptResult<GeometryTangent> {
        let geom = self.geom;
        let layout = &geom.layout;
        let (n, na) = (layout.n_ao(), layout.n_atoms());
        let AtomChange {
            charges,
            cn: dcn,
            q_eff,
            q_eff_h0,
        } = self.charges.along(u)?;
        let operator = |o: usize| {
            let m = &self.moments[o];
            self.combine(&m[..3], &[(&m[3], &m[4], &q_eff)], u)
        };
        let mut overlap = operator(0);
        if let Some(f) = &self.floor {
            overlap = f.first(&overlap);
        }
        let dipole: [Mat<f64>; 3] = std::array::from_fn(|k| operator(1 + k));
        let quadrupole: [Mat<f64>; 6] = std::array::from_fn(|k| operator(4 + k));
        // H0.
        let h = &self.one.h0;
        let mut one = self.combine(
            &h[..3],
            &[(&h[3], &h[4], &dcn), (&h[5], &h[6], &q_eff_h0)],
            u,
        );
        for mu in 0..n {
            one[(mu, mu)] += self.one.shift[mu] * dcn[self.ao_atom[mu]];
        }
        // Anisotropy.
        let mut da = vec![[0.0; 3]; na];
        for (x, y, j) in &self.one.anisotropy {
            for c in 0..3 {
                let f = u[3 * y + c] - u[3 * x + c];
                for k in 0..3 {
                    da[*x][k] += j[k][c] * f;
                }
            }
        }
        let a = &geom.one_electron.anisotropy_vectors;
        let mut t = Mat::<f64>::zeros(n, n);
        for k in 0..3 {
            let (d, dd) = (&geom.integrals.dipole[k], &dipole[k]);
            for nu in 0..n {
                for mu in 0..n {
                    let at = self.ao_atom[mu];
                    t[(mu, nu)] += da[at][k] * d[(mu, nu)] + a[at][k] * dd[(mu, nu)];
                }
            }
        }
        for nu in 0..n {
            for mu in 0..n {
                one[(mu, nu)] -= 0.5 * (t[(mu, nu)] + t[(nu, mu)]);
            }
        }
        // ACP: dS_pv w S_pv^T + transpose.
        let spv = &geom.one_electron.projector_overlap;
        let w = &self.one.column_weights;
        let ds = self.projector_tangent(u, &q_eff);
        let weighted = Mat::from_fn(n, spv.ncols(), |mu, c| spv[(mu, c)] * w[c]);
        let x = mul(ds.as_ref(), weighted.transpose());
        for nu in 0..n {
            for mu in 0..n {
                one[(mu, nu)] += x[(mu, nu)] + x[(nu, mu)];
            }
        }
        // Kernels.
        let dr = Mat::from_fn(na, na, |a, b| {
            if a == b {
                return 0.0;
            }
            let e = unit(&geom.coords, a, b);
            (0..3).map(|k| e[k] * (u[3 * a + k] - u[3 * b + k])).sum()
        });
        let atom = |s: usize| layout.shells[s].atom;
        let ns = layout.n_shells();
        Ok(GeometryTangent {
            displacement: u.to_vec(),
            exchange: KernelChange {
                overlap: overlap.clone(),
                mfx: Mat::from_fn(ns, ns, |i, j| {
                    self.exchange.mfx[0][(i, j)] * dr[(atom(i), atom(j))]
                }),
                bond_order: Mat::from_fn(na, na, |a, b| {
                    self.exchange.bond_order[0][(a, b)] * dr[(a, b)]
                }),
            },
            integrals: MultipoleIntegrals {
                overlap,
                dipole,
                quadrupole,
            },
            one_electron: one,
            cn: dcn,
            charges,
            q_eff,
            q_eff_h0,
            dispersion: self.dispersion.along(u),
        })
    }

    /// `dS_pv` along `u`.
    fn projector_tangent(&self, u: &[f64], q_eff: &[f64]) -> Mat<f64> {
        let p = &self.projector;
        Mat::from_fn(p[0].nrows(), p[0].ncols(), |mu, c| {
            let (a, b) = (self.column_atom[c], self.ao_atom[mu]);
            let mut v = p[3][(mu, c)] * q_eff[b];
            for k in 0..3 {
                v += p[k][(mu, c)] * (u[3 * b + k] - u[3 * a + k]);
            }
            v
        })
    }

    /// The gradient (`3N`) of `sum W . I(R)` for the weights `w` of the intermediates: the
    /// adjoint of [`Self::along`].
    ///
    /// Test: `contract(w) . u = sum w . along(u)` for random weights and displacements, and the
    /// gradient of the energy against [`GeometryLayer::gradient`] (1e-10).
    pub fn contract(&self, w: &LayerWeights) -> MoptResult<Vec<f64>> {
        let geom = self.geom;
        let layout = &geom.layout;
        let (n, na) = (layout.n_ao(), layout.n_atoms());
        let mut pos = w.positions.clone();
        let mut dcn = w.de_dcn.clone();
        let mut dq = vec![0.0; na];
        let mut dq0 = vec![0.0; na];
        let p = &w.one_electron;
        // Anisotropy: weights of the dipoles and of the vectors.
        let a = &geom.one_electron.anisotropy_vectors;
        let mut de_da = vec![[0.0; 3]; na];
        let mut dipole = w.dipole.clone();
        for k in 0..3 {
            for nu in 0..n {
                for mu in 0..n {
                    let at = self.ao_atom[mu];
                    let c = -0.5 * (p[(mu, nu)] + p[(nu, mu)]);
                    dipole[k][(mu, nu)] += a[at][k] * c;
                    de_da[at][k] += c * geom.integrals.dipole[k][(mu, nu)];
                }
            }
        }
        for (x, y, j) in &self.one.anisotropy {
            for c in 0..3 {
                let v: f64 = (0..3).map(|k| de_da[*x][k] * j[k][c]).sum();
                pos[3 * y + c] += v;
                pos[3 * x + c] -= v;
            }
        }
        // S, D, Q (the weight of S from that of the floored metric).
        let floored = self.floor.as_ref().map(|f| f.first(&w.overlap));
        for o in 0..OPERATORS {
            let weight = match o {
                0 => floored.as_ref().unwrap_or(&w.overlap),
                1..=3 => &dipole[o - 1],
                _ => &w.quadrupole[o - 4],
            };
            let m = &self.moments[o];
            self.adjoint_pairs(weight, &m[..3], &mut pos);
            self.adjoint_atoms(weight, &m[3], &m[4], &mut dq);
        }
        // H0.
        let h = &self.one.h0;
        self.adjoint_pairs(p, &h[..3], &mut pos);
        self.adjoint_atoms(p, &h[3], &h[4], &mut dcn);
        self.adjoint_atoms(p, &h[5], &h[6], &mut dq0);
        for mu in 0..n {
            dcn[self.ao_atom[mu]] += self.one.shift[mu] * p[(mu, mu)];
        }
        // ACP: dE/dS_pv = (P + P^T) S_pv diag(w).
        let spv = &geom.one_electron.projector_overlap;
        let sym = Mat::from_fn(n, n, |i, j| p[(i, j)] + p[(j, i)]);
        let mut ws = mul(sym.as_ref(), spv.as_ref());
        for c in 0..ws.ncols() {
            for x in ws.col_as_slice_mut(c) {
                *x *= self.one.column_weights[c];
            }
        }
        for c in 0..ws.ncols() {
            let at = self.column_atom[c];
            for mu in 0..n {
                let b = self.ao_atom[mu];
                let f = ws[(mu, c)];
                for k in 0..3 {
                    let v = f * self.projector[k][(mu, c)];
                    pos[3 * b + k] += v;
                    pos[3 * at + k] -= v;
                }
                dq[b] += f * self.projector[3][(mu, c)];
            }
        }
        // Kernels.
        let mut slope = Mat::<f64>::zeros(na, na);
        for (j, sj) in layout.shells.iter().enumerate() {
            for (i, si) in layout.shells.iter().enumerate() {
                slope[(si.atom, sj.atom)] += w.mfx[(i, j)] * self.exchange.mfx[0][(i, j)];
            }
        }
        for a in 0..na {
            for b in 0..na {
                if a == b {
                    continue;
                }
                let f = slope[(a, b)] + w.bond_order[(a, b)] * self.exchange.bond_order[0][(a, b)];
                let e = unit(&geom.coords, a, b);
                for k in 0..3 {
                    pos[3 * a + k] += f * e[k];
                    pos[3 * b + k] -= f * e[k];
                }
            }
        }
        self.charges.adjoint(&dcn, &dq, &dq0, &mut pos)?;
        Ok(pos)
    }

    /// The second derivatives of the floored metric with respect to the overlap, contracted with
    /// a fixed weight `w` of the metric: `sum w . D^2 f[dS/dx, dS/dy]` (`3N x 3N`; zero where no
    /// floor acts).
    pub fn metric_curvature(&self, w: &Mat<f64>) -> MoptResult<Mat<f64>> {
        let na = self.geom.n_atoms();
        let m = 3 * na;
        let mut out = Mat::zeros(m, m);
        let Some(f) = &self.floor else {
            return Ok(out);
        };
        for y in 0..m {
            let mut u = vec![0.0; m];
            u[y] = 1.0;
            let q_eff = self.charges.q_eff_along(&u)?;
            let d = &self.moments[0];
            let ds = self.combine(&d[..3], &[(&d[3], &d[4], &q_eff)], &u);
            let weight = f.second(&ds, w);
            let mut pos = vec![0.0; m];
            let mut dq = vec![0.0; na];
            self.adjoint_pairs(&weight, &d[..3], &mut pos);
            self.adjoint_atoms(&weight, &d[3], &d[4], &mut dq);
            let zero = vec![0.0; na];
            self.charges.adjoint(&zero, &dq, &zero, &mut pos)?;
            for (x, v) in pos.into_iter().enumerate() {
                out[(x, y)] = v;
            }
        }
        Ok(out)
    }

    /// Add the position derivatives of `sum w . D_d d`.
    fn adjoint_pairs(&self, w: &Mat<f64>, d: &[Mat<f64>], pos: &mut [f64]) {
        let layout = &self.geom.layout;
        for nu in 0..layout.n_ao() {
            let b = self.ao_atom[nu];
            let wc = w.col_as_slice(nu);
            for (a, aos) in layout.atom_aos.iter().enumerate() {
                if a == b {
                    continue;
                }
                for (k, m) in d.iter().enumerate() {
                    let v: f64 = wc[aos.clone()]
                        .iter()
                        .zip(&m.col_as_slice(nu)[aos.clone()])
                        .map(|(x, y)| x * y)
                        .sum();
                    pos[3 * b + k] += v;
                    pos[3 * a + k] -= v;
                }
            }
        }
    }

    /// Add the derivatives of `sum w . (row x_A + col x_B)` with respect to the per-atom `x`.
    fn adjoint_atoms(&self, w: &Mat<f64>, row: &Mat<f64>, col: &Mat<f64>, out: &mut [f64]) {
        let layout = &self.geom.layout;
        for nu in 0..layout.n_ao() {
            let b = self.ao_atom[nu];
            let wc = w.col_as_slice(nu);
            for (a, aos) in layout.atom_aos.iter().enumerate() {
                let wa = &wc[aos.clone()];
                let dot = |m: &Mat<f64>| -> f64 {
                    wa.iter()
                        .zip(&m.col_as_slice(nu)[aos.clone()])
                        .map(|(x, y)| x * y)
                        .sum()
                };
                out[a] += dot(row);
                out[b] += dot(col);
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::density::tests::Rng;
    use super::super::geometry::tests::{setup_of, system};
    use super::super::integrals::tests::params;
    use super::super::scf::gates::{geometry_of, golden};
    use super::*;
    use crate::core_infra::json::JsonValue;

    /// Numbers in scientific notation.
    fn sci(v: &[f64]) -> String {
        v.iter()
            .map(|x| format!("{x:.1e}"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    fn intermediate(name: &str) -> (Vec<u8>, Vec<[f64; 3]>) {
        let doc = golden("intermediates");
        let list = doc.get("cases").and_then(JsonValue::as_array).unwrap();
        geometry_of(
            list.iter()
                .find(|v| v.get("name").and_then(JsonValue::as_str) == Some(name))
                .unwrap(),
        )
    }

    fn max_diff(a: &Mat<f64>, f: impl Fn(usize, usize) -> f64) -> f64 {
        let mut m = 0.0_f64;
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                m = m.max((a[(i, j)] - f(i, j)).abs());
            }
        }
        m
    }

    fn inner(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        let mut s = 0.0;
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                s += a[(i, j)] * b[(i, j)];
            }
        }
        s
    }

    /// The tangent along random displacements against 5-point differences of the rebuilt
    /// layer (1e-8), and the adjoint identity with random weights (1e-10 relative), in the
    /// three EEQ-BC models; up to f shells.
    #[test]
    fn the_layer_tangent_and_its_adjoint() {
        let p = params();
        let mut rng = Rng(0x1234_5678);
        let mut worst = [0.0_f64; 2];
        for (name, model) in [
            ("H2O", "switching"),
            ("PH3", "fragment"),
            ("Ni(CO)4", "original"),
            ("CeF4", "switching"),
        ] {
            let (numbers, coords) = intermediate(name);
            let sys = system(&numbers, &coords, 0, 1);
            let setup = setup_of(model, &sys);
            let layer = GeometryLayer::build(p, &sys, &setup).unwrap();
            for form in [ChargeForm::Stored, ChargeForm::Adjoint] {
                let d = LayerDerivatives::new(p, &setup, &layer, form).unwrap();
                let na = numbers.len();
                let u: Vec<f64> = (0..3 * na).map(|_| rng.next()).collect();
                let t = d.along(&u).unwrap();
                let h = 1e-3;
                let at = |s: f64| {
                    let x: Vec<[f64; 3]> = coords
                        .iter()
                        .enumerate()
                        .map(|(a, c)| std::array::from_fn(|k| c[k] + s * u[3 * a + k]))
                        .collect();
                    GeometryLayer::build(p, &system(&numbers, &x, 0, 1), &setup).unwrap()
                };
                let l = [at(h), at(-h), at(2.0 * h), at(-2.0 * h)];
                let fd = |f: &dyn Fn(&GeometryLayer) -> f64| {
                    (8.0 * (f(&l[0]) - f(&l[1])) - (f(&l[2]) - f(&l[3]))) / (12.0 * h)
                };
                let mut dev = [0.0_f64; 7];
                dev[0] = max_diff(&t.integrals.overlap, |i, j| {
                    fd(&|g| g.integrals.overlap[(i, j)])
                });
                for k in 0..3 {
                    dev[1] = dev[1].max(max_diff(&t.integrals.dipole[k], |i, j| {
                        fd(&|g| g.integrals.dipole[k][(i, j)])
                    }));
                }
                for k in 0..6 {
                    dev[2] = dev[2].max(max_diff(&t.integrals.quadrupole[k], |i, j| {
                        fd(&|g| g.integrals.quadrupole[k][(i, j)])
                    }));
                }
                dev[3] = max_diff(&t.one_electron, |i, j| {
                    fd(&|g| g.one_electron.total[(i, j)])
                });
                dev[4] = max_diff(&t.exchange.mfx, |i, j| fd(&|g| g.exchange.mfx[(i, j)])).max(
                    max_diff(&t.exchange.bond_order, |i, j| {
                        fd(&|g| g.exchange.bond_order[(i, j)])
                    }),
                );
                for a in 0..na {
                    dev[5] = dev[5]
                        .max((t.cn[a] - fd(&|g| g.cn[a])).abs())
                        .max((t.charges[a] - fd(&|g| g.eeqbc.charges[a])).abs())
                        .max((t.q_eff[a] - fd(&|g| g.scf_basis.q_eff[a])).abs())
                        .max((t.q_eff_h0[a] - fd(&|g| g.h0_basis.q_eff[a])).abs());
                }
                for &(a, b, x) in &t.dispersion {
                    dev[6] = dev[6].max((x - fd(&|g| g.dispersion.pair[(a, b)])).abs());
                }
                // The adjoint.
                let layout = &layer.layout;
                let mut w = LayerWeights::zeros(layout);
                let (n, ns) = (layout.n_ao(), layout.n_shells());
                let mut random = |r: usize, c: usize| Mat::from_fn(r, c, |_, _| rng.next());
                w.overlap = random(n, n);
                w.dipole = std::array::from_fn(|_| random(n, n));
                w.quadrupole = std::array::from_fn(|_| random(n, n));
                let s = random(n, n);
                w.one_electron = Mat::from_fn(n, n, |i, j| s[(i, j)] + s[(j, i)]);
                w.mfx = random(ns, ns);
                w.bond_order = random(na, na);
                w.de_dcn = (0..na).map(|_| rng.next()).collect();
                w.positions = (0..3 * na).map(|_| rng.next()).collect();
                let g = d.contract(&w).unwrap();
                let left: f64 = g.iter().zip(&u).map(|(x, y)| x * y).sum();
                let mut right = inner(&w.overlap, &t.integrals.overlap);
                for k in 0..3 {
                    right += inner(&w.dipole[k], &t.integrals.dipole[k]);
                }
                for k in 0..6 {
                    right += inner(&w.quadrupole[k], &t.integrals.quadrupole[k]);
                }
                right += inner(&w.one_electron, &t.one_electron);
                right += inner(&w.mfx, &t.exchange.mfx);
                right += inner(&w.bond_order, &t.exchange.bond_order);
                right += w.de_dcn.iter().zip(&t.cn).map(|(x, y)| x * y).sum::<f64>();
                right += w.positions.iter().zip(&u).map(|(x, y)| x * y).sum::<f64>();
                let adjoint = (left - right).abs() / right.abs().max(1.0);
                println!(
                    "{name} ({model}, {form:?}): tangent {}, adjoint {adjoint:.1e}",
                    sci(&dev)
                );
                worst[0] = dev.iter().fold(worst[0], |m, x| m.max(*x));
                worst[1] = worst[1].max(adjoint);
            }
        }
        assert!(worst[0] <= 1e-8 && worst[1] <= 1e-10, "{worst:?}");
    }
}
