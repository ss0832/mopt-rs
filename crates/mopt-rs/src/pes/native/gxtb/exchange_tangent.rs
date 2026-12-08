//! The first-order changes of the exchange terms, with the products of the reference density
//! kept ([`super::exchange`] has the formulas; this module differentiates them once).
//!
//! For one real component `X` of the density (`E = sum weight E[X]`, [`super::exchange`]
//! "Spin blocks") with `M = S X`, `N = X S`, `D = S X S`, `A0 = H0[X]`, `A1 = H1[M]`,
//! `B1 = H1[N]`:
//!
//! `g = dE/dX = -1/8 (H0[D] + A1 S + S B1 + S A0 S)`,
//! `dE/dS = -1/8 (A0 N^T + M^T A0 + X^T A1 + B1 X^T)`.
//!
//! A component is symmetric or antisymmetric ([`Parity`]; `N = +-M^T`, `B1 = +-A1^T`) except
//! the two of the spin-flip block of a G density, so that most products are formed once; of
//! the spin-flip block the transposes (equal energies) are not formed at all.
//!
//! A change is `(dX, dS, dG, dK, dq)`: of the density, the metric, the kernels and the shell
//! charges (through `lambda(q)`). Every derivative below is the product rule written out:
//!
//! - [`ExchangeState::fock_change`]: `dF` and the change of the shell potential;
//! - [`ExchangeState::weights_change`]: the change of the gradient weights
//!   ([`super::exchange::ExchangeWeights`]).
//!
//! The kernel-vector products of the coupled-perturbed equations are `fock_change` with `dX`
//! and `dq` alone (five matrix products per component; the same numbers as
//! [`super::exchange::fock_response`]).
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
use super::density::{DensityKind, SpinDensity, SpinFock};
use super::exchange::{
    onsite_coefficients, shell_potential, ExchangeKernels, ExchangeWeights, Onsite,
};
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::mul;

/// The symmetry of a component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Parity {
    Symmetric,
    Antisymmetric,
    General,
}

impl Parity {
    fn sign(self) -> f64 {
        if self == Self::Antisymmetric {
            -1.0
        } else {
            1.0
        }
    }
}

/// The real components `(weight, parity, X)` of a density, the spin-flip block once.
fn components(density: &SpinDensity) -> Vec<(f64, Parity, Mat<f64>)> {
    let re = |m: &Mat<c64>| Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)].re);
    let im = |m: &Mat<c64>| Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)].im);
    match density {
        SpinDensity::Restricted(p) => vec![(1.0, Parity::Symmetric, p.clone())],
        SpinDensity::Collinear { alpha, beta } => vec![
            (2.0, Parity::Symmetric, alpha.clone()),
            (2.0, Parity::Symmetric, beta.clone()),
        ],
        SpinDensity::General { aa, ab, bb } => vec![
            (2.0, Parity::Symmetric, re(aa)),
            (2.0, Parity::Antisymmetric, im(aa)),
            (2.0, Parity::Symmetric, re(bb)),
            (2.0, Parity::Antisymmetric, im(bb)),
            (4.0, Parity::General, re(ab)),
            (4.0, Parity::General, im(ab)),
        ],
    }
}

/// The Fock blocks of the gradients `g` of the components (order of [`components`]).
fn assemble(kind: DensityKind, mut g: Vec<Mat<f64>>) -> MoptResult<SpinFock> {
    let complex = |r: &Mat<f64>, i: &Mat<f64>| {
        Mat::from_fn(r.nrows(), r.ncols(), |a, b| {
            c64::new(2.0 * r[(a, b)], 2.0 * i[(a, b)])
        })
    };
    match (kind, g.len()) {
        (DensityKind::Restricted, 1) => Ok(SpinFock::Restricted(g.remove(0))),
        (DensityKind::Collinear, 2) => Ok(SpinFock::Collinear {
            alpha: scaled(&g[0], 2.0),
            beta: scaled(&g[1], 2.0),
        }),
        (DensityKind::General, 6) => Ok(SpinFock::General {
            aa: complex(&g[0], &g[1]),
            bb: complex(&g[2], &g[3]),
            ab: complex(&g[4], &g[5]),
        }),
        _ => Err(MoptError::calc(
            "g-xTB exchange: components of another representation".to_string(),
        )),
    }
}

fn scaled(a: &Mat<f64>, f: f64) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| f * a[(i, j)])
}

fn add(a: &mut Mat<f64>, b: &Mat<f64>) {
    for j in 0..a.ncols() {
        let (x, y) = (a.col_as_slice_mut(j), b.col_as_slice(j));
        for (p, q) in x.iter_mut().zip(y) {
            *p += q;
        }
    }
}

fn transposed(a: &Mat<f64>, sign: f64) -> Mat<f64> {
    Mat::from_fn(a.ncols(), a.nrows(), |i, j| sign * a[(j, i)])
}

/// `a += z + sign z^T`.
fn add_paired(a: &mut Mat<f64>, z: &Mat<f64>, sign: f64) {
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            a[(i, j)] += z[(i, j)] + sign * z[(j, i)];
        }
    }
}

/// `out += g o y` (elementwise).
fn add_hadamard(out: &mut Mat<f64>, g: &Mat<f64>, y: &Mat<f64>) {
    for j in 0..out.ncols() {
        let (gc, yc) = (g.col_as_slice(j), y.col_as_slice(j));
        for (o, (p, q)) in out.col_as_slice_mut(j).iter_mut().zip(gc.iter().zip(yc)) {
            *o += p * q;
        }
    }
}

/// The geometry part of a change: of the metric, of the MFX kernel (shell pairs), of the
/// bond-order kernel (atom pairs).
#[derive(Debug, Clone)]
pub struct KernelChange {
    /// `dS` (the shift of the metric is constant).
    pub overlap: Mat<f64>,
    /// `dG` per shell pair.
    pub mfx: Mat<f64>,
    /// `dK` per atom pair.
    pub bond_order: Mat<f64>,
}

/// One component of the reference density with its products.
#[derive(Debug, Clone)]
struct Component {
    weight: f64,
    parity: Parity,
    x: Mat<f64>,
    m: Mat<f64>,
    n: Mat<f64>,
    d: Mat<f64>,
    a0: Mat<f64>,
    a1: Mat<f64>,
    b1: Mat<f64>,
    /// `A0 S`.
    a0s: Mat<f64>,
    /// `S A0` (general components).
    sa0: Mat<f64>,
}

/// The exchange terms at one density, ready for their first-order changes.
#[derive(Debug, Clone)]
pub struct ExchangeState<'a> {
    layout: &'a BasisLayout,
    kernels: &'a ExchangeKernels,
    kind: DensityKind,
    s: Mat<f64>,
    /// `G` expanded to AOs.
    g0: Mat<f64>,
    /// `G - 4 K` expanded to AOs.
    g1: Mat<f64>,
    onsite: Onsite,
    components: Vec<Component>,
}

/// The kernels of a change expanded to AOs, with the change of the onsite parameters.
struct OperatorChange<'c> {
    g0: Option<Mat<f64>>,
    g1: Option<Mat<f64>>,
    onsite: Onsite,
    ds: Option<&'c Mat<f64>>,
}

/// The first-order changes of the products of a component.
struct ComponentChange {
    dm: Mat<f64>,
    dn: Mat<f64>,
    dd: Mat<f64>,
    /// `d(H0[X])`.
    da0: Mat<f64>,
    /// `d(H1[M])`.
    da1: Mat<f64>,
    /// `d(H1[N])`.
    db1: Mat<f64>,
}

/// `G` (or its change) over shells and `-4 K` over atoms, expanded to AOs: `(G, G - 4 K)`.
fn expand(layout: &BasisLayout, mfx: &Mat<f64>, bond: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    let n = layout.n_ao();
    let sh = &layout.ao_shell;
    let atom: Vec<usize> = (0..n).map(|u| layout.ao_atom(u)).collect();
    let g0 = Mat::from_fn(n, n, |u, v| mfx[(sh[u], sh[v])]);
    let g1 = Mat::from_fn(n, n, |u, v| {
        let k = if atom[u] == atom[v] {
            0.0
        } else {
            4.0 * bond[(atom[u], atom[v])]
        };
        g0[(u, v)] - k
    });
    (g0, g1)
}

/// `out += H_lambda[y]` (the onsite operator of [`super::exchange`]).
fn add_onsite(layout: &BasisLayout, onsite: &Onsite, y: &Mat<f64>, out: &mut Mat<f64>) {
    for (atom, aos) in layout.atom_aos.iter().enumerate() {
        let s0 = layout.atom_shells[atom].start;
        let lam = &onsite.lambda[atom];
        for u in aos.clone() {
            let a = layout.ao_shell[u];
            let mut diag = -2.0 * onsite.ri[a] * y[(u, u)];
            for v in aos.clone() {
                let b = layout.ao_shell[v];
                if a == b && u != v {
                    let f = 0.5 * (layout.shells[a].l * (layout.shells[a].l + 1)) as f64;
                    out[(u, v)] += onsite.ri[a] * ((f + 2.0) * y[(v, u)] - 2.0 * y[(u, v)]);
                } else {
                    out[(u, v)] += 0.5 * lam[(a - s0, b - s0)] * y[(v, u)];
                }
                diag += 0.5 * lam[(a - s0, b - s0)] * y[(v, v)];
            }
            out[(u, u)] += diag;
        }
    }
}

impl<'a> ExchangeState<'a> {
    /// The state of `density` with shell charges `q` in the metric `s`.
    pub fn new(
        layout: &'a BasisLayout,
        kernels: &'a ExchangeKernels,
        s: &Mat<f64>,
        density: &SpinDensity,
        q: &[f64],
    ) -> MoptResult<Self> {
        let n = layout.n_ao();
        if density.n_ao() != n || s.nrows() != n || q.len() != layout.n_shells() {
            return Err(MoptError::calc(format!(
                "g-xTB exchange state: a density of {} AOs for a basis of {n}",
                density.n_ao()
            )));
        }
        let (g0, g1) = expand(layout, &kernels.mfx, &kernels.bond_order);
        let mut out = Self {
            layout,
            kernels,
            kind: density.kind(),
            s: s.clone(),
            g0,
            g1,
            onsite: Onsite::new(layout, kernels, q, false),
            components: Vec::new(),
        };
        out.components = components(density)
            .into_iter()
            .map(|(w, parity, x)| out.component(w, parity, x))
            .collect();
        Ok(out)
    }

    /// `H0[y]`.
    fn h0(&self, y: &Mat<f64>) -> Mat<f64> {
        let mut out = Mat::zeros(y.nrows(), y.ncols());
        add_hadamard(&mut out, &self.g0, y);
        add_onsite(self.layout, &self.onsite, y, &mut out);
        out
    }

    /// `H1[y]`.
    fn h1(&self, y: &Mat<f64>) -> Mat<f64> {
        let mut out = Mat::zeros(y.nrows(), y.ncols());
        add_hadamard(&mut out, &self.g1, y);
        add_onsite(self.layout, &self.onsite, y, &mut out);
        out
    }

    fn component(&self, weight: f64, parity: Parity, x: Mat<f64>) -> Component {
        let s = &self.s;
        let m = mul(s.as_ref(), x.as_ref());
        let general = parity == Parity::General;
        let n = if general {
            mul(x.as_ref(), s.as_ref())
        } else {
            transposed(&m, parity.sign())
        };
        let d = mul(m.as_ref(), s.as_ref());
        let a0 = self.h0(&x);
        let a1 = self.h1(&m);
        let b1 = if general {
            self.h1(&n)
        } else {
            transposed(&a1, parity.sign())
        };
        let a0s = mul(a0.as_ref(), s.as_ref());
        let sa0 = if general {
            mul(s.as_ref(), a0.as_ref())
        } else {
            transposed(&a0s, parity.sign())
        };
        Component {
            weight,
            parity,
            x,
            m,
            n,
            d,
            a0,
            a1,
            b1,
            a0s,
            sa0,
        }
    }

    fn operator_change<'c>(
        &self,
        dq: &[f64],
        geometry: Option<&'c KernelChange>,
    ) -> MoptResult<OperatorChange<'c>> {
        if dq.len() != self.layout.n_shells() {
            return Err(MoptError::calc(
                "g-xTB exchange change: shell charges of another basis".to_string(),
            ));
        }
        let (g0, g1) = match geometry {
            Some(c) => {
                let (a, b) = expand(self.layout, &c.mfx, &c.bond_order);
                (Some(a), Some(b))
            }
            None => (None, None),
        };
        Ok(OperatorChange {
            g0,
            g1,
            onsite: Onsite::new(self.layout, self.kernels, dq, true),
            ds: geometry.map(|c| &c.overlap),
        })
    }

    /// `(dH0)[y]` (`first`) or `(dH1)[y]` added to `out`.
    fn add_changed(&self, op: &OperatorChange<'_>, bond: bool, y: &Mat<f64>, out: &mut Mat<f64>) {
        let g = if bond { &op.g1 } else { &op.g0 };
        if let Some(g) = g {
            add_hadamard(out, g, y);
        }
        add_onsite(self.layout, &op.onsite, y, out);
    }

    fn component_change(
        &self,
        c: &Component,
        dx: Option<&Mat<f64>>,
        op: &OperatorChange<'_>,
    ) -> ComponentChange {
        let n = c.x.nrows();
        let s = &self.s;
        let general = c.parity == Parity::General;
        let mut dm = match dx {
            Some(dx) => mul(s.as_ref(), dx.as_ref()),
            None => Mat::zeros(n, n),
        };
        if let Some(ds) = op.ds {
            add(&mut dm, &mul(ds.as_ref(), c.x.as_ref()));
        }
        let dn = if general {
            let mut dn = match dx {
                Some(dx) => mul(dx.as_ref(), s.as_ref()),
                None => Mat::zeros(n, n),
            };
            if let Some(ds) = op.ds {
                add(&mut dn, &mul(c.x.as_ref(), ds.as_ref()));
            }
            dn
        } else {
            transposed(&dm, c.parity.sign())
        };
        let mut dd = mul(dm.as_ref(), s.as_ref());
        if let Some(ds) = op.ds {
            add(&mut dd, &mul(c.m.as_ref(), ds.as_ref()));
        }
        let mut da0 = match dx {
            Some(dx) => self.h0(dx),
            None => Mat::zeros(n, n),
        };
        self.add_changed(op, false, &c.x, &mut da0);
        let mut da1 = self.h1(&dm);
        self.add_changed(op, true, &c.m, &mut da1);
        let db1 = if general {
            let mut db1 = self.h1(&dn);
            self.add_changed(op, true, &c.n, &mut db1);
            db1
        } else {
            transposed(&da1, c.parity.sign())
        };
        ComponentChange {
            dm,
            dn,
            dd,
            da0,
            da1,
            db1,
        }
    }

    /// The change of `g` of one component.
    fn gradient_change(
        &self,
        c: &Component,
        t: &ComponentChange,
        op: &OperatorChange<'_>,
    ) -> Mat<f64> {
        let s = &self.s;
        let mut g = self.h0(&t.dd);
        self.add_changed(op, false, &c.d, &mut g);
        // S dA0 S.
        add(
            &mut g,
            &mul(mul(s.as_ref(), t.da0.as_ref()).as_ref(), s.as_ref()),
        );
        // dA1 S + A1 dS + dS A0 S, and their transposes' counterparts.
        let mut z = mul(t.da1.as_ref(), s.as_ref());
        if let Some(ds) = op.ds {
            add(&mut z, &mul(c.a1.as_ref(), ds.as_ref()));
            add(&mut z, &mul(ds.as_ref(), c.a0s.as_ref()));
        }
        if c.parity == Parity::General {
            add(&mut g, &z);
            let mut y = mul(s.as_ref(), t.db1.as_ref());
            if let Some(ds) = op.ds {
                add(&mut y, &mul(ds.as_ref(), c.b1.as_ref()));
                add(&mut y, &mul(c.sa0.as_ref(), ds.as_ref()));
            }
            add(&mut g, &y);
        } else {
            add_paired(&mut g, &z, c.parity.sign());
        }
        scaled(&g, -0.125)
    }

    /// The components of a density change matched with those of the reference.
    fn matched(&self, delta: Option<&SpinDensity>) -> MoptResult<Vec<Option<Mat<f64>>>> {
        match delta {
            None => Ok(vec![None; self.components.len()]),
            Some(d) => {
                if d.kind() != self.kind || d.n_ao() != self.layout.n_ao() {
                    return Err(MoptError::calc(
                        "g-xTB exchange change: density and change of different references"
                            .to_string(),
                    ));
                }
                Ok(components(d).into_iter().map(|(_, _, x)| Some(x)).collect())
            }
        }
    }

    /// The change of the Fock blocks (at fixed shell potential) and of the shell potential for
    /// the changes `delta` of the density, `dq` of the shell charges and `geometry` of metric
    /// and kernels.
    ///
    /// Test: against [`super::exchange::fock_response`] (no geometry) and against central
    /// differences of [`super::exchange::evaluate`] (1e-9).
    pub fn fock_change(
        &self,
        delta: Option<&SpinDensity>,
        dq: &[f64],
        geometry: Option<&KernelChange>,
    ) -> MoptResult<(SpinFock, Vec<f64>)> {
        let op = self.operator_change(dq, geometry)?;
        let dx = self.matched(delta)?;
        let mut grads = Vec::with_capacity(self.components.len());
        let mut lam: Vec<Mat<f64>> = self
            .kernels
            .onsite
            .iter()
            .map(|m| Mat::zeros(m.nrows(), m.ncols()))
            .collect();
        let mut ri = vec![0.0; self.layout.n_shells()];
        for (c, dx) in self.components.iter().zip(&dx) {
            let t = self.component_change(c, dx.as_ref(), &op);
            grads.push(self.gradient_change(c, &t, &op));
            let mut pairs: Vec<(&Mat<f64>, &Mat<f64>)> =
                vec![(&c.x, &t.dd), (&t.dn, &c.m), (&c.n, &t.dm)];
            if let Some(dx) = dx {
                pairs.push((dx, &c.d));
            }
            let (l, r) = onsite_coefficients(self.layout, &pairs);
            for (a, m) in lam.iter_mut().zip(&l) {
                add(a, &scaled(m, c.weight));
            }
            for (a, x) in ri.iter_mut().zip(&r) {
                *a += c.weight * x;
            }
        }
        let v = shell_potential(self.layout, self.kernels, &lam, &ri);
        Ok((assemble(self.kind, grads)?, v))
    }

    /// The gradient weights at the reference ([`super::exchange::kernel_weights`]).
    pub fn weights(&self) -> ExchangeWeights {
        let n = self.layout.n_ao();
        let mut out = self.no_weights();
        let mut ws = Mat::<f64>::zeros(n, n);
        for c in &self.components {
            let w = -0.125 * c.weight;
            let mut d = mul(c.a0.as_ref(), c.n.transpose());
            add(&mut d, &mul(c.m.transpose(), c.a0.as_ref()));
            add(&mut d, &mul(c.x.transpose(), c.a1.as_ref()));
            add(&mut d, &mul(c.b1.as_ref(), c.x.transpose()));
            add(&mut ws, &scaled(&d, w));
            self.add_kernel_weights(c.weight, &[(&c.x, &c.d)], &[(&c.n, &c.m)], &mut out);
        }
        out.overlap = Mat::from_fn(n, n, |i, j| 0.5 * (ws[(i, j)] + ws[(j, i)]));
        out
    }

    fn no_weights(&self) -> ExchangeWeights {
        let l = self.layout;
        ExchangeWeights {
            overlap: Mat::zeros(l.n_ao(), l.n_ao()),
            mfx_kernel: Mat::zeros(l.n_shells(), l.n_shells()),
            bond_order_kernel: Mat::zeros(l.n_atoms(), l.n_atoms()),
        }
    }

    /// Add `-w/8 sum (u o v)` of both lists per shell pair, `w/2 sum (u o v)` of the second
    /// per atom pair.
    fn add_kernel_weights(
        &self,
        w: f64,
        first: &[(&Mat<f64>, &Mat<f64>)],
        second: &[(&Mat<f64>, &Mat<f64>)],
        out: &mut ExchangeWeights,
    ) {
        let l = self.layout;
        let n = l.n_ao();
        let atom: Vec<usize> = (0..n).map(|u| l.ao_atom(u)).collect();
        for v in 0..n {
            for u in 0..n {
                let mut x = 0.0;
                for (a, b) in first {
                    x += a[(u, v)] * b[(u, v)];
                }
                let mut y = 0.0;
                for (a, b) in second {
                    y += a[(u, v)] * b[(u, v)];
                }
                out.mfx_kernel[(l.ao_shell[u], l.ao_shell[v])] -= 0.125 * w * (x + y);
                if atom[u] != atom[v] {
                    out.bond_order_kernel[(atom[u], atom[v])] += 0.5 * w * y;
                }
            }
        }
    }

    /// The change of [`Self::weights`] and of the shell potential for the changes `delta`, `dq`
    /// and `geometry`.
    ///
    /// Test: against central differences of [`super::exchange::kernel_weights`] (1e-9).
    pub fn weights_change(
        &self,
        delta: &SpinDensity,
        dq: &[f64],
        geometry: &KernelChange,
    ) -> MoptResult<(ExchangeWeights, Vec<f64>)> {
        let op = self.operator_change(dq, Some(geometry))?;
        let dx = self.matched(Some(delta))?;
        let n = self.layout.n_ao();
        let mut out = self.no_weights();
        let mut ws = Mat::<f64>::zeros(n, n);
        let mut lam: Vec<Mat<f64>> = self
            .kernels
            .onsite
            .iter()
            .map(|m| Mat::zeros(m.nrows(), m.ncols()))
            .collect();
        let mut ri = vec![0.0; self.layout.n_shells()];
        for (c, dx) in self.components.iter().zip(&dx) {
            let Some(dx) = dx else { continue };
            let t = self.component_change(c, Some(dx), &op);
            let (l, r) = onsite_coefficients(
                self.layout,
                &[(dx, &c.d), (&c.x, &t.dd), (&t.dn, &c.m), (&c.n, &t.dm)],
            );
            for (a, m) in lam.iter_mut().zip(&l) {
                add(a, &scaled(m, c.weight));
            }
            for (a, x) in ri.iter_mut().zip(&r) {
                *a += c.weight * x;
            }
            let w = -0.125 * c.weight;
            if c.parity == Parity::General {
                let mut d = mul(t.da0.as_ref(), c.n.transpose());
                add(&mut d, &mul(c.a0.as_ref(), t.dn.transpose()));
                add(&mut d, &mul(t.dm.transpose(), c.a0.as_ref()));
                add(&mut d, &mul(c.m.transpose(), t.da0.as_ref()));
                add(&mut d, &mul(dx.transpose(), c.a1.as_ref()));
                add(&mut d, &mul(c.x.transpose(), t.da1.as_ref()));
                add(&mut d, &mul(t.db1.as_ref(), c.x.transpose()));
                add(&mut d, &mul(c.b1.as_ref(), dx.transpose()));
                add(&mut ws, &scaled(&d, w));
            } else {
                // dE/dS = -w/8 sign (Y + Y^T), Y = A0 M + X A1.
                let mut d = mul(t.da0.as_ref(), c.m.as_ref());
                add(&mut d, &mul(c.a0.as_ref(), t.dm.as_ref()));
                add(&mut d, &mul(dx.as_ref(), c.a1.as_ref()));
                add(&mut d, &mul(c.x.as_ref(), t.da1.as_ref()));
                add(&mut ws, &scaled(&d, 2.0 * w * c.parity.sign()));
            }
            self.add_kernel_weights(
                c.weight,
                &[(dx, &c.d), (&c.x, &t.dd)],
                &[(&t.dn, &c.m), (&c.n, &t.dm)],
                &mut out,
            );
        }
        out.overlap = Mat::from_fn(n, n, |i, j| 0.5 * (ws[(i, j)] + ws[(j, i)]));
        let v = shell_potential(self.layout, self.kernels, &lam, &ri);
        Ok((out, v))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::density::tests::{open_shell_fixtures, Rng};
    use super::super::exchange::{evaluate, kernel_weights, response};
    use super::super::functional::tests::random_change;
    use super::super::integrals::tests::params;
    use super::*;

    fn max_diff(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        let mut m = 0.0_f64;
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                m = m.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        m
    }

    fn fock_diff(a: &SpinFock, b: &SpinFock) -> f64 {
        let c = |x: &Mat<c64>, y: &Mat<c64>| {
            let mut m = 0.0_f64;
            for j in 0..x.ncols() {
                for i in 0..x.nrows() {
                    let d = x[(i, j)] - y[(i, j)];
                    m = m.max(d.re.abs()).max(d.im.abs());
                }
            }
            m
        };
        match (a, b) {
            (SpinFock::Restricted(x), SpinFock::Restricted(y)) => max_diff(x, y),
            (
                SpinFock::Collinear { alpha, beta },
                SpinFock::Collinear {
                    alpha: ya,
                    beta: yb,
                },
            ) => max_diff(alpha, ya).max(max_diff(beta, yb)),
            (
                SpinFock::General { aa, ab, bb },
                SpinFock::General {
                    aa: ya,
                    ab: yab,
                    bb: yb,
                },
            ) => c(aa, ya).max(c(ab, yab)).max(c(bb, yb)),
            _ => f64::NAN,
        }
    }

    fn fock_fd(a: &SpinFock, b: &SpinFock, h: f64) -> SpinFock {
        let r = |x: &Mat<f64>, y: &Mat<f64>| {
            Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
                (x[(i, j)] - y[(i, j)]) / (2.0 * h)
            })
        };
        let c = |x: &Mat<c64>, y: &Mat<c64>| {
            Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
                (x[(i, j)] - y[(i, j)]) * (0.5 / h)
            })
        };
        match (a, b) {
            (SpinFock::Restricted(x), SpinFock::Restricted(y)) => SpinFock::Restricted(r(x, y)),
            (
                SpinFock::Collinear { alpha, beta },
                SpinFock::Collinear {
                    alpha: ya,
                    beta: yb,
                },
            ) => SpinFock::Collinear {
                alpha: r(alpha, ya),
                beta: r(beta, yb),
            },
            (
                SpinFock::General { aa, ab, bb },
                SpinFock::General {
                    aa: ya,
                    ab: yab,
                    bb: yb,
                },
            ) => SpinFock::General {
                aa: c(aa, ya),
                ab: c(ab, yab),
                bb: c(bb, yb),
            },
            _ => a.clone(),
        }
    }

    /// Every change against the reference implementation (no geometry) and against central
    /// differences along a joint change of density, metric, kernels and charges (the terms are
    /// polynomials of low order in them), for R, U and G densities of O2.
    #[test]
    fn exchange_changes_against_differences() {
        let p = params();
        let mut rng = Rng(0x51ed_270b);
        let f = &open_shell_fixtures()[0];
        let layout = f.layout();
        let coords = f.coords();
        let kernels = ExchangeKernels::new(p, &layout, &coords).unwrap();
        let s = f.metric.clone();
        let n = layout.n_ao();
        let (ns, na) = (layout.n_shells(), layout.n_atoms());
        let densities = [
            SpinDensity::Restricted(rng.symmetric(n)),
            SpinDensity::Collinear {
                alpha: rng.symmetric(n),
                beta: rng.symmetric(n),
            },
            rng.general(n),
        ];
        let mut worst = [0.0_f64; 4];
        for density in densities {
            let q: Vec<f64> = (0..ns).map(|_| 0.3 * rng.next()).collect();
            let dq: Vec<f64> = (0..ns).map(|_| 0.3 * rng.next()).collect();
            let delta = random_change(&mut rng, &density);
            let symmetric = |m: Mat<f64>| {
                Mat::from_fn(m.nrows(), m.ncols(), |i, j| 0.5 * (m[(i, j)] + m[(j, i)]))
            };
            let change = KernelChange {
                overlap: rng.symmetric(n),
                mfx: symmetric(Mat::from_fn(ns, ns, |_, _| rng.next())),
                bond_order: symmetric(Mat::from_fn(na, na, |_, _| rng.next())),
            };
            let state = ExchangeState::new(&layout, &kernels, &s, &density, &q).unwrap();
            // Against exchange.rs.
            let (a, va) = state.fock_change(Some(&delta), &dq, None).unwrap();
            let (b, vb) = response(&layout, &kernels, &s, &density, &q, &delta, &dq).unwrap();
            worst[0] = worst[0].max(fock_diff(&a, &b));
            for (x, y) in va.iter().zip(&vb) {
                worst[0] = worst[0].max((x - y).abs());
            }
            let w = state.weights();
            let wr = kernel_weights(&layout, &kernels, &s, &density, &q).unwrap();
            // The kernels are symmetric: only the symmetric parts of their weights count.
            worst[1] = worst[1]
                .max(max_diff(&w.overlap, &wr.overlap))
                .max(max_diff(
                    &symmetric(w.mfx_kernel),
                    &symmetric(wr.mfx_kernel.clone()),
                ))
                .max(max_diff(
                    &symmetric(w.bond_order_kernel),
                    &symmetric(wr.bond_order_kernel.clone()),
                ));
            // Differences along everything.
            let h = 1e-4;
            let at = |t: f64| {
                let k = ExchangeKernels {
                    mfx: Mat::from_fn(ns, ns, |i, j| kernels.mfx[(i, j)] + t * change.mfx[(i, j)]),
                    bond_order: Mat::from_fn(na, na, |i, j| {
                        kernels.bond_order[(i, j)] + t * change.bond_order[(i, j)]
                    }),
                    ..kernels.clone()
                };
                let st = Mat::from_fn(n, n, |i, j| s[(i, j)] + t * change.overlap[(i, j)]);
                let d = super::super::functional::tests::displaced(&density, &delta, t);
                let qt: Vec<f64> = q.iter().zip(&dq).map(|(x, y)| x + t * y).collect();
                let (_, fock, v) = evaluate(&layout, &k, &st, &d, &qt).unwrap();
                (fock, v, kernel_weights(&layout, &k, &st, &d, &qt).unwrap())
            };
            let (fp, vp, wp) = at(h);
            let (fm, vm, wm) = at(-h);
            let (df, dv) = state.fock_change(Some(&delta), &dq, Some(&change)).unwrap();
            let scale = wr.overlap.norm_max().max(1.0);
            worst[2] = worst[2].max(fock_diff(&df, &fock_fd(&fp, &fm, h)) / scale);
            for k in 0..ns {
                worst[2] = worst[2].max((dv[k] - (vp[k] - vm[k]) / (2.0 * h)).abs() / scale);
            }
            let (dw, dvw) = state.weights_change(&delta, &dq, &change).unwrap();
            for k in 0..ns {
                worst[0] = worst[0].max((dvw[k] - dv[k]).abs() / scale);
            }
            let fd = |a: &Mat<f64>, b: &Mat<f64>| {
                Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
                    (a[(i, j)] - b[(i, j)]) / (2.0 * h)
                })
            };
            worst[3] = worst[3]
                .max(max_diff(&dw.overlap, &fd(&wp.overlap, &wm.overlap)) / scale)
                .max(
                    max_diff(
                        &symmetric(dw.mfx_kernel),
                        &symmetric(fd(&wp.mfx_kernel, &wm.mfx_kernel)),
                    ) / scale,
                )
                .max(
                    max_diff(
                        &symmetric(dw.bond_order_kernel),
                        &symmetric(fd(&wp.bond_order_kernel, &wm.bond_order_kernel)),
                    ) / scale,
                );
        }
        println!("exchange changes: {worst:?}");
        assert!(worst[0] <= 1e-10 && worst[1] <= 1e-10, "{worst:?}");
        assert!(worst[2] <= 1e-6 && worst[3] <= 1e-6, "{worst:?}");
    }
}
