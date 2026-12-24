//! The analytic Hessian of a converged SCF (gxtb-rs 0.5.2 `hessian/relaxed_total.rs`,
//! `hessian/frozen_total.rs`; `response/mrsf/hessian.rs` for RO, `spin/generalized_ks/nuclear.rs`
//! for G assemble the same quantity term by term).
//!
//! The gradient is `g = sum W . dI/dR` with the weights `W` of the geometry-layer intermediates
//! `I` at the density `P` and the energy-weighted density ([`super::gradient`]). Its derivative
//! along a Cartesian coordinate `y` is, exactly,
//!
//! `H_xy = sum W . d^2I/dx dy + sum dW/dy . dI/dx`:
//!
//! - the first sum, once for all `x, y`, is
//!   [`super::geometry::GeometryLayer::explicit_hessian`] (integrals, `q_eff`, EEQ-BC charges,
//!   CNs, exchange kernels, and the whole of `Tr(H P)` at fixed `P`) and
//!   [`super::dispersion::RevD4::explicit_hessian`] (revD4 two- and three-body at fixed charges);
//! - the second, per `y`, has the first-order changes of the weights under the displacement:
//!   through the geometry ([`super::tangent::LayerDerivatives::along`]: integrals, H, CNs,
//!   kernels, and with the integrals the populations at fixed `P`) and through `dP^y`, `dW^y` of
//!   the coupled-perturbed equations ([`super::response`]). They are contracted with the first
//!   derivatives `dI/dx` of all coordinates `x` at once by the adjoint of the tangent
//!   ([`super::tangent::LayerDerivatives::contract`]).
//!
//! The population terms enter with one pass of their first derivatives over [`Dual`] numbers
//! that carry the joint change of positions, CNs and populations
//! ([`super::coulomb::derivatives`], [`super::repulsion::derivatives`]), the exchange terms with
//! [`super::exchange_tangent`]. Per `y` the Fock change `F^(y)` at fixed density is formed, used
//! as the right-hand side and freed: nothing of the size `3N x n x n` is stored. The
//! coordinates run in parallel, each by itself, so that the result does not depend on the number
//! of threads. No line is a finite difference.
//!
//! **Cost.** Per coordinate: the tangent and its adjoint (about 60 `n^2` operations each, no
//! integrals), the exchange changes (about 16 matrix products), and the coupled-perturbed
//! solution (10 to 25 Fock responses of 5 matrix products per density component); once: the
//! second derivatives of the integrals and of the revD4 triples.
//!
//! **Accuracy.** The response solution enters at first order in its residual
//! ([`super::response::TOLERANCE`]), the SCF solution at first order in its orbital gradient;
//! the asymmetry of the raw matrix measures both ([`Hessian::asymmetry`]). It is symmetrized at
//! the end.
//!
//! **Memory** is estimated before anything is built ([`estimate_bytes`]) and an estimate
//! above the budget ([`crate::core_infra::memory::budget_bytes`] of `-calc_opt
//! hessian_memory=GIB`) is refused with a message that states both, never answered by finite
//! differences.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over AOs, atoms and coordinates read clearer here.
#![allow(clippy::needless_range_loop)]

use faer::Mat;
use rayon::prelude::*;

use super::basis::BasisLayout;
use super::coulomb::{self, PopulationTerm};
use super::density::{
    magnetization_densities, mulliken, potential_fock, scf_metric, Populations, Potentials,
    SpinDensity, SpinFock,
};
use super::eeqbc::EeqbcSetup;
use super::exchange;
use super::functional::{add_fock, Functional};
use super::gradient;
use super::options::Reference;
use super::params::GxtbParams;
use super::repulsion;
use super::response::{FirstOrder, KeptResponse, Response, Starts};
use super::scf::ScfSolution;
use super::tangent::{ChargeForm, Charges, GeometryTangent, LayerDerivatives, LayerWeights};
use crate::core_infra::memory;
use crate::error::{MoptError, MoptResult};
use crate::math::ad::Dual;

/// The model of the Hessian's peak memory (bytes) for `n_atoms` atoms, `n_ao` AOs,
/// `n_occ` occupied orbitals (spinors for G), `threads` threads and the form `form` of the
/// derivatives of the charges: a part once per Hessian (the kept first derivatives of the
/// layer, 61 matrices; the explicit second derivatives are made before them and take less)
/// and a part per thread (the tangent, the weights and the response of one coordinate) in
/// units of `n_ao^2` numbers, the matrices over the atoms (`(6N)^2`, `(5N)^2`, the Hessian;
/// stored charges: their Jacobians), and five amplitude vectors per thread. Fitted with a
/// margin of about a quarter to the largest resident memory above that before the Hessian (1
/// and 4 threads, in `n_ao^2` numbers; aspirin, caffeine, C16H34 and sildenafil): R 108 to 153
/// and 229 to 305, U 121 to 146 and 241 to 353, RO 143 to 150 and 287 to 303, G 217 and 523 to 638
/// in the adjoint form (the stored one at most a tenth more).
pub fn estimate_bytes(
    reference: Reference,
    n_atoms: usize,
    n_ao: usize,
    n_occ: usize,
    threads: usize,
    form: ChargeForm,
) -> f64 {
    let (n, a) = (n_ao as f64, n_atoms as f64);
    let (once, per_thread) = match reference {
        Reference::Restricted => (90.0, 55.0),
        Reference::Unrestricted | Reference::RestrictedOpen => (90.0, 70.0),
        Reference::Generalized => (100.0, 160.0),
    };
    let (dim, parts) = match reference {
        Reference::Generalized => (2.0 * n, 2.0),
        _ => (n, 1.0),
    };
    let channels = match reference {
        Reference::Unrestricted | Reference::RestrictedOpen => 2.0,
        _ => 1.0,
    };
    let n_virt = (dim - n_occ as f64).max(0.0);
    let amplitudes = 5.0 * channels * parts * n_occ as f64 * n_virt;
    let atoms = match form {
        ChargeForm::Stored => 270.0,
        ChargeForm::Adjoint => 250.0,
    };
    let fixed = once * n * n + atoms * a * a;
    8.0 * (fixed + threads.max(1) as f64 * (per_thread * n * n + amplitudes))
}

/// The most memory the response of one structure may take as the start of later ones (bytes).
pub const KEPT_RESPONSE: f64 = 256.0 * 1024.0 * 1024.0;

/// Refuse a Hessian whose estimated memory exceeds the budget (`given_gib`: the
/// `hessian_memory` setting; otherwise half of the free memory); what is left of the budget
/// (bytes).
pub fn check_memory(
    reference: Reference,
    n_atoms: usize,
    n_ao: usize,
    n_occ: usize,
    threads: usize,
    form: ChargeForm,
    given_gib: Option<f64>,
) -> MoptResult<f64> {
    let need = estimate_bytes(reference, n_atoms, n_ao, n_occ, threads, form);
    let (budget, source) = memory::budget_bytes(given_gib);
    if need > budget {
        return Err(MoptError::unsupported(format!(
            "g-xTB ({}): the analytic Hessian of {n_atoms} atoms ({n_ao} AOs) would need about \
             {:.2} GiB, more than the budget of {}; raise it with -calc_opt hessian_memory=GIB \
             or use fewer threads (-core). No finite-difference Hessian is made instead",
            reference.letter(),
            need / memory::GIB,
            memory::describe(budget, source)
        )));
    }
    Ok(budget - need)
}

/// A Hessian before and after its symmetrization.
#[derive(Debug, Clone)]
pub struct Hessian {
    /// The symmetric `3N x 3N` matrix (Hartree/Bohr^2).
    pub matrix: Mat<f64>,
    /// The largest `|H_xy - H_yx|` before the symmetrization.
    pub asymmetry: f64,
    /// The largest number of CG iterations of a coordinate.
    pub iterations: usize,
    /// The CG iterations of all coordinates.
    pub total_iterations: usize,
    /// The response of the coordinates, where it was asked for (the start of later ones).
    pub response: Option<KeptResponse>,
}

/// The change of the population terms along a joint change of geometry and populations.
struct TermChange {
    /// `dV` (without the exchange shell potential).
    potentials: Potentials<f64>,
    /// The change of the explicit position derivatives (`3N`).
    positions: Vec<f64>,
    /// The change of the derivatives with respect to the g-xTB CNs.
    de_dcn: Vec<f64>,
}

fn dual(re: &[f64], eps: &[f64]) -> Vec<Dual> {
    re.iter()
        .zip(eps)
        .map(|(&re, &eps)| Dual { re, eps })
        .collect()
}

fn dual_rows<const K: usize>(re: &[[f64; K]], eps: &[[f64; K]]) -> Vec<[Dual; K]> {
    re.iter()
        .zip(eps)
        .map(|(a, b)| {
            std::array::from_fn(|k| Dual {
                re: a[k],
                eps: b[k],
            })
        })
        .collect()
}

/// `a + b` of populations.
fn add_populations(a: &mut Populations<f64>, b: &Populations<f64>) {
    let add = |x: &mut [f64], y: &[f64]| {
        for (p, q) in x.iter_mut().zip(y) {
            *p += q;
        }
    };
    add(&mut a.shell_charges, &b.shell_charges);
    add(&mut a.atomic_charges, &b.atomic_charges);
    for (x, y) in a.shell_magnetization.iter_mut().zip(&b.shell_magnetization) {
        add(x, y);
    }
    for (x, y) in a.dipoles.iter_mut().zip(&b.dipoles) {
        add(x, y);
    }
    for (x, y) in a.quadrupoles.iter_mut().zip(&b.quadrupoles) {
        add(x, y);
    }
}

/// `out_mu,nu += sign v_s(nu) p_nu,mu`: the weight of the metric in `sum_s v_s sum_(nu in s) (p
/// S')_nu,nu`.
fn add_population_weights(
    layout: &BasisLayout,
    v: &[f64],
    p: &Mat<f64>,
    sign: f64,
    out: &mut Mat<f64>,
) {
    for nu in 0..p.ncols() {
        let w = sign * v[layout.ao_shell[nu]];
        for mu in 0..p.nrows() {
            out[(mu, nu)] += w * p[(nu, mu)];
        }
    }
}

/// Everything the derivatives of one converged solution share.
pub struct Derivatives<'a> {
    params: &'a GxtbParams,
    setup: &'a EeqbcSetup,
    functional: Functional<'a>,
    solution: &'a ScfSolution,
    layer: LayerDerivatives<'a>,
    response: Response<'a>,
    metric: Mat<f64>,
    /// The spin-summed density.
    total: Mat<f64>,
    /// The magnetization densities.
    magnetization: Option<[Mat<f64>; 3]>,
}

impl<'a> Derivatives<'a> {
    /// The derivatives of `solution` (its SCF at the electronic temperature `temperature`, K),
    /// those of the charges in the form `form`.
    pub fn new(
        params: &'a GxtbParams,
        setup: &'a EeqbcSetup,
        functional: &Functional<'a>,
        solution: &'a ScfSolution,
        temperature: f64,
        form: ChargeForm,
    ) -> MoptResult<Self> {
        let charges = Charges::new(params, setup, functional.geom, form)?;
        Self::with_charges(params, setup, functional, solution, temperature, charges)
    }

    /// [`Self::new`] with the derivatives of the charges.
    fn with_charges(
        params: &'a GxtbParams,
        setup: &'a EeqbcSetup,
        functional: &Functional<'a>,
        solution: &'a ScfSolution,
        temperature: f64,
        charges: Charges<'a>,
    ) -> MoptResult<Self> {
        let geom = functional.geom;
        Ok(Self {
            params,
            setup,
            functional: *functional,
            solution,
            layer: LayerDerivatives::with_charges(params, geom, charges)?,
            response: Response::new(functional, solution, temperature)?,
            metric: scf_metric(&geom.integrals.overlap),
            total: solution.density.total(),
            magnetization: magnetization_densities(&solution.density),
        })
    }

    /// The layer's derivatives.
    pub fn layer(&self) -> &LayerDerivatives<'a> {
        &self.layer
    }

    /// The functional at the structure of the solution.
    pub fn functional(&self) -> &Functional<'a> {
        &self.functional
    }

    /// The solution.
    pub fn solution(&self) -> &'a ScfSolution {
        self.solution
    }

    /// The coupled-perturbed equations.
    pub fn response(&self) -> &Response<'a> {
        &self.response
    }

    fn layout(&self) -> &'a BasisLayout {
        &self.functional.geom.layout
    }

    /// The change of the populations: through the integrals at fixed density, and through the
    /// density change `delta`.
    fn population_change(
        &self,
        t: &GeometryTangent,
        delta: Option<&SpinDensity>,
    ) -> MoptResult<Populations<f64>> {
        let layout = self.layout();
        let mut out = mulliken(
            layout,
            &t.integrals.overlap,
            &t.integrals,
            &self.solution.density,
            None,
        )?;
        if let Some(d) = delta {
            let ints = &self.functional.geom.integrals;
            add_populations(&mut out, &mulliken(layout, &self.metric, ints, d, None)?);
        }
        Ok(out)
    }

    /// The change of the population terms along the displacement of `t` with the population
    /// change `dpop`.
    fn term_change(&self, t: &GeometryTangent, dpop: &Populations<f64>) -> MoptResult<TermChange> {
        let geom = self.functional.geom;
        let layout = self.layout();
        let na = layout.n_atoms();
        let pop = &self.solution.evaluation.populations;
        let coords: Vec<[Dual; 3]> = (0..na)
            .map(|a| {
                std::array::from_fn(|k| Dual {
                    re: geom.coords[a][k],
                    eps: t.displacement[3 * a + k],
                })
            })
            .collect();
        let cn = dual(&geom.cn, &t.cn);
        let pd = Populations {
            shell_charges: dual(&pop.shell_charges, &dpop.shell_charges),
            atomic_charges: dual(&pop.atomic_charges, &dpop.atomic_charges),
            shell_magnetization: dual_rows(&pop.shell_magnetization, &dpop.shell_magnetization),
            dipoles: dual_rows(&pop.dipoles, &dpop.dipoles),
            quadrupoles: dual_rows(&pop.quadrupoles, &dpop.quadrupoles),
        };
        let mut c = coulomb::derivatives(self.params, layout, &coords, &cn, &pd)?;
        geom.spin.add_potentials(&pd, &mut c.potentials);
        let rep =
            repulsion::derivatives(self.params, &geom.numbers, &coords, &cn, &pd.atomic_charges);
        // revD4: the geometry dependence at fixed charges is in the explicit Hessian.
        let scales = geom.dispersion.charge_scales(&pd.atomic_charges);
        let mut vd: Vec<f64> = vec![0.0; na];
        for &(a, b, dpair) in &t.dispersion {
            let pair = Dual {
                re: geom.dispersion.pair[(a, b)],
                eps: dpair,
            };
            vd[a] -= (scales[a].1 * scales[b].0 * pair).eps;
            vd[b] -= (scales[b].1 * scales[a].0 * pair).eps;
        }
        let mut positions: Vec<f64> = (0..3 * na)
            .map(|x| c.positions[x / 3][x % 3].eps + rep.positions[x / 3][x % 3].eps)
            .collect();
        self.layer
            .dispersion
            .contract(|a, b| -(scales[a].0 * scales[b].0).eps, &mut positions);
        let mut potentials = Potentials {
            shell: c
                .potentials
                .shell
                .iter()
                .map(|d| d.eps)
                .collect::<Vec<f64>>(),
            magnetization: c
                .potentials
                .magnetization
                .iter()
                .map(|v| v.map(|d| d.eps))
                .collect(),
            dipole: c
                .potentials
                .dipole
                .iter()
                .map(|v| v.map(|d| d.eps))
                .collect(),
            quadrupole: c
                .potentials
                .quadrupole
                .iter()
                .map(|v| v.map(|d| d.eps))
                .collect(),
        };
        for a in 0..na {
            for s in layout.atom_shells[a].clone() {
                potentials.shell[s] += rep.potential[a].eps + vd[a];
            }
        }
        Ok(TermChange {
            potentials,
            positions,
            de_dcn: c
                .de_dcn
                .iter()
                .zip(&rep.de_dcn)
                .map(|(x, y)| x.eps + y.eps)
                .collect(),
        })
    }

    /// `F^(x)`: the change of the Fock blocks along the displacement of `t` at fixed density.
    ///
    /// Test: against central differences of the Fock blocks of the displaced layer at the same
    /// density (1e-8), R, U and G.
    pub fn fock_change(&self, t: &GeometryTangent) -> MoptResult<SpinFock> {
        let geom = self.functional.geom;
        let layout = self.layout();
        let kind = self.solution.density.kind();
        let dpop = self.population_change(t, None)?;
        let mut dv = self.term_change(t, &dpop)?.potentials;
        let (dfx, dvx) =
            self.response
                .exchange()
                .fock_change(None, &dpop.shell_charges, Some(&t.exchange))?;
        for (v, w) in dv.shell.iter_mut().zip(&dvx) {
            *v += w;
        }
        let mut f = potential_fock(
            layout,
            &t.integrals.overlap,
            &t.integrals,
            &self.solution.evaluation.potentials,
            kind,
        )?;
        add_fock(
            &mut f,
            &potential_fock(layout, &self.metric, &geom.integrals, &dv, kind)?,
        )?;
        f.add_charge_channel(&t.one_electron);
        add_fock(&mut f, &dfx)?;
        Ok(f)
    }

    /// The change of the gradient weights along the displacement of `t` with the first-order
    /// response `first` (the geometry part of the one-electron and revD4 weights left out: it
    /// is in the explicit Hessian).
    fn weights_change(&self, t: &GeometryTangent, first: &FirstOrder) -> MoptResult<LayerWeights> {
        self.weights_change_with(t, first, None)
    }

    /// [`Self::weights_change`] with the change `own` of the potentials at fixed populations and
    /// geometry (that of a parameter of the terms).
    pub(super) fn weights_change_with(
        &self,
        t: &GeometryTangent,
        first: &FirstOrder,
        own: Option<&Potentials<f64>>,
    ) -> MoptResult<LayerWeights> {
        let layout = self.layout();
        let n = layout.n_ao();
        let dpop = self.population_change(t, Some(&first.density))?;
        let terms = self.term_change(t, &dpop)?;
        let (exchange, dvx) = self.response.exchange().weights_change(
            &first.density,
            &dpop.shell_charges,
            &t.exchange,
        )?;
        let mut dv = terms.potentials;
        for (v, w) in dv.shell.iter_mut().zip(&dvx) {
            *v += w;
        }
        for (v, w) in dv
            .shell
            .iter_mut()
            .zip(own.into_iter().flat_map(|o| &o.shell))
        {
            *v += w;
        }
        let pot = &self.solution.evaluation.potentials;
        let dtotal = first.density.total();
        let mut out = LayerWeights::zeros(layout);
        out.overlap = exchange.overlap;
        out.overlap -= &first.weighted;
        add_population_weights(layout, &dv.shell, &self.total, -1.0, &mut out.overlap);
        add_population_weights(layout, &pot.shell, &dtotal, -1.0, &mut out.overlap);
        if let (Some(rho), Some(drho)) =
            (&self.magnetization, magnetization_densities(&first.density))
        {
            for k in 0..3 {
                let w: Vec<f64> = pot.magnetization.iter().map(|m| m[k]).collect();
                let dw: Vec<f64> = dv.magnetization.iter().map(|m| m[k]).collect();
                add_population_weights(layout, &dw, &rho[k], 1.0, &mut out.overlap);
                add_population_weights(layout, &w, &drho[k], 1.0, &mut out.overlap);
            }
        }
        for nu in 0..n {
            for mu in 0..n {
                let a = layout.ao_atom(mu);
                let (p, dp) = (self.total[(mu, nu)], dtotal[(mu, nu)]);
                for k in 0..3 {
                    out.dipole[k][(mu, nu)] -= dv.dipole[a][k] * p + pot.dipole[a][k] * dp;
                }
                for k in 0..6 {
                    out.quadrupole[k][(mu, nu)] -=
                        dv.quadrupole[a][k] * p + pot.quadrupole[a][k] * dp;
                }
            }
        }
        out.one_electron = dtotal;
        out.positions = terms.positions;
        out.de_dcn = terms.de_dcn;
        out.mfx = exchange.mfx_kernel;
        out.bond_order = exchange.bond_order_kernel;
        Ok(out)
    }

    /// The tangent of the layer and the first-order response of the solution along the
    /// displacement `u` (`3N`), from `starts` (zero without them).
    pub fn first_order(
        &self,
        u: &[f64],
        starts: Option<&Starts<'_>>,
    ) -> MoptResult<(GeometryTangent, FirstOrder)> {
        let t = self.layer.along(u)?;
        let f = self.fock_change(&t)?;
        let start = starts.map(|s| s.along(&self.response, u));
        let first = self
            .response
            .first_order(&f, &t.integrals.overlap, start.as_deref())?;
        Ok((t, first))
    }

    /// The Hessian, the coupled-perturbed equations started from the solutions `kept` of an
    /// earlier structure where they fit; with the solutions of this one where they take at most
    /// `room` bytes (and [`KEPT_RESPONSE`]).
    pub fn hessian(&self, kept: Option<&KeptResponse>, room: f64) -> MoptResult<Hessian> {
        let explicit = explicit(
            self.params,
            self.setup,
            &self.functional,
            self.solution,
            &self.layer.charges,
        )?;
        self.hessian_with(explicit, kept, room)
    }

    /// [`Self::hessian`] with the second derivatives at fixed weights, density and charges
    /// ([`explicit`]).
    fn hessian_with(
        &self,
        mut explicit: Mat<f64>,
        kept: Option<&KeptResponse>,
        room: f64,
    ) -> MoptResult<Hessian> {
        let m = 3 * self.layout().n_atoms();
        if self.functional.geom.metric_floor.is_some() {
            let w = gradient::energy_weighted_density(
                &self.solution.orbitals,
                &self.solution.evaluation.fock,
            )?;
            let weights = gradient::weights(self.params, &self.functional, self.solution, &w)?;
            let mut floor = self.layer.metric_curvature(&weights.integrals.overlap)?;
            crate::math::linalg::symmetrize(&mut floor);
            explicit += floor;
        }
        let starts = kept
            .and_then(|k| self.response.starts(k))
            .filter(|s| s.len() == m);
        let keep = KeptResponse::bytes_of(&self.response, m) as f64 <= room.min(KEPT_RESPONSE);
        let columns: Vec<(Vec<f64>, usize, Vec<f64>)> = (0..m)
            .into_par_iter()
            .map(|y| {
                let mut u = vec![0.0; m];
                u[y] = 1.0;
                let (t, first) = self.first_order(&u, starts.as_ref())?;
                let w = self.weights_change(&t, &first)?;
                let amplitudes = if keep {
                    self.response.kept(&first.amplitudes)
                } else {
                    Vec::new()
                };
                Ok((self.layer.contract(&w)?, first.iterations, amplitudes))
            })
            .collect::<MoptResult<_>>()?;
        let raw = Mat::from_fn(m, m, |x, y| explicit[(x, y)] + columns[y].0[x]);
        let mut asymmetry = 0.0_f64;
        for y in 0..m {
            for x in 0..y {
                asymmetry = asymmetry.max((raw[(x, y)] - raw[(y, x)]).abs());
            }
        }
        let matrix = Mat::from_fn(m, m, |x, y| 0.5 * (raw[(x, y)] + raw[(y, x)]));
        if (0..m).any(|y| matrix.col_as_slice(y).iter().any(|v| !v.is_finite())) {
            return Err(MoptError::calc(
                "g-xTB: the analytic Hessian is not finite".to_string(),
            ));
        }
        Ok(Hessian {
            matrix,
            asymmetry,
            iterations: columns.iter().map(|c| c.1).max().unwrap_or(0),
            total_iterations: columns.iter().map(|c| c.1).sum(),
            response: keep.then(|| {
                self.response
                    .keep(columns.into_iter().map(|c| c.2).collect())
            }),
        })
    }
}

/// The analytic Hessian of `solution` (its SCF at the electronic temperature `temperature`, K;
/// at `T > 0` that of the free energy).
///
/// Tests: against Richardson-extrapolated central differences of the analytic gradient for
/// water, O2 (U, RO, G), ions, Ni(CO)4, \[CuCl4\]2-, CeF4, scalene H3 (non-collinear G), with
/// Fermi smearing (R, U), in the three EEQ-BC models; against `tests/golden/gxtb_*.json`
/// (gxtb-rs); symmetry and sum rules; 1, 4 and 16 threads; G at a collinear state equals U.
pub fn hessian(
    params: &GxtbParams,
    setup: &EeqbcSetup,
    functional: &Functional<'_>,
    solution: &ScfSolution,
    temperature: f64,
) -> MoptResult<Hessian> {
    let form = ChargeForm::of(functional.geom.n_atoms());
    hessian_from(
        params,
        setup,
        functional,
        solution,
        temperature,
        None,
        0.0,
        form,
    )
}

/// [`hessian`] with the coupled-perturbed equations started from the response `kept` of another
/// structure, with the response of this one where it takes at most `room` bytes, and with the
/// derivatives of the charges in the form `form` (the result does not depend on it).
///
/// Test: the two forms give the same Hessian (R, U, RO, G, the three EEQ-BC models, with
/// smearing).
#[allow(clippy::too_many_arguments)]
pub fn hessian_from(
    params: &GxtbParams,
    setup: &EeqbcSetup,
    functional: &Functional<'_>,
    solution: &ScfSolution,
    temperature: f64,
    kept: Option<&KeptResponse>,
    room: f64,
    form: ChargeForm,
) -> MoptResult<Hessian> {
    // The explicit part first: what it needs is gone before the first derivatives of the layer
    // are kept.
    let charges = Charges::new(params, setup, functional.geom, form)?;
    let explicit = explicit(params, setup, functional, solution, &charges)?;
    Derivatives::with_charges(params, setup, functional, solution, temperature, charges)?
        .hessian_with(explicit, kept, room)
}

/// The second derivatives at fixed weights, density and charges (without the curvature of a floor
/// of the metric).
///
/// Test: through the whole Hessian.
fn explicit(
    params: &GxtbParams,
    setup: &EeqbcSetup,
    functional: &Functional<'_>,
    solution: &ScfSolution,
    charges: &Charges<'_>,
) -> MoptResult<Mat<f64>> {
    let geom = functional.geom;
    let w = gradient::energy_weighted_density(&solution.orbitals, &solution.evaluation.fock)?;
    let weights = gradient::weights(params, functional, solution, &w)?;
    drop(w);
    let kernels = exchange::kernel_slopes(params, &geom.layout, &geom.coords);
    let mut out = geom.explicit_hessian(
        params,
        setup,
        &weights,
        Some(&solution.density.total()),
        charges,
        &kernels,
    )?;
    drop(weights);
    out += geom.dispersion.explicit_hessian(
        params,
        &geom.numbers,
        &geom.coords,
        &solution.evaluation.populations.atomic_charges,
    )?;
    Ok(out)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines
)]
mod tests {
    use super::super::cubic;
    use super::super::density::tests::Rng;
    use super::super::geometry::tests::{setup_of, system};
    use super::super::geometry::GeometryLayer;
    use super::super::integrals::tests::params;
    use super::super::metric_floor::TAU;
    use super::super::scf::gates::{geometry_of, golden};
    use super::super::scf::{self, ElectronCount, Guess, ScfSettings};
    use super::super::spin::SpinTexture;
    use super::*;
    use crate::core_infra::json::JsonValue;
    use crate::domain::MolecularSystem;

    /// Numbers in scientific notation.
    fn sci(v: &[f64]) -> String {
        v.iter()
            .map(|x| format!("{x:.1e}"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    fn items<'a>(doc: &'a JsonValue, key: &str) -> &'a [JsonValue] {
        doc.get(key).and_then(JsonValue::as_array).unwrap()
    }

    fn text<'a>(v: &'a JsonValue, key: &str) -> &'a str {
        v.get(key).and_then(JsonValue::as_str).unwrap_or("")
    }

    fn number(v: &JsonValue, key: &str) -> Option<f64> {
        v.get(key).and_then(JsonValue::as_f64)
    }

    #[derive(Clone)]
    struct Molecule {
        name: String,
        numbers: Vec<u8>,
        coords: Vec<[f64; 3]>,
        charge: i32,
        multiplicity: u32,
    }

    impl Molecule {
        fn of(v: &JsonValue) -> Self {
            let (numbers, coords) = geometry_of(v);
            let multiplicity = number(v, "multiplicity")
                .map(|m| m as u32)
                .or_else(|| number(v, "unpaired_electrons").map(|u| u as u32 + 1))
                .or_else(|| number(v, "uhf").map(|u| u as u32 + 1))
                .unwrap_or(1);
            Self {
                name: text(v, "name").to_string(),
                numbers,
                coords,
                charge: number(v, "charge").unwrap_or(0.0) as i32,
                multiplicity,
            }
        }

        fn find(file: &str, key: &str, name: &str) -> Self {
            let doc = golden(file);
            Self::of(
                items(&doc, key)
                    .iter()
                    .find(|c| text(c, "name") == name)
                    .unwrap_or_else(|| panic!("{file}: no {name}")),
            )
        }

        fn at(&self, coords: &[[f64; 3]]) -> MolecularSystem {
            system(&self.numbers, coords, self.charge, self.multiplicity)
        }

        fn scalene_h3() -> Self {
            let (a, b, c) = (4.0_f64, 4.4_f64, 4.8_f64);
            let x = (a * a + c * c - b * b) / (2.0 * a);
            Self {
                name: "scalene".to_string(),
                numbers: vec![1; 3],
                coords: vec![
                    [0.0, 0.0, 0.0],
                    [a, 0.0, 0.0],
                    [x, (c * c - x * x).sqrt(), 0.0],
                ],
                charge: 0,
                multiplicity: 4,
            }
        }
    }

    fn seed_of(name: &str, n: usize) -> SpinTexture {
        let mut t = SpinTexture::collinear(n);
        if name.contains("triangle_120") || name.contains("scalene") {
            for (k, d) in t.directions.iter_mut().enumerate() {
                let a = (120.0 * k as f64).to_radians();
                *d = [a.sin(), 0.0, a.cos()];
            }
        } else if name == "O2_triplet_90" {
            t.directions[1] = [0.0, -1.0, 0.0];
        }
        t
    }

    fn tight(temperature: f64) -> ScfSettings {
        ScfSettings {
            accuracy: 1e-8,
            temperature,
            ..ScfSettings::default()
        }
    }

    struct Run {
        layer: GeometryLayer,
        setup: EeqbcSetup,
        solution: ScfSolution,
        temperature: f64,
        /// The floor of the metric.
        tau: f64,
    }

    impl Run {
        fn new(
            sys: &MolecularSystem,
            setup: &EeqbcSetup,
            reference: Reference,
            temperature: f64,
            guess: Guess,
            tau: f64,
        ) -> Self {
            let p = params();
            let layer = GeometryLayer::build_with_floor(p, sys, setup, tau).unwrap();
            let electrons = ElectronCount::of_structure(p, &layer.layout, sys.spin_charge).unwrap();
            let solution = scf::solve(
                &Functional { geom: &layer },
                reference,
                electrons,
                &tight(temperature),
                guess,
                false,
            )
            .unwrap();
            Self {
                layer,
                setup: setup.clone(),
                solution,
                temperature,
                tau,
            }
        }

        fn first(mol: &Molecule, model: &str, reference: Reference, temperature: f64) -> Self {
            Self::floored(mol, model, reference, temperature, TAU)
        }

        fn floored(
            mol: &Molecule,
            model: &str,
            reference: Reference,
            temperature: f64,
            tau: f64,
        ) -> Self {
            let sys = mol.at(&mol.coords);
            let guess = if reference == Reference::Generalized {
                Guess::Texture(seed_of(&mol.name, sys.n_atoms()))
            } else {
                Guess::Eeqbc
            };
            Self::new(
                &sys,
                &setup_of(model, &sys),
                reference,
                temperature,
                guess,
                tau,
            )
        }

        fn hessian(&self) -> Hessian {
            hessian(
                params(),
                &self.setup,
                &Functional { geom: &self.layer },
                &self.solution,
                self.temperature,
            )
            .unwrap()
        }

        fn gradient(&self) -> Vec<f64> {
            gradient::gradient(
                params(),
                &self.setup,
                &Functional { geom: &self.layer },
                &self.solution,
            )
            .unwrap()
        }

        /// The gradient at `coords` on this solution's branch.
        fn gradient_at(&self, mol: &Molecule, coords: &[[f64; 3]]) -> Vec<f64> {
            Self::new(
                &mol.at(coords),
                &self.setup,
                self.solution.reference,
                self.temperature,
                Guess::Previous(self.solution.state()),
                self.tau,
            )
            .gradient()
        }
    }

    fn displaced(coords: &[[f64; 3]], d: &[f64], t: f64) -> Vec<[f64; 3]> {
        coords
            .iter()
            .enumerate()
            .map(|(a, x)| std::array::from_fn(|k| x[k] + t * d[3 * a + k]))
            .collect()
    }

    /// `d g / dt` along `d` by Richardson-extrapolated central differences.
    fn richardson(run: &Run, mol: &Molecule, d: &[f64], h: f64) -> Vec<f64> {
        let g = |t: f64| run.gradient_at(mol, &displaced(&mol.coords, d, t));
        let (p1, m1, p2, m2) = (g(h), g(-h), g(0.5 * h), g(-0.5 * h));
        (0..d.len())
            .map(|i| {
                let coarse = (p1[i] - m1[i]) / (2.0 * h);
                let fine = (p2[i] - m2[i]) / h;
                (4.0 * fine - coarse) / 3.0
            })
            .collect()
    }

    /// The largest deviation of `H d` from differences along `count` random directions.
    fn directional(run: &Run, mol: &Molecule, h: &Hessian, count: usize, seed: u64) -> f64 {
        let m = 3 * mol.numbers.len();
        let mut rng = Rng(seed);
        let mut worst = 0.0_f64;
        for _ in 0..count {
            let mut d: Vec<f64> = (0..m).map(|_| rng.next()).collect();
            let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            d.iter_mut().for_each(|x| *x /= norm);
            let fd = richardson(run, mol, &d, 2e-3);
            for x in 0..m {
                let an: f64 = (0..m).map(|y| h.matrix[(x, y)] * d[y]).sum();
                worst = worst.max((an - fd[x]).abs());
            }
        }
        worst
    }

    /// The largest translational and rotational defects of `H`: `sum_B H_A,B` and `H (e x R) -
    /// e x g` (the gradient turns with the molecule).
    fn sum_rules(mol: &Molecule, h: &Mat<f64>, g: &[f64]) -> (f64, f64) {
        let n = mol.numbers.len();
        let (mut t, mut r) = (0.0_f64, 0.0_f64);
        for x in 0..3 * n {
            for k in 0..3 {
                t = t.max((0..n).map(|b| h[(x, 3 * b + k)]).sum::<f64>().abs());
            }
        }
        for axis in 0..3 {
            let cross = |v: [f64; 3]| -> [f64; 3] {
                let mut e = [0.0; 3];
                e[axis] = 1.0;
                [
                    e[1] * v[2] - e[2] * v[1],
                    e[2] * v[0] - e[0] * v[2],
                    e[0] * v[1] - e[1] * v[0],
                ]
            };
            let u: Vec<f64> = mol.coords.iter().flat_map(|&c| cross(c)).collect();
            for a in 0..n {
                let turned = cross([g[3 * a], g[3 * a + 1], g[3 * a + 2]]);
                for k in 0..3 {
                    let v: f64 = (0..3 * n).map(|y| h[(3 * a + k, y)] * u[y]).sum();
                    r = r.max((v - turned[k]).abs());
                }
            }
        }
        (t, r)
    }

    /// One molecule: asymmetry, sum rules and directional differences, printed and returned as
    /// `(asymmetry, translation, rotation, differences)`.
    fn gate(
        mol: &Molecule,
        model: &str,
        reference: Reference,
        t: f64,
        directions: usize,
    ) -> [f64; 4] {
        let run = Run::first(mol, model, reference, t);
        let h = run.hessian();
        let (tr, rot) = sum_rules(mol, &h.matrix, &run.gradient());
        let fd = directional(&run, mol, &h, directions, 99);
        println!(
            "{:<22} {} {model:<9} T = {t:>6}: asymmetry {:.1e}, translation {tr:.1e}, rotation \
             {rot:.1e}, differences {fd:.1e}, {} CG iterations",
            mol.name,
            reference.letter(),
            h.asymmetry,
            h.iterations
        );
        [h.asymmetry, tr, rot, fd]
    }

    fn check(worst: &mut [f64; 4], x: [f64; 4]) {
        for (w, v) in worst.iter_mut().zip(x) {
            *w = w.max(v);
        }
    }

    #[test]
    fn a_hessian_beyond_its_budget_is_refused_with_both_numbers() {
        // 600 atoms, 1500 AOs in G: tens of GiB against a budget of 1 GiB.
        let adjoint = ChargeForm::Adjoint;
        let err = check_memory(
            Reference::Generalized,
            600,
            1500,
            1200,
            8,
            adjoint,
            Some(1.0),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(
            err.contains("GiB") && err.contains("hessian_memory"),
            "{err}"
        );
        assert!(err.contains("No finite-difference"), "{err}");
        let stored = ChargeForm::Stored;
        assert!(check_memory(Reference::Restricted, 3, 7, 4, 1, stored, Some(1.0)).is_ok());
        assert!(
            estimate_bytes(Reference::Generalized, 10, 40, 16, 1, stored)
                > estimate_bytes(Reference::Unrestricted, 10, 40, 8, 1, stored)
        );
        assert!(
            estimate_bytes(Reference::Restricted, 10, 25, 14, 1, stored)
                > estimate_bytes(Reference::Restricted, 10, 25, 14, 1, adjoint)
        );
    }

    const MODELS: [&str; 3] = ["switching", "fragment", "original"];

    fn assert_gates(worst: [f64; 4]) {
        println!(
            "worst (asymmetry, translation, rotation, differences): {}",
            sci(&worst)
        );
        assert!(
            worst[0] <= 1e-9 && worst[1] <= 1e-9 && worst[2] <= 1e-8 && worst[3] <= 1e-8,
            "{worst:?}"
        );
    }

    /// Water in every reference and every EEQ-BC model.
    #[test]
    fn hessian_differences_water() {
        let mol = Molecule::find("intermediates", "cases", "H2O");
        let mut worst = [0.0_f64; 4];
        for model in MODELS {
            for reference in [
                Reference::Restricted,
                Reference::Unrestricted,
                Reference::RestrictedOpen,
                Reference::Generalized,
            ] {
                check(&mut worst, gate(&mol, model, reference, 0.0, 2));
            }
        }
        assert_gates(worst);
    }

    /// Triplets of CH2 and O2 in U, RO and G and every EEQ-BC model; O2 from the 90 degree
    /// seed too.
    #[test]
    fn hessian_differences_triplets() {
        let mut worst = [0.0_f64; 4];
        for name in ["CH2_triplet", "O2_triplet"] {
            let mol = Molecule::find("U", "cases", name);
            for model in MODELS {
                for reference in [
                    Reference::Unrestricted,
                    Reference::RestrictedOpen,
                    Reference::Generalized,
                ] {
                    check(&mut worst, gate(&mol, model, reference, 0.0, 2));
                }
            }
        }
        let mol = Molecule::find("G", "cases", "O2_triplet_90");
        check(
            &mut worst,
            gate(&mol, "switching", Reference::Generalized, 0.0, 2),
        );
        assert_gates(worst);
    }

    /// The response of one structure starts the coupled-perturbed equations of another one (R, U,
    /// RO, G, with smearing) and of the third derivatives along patterns of its own: the Hessians
    /// and third derivatives are those without the start (1e-10; the residual at the end is the
    /// same), with fewer CG iterations for a near structure (not O2 and H3, whose CG ends because
    /// it has exhausted its small space), and nearly none for its own patterns; another reference
    /// or a structure of other atoms gives no start.
    #[test]
    fn the_response_of_another_structure_starts_the_equations() {
        let water = Molecule::find("intermediates", "cases", "H2O");
        let triplet = Molecule::find("U", "cases", "CH2_triplet");
        let canted = Molecule::find("G", "cases", "O2_triplet_90");
        let scalene = Molecule::scalene_h3();
        let mut rng = Rng(0x5eed);
        let mut worst = 0.0_f64;
        for (mol, reference, temperature) in [
            (&water, Reference::Restricted, 0.0),
            (&water, Reference::Restricted, 20000.0),
            (&triplet, Reference::Unrestricted, 0.0),
            (&triplet, Reference::Unrestricted, 8000.0),
            (&triplet, Reference::RestrictedOpen, 0.0),
            (&triplet, Reference::Generalized, 0.0),
            (&canted, Reference::Generalized, 0.0),
            (&scalene, Reference::Generalized, 0.0),
        ] {
            let m = 3 * mol.numbers.len();
            let run = Run::first(mol, "switching", reference, temperature);
            let of = |r: &Run, kept: Option<&KeptResponse>, room: f64| {
                hessian_from(
                    params(),
                    &r.setup,
                    &Functional { geom: &r.layer },
                    &r.solution,
                    r.temperature,
                    kept,
                    room,
                    ChargeForm::Stored,
                )
                .unwrap()
            };
            let first = of(&run, None, KEPT_RESPONSE);
            let kept = first.response.as_ref().unwrap();
            assert!(of(&run, None, kept.bytes() as f64 / 100.0)
                .response
                .is_none());
            // Its own patterns.
            let patterns: Vec<Vec<f64>> = (0..2)
                .map(|_| (0..m).map(|_| 2.0 * rng.next() - 1.0).collect())
                .collect();
            let third = |kept: Option<&KeptResponse>| {
                cubic::cubic_contractions_from(
                    params(),
                    &run.setup,
                    &Functional { geom: &run.layer },
                    &run.solution,
                    run.temperature,
                    &patterns,
                    &[[0, 0, 1], [1, 1, 1]],
                    kept,
                    ChargeForm::Stored,
                )
                .unwrap()
            };
            let (cold, warm) = (third(None), third(Some(kept)));
            for (a, b) in cold.0.iter().zip(&warm.0) {
                worst = worst.max((a - b).abs() / a.abs().max(1.0));
            }
            assert!(warm.1 <= 4 && warm.1 < cold.1, "{} {}", warm.1, cold.1);
            // Near structures.
            let mut line = format!(
                "{} {} {temperature} K: third derivatives {} -> {} CG iterations; Hessian {}",
                mol.name,
                reference.letter(),
                cold.1,
                warm.1,
                first.total_iterations
            );
            for (k, size) in [0.001, 0.01, 0.05].into_iter().enumerate() {
                let d: Vec<f64> = (0..m).map(|_| 2.0 * rng.next() - 1.0).collect();
                let coords = displaced(&mol.coords, &d, size);
                let sys = mol.at(&coords);
                let near = Run::new(
                    &sys,
                    &run.setup,
                    reference,
                    temperature,
                    Guess::Previous(run.solution.state()),
                    TAU,
                );
                let (a, b) = (of(&near, None, 0.0), of(&near, Some(kept), 0.0));
                let mut dev = 0.0_f64;
                for y in 0..m {
                    for x in 0..m {
                        dev = dev.max((a.matrix[(x, y)] - b.matrix[(x, y)]).abs());
                    }
                }
                worst = worst.max(dev);
                line += &format!(
                    "; displaced by {size}: {} -> {} ({dev:.1e})",
                    a.total_iterations, b.total_iterations
                );
                if k == 0 && mol.numbers.len() > 2 && mol.numbers[0] != 1 {
                    assert!(b.total_iterations < a.total_iterations, "{line}");
                }
            }
            println!("{line}");
        }
        println!("largest difference {worst:.1e}");
        assert!(worst <= 1e-10, "{worst:e}");
        // No start for another reference or other atoms.
        let r = Run::first(&water, "switching", Reference::Restricted, 0.0);
        let kept = of_response(&r);
        let u = Run::first(&triplet, "switching", Reference::Unrestricted, 0.0);
        let d = Derivatives::new(
            params(),
            &u.setup,
            &Functional { geom: &u.layer },
            &u.solution,
            0.0,
            ChargeForm::Stored,
        )
        .unwrap();
        assert!(d.response().starts(&kept).is_none());
    }

    /// The response of `r`.
    fn of_response(r: &Run) -> KeptResponse {
        hessian_from(
            params(),
            &r.setup,
            &Functional { geom: &r.layer },
            &r.solution,
            r.temperature,
            None,
            KEPT_RESPONSE,
            ChargeForm::Stored,
        )
        .unwrap()
        .response
        .unwrap()
    }

    /// The two forms of the derivatives of the charges give the same Hessian and the same third
    /// derivatives (1e-12): R, U, RO and G, the three EEQ-BC models, with a smearing for R, U and
    /// G, with a floor of the metric.
    #[test]
    fn the_two_forms_of_the_charges_give_the_same_derivatives() {
        let water = Molecule::find("intermediates", "cases", "H2O");
        let triplet = Molecule::find("U", "cases", "CH2_triplet");
        let canted = Molecule::find("G", "cases", "O2_triplet_90");
        let scalene = Molecule::scalene_h3();
        let carbonyl = Molecule::find("intermediates", "cases", "Ni(CO)4");
        let mut cases: Vec<(&Molecule, Reference, f64, &str)> = Vec::new();
        for model in MODELS {
            for reference in [
                Reference::Restricted,
                Reference::Unrestricted,
                Reference::RestrictedOpen,
                Reference::Generalized,
            ] {
                cases.push((&water, reference, 0.0, model));
                if reference != Reference::Restricted {
                    cases.push((&triplet, reference, 0.0, model));
                }
                if reference != Reference::RestrictedOpen {
                    cases.push((&water, reference, 20000.0, model));
                }
            }
            cases.push((&canted, Reference::Generalized, 0.0, model));
            cases.push((&scalene, Reference::Generalized, 0.0, model));
        }
        cases.push((&carbonyl, Reference::Restricted, 0.0, "switching"));
        // Where the floor of the metric acts.
        let floored = [
            (&water, Reference::Restricted),
            (&triplet, Reference::Unrestricted),
            (&triplet, Reference::RestrictedOpen),
            (&triplet, Reference::Generalized),
        ];
        let plain = cases.len();
        cases.extend(floored.map(|(mol, reference)| (mol, reference, 0.0, "switching")));
        let mut rng = Rng(0x0adf);
        let mut worst = [0.0_f64; 3];
        for (k, (mol, reference, temperature, model)) in cases.into_iter().enumerate() {
            let m = 3 * mol.numbers.len();
            let mut run = Run::first(mol, model, reference, temperature);
            if k >= plain {
                let (l, _) =
                    crate::math::linalg::symmetric_eigen(&run.layer.integrals.overlap).unwrap();
                let smallest = l.iter().copied().fold(f64::INFINITY, f64::min);
                run = Run::floored(mol, model, reference, temperature, 0.7 * smallest);
                assert!(run.layer.metric_floor.is_some());
            }
            let functional = Functional { geom: &run.layer };
            let patterns: Vec<Vec<f64>> = (0..2)
                .map(|_| (0..m).map(|_| 2.0 * rng.next() - 1.0).collect())
                .collect();
            let of = |form: ChargeForm| {
                let h = hessian_from(
                    params(),
                    &run.setup,
                    &functional,
                    &run.solution,
                    temperature,
                    None,
                    0.0,
                    form,
                )
                .unwrap();
                let third = cubic::cubic_contractions_from(
                    params(),
                    &run.setup,
                    &functional,
                    &run.solution,
                    temperature,
                    &patterns,
                    &[[0, 0, 1], [1, 1, 1]],
                    None,
                    form,
                )
                .unwrap();
                (h, third.0)
            };
            let (a, b) = (of(ChargeForm::Stored), of(ChargeForm::Adjoint));
            let (mut dev, mut top) = (0.0_f64, 0.0_f64);
            for y in 0..m {
                for x in 0..m {
                    dev = dev.max((a.0.matrix[(x, y)] - b.0.matrix[(x, y)]).abs());
                    top = top.max(a.0.matrix[(x, y)].abs());
                }
            }
            let third =
                a.1.iter()
                    .zip(&b.1)
                    .fold(0.0_f64, |t, (x, y)| t.max((x - y).abs() / x.abs().max(1.0)));
            println!(
                "{} {} {temperature} K {model}: Hessians (largest element {top:.2}) {dev:.1e}, \
                 third derivatives {third:.1e}, asymmetry {:.1e} {:.1e}",
                mol.name,
                reference.letter(),
                a.0.asymmetry,
                b.0.asymmetry
            );
            worst[0] = worst[0].max(dev);
            worst[1] = worst[1].max(third);
            worst[2] = worst[2].max(b.0.asymmetry);
        }
        println!("largest (Hessian, third derivatives, asymmetry): {worst:?}");
        assert!(worst[0] <= 1e-12 && worst[1] <= 1e-12, "{worst:?}");
    }

    /// Cations and anions in every reference that can describe them.
    #[test]
    fn hessian_differences_ions() {
        let mut worst = [0.0_f64; 4];
        for (file, name, references) in [
            ("R", "NH4+", vec![Reference::Restricted]),
            ("R", "OH-", vec![Reference::Restricted]),
            (
                "U",
                "H2O+",
                vec![
                    Reference::Unrestricted,
                    Reference::RestrictedOpen,
                    Reference::Generalized,
                ],
            ),
            (
                "U",
                "CH3",
                vec![
                    Reference::Unrestricted,
                    Reference::RestrictedOpen,
                    Reference::Generalized,
                ],
            ),
        ] {
            let mol = Molecule::find(file, "cases", name);
            for reference in references {
                check(&mut worst, gate(&mol, "switching", reference, 0.0, 2));
            }
        }
        assert_gates(worst);
    }

    /// d and f elements. The rotational sum rule holds for d shells, not for f shells: the
    /// program's onsite exchange of a shell of angular momentum `l` is invariant only where
    /// `l (l + 1)/2 = 2 l - 1` (`l` = 0 to 2; see the next test), so that the energy of an f
    /// element depends on the orientation.
    #[test]
    fn hessian_differences_metals() {
        let mut worst = [0.0_f64; 4];
        for (mol, reference, model) in [
            (
                Molecule::find("intermediates", "cases", "Ni(CO)4"),
                Reference::Restricted,
                "switching",
            ),
            (
                Molecule::find("official", "entries", "tetrachlorocuprate"),
                Reference::Unrestricted,
                "original",
            ),
            (
                Molecule::find("intermediates", "cases", "CeF4"),
                Reference::Restricted,
                "switching",
            ),
        ] {
            let mut found = gate(&mol, model, reference, 0.0, 1);
            if mol
                .numbers
                .iter()
                .any(|&z| (57..=71).contains(&z) || z >= 89)
            {
                found[2] = 0.0;
            }
            check(&mut worst, found);
        }
        assert_gates(worst);
    }

    /// The energy of a rotated structure: unchanged up to d shells, not with f shells (a
    /// property of the model, gxtb-rs has it too), which is what the rotational sum rule of the
    /// Hessian of CeF4 measures.
    #[test]
    fn f_shells_are_not_rotationally_invariant() {
        let turned = |coords: &[[f64; 3]]| -> Vec<[f64; 3]> {
            let (s1, c1) = 0.7_f64.sin_cos();
            let (s2, c2) = 0.4_f64.sin_cos();
            coords
                .iter()
                .map(|x| {
                    let y = [c1 * x[0] - s1 * x[1], s1 * x[0] + c1 * x[1], x[2]];
                    [y[0], c2 * y[1] - s2 * y[2], s2 * y[1] + c2 * y[2]]
                })
                .collect()
        };
        for (name, invariant) in [("Ni(CO)4", true), ("CeF4", false)] {
            let mol = Molecule::find("intermediates", "cases", name);
            let mut other = mol.clone();
            other.coords = turned(&mol.coords);
            let e = [&mol, &other].map(|m| {
                let run = Run::first(m, "switching", Reference::Restricted, 0.0);
                run.solution.energies.total()
            });
            println!(
                "{name}: energy of the rotated structure {:+.2e}",
                e[1] - e[0]
            );
            assert_eq!((e[1] - e[0]).abs() <= 1e-10, invariant, "{name}");
        }
    }

    /// The error of the Hessian against the accuracy of the SCF (the choice of
    /// [`super::super::calculator::HESSIAN_ACCURACY`]).
    #[test]
    fn the_hessian_error_follows_the_scf_accuracy() {
        use super::super::calculator::HESSIAN_ACCURACY;
        let p = params();
        let cases = [
            (
                Molecule::find("intermediates", "cases", "H2O"),
                Reference::Restricted,
            ),
            (
                Molecule::find("U", "cases", "CH2_triplet"),
                Reference::Unrestricted,
            ),
            (
                Molecule::find("U", "cases", "CH2_triplet"),
                Reference::Generalized,
            ),
            (
                Molecule::find("official", "entries", "tetrachlorocuprate"),
                Reference::Unrestricted,
            ),
        ];
        for (mol, reference) in cases {
            let sys = mol.at(&mol.coords);
            let setup = setup_of("original", &sys);
            let layer = GeometryLayer::build(p, &sys, &setup).unwrap();
            let functional = Functional { geom: &layer };
            let electrons = ElectronCount::of_structure(p, &layer.layout, sys.spin_charge).unwrap();
            let at = |accuracy: f64| {
                let guess = if reference == Reference::Generalized {
                    Guess::Texture(SpinTexture::collinear(sys.n_atoms()))
                } else {
                    Guess::Eeqbc
                };
                let settings = ScfSettings {
                    accuracy,
                    ..ScfSettings::default()
                };
                let solution =
                    scf::solve(&functional, reference, electrons, &settings, guess, false).unwrap();
                let h = hessian(p, &setup, &functional, &solution, 0.0).unwrap();
                (h, solution.iterations)
            };
            let (exact, _) = at(1e-9);
            let mut line = format!("{:<20} {}", mol.name, reference.letter());
            for accuracy in [1e-3, 1e-4, 1e-5, 1e-6] {
                let (h, iterations) = at(accuracy);
                let mut dev = 0.0_f64;
                for y in 0..h.matrix.ncols() {
                    for x in 0..h.matrix.nrows() {
                        dev = dev.max((h.matrix[(x, y)] - exact.matrix[(x, y)]).abs());
                    }
                }
                line += &format!(
                    "  acc {accuracy:.0e}: dH {dev:.1e} asym {:.1e} ({iterations} it)",
                    h.asymmetry
                );
                if accuracy <= HESSIAN_ACCURACY {
                    assert!(dev <= 1e-7, "{} {accuracy:e}: {dev:e}", mol.name);
                }
            }
            println!("{line}");
        }
    }

    /// One record of the S8 set: the directional gradient against 5-point differences of the
    /// energy and the Hessian against Richardson differences of the gradient along one random
    /// direction; every displaced SCF starts from the base structure's solution. `Err`: the
    /// message of a refusal (SCF or response).
    fn s8_record(mol: &Molecule, reference: Reference) -> Result<[f64; 4], String> {
        let p = params();
        let sys = mol.at(&mol.coords);
        let setup = setup_of("switching", &sys);
        let layer = GeometryLayer::build(p, &sys, &setup).map_err(|e| e.to_string())?;
        let electrons = ElectronCount::of_structure(p, &layer.layout, sys.spin_charge)
            .map_err(|e| e.to_string())?;
        electrons
            .check(reference, layer.n_ao())
            .map_err(|e| e.to_string())?;
        let guess = if reference == Reference::Generalized {
            Guess::Texture(SpinTexture::collinear(sys.n_atoms()))
        } else {
            Guess::Eeqbc
        };
        let solution = scf::solve(
            &Functional { geom: &layer },
            reference,
            electrons,
            &tight(0.0),
            guess,
            false,
        )
        .map_err(|e| e.to_string())?;
        let run = Run {
            layer,
            setup,
            solution,
            temperature: 0.0,
            tau: TAU,
        };
        let functional = Functional { geom: &run.layer };
        let h =
            hessian(p, &run.setup, &functional, &run.solution, 0.0).map_err(|e| e.to_string())?;
        let m = 3 * mol.numbers.len();
        let mut rng = Rng(123);
        let mut d: Vec<f64> = (0..m).map(|_| rng.next()).collect();
        let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        d.iter_mut().for_each(|x| *x /= norm);
        let g = run.gradient();
        let energy = |t: f64| {
            Run::new(
                &mol.at(&displaced(&mol.coords, &d, t)),
                &run.setup,
                reference,
                0.0,
                Guess::Previous(run.solution.state()),
                TAU,
            )
            .solution
            .energies
            .total()
        };
        let step = 2e-3;
        let fd = (8.0 * (energy(step) - energy(-step))
            - (energy(2.0 * step) - energy(-2.0 * step)))
            / (12.0 * step);
        let slope: f64 = d.iter().zip(&g).map(|(x, y)| x * y).sum();
        let hd = richardson(&run, mol, &d, 2e-3);
        let mut dev = 0.0_f64;
        for x in 0..m {
            let an: f64 = (0..m).map(|y| h.matrix[(x, y)] * d[y]).sum();
            dev = dev.max((an - hd[x]).abs());
        }
        Ok([
            (slope - fd).abs(),
            dev,
            h.asymmetry,
            run.solution.energies.total(),
        ])
    }

    /// S8 (a sample): cations, anions and high-spin cases of `gxtb_charge_multiplicity.json` and
    /// a transition-metal complex, spread over U, RO and G: gradient against the energy (1e-9
    /// Eh/Bohr; 1e-8 for the metal complex, whose energy of 2e3 Eh bounds the differences) and
    /// Hessian against the gradient (1e-8).
    #[test]
    fn s8_gradients_and_hessians_of_charges_and_multiplicities() {
        use Reference::{Generalized as G, RestrictedOpen as RO, Unrestricted as U};
        let doc = golden("charge_multiplicity");
        let geometries = doc.get("geometries").unwrap();
        let mut cases: Vec<(Molecule, Reference)> = [
            ("H2O", 1, 2, U),
            ("H2O", 2, 3, RO),
            ("CH2", -1, 2, G),
            ("CH2", -1, 2, RO),
            ("CH2", 0, 5, U),
            ("CH2", 1, 4, G),
            ("O2", 1, 4, U),
            ("O2", 0, 5, RO),
        ]
        .into_iter()
        .map(|(name, charge, multiplicity, reference)| {
            let (numbers, coords) = geometry_of(geometries.get(name).unwrap());
            let mol = Molecule {
                name: format!("{name} {charge:+} {multiplicity}"),
                numbers,
                coords,
                charge,
                multiplicity,
            };
            (mol, reference)
        })
        .collect();
        let metal = Molecule::find("U", "cases", "MnCl2_sextet");
        for reference in [U, RO, G] {
            cases.push((metal.clone(), reference));
        }
        let mut worst = [0.0_f64; 3];
        for (mol, reference) in &cases {
            let x = s8_record(mol, *reference).unwrap();
            println!(
                "{:<14} {:<2}: gradient {:.1e}, Hessian {:.1e}, asymmetry {:.1e}, energy {:.6}",
                mol.name,
                reference.letter(),
                x[0],
                x[1],
                x[2],
                x[3]
            );
            let heavy = mol.numbers.iter().any(|&z| z > 20);
            assert!(x[0] <= if heavy { 1e-8 } else { 1e-9 }, "{}", mol.name);
            assert!(x[1] <= 1e-8, "{}", mol.name);
            for k in 0..3 {
                worst[k] = worst[k].max(x[k]);
            }
        }
        println!("worst {}", sci(&worst));
    }

    /// The Hessian where the floor of the metric acts (a floor above the smallest eigenvalue of
    /// an ordinary structure, where the SCF is well conditioned): R, U, RO and G against
    /// differences of the gradient, sum rules.
    #[test]
    fn hessian_differences_through_the_metric_floor() {
        let water = Molecule::find("intermediates", "cases", "H2O");
        let ph3 = Molecule::find("intermediates", "cases", "PH3");
        let ch2 = Molecule::find("U", "cases", "CH2_triplet");
        let mut worst = [0.0_f64; 4];
        for (mol, reference, t, factor) in [
            (&water, Reference::Restricted, 0.0, 0.7),
            (&water, Reference::Restricted, 0.0, 1.5),
            (&ph3, Reference::Restricted, 0.0, 0.8),
            (&water, Reference::Restricted, 20000.0, 0.7),
            (&ch2, Reference::Unrestricted, 0.0, 0.7),
            (&ch2, Reference::RestrictedOpen, 0.0, 0.7),
            (&ch2, Reference::Generalized, 0.0, 0.7),
        ] {
            let plain = Run::floored(mol, "switching", reference, t, 0.0);
            let (l, _) =
                crate::math::linalg::symmetric_eigen(&plain.layer.integrals.overlap).unwrap();
            let smallest = l.iter().copied().fold(f64::INFINITY, f64::min);
            let run = Run::floored(mol, "switching", reference, t, factor * smallest);
            assert!(run.layer.metric_floor.is_some());
            let h = run.hessian();
            let (tr, rot) = sum_rules(mol, &h.matrix, &run.gradient());
            let fd = directional(&run, mol, &h, 2, 7);
            println!(
                "{:<14} {} T = {t}, floor {factor} of the smallest eigenvalue {smallest:.3}: \
                 asymmetry {:.1e}, translation {tr:.1e}, rotation {rot:.1e}, differences {fd:.1e}",
                mol.name,
                reference.letter(),
                h.asymmetry
            );
            check(&mut worst, [h.asymmetry, tr, rot, fd]);
        }
        assert_gates(worst);
    }

    /// The zigzag alkane `C_n H_(2n+2)` (idealized geometry).
    fn alkane(n: usize) -> Molecule {
        let bohr = 1.889_726_124_620_440_4;
        let (cc, ch) = (1.53 * bohr, 1.09 * bohr);
        let half = (109.5_f64 / 2.0).to_radians();
        let (dx, dz) = (cc * half.sin(), cc * half.cos());
        let mut numbers = Vec::new();
        let mut coords = Vec::new();
        for k in 0..n {
            let up = if k % 2 == 0 { 1.0 } else { -1.0 };
            let c = [k as f64 * dx, 0.0, 0.5 * up * dz];
            numbers.push(6);
            coords.push(c);
            for side in [1.0, -1.0] {
                numbers.push(1);
                coords.push([
                    c[0],
                    c[1] + side * ch * half.sin(),
                    c[2] + up * ch * half.cos(),
                ]);
            }
            for (end, sign) in [(0, -1.0), (n - 1, 1.0)] {
                if k == end {
                    numbers.push(1);
                    coords.push([
                        c[0] + sign * ch * half.sin(),
                        c[1],
                        c[2] - up * ch * half.cos(),
                    ]);
                }
            }
        }
        Molecule {
            name: format!("C{n}H{}", 2 * n + 2),
            numbers,
            coords,
            charge: 0,
            multiplicity: 1,
        }
    }

    /// Timings and peak memory of energy, gradient, Hessian and one third derivative (by hand:
    /// `GXTB_TIMING=water|benzene|caffeine|alkane`, all without it).
    #[test]
    #[ignore = "timings, by hand"]
    fn timings() {
        use std::time::Instant;
        let p = params();
        let only = std::env::var("GXTB_TIMING").unwrap_or_default();
        let peak = || -> f64 {
            std::fs::read_to_string("/proc/self/status")
                .unwrap_or_default()
                .lines()
                .find(|l| l.starts_with("VmHWM"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
                .unwrap_or(0.0)
                / 1024.0
        };
        for (key, mol) in [
            ("water", Molecule::find("R", "cases", "H2O")),
            ("benzene", Molecule::find("R", "cases", "benzene")),
            (
                "caffeine",
                Molecule::find("official", "entries", "caffeine"),
            ),
            ("alkane", alkane(16)),
        ] {
            if !only.is_empty() && only != key {
                continue;
            }
            for reference in [
                Reference::Restricted,
                Reference::Unrestricted,
                Reference::RestrictedOpen,
                Reference::Generalized,
            ] {
                let sys = mol.at(&mol.coords);
                let setup = setup_of("switching", &sys);
                let t = Instant::now();
                let layer = GeometryLayer::build(p, &sys, &setup).unwrap();
                let built = t.elapsed().as_secs_f64();
                let functional = Functional { geom: &layer };
                let electrons =
                    ElectronCount::of_structure(p, &layer.layout, sys.spin_charge).unwrap();
                let settings = ScfSettings {
                    accuracy: 1e-5,
                    ..ScfSettings::default()
                };
                let guess = if reference == Reference::Generalized {
                    Guess::Texture(SpinTexture::collinear(sys.n_atoms()))
                } else {
                    Guess::Eeqbc
                };
                let t = Instant::now();
                let solution =
                    scf::solve(&functional, reference, electrons, &settings, guess, false).unwrap();
                let scf_time = t.elapsed().as_secs_f64();
                let t = Instant::now();
                gradient::gradient(p, &setup, &functional, &solution).unwrap();
                let gradient_time = t.elapsed().as_secs_f64();
                let before = peak();
                let t = Instant::now();
                let d =
                    Derivatives::new(p, &setup, &functional, &solution, 0.0, ChargeForm::Stored)
                        .unwrap();
                let prepare = t.elapsed().as_secs_f64();
                let t = Instant::now();
                explicit(p, &setup, &functional, &solution, &d.layer.charges).unwrap();
                let explicit = t.elapsed().as_secs_f64();
                let t = Instant::now();
                let h = d.hessian(None, 0.0).unwrap();
                let total = t.elapsed().as_secs_f64();
                let u: Vec<Vec<f64>> = vec![(0..3 * sys.n_atoms())
                    .map(|i| ((i * 7 % 5) as f64 - 2.0) * 0.3)
                    .collect()];
                let t = Instant::now();
                super::super::cubic::cubic_contractions(
                    p,
                    &setup,
                    &functional,
                    &solution,
                    0.0,
                    &u,
                    &[[0, 0, 0]],
                )
                .unwrap();
                let cubic = t.elapsed().as_secs_f64();
                println!(
                    "{:<10} {:<2} {} atoms {} AOs, {} threads: layer {built:.3} s, SCF \
                     {scf_time:.3} s ({} it), gradient {gradient_time:.3} s, Hessian {:.3} s \
                     (prepare {prepare:.3}, explicit {explicit:.3}, all {total:.3}; {} CG), one \
                     cubic {cubic:.3} s, peak {before:.0} -> {:.0} MiB, estimate {:.0} MiB",
                    mol.name,
                    reference.letter(),
                    sys.n_atoms(),
                    layer.n_ao(),
                    rayon::current_num_threads(),
                    solution.iterations,
                    prepare + total,
                    h.iterations,
                    peak(),
                    estimate_bytes(
                        reference,
                        sys.n_atoms(),
                        layer.n_ao(),
                        if reference == Reference::Generalized {
                            electrons.total
                        } else {
                            electrons.alpha()
                        },
                        rayon::current_num_threads(),
                        ChargeForm::Stored
                    ) / (1024.0 * 1024.0)
                );
            }
        }
    }

    /// Non-collinear G solutions: the equilateral and the scalene H3.
    #[test]
    fn hessian_differences_noncollinear() {
        let mut worst = [0.0_f64; 4];
        for mol in [
            Molecule::find("G", "cases", "H3_triangle_120"),
            Molecule::scalene_h3(),
        ] {
            for model in MODELS {
                check(
                    &mut worst,
                    gate(&mol, model, Reference::Generalized, 0.0, 2),
                );
            }
        }
        assert_gates(worst);
    }

    /// Fermi smearing (the free energy) for R and U, occupations strongly and weakly fractional.
    #[test]
    fn hessian_differences_smearing() {
        let water = Molecule::find("intermediates", "cases", "H2O");
        let o2 = Molecule::find("U", "cases", "O2_triplet");
        let mut worst = [0.0_f64; 4];
        for (mol, reference, t) in [
            (&water, Reference::Restricted, 20000.0),
            (&water, Reference::Unrestricted, 10000.0),
            (&o2, Reference::Unrestricted, 300.0),
            (&o2, Reference::Unrestricted, 8000.0),
        ] {
            check(&mut worst, gate(mol, "switching", reference, t, 2));
        }
        assert_gates(worst);
    }

    /// The Hessians of the golden files of gxtb-rs (`original` EEQ-BC), all four references
    /// (1e-6); a record whose energy differs by more than 1e-6 Eh from ours belongs to another
    /// SCF solution and is checked by differences alone (gxtb-rs adds 1e-8 to the diagonal of
    /// the overlap, which changes energies by up to 1e-7 Eh).
    #[test]
    fn hessian_against_gxtb_rs() {
        let mut worst = 0.0_f64;
        let mut own = [0.0_f64; 4];
        for (file, reference) in [
            ("R", Reference::Restricted),
            ("U", Reference::Unrestricted),
            ("RO", Reference::RestrictedOpen),
            ("G", Reference::Generalized),
        ] {
            let doc = golden(file);
            for v in items(&doc, "cases") {
                let Some(h) = v.get("hessian") else { continue };
                let mol = Molecule::of(v);
                let reference_h = super::super::cn::tests::numbers_of(h, "matrix");
                let run = Run::first(&mol, "original", reference, 0.0);
                let ours = run.hessian();
                let m = 3 * mol.numbers.len();
                let mut dev = 0.0_f64;
                for x in 0..m {
                    for y in 0..m {
                        dev = dev.max((ours.matrix[(x, y)] - reference_h[x * m + y]).abs());
                    }
                }
                let de = run.solution.energies.total() - number(v, "energy").unwrap();
                println!(
                    "{:<18} {file:<2} max |H - H(gxtb-rs)| {dev:.2e} (energy difference {de:+.1e})",
                    mol.name
                );
                if de.abs() <= 1e-6 {
                    worst = worst.max(dev);
                } else {
                    check(&mut own, gate(&mol, "original", reference, 0.0, 2));
                }
            }
        }
        println!("largest deviation from gxtb-rs: {worst:.2e}; other solutions: {own:?}");
        assert!(worst <= 1e-6, "{worst:e}");
        assert!(own[3] <= 1e-8, "{own:?}");
    }

    /// G at a collinear state is U where U is stable towards non-collinear rotations.
    #[test]
    fn the_collinear_limit_of_g_is_u() {
        for name in ["O2_triplet", "CH2_triplet", "CH3"] {
            let mol = Molecule::find("U", "cases", name);
            let u = Run::first(&mol, "switching", Reference::Unrestricted, 0.0).hessian();
            let mut collinear = mol.clone();
            collinear.name = "collinear".to_string();
            let g = Run::first(&collinear, "switching", Reference::Generalized, 0.0).hessian();
            let m = 3 * mol.numbers.len();
            let mut dev = 0.0_f64;
            for x in 0..m {
                for y in 0..m {
                    dev = dev.max((u.matrix[(x, y)] - g.matrix[(x, y)]).abs());
                }
            }
            println!("{name}: max |H(G) - H(U)| {dev:.1e}");
            assert!(dev <= 1e-8, "{name}: {dev:e}");
        }
    }

    /// The same Hessian for 1, 4 and 16 threads, R, U, RO and G.
    #[test]
    fn the_hessian_does_not_depend_on_the_threads() {
        let mol = Molecule::find("U", "cases", "CH2_triplet");
        let water = Molecule::find("intermediates", "cases", "H2O");
        let mut worst = 0.0_f64;
        for (mol, reference) in [
            (&water, Reference::Restricted),
            (&mol, Reference::Unrestricted),
            (&mol, Reference::RestrictedOpen),
            (&mol, Reference::Generalized),
        ] {
            let h: Vec<Mat<f64>> = [1, 4, 16]
                .into_iter()
                .map(|n| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(n)
                        .build()
                        .unwrap()
                        .install(|| {
                            Run::first(mol, "switching", reference, 0.0)
                                .hessian()
                                .matrix
                        })
                })
                .collect();
            for k in 1..3 {
                for y in 0..h[0].ncols() {
                    for x in 0..h[0].nrows() {
                        worst = worst.max((h[k][(x, y)] - h[0][(x, y)]).abs());
                    }
                }
            }
        }
        println!("thread dependence {worst:.1e}");
        assert!(worst <= 1e-9);
    }

    /// Each explicit piece against differences: the layer's explicit second derivatives with
    /// fixed random weights (linear in the integrals) against the gradient of the layer, with
    /// `Tr(H P)` against its gradient at fixed `P`, and `F^(x)` against the Fock blocks at fixed
    /// density (1e-8 relative), three EEQ-BC models.
    #[test]
    fn explicit_second_derivatives_against_differences() {
        use super::super::exchange::ExchangeWeights;
        use super::super::geometry::GeometryWeights;
        use super::super::h0;
        use super::super::integrals::IntegralWeights;
        let p = params();
        let mut rng = Rng(0xabcd);
        let mut worst = [0.0_f64; 3];
        for (name, reference, model) in [
            ("H2O", Reference::Restricted, "switching"),
            ("PH3", Reference::Restricted, "fragment"),
            ("Ni(CO)4", Reference::Restricted, "original"),
            ("H2O", Reference::Generalized, "switching"),
        ] {
            let mol = Molecule::find("intermediates", "cases", name);
            let run = Run::first(&mol, model, reference, 0.0);
            let layer = &run.layer;
            let d = LayerDerivatives::new(p, &run.setup, layer, ChargeForm::Stored).unwrap();
            let other = Charges::new(p, &run.setup, layer, ChargeForm::Adjoint).unwrap();
            let (n, na, ns) = (layer.n_ao(), layer.n_atoms(), layer.layout.n_shells());
            let ncols = layer.one_electron.projector_overlap.ncols();
            let mut random = |r: usize, c: usize| Mat::from_fn(r, c, |_, _| rng.next());
            let symmetric =
                |m: Mat<f64>| Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)] + m[(j, i)]);
            let w = GeometryWeights {
                integrals: IntegralWeights {
                    overlap: random(n, n),
                    dipole: std::array::from_fn(|_| random(n, n)),
                    quadrupole: std::array::from_fn(|_| random(n, n)),
                    h0_overlap: random(n, n),
                    projector_overlap: random(n, ncols),
                },
                de_dcn: (0..na).map(|a| 0.1 * a as f64 - 0.2).collect(),
                explicit: vec![[0.0; 3]; na],
                exchange: ExchangeWeights {
                    overlap: Mat::zeros(n, n),
                    mfx_kernel: random(ns, ns),
                    bond_order_kernel: random(na, na),
                },
            };
            let density = symmetric(random(n, n));
            let m = 3 * na;
            let u: Vec<f64> = random(m, 1).col_as_slice(0).to_vec();
            let built = |t: f64| {
                GeometryLayer::build(p, &mol.at(&displaced(&mol.coords, &u, t)), &run.setup)
                    .unwrap()
            };
            // d/dt of a vector function of the layer (Richardson).
            let derivative = |f: &dyn Fn(&GeometryLayer) -> Vec<f64>| -> Vec<f64> {
                let h = 2e-3;
                let (p1, m1) = (f(&built(h)), f(&built(-h)));
                let (p2, m2) = (f(&built(0.5 * h)), f(&built(-0.5 * h)));
                (0..p1.len())
                    .map(|i| {
                        let coarse = (p1[i] - m1[i]) / (2.0 * h);
                        let fine = (p2[i] - m2[i]) / h;
                        (4.0 * fine - coarse) / 3.0
                    })
                    .collect()
            };
            let times = |h: &Mat<f64>| -> Vec<f64> {
                (0..m)
                    .map(|x| (0..m).map(|y| h[(x, y)] * u[y]).sum())
                    .collect()
            };
            let compare = |a: &[f64], b: &[f64]| {
                let scale = b.iter().fold(1.0_f64, |s, x| s.max(x.abs()));
                a.iter()
                    .zip(b)
                    .fold(0.0_f64, |s, (x, y)| s.max((x - y).abs()))
                    / scale
            };
            let h = layer
                .explicit_hessian(p, &run.setup, &w, None, &d.charges, &d.exchange)
                .unwrap();
            let same = |a: &Mat<f64>, b: &Mat<f64>| {
                let (mut dev, mut scale) = (0.0_f64, 1.0_f64);
                for y in 0..m {
                    for x in 0..m {
                        dev = dev.max((a[(x, y)] - b[(x, y)]).abs());
                        scale = scale.max(a[(x, y)].abs());
                    }
                }
                dev / scale
            };
            let adjoint = layer
                .explicit_hessian(p, &run.setup, &w, None, &other, &d.exchange)
                .unwrap();
            let mut forms = same(&h, &adjoint);
            let fd = derivative(&|g| {
                g.gradient(p, &run.setup, &w)
                    .unwrap()
                    .into_iter()
                    .flatten()
                    .collect()
            });
            let linear = compare(&times(&h), &fd);
            let one_weights = |g: &GeometryLayer| {
                let one = h0::one_electron_weights(
                    p,
                    &g.layout,
                    &g.coords,
                    &g.cn,
                    &g.one_electron,
                    &g.h0_overlap,
                    &g.integrals.dipole,
                    &density,
                )
                .unwrap();
                let mut w = GeometryWeights {
                    integrals: IntegralWeights::zeros(n, ncols),
                    de_dcn: one.de_dcn,
                    explicit: one.positions,
                    exchange: ExchangeWeights {
                        overlap: Mat::zeros(n, n),
                        mfx_kernel: Mat::zeros(ns, ns),
                        bond_order_kernel: Mat::zeros(na, na),
                    },
                };
                w.integrals.h0_overlap = one.h0_overlap;
                w.integrals.dipole = one.dipole;
                w.integrals.projector_overlap = one.projector_overlap;
                w
            };
            let h = layer
                .explicit_hessian(
                    p,
                    &run.setup,
                    &one_weights(layer),
                    Some(&density),
                    &d.charges,
                    &d.exchange,
                )
                .unwrap();
            let adjoint = layer
                .explicit_hessian(
                    p,
                    &run.setup,
                    &one_weights(layer),
                    Some(&density),
                    &other,
                    &d.exchange,
                )
                .unwrap();
            forms = forms.max(same(&h, &adjoint));
            assert!(
                forms <= 1e-12,
                "{name} {model}: the two forms differ by {forms:e}"
            );
            let fd = derivative(&|g| {
                g.gradient(p, &run.setup, &one_weights(g))
                    .unwrap()
                    .into_iter()
                    .flatten()
                    .collect()
            });
            let one = compare(&times(&h), &fd);
            // F^(x).
            let functional = Functional { geom: layer };
            let deriv = Derivatives::new(
                p,
                &run.setup,
                &functional,
                &run.solution,
                0.0,
                ChargeForm::Stored,
            )
            .unwrap();
            let flat = |f: &SpinFock| -> Vec<f64> {
                let real = |m: &Mat<f64>| -> Vec<f64> {
                    (0..n).flat_map(|j| m.col_as_slice(j).to_vec()).collect()
                };
                let complex = |m: &Mat<faer::c64>| -> Vec<f64> {
                    (0..n)
                        .flat_map(|j| (0..n).flat_map(move |i| [(i, j)]))
                        .flat_map(|ij| [m[ij].re, m[ij].im])
                        .collect()
                };
                match f {
                    SpinFock::Restricted(a) => real(a),
                    SpinFock::Collinear { alpha, beta } => [real(alpha), real(beta)].concat(),
                    SpinFock::General { aa, ab, bb } => {
                        [complex(aa), complex(ab), complex(bb)].concat()
                    }
                }
            };
            let f = flat(
                &deriv
                    .fock_change(&deriv.layer().along(&u).unwrap())
                    .unwrap(),
            );
            let fd = derivative(&|g| {
                flat(
                    &Functional { geom: g }
                        .evaluate(&run.solution.density)
                        .unwrap()
                        .fock,
                )
            });
            let fock = compare(&f, &fd);
            println!(
                "{name} {} ({model}): linear weights {linear:.1e}, Tr(H P) {one:.1e}, F^(x) \
                 {fock:.1e}",
                reference.letter()
            );
            for (w, x) in worst.iter_mut().zip([linear, one, fock]) {
                *w = w.max(x);
            }
        }
        println!("worst {}", sci(&worst));
        assert!(worst.iter().all(|&x| x <= 1e-8), "{worst:?}");
    }

    /// The Coulomb, repulsion and revD4 pieces with everything variable: values against the
    /// terms' own functions, changes along a joint change of geometry and populations against
    /// differences (1e-8).
    #[test]
    fn population_term_changes_against_differences() {
        let p = params();
        let mut worst = [0.0_f64; 2];
        for (name, model) in [
            ("H2O", "switching"),
            ("PH3", "original"),
            ("Ni(CO)4", "fragment"),
        ] {
            let mol = Molecule::find("intermediates", "cases", name);
            let run = Run::first(&mol, model, Reference::Restricted, 0.0);
            let layer = &run.layer;
            let functional = Functional { geom: layer };
            let d = Derivatives::new(
                p,
                &run.setup,
                &functional,
                &run.solution,
                0.0,
                ChargeForm::Stored,
            )
            .unwrap();
            let mut rng = Rng(31);
            let na = layer.n_atoms();
            let u: Vec<f64> = (0..3 * na).map(|_| rng.next()).collect();
            let pop = &run.solution.evaluation.populations;
            let mut dpop = pop.clone();
            for x in &mut dpop.shell_charges {
                *x = 0.1 * rng.next();
            }
            for (a, r) in layer.layout.atom_shells.iter().enumerate() {
                dpop.atomic_charges[a] = r.clone().map(|s| dpop.shell_charges[s]).sum();
            }
            for x in &mut dpop.shell_magnetization {
                *x = [0.0, 0.0, 0.1 * rng.next()];
            }
            for x in &mut dpop.dipoles {
                *x = std::array::from_fn(|_| 0.1 * rng.next());
            }
            for x in &mut dpop.quadrupoles {
                *x = std::array::from_fn(|_| 0.1 * rng.next());
            }
            let t = d.layer().along(&u).unwrap();
            let change = d.term_change(&t, &dpop).unwrap();
            let moved = |s: f64| {
                let mut q = pop.clone();
                let mut add = dpop.clone();
                let scale = |v: &mut [f64]| v.iter_mut().for_each(|x| *x *= s);
                scale(&mut add.shell_charges);
                scale(&mut add.atomic_charges);
                add.shell_magnetization.iter_mut().for_each(|v| scale(v));
                add.dipoles.iter_mut().for_each(|v| scale(v));
                add.quadrupoles.iter_mut().for_each(|v| scale(v));
                add_populations(&mut q, &add);
                q
            };
            // The potentials, positions and CN derivatives at displacement `s` by the terms' own
            // functions; the revD4 positions at the charges of the displaced populations but the
            // pair factors of the fixed geometry (its geometry part is in the explicit Hessian).
            let at = |s: f64| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
                let coords = displaced(&mol.coords, &u, s);
                let g = GeometryLayer::build(p, &mol.at(&coords), &run.setup).unwrap();
                let q = moved(s);
                let mut pot = Potentials::<f64>::zeros(&g.layout);
                g.first_order.add_potentials(&q, &mut pot);
                g.second_order.add_potentials(&q, &mut pot);
                g.third_order.add_potentials(&q, &mut pot);
                g.fourth_order.add_potentials(&q, &mut pot);
                g.multipole.add_potentials(&q, &mut pot);
                g.spin.add_potentials(&q, &mut pot);
                g.repulsion.add_potentials(&q, &mut pot);
                g.dispersion.add_potentials(&q, &mut pot);
                let mut v = pot.shell.clone();
                v.extend(pot.magnetization.iter().flatten());
                v.extend(pot.dipole.iter().flatten());
                v.extend(pot.quadrupole.iter().flatten());
                let c = coulomb::geometry_gradient(p, &g.layout, &g.coords, &g.cn, &q).unwrap();
                let (rp, rc) = g
                    .repulsion
                    .geometry_gradient(p, &g.numbers, &g.coords, &g.cn, &q.atomic_charges)
                    .unwrap();
                let disp = layer
                    .dispersion
                    .geometry_gradient(p, &layer.numbers, &layer.coords, &q.atomic_charges)
                    .unwrap();
                let pos = (0..3 * na)
                    .map(|x| c.positions[x / 3][x % 3] + rp[x / 3][x % 3] + disp[x / 3][x % 3])
                    .collect();
                let cn = c.de_dcn.iter().zip(&rc).map(|(x, y)| x + y).collect();
                (v, pos, cn)
            };
            let h = 1e-3;
            let s = [at(h), at(-h), at(2.0 * h), at(-2.0 * h)];
            let fd = |f: &dyn Fn(&(Vec<f64>, Vec<f64>, Vec<f64>)) -> f64| {
                (8.0 * (f(&s[0]) - f(&s[1])) - (f(&s[2]) - f(&s[3]))) / (12.0 * h)
            };
            let mut v = change.potentials.shell.clone();
            v.extend(change.potentials.magnetization.iter().flatten());
            v.extend(change.potentials.dipole.iter().flatten());
            v.extend(change.potentials.quadrupole.iter().flatten());
            let mut dev = [0.0_f64; 3];
            for (i, x) in v.iter().enumerate() {
                dev[0] = dev[0].max((x - fd(&|t| t.0[i])).abs());
            }
            for (i, x) in change.positions.iter().enumerate() {
                dev[1] = dev[1].max((x - fd(&|t| t.1[i])).abs());
            }
            for (i, x) in change.de_dcn.iter().enumerate() {
                dev[2] = dev[2].max((x - fd(&|t| t.2[i])).abs());
            }
            // The values of the generic derivatives against the terms' own.
            let generic =
                coulomb::derivatives::<f64>(p, &layer.layout, &layer.coords, &layer.cn, pop)
                    .unwrap();
            let own = coulomb::geometry_gradient(p, &layer.layout, &layer.coords, &layer.cn, pop)
                .unwrap();
            let mut value = 0.0_f64;
            for a in 0..na {
                for k in 0..3 {
                    value = value.max((generic.positions[a][k] - own.positions[a][k]).abs());
                }
                value = value.max((generic.de_dcn[a] - own.de_dcn[a]).abs());
            }
            println!(
                "{name} ({model}): potentials, positions, CN {}, values {value:.1e}",
                sci(&dev)
            );
            worst[0] = dev.iter().fold(worst[0], |m, x| m.max(*x));
            worst[1] = worst[1].max(value);
        }
        assert!(worst[0] <= 1e-8 && worst[1] <= 1e-11, "{worst:?}");
    }
}
