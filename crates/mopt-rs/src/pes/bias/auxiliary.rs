//! Bias potentials with auxiliary variables minimized at every evaluation.
//!
//! An [`AuxiliaryBias`] is an energy `E(x, y)` of atom positions `x` and auxiliary variables `y`
//! (rotation angles of an ellipsoid, positions of solvent particles). [`MicroBias`] turns it into
//! the surface term `E*(x) = min_y E(x, y)`: the inner minimization runs through the same
//! microiteration machinery as ONIOM ([`crate::pes::microiter`], with mode kill), the gradient is
//! `dE/dx` at the relaxed `y`, and the Hessian is the Schur complement
//! `H_xx - H_xy H_yy^+ H_yx`, all from automatic differentiation over `(x, y)`. A bias that names
//! its constants `c` ([`AuxiliaryBias::constants`]) has the derivatives in them as well, with the
//! response of the relaxed variables, `y_p = -H_yy^+ H_yp` for `p` a coordinate or a constant:
//! `dE*/dc = E_c`, `d2E*/dp dc = E_pc + E_py y_c`, and the third derivatives `d3E*/dx dx' dc` as
//! those of `E` along the directions `(e_p, y_p)` (the first-order response is enough for them,
//! because `E` is stationary in `y`).
//!
//! MultiOptPy: `Potential/asym_elllipsoidal_potential.py`, `Potential/spacer_model_potential.py`
//!  (the biases whose auxiliary positions MultiOptPy optimizes).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::{Arc, Mutex};

use faer::{Col, Mat};

use super::engine::{local_coordinates, scatter_local, Clock, Geom};
use crate::domain::{AtomId, EvalOutput, MolecularSystem, PeriodicCell, Quantity};
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{
    eval_value_and_gradient, eval_value_grad_hessian, Dual, HyperDual, Nested, Scalar,
};
use crate::math::linalg::pseudo_inverse;
use crate::pes::microiter::{effective_hessian, relax, MicroEval, MicroProblem, MicroSettings};
use crate::pes::term::{
    check_term_output, ConstantDerivatives, Frame, History, PesTerm, TermContext,
};

/// A bias written as an energy of atom positions and auxiliary variables.
pub trait AuxiliaryBias: Send + Sync {
    /// Canonical name.
    fn name(&self) -> &str;

    /// Atoms the energy depends on.
    fn atoms(&self) -> Vec<AtomId>;

    /// Number of auxiliary variables.
    fn n_aux(&self) -> usize;

    /// Energy (Hartree) at `g` and auxiliary variables `aux`.
    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, aux: &[T], clock: Clock) -> T;

    /// The constants of the energy that it can be differentiated in, in the units it uses (see
    /// [`super::engine::GeometricBias::constants`]). The default is none.
    fn constants(&self) -> Vec<f64> {
        Vec::new()
    }

    /// The energy with `constants` in the place of the values of [`Self::constants`]. A bias
    /// with constants overrides both and has [`Self::energy`] call this one.
    fn energy_with<T: Scalar>(
        &self,
        g: &Geom<'_, T>,
        aux: &[T],
        clock: Clock,
        _constants: &[T],
    ) -> T {
        self.energy(g, aux, clock)
    }

    /// Starting values of the auxiliary variables when there is no previous solution (or as a
    /// second candidate next to it).
    fn initial_aux(&self, g: &Geom<'_, f64>, clock: Clock) -> Vec<f64>;

    /// Whether `min_y E(x, y)` depends on the absolute position of the atoms (see
    /// [`PesTerm::frame`]); the default is the safe [`Frame::Absolute`].
    fn frame(&self) -> Frame {
        Frame::Absolute
    }

    /// A copy of the bias for [`PesTerm::fork`] (`None`: the term cannot be copied).
    fn duplicate(&self) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }
}

/// [`PesTerm`] `min_y E(x, y)` of an [`AuxiliaryBias`].
#[derive(Debug)]
pub struct MicroBias<B> {
    /// The bias.
    pub bias: B,
    /// Inner minimization settings.
    pub settings: MicroSettings,
    last: Mutex<Option<Vec<f64>>>,
}

impl<B: AuxiliaryBias> MicroBias<B> {
    /// Wrap `bias` with the default microiteration settings. They have no methods of the
    /// optimizer registry (this layer is below the optimizers), so a relaxation whose line
    /// search fails ends there; `with_settings(bias, opt::micro::settings())` has them, as the
    /// commands do.
    pub fn new(bias: B) -> Self {
        Self::with_settings(bias, MicroSettings::default())
    }

    /// Wrap `bias` with `settings`.
    pub fn with_settings(bias: B, settings: MicroSettings) -> Self {
        Self {
            bias,
            settings,
            last: Mutex::new(None),
        }
    }

    /// Auxiliary variables of the last evaluation.
    pub fn auxiliary(&self) -> Option<Vec<f64>> {
        self.last.lock().ok().and_then(|l| l.clone())
    }

    /// Relaxed auxiliary variables at the local coordinates `x` of `atoms`.
    fn relax_aux(
        &self,
        atoms: &[AtomId],
        x: &[f64],
        cell: Option<&PeriodicCell>,
        clock: Clock,
    ) -> MoptResult<Vec<f64>> {
        let problem = AuxProblem {
            bias: &self.bias,
            atoms,
            x,
            cell,
            clock,
        };
        let mut starts = Vec::new();
        if let Some(prev) = self.auxiliary().filter(|p| p.len() == self.bias.n_aux()) {
            starts.push(prev);
        }
        starts.push(self.bias.initial_aux(&Geom::new(atoms, x, x, cell), clock));
        let mut best: Option<crate::pes::microiter::MicroResult> = None;
        for y0 in &starts {
            let r = relax(&problem, y0, &self.settings)?;
            // The previous solution is kept unless the fresh start is clearly lower.
            if best.as_ref().is_none_or(|b| r.energy < b.energy - 1e-12) {
                best = Some(r);
            }
        }
        let best = best.ok_or_else(|| MoptError::calc("microiteration has no start"))?;
        if !best.converged {
            return Err(MoptError::calc(format!(
                "microiteration of '{}' did not converge (max gradient {:.3e} after {} steps)",
                self.bias.name(),
                best.max_gradient,
                best.iterations
            )));
        }
        if let Ok(mut l) = self.last.lock() {
            *l = Some(best.y.clone());
        }
        Ok(best.y)
    }
}

struct AuxProblem<'a, B> {
    bias: &'a B,
    atoms: &'a [AtomId],
    x: &'a [f64],
    cell: Option<&'a PeriodicCell>,
    clock: Clock,
}

impl<B: AuxiliaryBias> MicroProblem for AuxProblem<'_, B> {
    fn dim(&self) -> usize {
        self.bias.n_aux()
    }

    fn evaluate(&self, y: &[f64], need_hessian: bool) -> MoptResult<MicroEval> {
        let (energy, gradient, hessian) = if need_hessian {
            let xt: Vec<HyperDual> = self.x.iter().map(|&v| HyperDual::from_f64(v)).collect();
            let g = Geom::new(self.atoms, &xt, self.x, self.cell);
            let (e, gr, h) =
                eval_value_grad_hessian(y, None, |v| self.bias.energy(&g, v, self.clock));
            (e, gr, Some(h))
        } else {
            let xt: Vec<Dual> = self.x.iter().map(|&v| Dual::from_f64(v)).collect();
            let g = Geom::new(self.atoms, &xt, self.x, self.cell);
            let (e, gr) = eval_value_and_gradient(y, |v| self.bias.energy(&g, v, self.clock));
            (e, gr, None)
        };
        Ok(MicroEval {
            energy,
            gradient,
            hessian,
        })
    }
}

impl<B: AuxiliaryBias + 'static> PesTerm for MicroBias<B> {
    fn name(&self) -> &str {
        self.bias.name()
    }

    fn frame(&self) -> Frame {
        self.bias.frame()
    }

    /// Stateful: the inner minimization starts from the previous solution and keeps it
    /// unless a fresh start is clearly lower, so where `E(x, y)` has several minima in `y`
    /// the value depends on the structures evaluated before.
    fn history(&self) -> History {
        History::Stateful
    }

    /// The Schur complement of exact second derivatives.
    fn analytic_hessian(&self) -> bool {
        true
    }

    /// The same bias and settings with a copy of the last auxiliary variables.
    fn fork(&self) -> Option<Arc<dyn PesTerm>> {
        let bias = self.bias.duplicate()?;
        Some(Arc::new(Self {
            bias,
            settings: self.settings.clone(),
            last: Mutex::new(self.auxiliary()),
        }))
    }

    fn atoms(&self) -> Option<Vec<AtomId>> {
        Some(self.bias.atoms())
    }

    fn constants(&self, _ctx: &TermContext<'_>) -> Vec<f64> {
        self.bias.constants()
    }

    fn constant_derivatives(
        &self,
        sys: &MolecularSystem,
        ctx: &TermContext<'_>,
        need_hessian: bool,
    ) -> MoptResult<Option<ConstantDerivatives>> {
        let values = self.bias.constants();
        if values.is_empty() {
            return Ok(None);
        }
        let (atoms, x) = local_coordinates(self.bias.atoms(), sys)?;
        let cell = sys.active_cell();
        let clock = Clock::of(ctx);
        let y = self.relax_aux(&atoms, &x, cell, clock)?;
        relaxed_constant_derivatives(&self.bias, atoms, &x, &y, cell, clock, values, need_hessian)
            .map(Some)
    }

    fn evaluate(
        &self,
        sys: &MolecularSystem,
        ctx: &TermContext<'_>,
        need_hessian: bool,
    ) -> MoptResult<EvalOutput> {
        let (atoms, x) = local_coordinates(self.bias.atoms(), sys)?;
        let cell = sys.active_cell();
        let it = Clock::of(ctx);
        let y = self.relax_aux(&atoms, &x, cell, it)?;
        let nx = x.len();
        let z: Vec<f64> = x.iter().chain(&y).copied().collect();
        let (energy, g, h): (f64, Col<f64>, Option<Mat<f64>>) = if need_hessian {
            let (e, g, h) = eval_value_grad_hessian(&z, None, |v| {
                self.bias
                    .energy(&Geom::new(&atoms, &v[..nx], &x, cell), &v[nx..], it)
            });
            (e, g, Some(effective_hessian(&h, nx)?))
        } else {
            let (e, g) = eval_value_and_gradient(&z, |v| {
                self.bias
                    .energy(&Geom::new(&atoms, &v[..nx], &x, cell), &v[nx..], it)
            });
            (e, g, None)
        };
        let local_g: Vec<f64> = (0..nx).map(|i| g[i]).collect();
        let (gradient_bohr, hessian_bohr) = scatter_local(sys, &atoms, &local_g, h.as_ref());
        let out = EvalOutput {
            energy: Quantity::new(energy),
            gradient_bohr,
            hessian_bohr,
            orbitals: None,
            stress: None,
            strain_hessian: None,
        };
        check_term_output(self.bias.name(), &out)?;
        Ok(out)
    }
}

/// The derivatives of `min_y E(x, y; c)` in the constants `c = values`, at the relaxed `y` (see the
/// module documentation).
#[allow(clippy::too_many_arguments)]
fn relaxed_constant_derivatives<B: AuxiliaryBias>(
    bias: &B,
    atoms: Vec<AtomId>,
    x: &[f64],
    y: &[f64],
    cell: Option<&PeriodicCell>,
    clock: Clock,
    values: Vec<f64>,
    need_hessian: bool,
) -> MoptResult<ConstantDerivatives> {
    let (nx, ny, nc) = (x.len(), y.len(), values.len());
    let n = nx + ny + nc;
    let z: Vec<f64> = x.iter().chain(y).chain(&values).copied().collect();
    // The rows of the second derivatives of E in the auxiliary variables and the constants.
    let mut v: Vec<HyperDual> = z.iter().map(|&a| HyperDual::constant(a)).collect();
    let mut first = vec![0.0; ny + nc];
    let mut second = Mat::<f64>::zeros(ny + nc, n);
    for r in 0..ny + nc {
        v[nx + r].f1 = 1.0;
        for k in 0..n {
            v[k].f2 = 1.0;
            let e = bias.energy_with(
                &Geom::new(&atoms, &v[..nx], x, cell),
                &v[nx..nx + ny],
                clock,
                &v[nx + ny..],
            );
            v[k].f2 = 0.0;
            first[r] = e.f1;
            second[(r, k)] = e.f12;
        }
        v[nx + r].f1 = 0.0;
    }
    // y_p for every coordinate and constant p (columns; zero for the variables themselves).
    let inverse = pseudo_inverse(&Mat::from_fn(ny, ny, |i, j| second[(i, nx + j)]))?;
    let response = -(&inverse * &second.as_ref().subrows(0, ny).to_owned());
    let relaxed = |c: usize, p: usize| -> f64 {
        second[(ny + c, p)]
            + (0..ny)
                .map(|i| second[(ny + c, nx + i)] * response[(i, p)])
                .sum::<f64>()
    };
    let d_energy = first[ny..].to_vec();
    let d2_energy = Mat::from_fn(nc, nc, |a, b| {
        0.5 * (relaxed(a, nx + ny + b) + relaxed(b, nx + ny + a))
    });
    let d_gradient = (0..nc)
        .map(|c| Col::from_fn(nx, |p| relaxed(c, p)))
        .collect();
    let d_hessian = need_hessian.then(|| {
        // The third derivative along (e_a, y_a), (e_b, y_b), (e_c, y_c).
        let direction = |p: usize, k: usize| -> f64 {
            if (nx..nx + ny).contains(&k) {
                response[(k - nx, p)]
            } else if k == p {
                1.0
            } else {
                0.0
            }
        };
        (0..nc)
            .map(|c| {
                let mut h = Mat::<f64>::zeros(nx, nx);
                for a in 0..nx {
                    for b in a..nx {
                        let v: Vec<Nested<HyperDual>> = (0..n)
                            .map(|k| Nested {
                                re: HyperDual {
                                    f0: z[k],
                                    f1: direction(a, k),
                                    f2: direction(b, k),
                                    f12: 0.0,
                                },
                                eps: HyperDual::constant(direction(nx + ny + c, k)),
                            })
                            .collect();
                        let e = bias.energy_with(
                            &Geom::new(&atoms, &v[..nx], x, cell),
                            &v[nx..nx + ny],
                            clock,
                            &v[nx + ny..],
                        );
                        h[(a, b)] = e.eps.f12;
                        h[(b, a)] = e.eps.f12;
                    }
                }
                h
            })
            .collect()
    });
    Ok(ConstantDerivatives {
        atoms,
        values,
        d_energy,
        d2_energy,
        d_gradient,
        d_hessian,
    })
}
