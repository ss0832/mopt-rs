//! Shared machinery of the bias potentials.
//!
//! A [`GeometricBias`] states which atoms it depends on and its energy as a function of their
//! positions, written once over [`Scalar`]. [`AdBias`] turns it into a [`PesTerm`] with exact
//! gradients and Hessians by forward-mode automatic differentiation over the coordinates of
//! those atoms only. Geometry goes through [`Geom`], which applies minimum-image shifts along
//! the periodic axes of the cell (isolated, 1D, 2D, or 3D). The shifts are piecewise constant,
//! so they do not enter the derivatives, and every bias works under periodic boundary
//! conditions without bias-specific code. In a cell [`AdBias`] also returns the stress
//! exactly: under a homogeneous strain `r -> (1 + e) r` every coordinate and every
//! minimum-image shift (a lattice vector combination) scales, so the nine strain components
//! are seeded as dual numbers ([`Geom::strained`]); fixed points of a bias do not move.
//!
//! MultiOptPy: `Potential/potential.py` (`BiasPotentialCalculation`, `gradually_change_param`).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use faer::{Col, Mat};

use crate::domain::{AtomId, Element, EvalOutput, MolecularSystem, PeriodicCell, Quantity};
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{
    eval_value_and_gradient, eval_value_grad_hessian, Dual, HyperDual, Nested, Scalar,
};
use crate::pes::term::{
    check_term_output, ConstantDerivatives, Frame, History, PesTerm, TermContext,
};

/// MultiOptPy's parameter ramp (`gradually_change_param`): linear from `start` to `end` over
/// 300 iterations, then constant; a single value is constant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ramp {
    /// Value at iteration 0.
    pub start: f64,
    /// Final value (`None`: constant).
    pub end: Option<f64>,
}

impl Ramp {
    /// Iterations of the ramp.
    pub const ITERATIONS: f64 = 300.0;

    /// Constant value.
    pub fn constant(v: f64) -> Self {
        Self {
            start: v,
            end: None,
        }
    }

    /// Value at `iteration`.
    pub fn at(&self, iteration: usize) -> f64 {
        let Some(end) = self.end else {
            return self.start;
        };
        let v = self.start + (end - self.start) / Self::ITERATIONS * iteration as f64;
        if self.start < end {
            v.min(end)
        } else {
            v.max(end)
        }
    }

    /// Parse `"v"` or `"v1,v2"`.
    pub fn parse(s: &str) -> MoptResult<Self> {
        let vals = s
            .split(',')
            .map(|t| {
                t.trim()
                    .parse::<f64>()
                    .map_err(|e| MoptError::parse(format!("'{t}': {e}")))
            })
            .collect::<MoptResult<Vec<f64>>>()?;
        match vals.as_slice() {
            [v] => Ok(Self::constant(*v)),
            [a, b] => Ok(Self {
                start: *a,
                end: Some(*b),
            }),
            _ => Err(MoptError::parse(format!(
                "expected one value or two comma-separated values, got '{s}'"
            ))),
        }
    }

    /// Whether any value of the ramp is zero (MultiOptPy then skips the term).
    pub fn has_zero(&self) -> bool {
        self.start == 0.0 || self.end == Some(0.0)
    }
}

/// Iteration and simulated time at which a bias is evaluated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Clock {
    /// Optimizer iteration (parameter ramps follow it).
    pub iteration: usize,
    /// Simulated time (atomic units) in molecular dynamics; `None` in optimizations.
    pub time_au: Option<f64>,
}

impl Clock {
    /// Clock of a term evaluation.
    pub fn of(ctx: &TermContext<'_>) -> Self {
        Self {
            iteration: ctx.iteration,
            time_au: ctx.time_au,
        }
    }

    /// Clock at an iteration without simulated time.
    pub fn at_iteration(iteration: usize) -> Self {
        Self {
            iteration,
            time_au: None,
        }
    }
}

/// Positions of the atoms a bias depends on, with minimum-image geometry.
pub struct Geom<'a, T: Scalar> {
    atoms: &'a [AtomId],
    x: &'a [T],
    values: &'a [f64],
    cell: Option<&'a PeriodicCell>,
    /// Homogeneous strain `e` applied to the lattice shifts (`s -> (1 + e) s`), for the
    /// derivatives of the energy along the strain; `None`: the shifts are constants.
    strain: Option<[[T; 3]; 3]>,
    /// The elements of every atom of the system (by [`AtomId`]), where the evaluation knows
    /// them ([`Self::with_elements`]): the descriptors of `-ubias` that depend on them (HOMA,
    /// the steric ones) are not defined without.
    elements: Option<&'a [Element]>,
}

impl<'a, T: Scalar> Geom<'a, T> {
    /// Geometry of the sorted, unique `atoms` with coordinates `x` (three per atom, in the order
    /// of `atoms`), their values `values` (used for the minimum-image shifts), and the cell.
    pub fn new(
        atoms: &'a [AtomId],
        x: &'a [T],
        values: &'a [f64],
        cell: Option<&'a PeriodicCell>,
    ) -> Self {
        Self {
            atoms,
            x,
            values,
            cell,
            strain: None,
            elements: None,
        }
    }

    /// The same geometry with the elements of every atom of the system.
    pub fn with_elements(mut self, elements: &'a [Element]) -> Self {
        self.elements = Some(elements);
        self
    }

    /// The element of atom `a`, where known.
    pub fn element(&self, a: AtomId) -> Option<Element> {
        self.elements.and_then(|e| e.get(a.index()).copied())
    }

    /// [`Self::new`] under the homogeneous strain `strain` (`r -> (1 + e) r`): `x` holds the
    /// strained coordinates, and every minimum-image shift (a lattice vector combination with
    /// the integers chosen at `values`) is strained in the same way. Seeding `strain` with
    /// derivative parts gives the strain derivatives of the energy exactly.
    pub fn strained(
        atoms: &'a [AtomId],
        x: &'a [T],
        values: &'a [f64],
        cell: Option<&'a PeriodicCell>,
        strain: [[T; 3]; 3],
    ) -> Self {
        Self {
            strain: Some(strain),
            ..Self::new(atoms, x, values, cell)
        }
    }

    /// The lattice shift `s` as a variable: `(1 + e) s` under a strain `e`.
    fn lift(&self, s: [f64; 3]) -> [T; 3] {
        match &self.strain {
            None => s.map(T::from_f64),
            Some(e) => std::array::from_fn(|a| {
                let mut v = T::from_f64(s[a]);
                for (b, sb) in s.iter().enumerate() {
                    v += e[a][b] * T::from_f64(*sb);
                }
                v
            }),
        }
    }

    /// Minimum image of a difference vector `v` (shifted by lattice vectors of the periodic
    /// axes; unchanged for isolated systems).
    pub fn mic(&self, v: [T; 3]) -> [T; 3] {
        let s = self.lift(self.shift(v.map(|c| c.val())));
        std::array::from_fn(|c| v[c] + s[c])
    }

    /// Minimum-image vector `r_a - p` to a point `p` that is itself a variable.
    pub fn d_to(&self, a: AtomId, p: [T; 3]) -> [T; 3] {
        let pa = self.pos(a);
        self.mic(std::array::from_fn(|c| pa[c] - p[c]))
    }

    fn slot(&self, a: AtomId) -> usize {
        // `atoms` is sorted and contains every atom the bias declared.
        self.atoms.binary_search(&a).unwrap_or(0)
    }

    fn values_of(&self, a: AtomId) -> [f64; 3] {
        let k = self.slot(a);
        [
            self.values[3 * k],
            self.values[3 * k + 1],
            self.values[3 * k + 2],
        ]
    }

    fn shift(&self, raw: [f64; 3]) -> [f64; 3] {
        match self.cell {
            Some(c) => c.mic_lattice_shift_bohr(raw, [0.0; 3]),
            None => [0.0; 3],
        }
    }

    /// Position of `a` (as stored; use differences for anything periodic).
    pub fn pos(&self, a: AtomId) -> [T; 3] {
        let k = self.slot(a);
        [self.x[3 * k], self.x[3 * k + 1], self.x[3 * k + 2]]
    }

    /// Minimum-image vector `r_a - r_b`.
    pub fn d(&self, a: AtomId, b: AtomId) -> [T; 3] {
        let (va, vb) = (self.values_of(a), self.values_of(b));
        let s = self.lift(self.shift([va[0] - vb[0], va[1] - vb[1], va[2] - vb[2]]));
        let (pa, pb) = (self.pos(a), self.pos(b));
        std::array::from_fn(|c| pa[c] - pb[c] + s[c])
    }

    /// The vectors `r_a - r_b` of every periodic image of the pair that is shorter than
    /// `cutoff` (Bohr; chosen at the values of the coordinates): the minimum-image vector
    /// plus the lattice translations of the periodic axes that keep it within the cutoff.
    /// Under a strain the translations are strained with the coordinates, as the minimum
    /// image is. Without a cell: the vector of the pair, whatever its length.
    pub fn d_images(&self, a: AtomId, b: AtomId, cutoff: f64) -> Vec<[T; 3]> {
        let base = self.d(a, b);
        let Some(cell) = self.cell else {
            return vec![base];
        };
        let at = base.map(|c| c.val());
        // An image within the cutoff has, along each axis, a fractional coordinate of at most
        // the cutoff over the width of the cell there.
        let fractional = cell.cart_to_frac(at);
        let widths = cell.perpendicular_widths_bohr();
        let ranges: [i32; 3] = std::array::from_fn(|k| {
            if cell.periodic_axes[k] && widths[k].is_finite() {
                libm::ceil(cutoff / widths[k] + fractional[k].abs()) as i32
            } else {
                0
            }
        });
        cell.lattice_translations(ranges)
            .into_iter()
            .filter(|(_, t)| {
                let v: [f64; 3] = std::array::from_fn(|c| at[c] + t[c]);
                v[0] * v[0] + v[1] * v[1] + v[2] * v[2] < cutoff * cutoff
            })
            .map(|(_, t)| {
                let s = self.lift(t);
                std::array::from_fn(|c| base[c] + s[c])
            })
            .collect()
    }

    /// Minimum-image vector `r_a - p` to a fixed point `p` (Bohr). The point is a parameter of
    /// the bias: a strain moves the atom and the lattice, not the point.
    pub fn d_point(&self, a: AtomId, p: [f64; 3]) -> [T; 3] {
        let va = self.values_of(a);
        let raw = self.shift([va[0] - p[0], va[1] - p[1], va[2] - p[2]]);
        let pa = self.pos(a);
        if self.strain.is_none() {
            return std::array::from_fn(|c| pa[c] - T::from_f64(p[c] - raw[c]));
        }
        let s = self.lift(raw);
        std::array::from_fn(|c| pa[c] - T::from_f64(p[c]) + s[c])
    }

    /// [`Self::d_point`] to a point that is a constant of the bias given as a variable (for
    /// the derivatives in its coordinates): the image is chosen at the value of the point, and
    /// a strain moves the atom and the lattice, not the point.
    pub fn d_point_at(&self, a: AtomId, p: [T; 3]) -> [T; 3] {
        let va = self.values_of(a);
        let pv = p.map(|c| c.val());
        let raw = self.shift([va[0] - pv[0], va[1] - pv[1], va[2] - pv[2]]);
        let pa = self.pos(a);
        if self.strain.is_none() {
            // The point less the shift, as in `d_point` (the same rounding).
            return std::array::from_fn(|c| pa[c] - (p[c] - T::from_f64(raw[c])));
        }
        let s = self.lift(raw);
        std::array::from_fn(|c| pa[c] - p[c] + s[c])
    }

    /// Centroid of `atoms`, with each atom taken at its image nearest to the first one.
    pub fn centroid(&self, atoms: &[AtomId]) -> [T; 3] {
        let a0 = atoms[0];
        let p0 = self.pos(a0);
        let n = T::from_f64(atoms.len() as f64);
        let mut acc = [T::zero(); 3];
        for &a in atoms {
            let d = self.d(a, a0);
            for c in 0..3 {
                acc[c] += d[c];
            }
        }
        std::array::from_fn(|c| p0[c] + acc[c] / n)
    }

    /// Minimum-image vector between two centroids.
    pub fn d_centroids(&self, a: &[AtomId], b: &[AtomId]) -> [T; 3] {
        let (ca, cb) = (self.centroid(a), self.centroid(b));
        let raw: [f64; 3] = std::array::from_fn(|c| ca[c].val() - cb[c].val());
        let s = self.lift(self.shift(raw));
        std::array::from_fn(|c| ca[c] - cb[c] + s[c])
    }
}

/// Euclidean norm.
pub fn norm<T: Scalar>(v: [T; 3]) -> T {
    T::norm3(v)
}

/// A bias written as an energy of the positions of a set of atoms.
pub trait GeometricBias: Send + Sync {
    /// Canonical name.
    fn name(&self) -> &str;

    /// Atoms the energy depends on.
    fn atoms(&self) -> Vec<AtomId>;

    /// Energy (Hartree) at `g` and `clock`.
    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, clock: Clock) -> T;

    /// The constants of the energy at `clock` that it can be differentiated in (a force
    /// constant, an equilibrium value, a depth, a radius), in the units the energy uses and in
    /// the order [`Self::energy_with`] reads them. Exponents, atom lists, and switches are not
    /// among them. The default is none.
    fn constants(&self, _clock: Clock) -> Vec<f64> {
        Vec::new()
    }

    /// The energy with `constants` in place of the values of [`Self::constants`]: written over
    /// [`Scalar`] in the constants as well as in the positions, so that the derivatives in the
    /// constants (and the mixed ones with the positions) are exact. A bias that overrides
    /// [`Self::constants`] overrides this and has [`Self::energy`] call it with its own values
    /// ([`lift`]); the default, for a bias without constants, is [`Self::energy`].
    fn energy_with<T: Scalar>(&self, g: &Geom<'_, T>, clock: Clock, _constants: &[T]) -> T {
        self.energy(g, clock)
    }

    /// Record an accepted geometry (see [`PesTerm::commit`]).
    fn commit(&self, _g: &Geom<'_, f64>, _clock: Clock) {}

    /// See [`PesTerm::frame`]; the default is the safe [`Frame::Absolute`].
    fn frame(&self) -> Frame {
        Frame::Absolute
    }

    /// See [`PesTerm::history`]; the default is the safe [`History::Stateful`].
    fn history(&self) -> History {
        History::Stateful
    }

    /// A copy with its own state (see [`PesTerm::fork`]); `None`: no state of its own.
    fn fork(&self) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }

    /// Why the energy is not defined at `g`, for the error message when it comes out
    /// non-finite (a geometric variable that does not exist there, a power of a negative
    /// number); `None` when the bias cannot tell.
    fn diagnose(&self, _g: &Geom<'_, f64>, _clock: Clock) -> Option<String> {
        None
    }
}

/// The square root of a combination of constants that must not be negative: not a number
/// below zero (the scalars of the derivatives take the root of a negative number as zero,
/// which would turn a bias with an unphysical constant into a silent zero), so that the term
/// refuses the constant by its non-finite energy.
pub(crate) fn real_sqrt<T: Scalar>(x: T) -> T {
    if x.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    x.sqrt()
}

/// `values` as constants of the scalar type `T` (no derivative parts).
pub fn lift<T: Scalar>(values: &[f64]) -> Vec<T> {
    values.iter().map(|&v| T::from_f64(v)).collect()
}

/// The history of a bias whose constants follow `ramps`: [`History::IterationRamp`] when any
/// of them changes over the iterations, [`History::Static`] otherwise.
pub(crate) fn ramp_history(ramps: &[&Ramp]) -> History {
    if ramps.iter().any(|r| r.end.is_some()) {
        History::IterationRamp
    } else {
        History::Static
    }
}

/// Sorted unique atoms of a bias, checked against the system, and their coordinates.
pub(crate) fn local_coordinates(
    atoms: Vec<AtomId>,
    sys: &MolecularSystem,
) -> MoptResult<(Vec<AtomId>, Vec<f64>)> {
    let mut atoms = atoms;
    atoms.sort_unstable();
    atoms.dedup();
    for a in &atoms {
        a.check(sys.n_atoms())?;
    }
    let x = atoms
        .iter()
        .flat_map(|&a| sys.position(a).value())
        .collect();
    Ok((atoms, x))
}

/// Scatter a gradient (and Hessian) over the coordinates of `atoms` into the full system.
pub(crate) fn scatter_local(
    sys: &MolecularSystem,
    atoms: &[AtomId],
    local_g: &[f64],
    local_h: Option<&Mat<f64>>,
) -> (Col<f64>, Option<Mat<f64>>) {
    let dof = sys.dof();
    let mut gradient = Col::zeros(dof);
    for (k, a) in atoms.iter().enumerate() {
        for c in 0..3 {
            gradient[a.dof(c)] = local_g[3 * k + c];
        }
    }
    let hessian = local_h.map(|lh| {
        let mut h = Mat::zeros(dof, dof);
        for (k, a) in atoms.iter().enumerate() {
            for (l, b) in atoms.iter().enumerate() {
                for p in 0..3 {
                    for q in 0..3 {
                        h[(a.dof(p), b.dof(q))] = lh[(3 * k + p, 3 * l + q)];
                    }
                }
            }
        }
        h
    });
    (gradient, hessian)
}

/// [`PesTerm`] with exact derivatives for a [`GeometricBias`].
#[derive(Debug, Clone)]
pub struct AdBias<B> {
    /// The bias.
    pub bias: B,
}

impl<B: GeometricBias> AdBias<B> {
    /// Wrap `bias`.
    pub fn new(bias: B) -> Self {
        Self { bias }
    }
}

/// The stress `(1 / V) dE / d eps` (Hartree/Bohr^3, symmetric; see `pes::stress`) of `bias` at
/// the local coordinates `x` of `atoms` in `cell`, by forward-mode automatic differentiation
/// in the nine strain components: under `r -> (1 + e) r` every coordinate and every
/// minimum-image lattice shift is strained ([`Geom::strained`]), fixed points of the bias stay.
fn strain_stress<B: GeometricBias>(
    bias: &B,
    atoms: &[AtomId],
    x: &[f64],
    cell: &PeriodicCell,
    clock: Clock,
    elements: &[Element],
) -> [[f64; 3]; 3] {
    let (_, de) = eval_value_and_gradient(&[0.0; 9], |e| {
        let strain: [[Dual; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| e[3 * a + b]));
        let xs: Vec<Dual> = (0..x.len())
            .map(|i| {
                let (k, a) = (i / 3, i % 3);
                let mut v = Dual::from_f64(x[i]);
                for (b, e_ab) in strain[a].iter().enumerate() {
                    v += *e_ab * Dual::from_f64(x[3 * k + b]);
                }
                v
            })
            .collect();
        bias.energy(
            &Geom::strained(atoms, &xs, x, Some(cell), strain).with_elements(elements),
            clock,
        )
    });
    let volume = cell.volume_bohr3();
    std::array::from_fn(|a| std::array::from_fn(|b| 0.5 * (de[3 * a + b] + de[3 * b + a]) / volume))
}

impl<B: GeometricBias + 'static> PesTerm for AdBias<B> {
    fn name(&self) -> &str {
        self.bias.name()
    }

    fn atoms(&self) -> Option<Vec<AtomId>> {
        Some(self.bias.atoms())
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
        // The constants are read once and lifted once per kind of number.
        let constants = self.bias.constants(it);
        let (energy, local_g, local_h) = if need_hessian {
            let c: Vec<HyperDual> = lift(&constants);
            let (e, g, h) = eval_value_grad_hessian(&x, None, |v| {
                self.bias.energy_with(
                    &Geom::new(&atoms, v, &x, cell).with_elements(&sys.elements),
                    it,
                    &c,
                )
            });
            (e, g, Some(h))
        } else {
            let c: Vec<Dual> = lift(&constants);
            let (e, g) = eval_value_and_gradient(&x, |v| {
                self.bias.energy_with(
                    &Geom::new(&atoms, v, &x, cell).with_elements(&sys.elements),
                    it,
                    &c,
                )
            });
            (e, g, None)
        };
        let g: Vec<f64> = local_g.iter().copied().collect();
        let (gradient_bohr, hessian_bohr) = scatter_local(sys, &atoms, &g, local_h.as_ref());
        let stress = cell.map(|c| strain_stress(&self.bias, &atoms, &x, c, it, &sys.elements));
        let out = EvalOutput {
            energy: Quantity::new(energy),
            gradient_bohr,
            hessian_bohr,
            orbitals: None,
            stress,
            strain_hessian: None,
        };
        if let Err(e) = check_term_output(self.bias.name(), &out) {
            let why = self.bias.diagnose(
                &Geom::new(&atoms, &x, &x, cell).with_elements(&sys.elements),
                it,
            );
            return Err(match why {
                Some(why) => MoptError::calc(format!("bias '{}': {why}", self.bias.name())),
                None => e,
            });
        }
        Ok(out)
    }

    fn commit(&self, sys: &MolecularSystem, ctx: &TermContext<'_>) {
        if let Ok((atoms, x)) = local_coordinates(self.bias.atoms(), sys) {
            self.bias.commit(
                &Geom::new(&atoms, &x, &x, sys.active_cell()).with_elements(&sys.elements),
                Clock::of(ctx),
            );
        }
    }

    fn frame(&self) -> Frame {
        self.bias.frame()
    }

    fn history(&self) -> History {
        self.bias.history()
    }

    fn fork(&self) -> Option<Arc<dyn PesTerm>> {
        self.bias
            .fork()
            .map(|b| Arc::new(AdBias::new(b)) as Arc<dyn PesTerm>)
    }

    fn analytic_hessian(&self) -> bool {
        true
    }

    fn analytic_stress(&self) -> bool {
        true
    }

    fn constants(&self, ctx: &TermContext<'_>) -> Vec<f64> {
        self.bias.constants(Clock::of(ctx))
    }

    fn constant_derivatives(
        &self,
        sys: &MolecularSystem,
        ctx: &TermContext<'_>,
        need_hessian: bool,
    ) -> MoptResult<Option<ConstantDerivatives>> {
        let it = Clock::of(ctx);
        let values = self.bias.constants(it);
        if values.is_empty() {
            return Ok(None);
        }
        let (atoms, x) = local_coordinates(self.bias.atoms(), sys)?;
        let cell = sys.active_cell();
        Ok(Some(constant_derivatives(
            &self.bias,
            &atoms,
            &x,
            cell,
            it,
            &values,
            need_hessian,
            &sys.elements,
        )))
    }

    /// A hyper-dual number with its two directions along two patterns, inside a dual number
    /// along the third: the derivative part of the mixed part is the contraction.
    fn cubic_contractions(
        &self,
        sys: &MolecularSystem,
        ctx: &TermContext<'_>,
        patterns: &[Col<f64>],
        triples: &[[usize; 3]],
    ) -> MoptResult<Option<Vec<f64>>> {
        let (atoms, x) = local_coordinates(self.bias.atoms(), sys)?;
        let cell = sys.active_cell();
        let it = Clock::of(ctx);
        let constants: Vec<Nested<HyperDual>> = lift(&self.bias.constants(it));
        // The part of a pattern on the atoms of the bias.
        let local = |pattern: &Col<f64>| -> Vec<f64> {
            atoms
                .iter()
                .flat_map(|a| (0..3).map(move |c| a.dof(c)))
                .map(|i| pattern[i])
                .collect()
        };
        let mut out = Vec::with_capacity(triples.len());
        for [a, b, c] in triples {
            if [a, b, c].iter().any(|k| **k >= patterns.len()) {
                return Err(MoptError::config(
                    "cubic contractions: a triple names a pattern that is not there",
                ));
            }
            let (ua, ub, uc) = (
                local(&patterns[*a]),
                local(&patterns[*b]),
                local(&patterns[*c]),
            );
            let v: Vec<Nested<HyperDual>> = (0..x.len())
                .map(|i| Nested {
                    re: HyperDual {
                        f0: x[i],
                        f1: ua[i],
                        f2: ub[i],
                        f12: 0.0,
                    },
                    eps: HyperDual::constant(uc[i]),
                })
                .collect();
            let e = self.bias.energy_with(
                &Geom::new(&atoms, &v, &x, cell).with_elements(&sys.elements),
                it,
                &constants,
            );
            out.push(e.eps.f12);
        }
        Ok(Some(out))
    }
}

/// The exact derivatives of `bias` in its constants `values` at the local coordinates `x` of
/// `atoms`, by forward-mode automatic differentiation over the constants and the coordinates
/// together: a hyper-dual number with one direction on a constant and the other on a constant
/// or a coordinate gives `dE/dc`, `d^2 E / dc dc'`, and `dg/dc`; with `need_hessian`, a
/// hyper-dual number over two coordinates inside a [`Nested`] one on the constant gives
/// `dH/dc = d^3 E / dx dx' dc`.
fn constant_derivatives<B: GeometricBias>(
    bias: &B,
    atoms: &[AtomId],
    x: &[f64],
    cell: Option<&PeriodicCell>,
    clock: Clock,
    values: &[f64],
    need_hessian: bool,
    elements: &[Element],
) -> ConstantDerivatives {
    let (n, m) = (x.len(), values.len());
    let plain = |v: f64| HyperDual::constant(v);
    let xs: Vec<HyperDual> = x.iter().map(|&v| plain(v)).collect();
    let cs: Vec<HyperDual> = values.iter().map(|&v| plain(v)).collect();
    let mut d_energy = vec![0.0; m];
    let mut d2_energy = Mat::<f64>::zeros(m, m);
    let mut d_gradient = vec![Col::<f64>::zeros(n); m];
    for j in 0..m {
        let mut c = cs.clone();
        c[j].f1 = 1.0;
        // The other direction on a constant.
        for k in j..m {
            c[k].f2 = 1.0;
            let out = bias.energy_with(
                &Geom::new(atoms, &xs, x, cell).with_elements(elements),
                clock,
                &c,
            );
            c[k].f2 = 0.0;
            d_energy[j] = out.f1;
            d2_energy[(j, k)] = out.f12;
            d2_energy[(k, j)] = out.f12;
        }
        // The other direction on a coordinate.
        let mut v = xs.clone();
        for i in 0..n {
            v[i].f2 = 1.0;
            let out = bias.energy_with(
                &Geom::new(atoms, &v, x, cell).with_elements(elements),
                clock,
                &c,
            );
            v[i].f2 = 0.0;
            d_gradient[j][i] = out.f12;
        }
    }
    let d_hessian = need_hessian.then(|| {
        let inner: Vec<Nested<HyperDual>> = x.iter().map(|&v| Nested::constant(plain(v))).collect();
        let outer: Vec<Nested<HyperDual>> =
            values.iter().map(|&v| Nested::constant(plain(v))).collect();
        (0..m)
            .map(|j| {
                let mut c = outer.clone();
                c[j].eps = HyperDual::constant(1.0);
                let mut h = Mat::<f64>::zeros(n, n);
                let mut v = inner.clone();
                for a in 0..n {
                    v[a].re.f1 = 1.0;
                    for b in a..n {
                        v[b].re.f2 = 1.0;
                        let out = bias.energy_with(
                            &Geom::new(atoms, &v, x, cell).with_elements(elements),
                            clock,
                            &c,
                        );
                        v[b].re.f2 = 0.0;
                        h[(a, b)] = out.eps.f12;
                        h[(b, a)] = out.eps.f12;
                    }
                    v[a].re.f1 = 0.0;
                }
                h
            })
            .collect()
    });
    ConstantDerivatives {
        atoms: atoms.to_vec(),
        values: values.to_vec(),
        d_energy,
        d2_energy,
        d_gradient,
        d_hessian,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramp_like_multioptpy() {
        let r = Ramp::parse("1.0,4.0").unwrap_or(Ramp::constant(0.0));
        assert!((r.at(0) - 1.0).abs() < 1e-15);
        assert!((r.at(150) - 2.5).abs() < 1e-15);
        assert!((r.at(10_000) - 4.0).abs() < 1e-15);
        assert!((Ramp::parse("3").map(|r| r.at(99)).unwrap_or(0.0) - 3.0).abs() < 1e-15);
        assert!(Ramp::parse("1,2,3").is_err());
    }
}
