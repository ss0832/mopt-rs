//! Restricted-step image RFO (RS-I-RFO) for minima (`saddle_order = 0`) and saddle points.
//!
//! Banerjee et al., J. Phys. Chem. 1985, 89, 52; Heyden et al., J. Chem. Phys. 2005, 123,
//! 224101; Besalu and Bofill, Theor. Chem. Acc. 1998, 100, 265. Ported from MultiOptPy's
//! `Optimizer/rsirfo.py` (itself based on pysisyphus' `RSIRFOptimizer`).
//!
//! Per step: project rigid-body modes out of the gradient and Hessian (Cartesian coordinates
//! only), adjust the internal trust radius from the ratio of actual to predicted energy change,
//! build the image Hessian by reflecting the `saddle_order` lowest modes, drop near-zero modes,
//! and take the restricted-step RFO step.
//!
//! The trust radius follows MultiOptPy's rule ([`TrustRule::MultiOptPy`], the default) or,
//! with `rsirfo_<updater>:sella` (2.2.0), that of Sella ([`TrustRule::Sella`]; Hermes et al.,
//! J. Chem. Theory Comput. 2019, 15, 6536; 2022, 18, 6974), which in saddle-point searches
//! bounds the largest displacement of an atom ([`StepMetric::LargestAtom`]).
//!
//! MultiOptPy: `Optimizer/rsirfo.py:RSIRFO`.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::VecDeque;

use faer::{Col, Mat};

use super::mode_following::ModeFollowing;
use super::rfo_core::{rs_step, solve_rfo, RfoParams};
use super::{NullSpaceStep, StepGenerator, StepInput};
use crate::error::MoptResult;
use crate::math::linalg::{col_dot, col_norm, symmetric_eigen, symmetrize};
use crate::math::projection::{project_out_basis_mat, project_out_basis_vec};
use crate::opt::lowest_mode::LowestModeSettings;
use crate::opt::update::BlockSettings;

/// How the trust radius follows the ratio `rho` of the actual to the predicted energy change
/// of the last step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrustRule {
    /// MultiOptPy's rule (that of mopt-rs 2.1.1, the default): the radius grows by 1.2 for any
    /// `rho > 0.75` and halves below 0.25 (below a gradient norm of 0.01 the factors depend on
    /// the lowest curvature); the outer trust radius of the optimizer caps the step as well.
    MultiOptPy,
    /// The rule of Sella (Hermes, Sargsyan, Najm, Zador, J. Chem. Theory Comput. 2019, 15,
    /// 6536; 2022, 18, 6974): the radius is set from the length of the last step, not from the
    /// radius before it. It becomes `1.15 |s|` (if that is larger) when the prediction was
    /// nearly exact (`1 / 1.035 < rho < 1.035`), and `sigma |s|` when it was far off
    /// (`rho < 1 / rho_dec` or `rho > rho_dec`), with `rho_dec = 100`, `sigma = 0.9` for
    /// minima and `rho_dec = 5`, `sigma = 0.65` for saddle points; otherwise it is kept. The
    /// method then controls its step length itself (no outer cap unless `-tr` is given).
    Sella,
}

/// What the trust radius bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepMetric {
    /// The length of the whole step.
    Norm,
    /// The largest displacement of an atom (Cartesian coordinates, three per atom; Sella's
    /// "restricted atomic step"). The step is the restricted step on the sphere whose step
    /// moves no atom farther than the radius.
    LargestAtom,
}

impl StepMetric {
    fn describe(self) -> &'static str {
        match self {
            Self::Norm => "length of the step",
            Self::LargestAtom => "largest displacement of an atom",
        }
    }

    /// The size of `step` in this metric (`cartesian`: the variables are Cartesian, three per
    /// atom; otherwise the norm is taken).
    pub fn size(self, step: &Col<f64>, cartesian: bool) -> f64 {
        match self {
            Self::LargestAtom if cartesian && step.nrows().is_multiple_of(3) => {
                largest_atom_step(step)
            }
            _ => col_norm(step),
        }
    }
}

/// The largest displacement of an atom in a Cartesian step (three components per atom).
pub fn largest_atom_step(step: &Col<f64>) -> f64 {
    (0..step.nrows() / 3)
        .map(|a| {
            let (x, y, z) = (step[3 * a], step[3 * a + 1], step[3 * a + 2]);
            libm::sqrt(x * x + y * y + z * z)
        })
        .fold(0.0, f64::max)
}

/// Corrections of the radius of the sphere at most in the search for a step on the bound of
/// the largest atomic displacement.
const ATOM_STEP_SEARCH: usize = 30;

/// Lower bound of the radius under Sella's rule (Sella's `eta`, 1e-4).
const SELLA_MIN_RADIUS: f64 = 1e-4;

/// Lower bound of the radius after a step that was taken back (Bohr).
const LEAST_AFTER_STEP_BACK: f64 = 1e-3;

/// Initial radius of the largest atomic displacement under Sella's rule: 0.1 Angstrom.
const SELLA_INITIAL_ATOM_STEP: f64 = 0.1 * crate::domain::Units::ANGSTROM_TO_BOHR;

/// Internal trust-radius policy parameters.
#[derive(Debug, Clone, Copy)]
pub struct RsirfoTrust {
    /// The rule of the updates.
    pub rule: TrustRule,
    /// What the radius bounds.
    pub metric: StepMetric,
    /// Initial radius.
    pub initial: f64,
    /// Lower bound.
    pub min: f64,
    /// Upper bound.
    pub max: f64,
    /// The curvature-aware update is used only below this gradient norm.
    pub adaptive_gradient_threshold: f64,
    /// Upper bound on the curvature factor.
    pub max_curvature_factor: f64,
    /// Extra damping along negative curvature in saddle searches.
    pub negative_curvature_safety: f64,
}

impl RsirfoTrust {
    /// MultiOptPy defaults: radius 0.5 (minimization) or 0.1 (saddle search), minimum 0.01.
    pub fn for_saddle_order(saddle_order: usize, max: Option<f64>, min: Option<f64>) -> Self {
        let default = if saddle_order == 0 { 0.5 } else { 0.1 };
        Self {
            rule: TrustRule::MultiOptPy,
            metric: StepMetric::Norm,
            initial: default,
            min: min.unwrap_or(0.01),
            max: max.unwrap_or(default),
            adaptive_gradient_threshold: 1e-2,
            max_curvature_factor: 2.5,
            negative_curvature_safety: 0.8,
        }
    }

    /// The same radii under `rule`. Sella's rule has no upper bound of its own: `user_max`
    /// (`-tr`), or none. Under it a saddle search bounds the largest displacement of an atom,
    /// starting at 0.1 Angstrom, and a minimization the length of the step, starting at 0.5
    /// Bohr (measured: `docs/source/benchmarks.md`).
    pub fn with_rule(
        mut self,
        rule: TrustRule,
        user_max: Option<f64>,
        saddle_order: usize,
    ) -> Self {
        self.rule = rule;
        if rule == TrustRule::Sella {
            self.max = user_max.unwrap_or(f64::INFINITY);
            if saddle_order > 0 {
                self.metric = StepMetric::LargestAtom;
                self.initial = SELLA_INITIAL_ATOM_STEP;
            }
            self.initial = self.initial.min(self.max);
        }
        self
    }
}

/// Sella's thresholds and factors of [`TrustRule::Sella`]: `(rho_inc, rho_dec, sigma_inc,
/// sigma_dec)`.
fn sella_factors(saddle_order: usize) -> (f64, f64, f64, f64) {
    if saddle_order == 0 {
        (1.035, 100.0, 1.15, 0.90)
    } else {
        (1.035, 5.0, 1.15, 0.65)
    }
}

/// Options of an RS-I-RFO method string after its name, separated by `:`
/// (`rsirfo_block_bofill:davidson`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RsirfoOptions {
    /// The trust-radius rule: `multioptpy` (the default, that of 2.1.1) or `sella`.
    pub trust: TrustRule,
    /// `davidson`: the lowest modes of the Hessian are refined from gradients at displaced
    /// structures ([`crate::opt::lowest_mode`]).
    pub refinement: Option<LowestModeSettings>,
    /// Steps after which the energy rose by much more than the model allows are taken back
    /// (the default); `noreject`: every step is kept, as in MultiOptPy.
    pub reject: bool,
    /// Steps and updates of several molecules are made in the frames of the molecules
    /// ([`crate::opt::molecules`], the default); `fixedframe`: in the frame of space.
    pub molecular_frames: bool,
}

impl Default for RsirfoOptions {
    fn default() -> Self {
        Self {
            trust: TrustRule::MultiOptPy,
            refinement: None,
            reject: true,
            molecular_frames: true,
        }
    }
}

impl RsirfoOptions {
    /// The options of `method`; an unknown option is an error.
    pub fn from_method(method: &str) -> MoptResult<Self> {
        let mut out = Self::default();
        for part in method.split(':').skip(1).map(str::trim) {
            match part.to_ascii_lowercase().as_str() {
                "" => {}
                "davidson" => out.refinement = Some(LowestModeSettings::default()),
                "sella" => out.trust = TrustRule::Sella,
                "multioptpy" => out.trust = TrustRule::MultiOptPy,
                "noreject" => out.reject = false,
                "fixedframe" => out.molecular_frames = false,
                // The sizes of the block update, which takes them.
                block if BlockSettings::knows(block) => {}
                other => {
                    return Err(crate::error::MoptError::config(format!(
                        "unknown option '{other}' of '{method}' (RS-I-RFO knows: sella, \
                         multioptpy, davidson, noreject, fixedframe, and for block \
                         updates pairsN, windowN, independenceX, unscaled)"
                    )))
                }
            }
        }
        Ok(out)
    }
}

/// RS-I-RFO step generator.
#[derive(Debug, Clone)]
pub struct Rsirfo {
    rfo: RfoParams,
    trust: RsirfoTrust,
    radius: f64,
    small_eigval: f64,
    /// Reflect with `P = I - v v^T` instead of `I - 2 v v^T` (NEB climbing images).
    pub neb_mode: bool,
    predicted: VecDeque<f64>,
    actual: VecDeque<f64>,
    prev_energy: Option<f64>,
    /// Steps proposed so far.
    count: usize,
    /// What the last step found, for the debug level of the run log.
    debug: Vec<String>,
    /// Fallbacks of the last step, for the run log at its normal level.
    notes: Vec<String>,
    /// The size of the last step in the metric of the trust radius.
    last_metric: f64,
    /// Refinement of the lowest modes by the optimizer (`:davidson`).
    refinement: Option<LowestModeSettings>,
    /// Whether steps are taken back (not with `:noreject`).
    reject: bool,
    /// After a step that was taken back: the radius to go on with once a shorter step did as
    /// the model foresaw.
    after_step_back: Option<f64>,
    /// Whether several molecules are followed in their frames (not with `:fixedframe`).
    molecular_frames: bool,
}

/// Above this ratio of the largest to the smallest curvature the Hessian is called
/// ill-conditioned in the debug messages (MultiOptPy's `condition_number_threshold`).
const ILL_CONDITIONED: f64 = 1e8;

impl Rsirfo {
    /// New generator with the given trust-radius policy.
    pub fn new(trust: RsirfoTrust) -> Self {
        Self {
            rfo: RfoParams::default(),
            trust,
            radius: trust.initial,
            small_eigval: 1e-6,
            neb_mode: false,
            predicted: VecDeque::new(),
            actual: VecDeque::new(),
            prev_energy: None,
            count: 0,
            debug: Vec::new(),
            notes: Vec::new(),
            last_metric: 0.0,
            refinement: None,
            reject: true,
            after_step_back: None,
            molecular_frames: true,
        }
    }

    /// The same generator with its steps taken back or not (`reject`) and with the molecules
    /// of a structure followed in their frames or not.
    pub fn with_steps(mut self, reject: bool, molecular_frames: bool) -> Self {
        self.reject = reject;
        self.molecular_frames = molecular_frames;
        self
    }

    /// The same generator with the lowest modes of its Hessian refined by the optimizer
    /// ([`crate::opt::lowest_mode`]).
    pub fn with_lowest_mode_refinement(mut self, settings: Option<LowestModeSettings>) -> Self {
        self.refinement = settings;
        self
    }

    /// Current internal trust radius.
    pub fn trust_radius(&self) -> f64 {
        self.radius
    }

    /// Forget the energies of earlier steps (keeping the trust radius), so that the next call
    /// does not rate a step taken by another method.
    pub fn forget_last_step(&mut self) {
        self.predicted.clear();
        self.actual.clear();
        self.prev_energy = None;
    }

    fn push_bounded(q: &mut VecDeque<f64>, v: f64) {
        if q.len() >= 3 {
            q.pop_front();
        }
        q.push_back(v);
    }

    /// The lower bound of the radius: the one set, or the radius itself where a step that was
    /// taken back left it below.
    fn least_radius(&self) -> f64 {
        self.trust.min.min(self.radius)
    }

    fn adjust_conventional(&mut self, ratio: f64) {
        if ratio > 0.75 {
            self.radius = (self.radius * 1.2).min(self.trust.max);
        } else if ratio < 0.25 {
            self.radius = (self.radius * 0.5).max(self.least_radius());
        }
    }

    fn adjust_adaptive(&mut self, ratio: f64, min_eig: f64, saddle_order: usize) {
        let t = self.trust;
        let least = self.least_radius();
        let mut curvature = if min_eig.abs() > 1e-6 {
            t.max_curvature_factor.min(1.0 / min_eig.abs().max(0.1))
        } else {
            1.5
        };
        if saddle_order > 0 && min_eig < -1e-6 {
            curvature *= t.negative_curvature_safety;
        }
        self.radius = if ratio > 0.75 {
            (self.radius * (1.5 * curvature).min(t.max_curvature_factor)).min(t.max)
        } else if ratio > 0.5 {
            (self.radius * (1.1 * curvature).min(1.5)).min(t.max)
        } else if ratio > 0.25 {
            if curvature > 1.2 {
                (self.radius * 1.05).min(t.max)
            } else {
                self.radius
            }
        } else if ratio > 0.1 {
            (self.radius * 0.5).max(least)
        } else {
            (self.radius * 0.25).max(least)
        };
        self.radius = self.radius.clamp(least.min(t.max), t.max);
    }

    fn adjust_trust_radius(
        &mut self,
        actual: f64,
        predicted: f64,
        min_eig: f64,
        g_norm: f64,
        saddle_order: usize,
    ) {
        if predicted.abs() < 1e-10 {
            return;
        }
        let ratio = actual / predicted;
        // The radius that the step taken back left was for the next step alone: the Hessian has
        // learned from that step, and once it foresees a step the radius is the one that the
        // rules leave after a bad step.
        if let Some(radius) = self.after_step_back.take() {
            if ratio > 0.25 {
                self.radius = self.radius.max(radius);
            }
        }
        if self.trust.rule == TrustRule::Sella {
            let (rho_inc, rho_dec, sigma_inc, sigma_dec) = sella_factors(saddle_order);
            let s = self.last_metric;
            if ratio < 1.0 / rho_dec || ratio > rho_dec {
                if s > 0.0 {
                    self.radius = (s * sigma_dec).max(SELLA_MIN_RADIUS);
                }
            } else if 1.0 / rho_inc < ratio && ratio < rho_inc {
                self.radius = (sigma_inc * s).max(self.radius);
            }
            self.radius = self.radius.min(self.trust.max);
            self.debug.push(format!(
                "Trust radius (Sella's rule, {}): ratio {ratio:.4}, last step {s:.6}, radius {:.6}",
                self.trust.metric.describe(),
                self.radius
            ));
            return;
        }
        if g_norm < self.trust.adaptive_gradient_threshold {
            self.adjust_adaptive(ratio, min_eig, saddle_order);
        } else {
            self.adjust_conventional(ratio);
        }
    }

    /// Image projector reflecting the `order` lowest non-zero modes.
    fn image_projector(&self, eigvals: &Col<f64>, eigvecs: &Mat<f64>, order: usize) -> Mat<f64> {
        let n = eigvals.nrows();
        let mut p = Mat::<f64>::identity(n, n);
        let factor = if self.neb_mode { 1.0 } else { 2.0 };
        let mut found = 0;
        for i in 0..n {
            if found >= order {
                break;
            }
            if eigvals[i].abs() > 1e-10 {
                for r in 0..n {
                    for c in 0..n {
                        p[(r, c)] -= factor * eigvecs[(r, i)] * eigvecs[(c, i)];
                    }
                }
                found += 1;
            }
        }
        if found < order {
            Mat::identity(n, n)
        } else {
            p
        }
    }

    /// Image projector reflecting the given modes.
    fn reflector(&self, eigvecs: &Mat<f64>, modes: &[usize]) -> Mat<f64> {
        let n = eigvecs.nrows();
        let factor = if self.neb_mode { 1.0 } else { 2.0 };
        let mut p = Mat::<f64>::identity(n, n);
        for &i in modes {
            for r in 0..n {
                for c in 0..n {
                    p[(r, c)] -= factor * eigvecs[(r, i)] * eigvecs[(c, i)];
                }
            }
        }
        p
    }

    /// [`StepGenerator::propose`] with the modes to reflect chosen by a mode tracker instead of
    /// by their position in the spectrum (`None`: the lowest `saddle_order` modes). The tracker
    /// sees the modes with non-zero eigenvalues only, so rigid-body modes are never followed.
    pub fn propose_following(
        &mut self,
        input: &StepInput<'_>,
        follower: Option<&mut ModeFollowing>,
    ) -> MoptResult<Col<f64>> {
        let g_norm = col_norm(input.gradient);
        let gradient = match input.rigid_body_basis {
            Some(d) => project_out_basis_vec(d, input.gradient),
            None => input.gradient.clone(),
        };
        let mut h = match input.bias_hessian {
            Some(b) => input.hessian + b,
            None => input.hessian.clone(),
        };
        if let Some(d) = input.rigid_body_basis {
            h = project_out_basis_mat(d, &h);
        }
        symmetrize(&mut h);
        let n = h.nrows();
        let (eigvals, eigvecs) = match symmetric_eigen(&h) {
            Ok(e) if e.0.iter().all(|v| v.is_finite()) => e,
            failed => {
                self.notes.push(format!(
                    "RS-I-RFO: the eigenvalues of the Hessian could not be had ({}); the unit matrix is used for this step (a steepest-descent step within the trust radius).",
                    eigen_failure(&failed)
                ));
                (Col::from_fn(n, |_| 1.0), Mat::identity(n, n))
            }
        };
        let targets: Option<Vec<usize>> = match follower {
            Some(f) if input.saddle_order > 0 => {
                let live: Vec<usize> = (0..n).filter(|&k| eigvals[k].abs() > 1e-10).collect();
                let sub = Mat::from_fn(n, live.len(), |r, c| eigvecs[(r, live[c])]);
                // The followed modes are compared in the optimizer's coordinates: a null-space
                // basis changes from step to step, so its coefficients do not compare.
                let (sub, along) = match input.basis {
                    Some(z) => (z * &sub, z * &gradient),
                    None => (sub, gradient.clone()),
                };
                let picked = if f.is_initialized() {
                    f.matched_indices(&sub, Some(&along))?
                } else {
                    let found = f.set_references(&sub);
                    let wanted = f.settings().target_index;
                    if found.first().is_some_and(|&first| first != wanted) {
                        self.notes.push(format!(
                            "Warning: there is no mode {wanted} to follow among the {} modes (counted \
                             from 0): the lowest one is followed instead.",
                            live.len()
                        ));
                    }
                    found
                };
                Some(picked.into_iter().map(|c| live[c]).collect())
            }
            _ => None,
        };

        self.debug.clear();
        if let Some(prev) = self.prev_energy {
            let actual = input.energy.value() - prev;
            Self::push_bounded(&mut self.actual, actual);
            if let Some(&pred) = self.predicted.back() {
                // Curvature of the followed mode, or the lowest one.
                let first = targets.as_ref().and_then(|t| t.first().copied());
                let min_eig = match first {
                    Some(t) => eigvals[t],
                    None if n > 0 => eigvals[0],
                    None => 0.0,
                };
                self.adjust_trust_radius(actual, pred, min_eig, g_norm, input.saddle_order);
            }
        }

        let p = match &targets {
            Some(t) => self.reflector(&eigvecs, t),
            None => self.image_projector(&eigvals, &eigvecs, input.saddle_order),
        };
        let mut h_star = &p * &h;
        symmetrize(&mut h_star);
        let g_star = &p * &gradient;
        let (ev_star, vec_star) = match symmetric_eigen(&h_star) {
            Ok(e) if e.0.iter().all(|v| v.is_finite()) => e,
            failed => {
                self.notes.push(format!(
                    "RS-I-RFO: the eigenvalues of the image Hessian could not be had ({}); the unit matrix is used for this step.",
                    eigen_failure(&failed)
                ));
                (Col::from_fn(n, |_| 1.0), Mat::identity(n, n))
            }
        };
        let keep: Vec<usize> = (0..n)
            .filter(|&k| ev_star[k].abs() >= self.small_eigval)
            .collect();
        let lam: Vec<f64> = keep.iter().map(|&k| ev_star[k]).collect();
        let gt: Vec<f64> = keep
            .iter()
            .map(|&k| (0..n).map(|r| vec_star[(r, k)] * g_star[r]).sum())
            .collect();
        // MultiOptPy's messages of this step, then what became of the trust radius.
        let rule = "=".repeat(50);
        let radius_notes = std::mem::replace(
            &mut self.debug,
            vec![
                rule.clone(),
                format!("RS-I-RFO Iteration {}", self.count),
                rule,
                format!("Gradient norm: {g_norm:.6}"),
            ],
        );
        self.debug.extend(radius_notes);
        self.count += 1;
        let sizes: Vec<f64> = eigvals
            .iter()
            .map(|v| v.abs())
            .filter(|v| *v > 1e-10)
            .collect();
        let largest = sizes.iter().copied().fold(0.0, f64::max);
        let smallest = sizes.iter().copied().fold(f64::INFINITY, f64::min);
        self.debug.push(if sizes.is_empty() {
            "Condition number of Hessian: N/A, Ill-conditioned: True".to_string()
        } else {
            let condition = largest / smallest;
            format!(
                "Condition number of Hessian: {condition:.2}, Ill-conditioned: {}",
                if condition > ILL_CONDITIONED {
                    "True"
                } else {
                    "False"
                }
            )
        });
        self.debug.push(format!(
            "Found {} negative eigenvalues (target for saddle order: {})",
            eigvals.iter().filter(|v| **v < -1e-10).count(),
            input.saddle_order
        ));
        let free_step = solve_rfo(&lam, &gt, 1.0).0;
        let free = col_norm(&free_step);
        self.debug.push(format!(
            "Initial step with alpha=1.000000 has norm={free:.6}"
        ));
        if free > self.radius {
            self.debug.push(
                "Initial step exceeds trust radius, optimizing alpha to match radius..."
                    .to_string(),
            );
        }
        let to_full = |t: &Col<f64>| -> Col<f64> {
            let mut step: Col<f64> = Col::zeros(n);
            for (j, &k) in keep.iter().enumerate() {
                for r in 0..n {
                    step[r] += vec_star[(r, k)] * t[j];
                }
            }
            step
        };
        let metric = self.trust.metric;
        let cartesian = input.cartesian_coordinates;
        let step_t =
            if metric == StepMetric::Norm || !cartesian || !input.coordinates().is_multiple_of(3) {
                rs_step(&lam, &gt, self.radius, &self.rfo)
            } else {
                // The restricted step on the sphere whose step moves no atom farther than the
                // radius: the largest atomic displacement grows with the radius of the sphere, so
                // the radius is corrected by the ratio until the displacement is on the bound.
                let target = self.radius;
                if metric.size(&input.in_coordinates(&to_full(&free_step)), cartesian) <= target {
                    free_step
                } else {
                    let mut r = target;
                    let mut t = rs_step(&lam, &gt, r, &self.rfo);
                    for _ in 0..ATOM_STEP_SEARCH {
                        let m = metric.size(&input.in_coordinates(&to_full(&t)), cartesian);
                        if m <= 0.0 || (m - target).abs() <= 1e-3 * target {
                            break;
                        }
                        r = (r * target / m).min(free);
                        t = rs_step(&lam, &gt, r, &self.rfo);
                    }
                    t
                }
            };
        let mut step = to_full(&step_t);
        self.last_metric = metric.size(&input.in_coordinates(&step), cartesian);
        if !step.iter().all(|v| v.is_finite()) {
            self.notes.push(
                "RS-I-RFO: the step was not finite; a steepest-descent step within the trust radius is taken instead."
                    .to_string(),
            );
            step = -&gradient;
            let sn = col_norm(&step);
            if sn > self.radius {
                step *= self.radius / sn;
            }
        }

        let predicted = col_dot(&gradient, &step) + 0.5 * col_dot(&step, &(&h * &step));
        self.debug
            .push(format!("Final norm(step)={:.6}", col_norm(&step)));
        self.debug
            .push(format!("Predicted energy change: {predicted:.6}"));
        Self::push_bounded(&mut self.predicted, predicted);
        self.prev_energy = Some(input.energy.value());
        Ok(step)
    }
}

impl Default for Rsirfo {
    fn default() -> Self {
        Self::new(RsirfoTrust::for_saddle_order(0, None, None))
    }
}

/// Why an eigendecomposition is not used: its error, or that its values are not finite.
fn eigen_failure(result: &MoptResult<(Col<f64>, Mat<f64>)>) -> String {
    match result {
        Err(e) => e.to_string(),
        Ok(_) => "they are not finite".to_string(),
    }
}

impl StepGenerator for Rsirfo {
    fn name(&self) -> &str {
        "rsirfo"
    }

    fn uses_hessian(&self) -> bool {
        true
    }

    fn null_space(&self) -> NullSpaceStep {
        // The molecular frames of the `_block` methods are followed only without constraints
        // (`GeometryOptimizer::molecules_here`), where the null space does not enter.
        NullSpaceStep::Reduced
    }

    fn propose(&mut self, input: &StepInput<'_>) -> MoptResult<Col<f64>> {
        self.propose_following(input, None)
    }

    fn take_debug_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.debug)
    }

    fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notes)
    }

    fn gives_steps_back(&self) -> bool {
        self.reject
    }

    fn step_taken_back(&mut self, fraction: f64) {
        let before = self.after_step_back.unwrap_or(self.radius);
        self.after_step_back = Some(0.5 * before);
        // Below the lower bound of the rule where need be: the model was wrong at that length.
        self.radius = (fraction * self.last_metric.min(self.radius)).max(LEAST_AFTER_STEP_BACK);
        // The step is not rated: the next proposal is at the point before it.
        self.predicted.pop_back();
        self.prev_energy = None;
    }

    fn follows_molecules(&self) -> bool {
        self.molecular_frames
    }

    fn reset(&mut self) {
        *self = Self::new(self.trust)
            .with_lowest_mode_refinement(self.refinement)
            .with_steps(self.reject, self.molecular_frames);
    }

    fn lowest_mode_refinement(&self) -> Option<LowestModeSettings> {
        self.refinement
    }

    fn controls_step_length(&self) -> bool {
        self.trust.rule == TrustRule::Sella
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input<'a>(x: &'a Col<f64>, g: &'a Col<f64>, h: &'a Mat<f64>, order: usize) -> StepInput<'a> {
        StepInput {
            iteration: 0,
            cartesian: x,
            energy: crate::domain::Quantity::zero(),
            gradient: g,
            raw_gradient: g,
            previous: None,
            hessian: h,
            bias_hessian: None,
            rigid_body_basis: None,
            project_updates: true,
            saddle_order: order,
            system: None,
            cartesian_coordinates: true,
            frame: None,
            cartesian_gradient: None,
            basis: None,
        }
    }

    #[test]
    fn minimization_step_on_quadratic_is_newton_like() {
        let x = Col::zeros(2);
        let g = Col::from_fn(2, |i| [0.01, -0.02][i]);
        let h = Mat::from_fn(2, 2, |i, j| if i == j { [1.0, 2.0][i] } else { 0.0 });
        let mut opt = Rsirfo::default();
        let s = opt.propose(&input(&x, &g, &h, 0)).unwrap();
        assert!((s[0] + 0.01).abs() < 1e-3 && (s[1] - 0.01).abs() < 1e-3);
    }

    #[test]
    fn a_minimization_step_never_climbs_its_model() {
        // Random Hessians with up to two negative curvatures, gradients whose components span
        // many orders of magnitude, and trust radii from 0.05 to 0.5 Bohr: the step of a
        // minimization lowers its quadratic model.
        use crate::core_infra::rng::Rng;
        use crate::math::linalg::orthonormalize_columns;
        let mut rng = Rng::from_seed(7);
        let mut worst: Option<(f64, String)> = None;
        let mut longest: Option<(f64, String)> = None;
        let (mut rises, mut long) = (0, 0);
        for case in 0..1500 {
            let n = 3 + rng.gen_range_usize(22);
            let cols: Vec<Col<f64>> = (0..n)
                .map(|_| Col::from_fn(n, |_| rng.standard_normal()))
                .collect();
            let q = orthonormalize_columns(n, &cols, 1e-10);
            if q.ncols() < n {
                continue;
            }
            let negatives = rng.gen_range_usize(3);
            let eig: Vec<f64> = (0..n)
                .map(|k| {
                    let size = libm::pow(10.0, rng.uniform(-4.0, 0.3));
                    if k < negatives {
                        -size
                    } else {
                        size
                    }
                })
                .collect();
            let h = Mat::from_fn(n, n, |r, c| {
                (0..n).map(|k| q[(r, k)] * eig[k] * q[(c, k)]).sum()
            });
            let comps: Vec<f64> = (0..n)
                .map(|_| {
                    let sign = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
                    sign * libm::pow(10.0, rng.uniform(-9.0, -1.5))
                })
                .collect();
            let g = Col::from_fn(n, |r| (0..n).map(|k| q[(r, k)] * comps[k]).sum());
            let radius = [0.05, 0.1, 0.15625, 0.3125, 0.5][case % 5];
            let mut opt = Rsirfo::new(RsirfoTrust {
                initial: radius,
                ..RsirfoTrust::for_saddle_order(0, None, None)
            });
            let x = Col::zeros(n);
            let s = opt.propose(&input(&x, &g, &h, 0)).unwrap();
            let model = col_dot(&g, &s) + 0.5 * col_dot(&s, &(&h * &s));
            // The restricted step lands within the tolerance of its search on the radius.
            let over = col_norm(&s) / radius;
            if col_norm(&s) > radius + RfoParams::default().step_norm_tolerance + 1e-12 {
                long += 1;
                if longest.as_ref().is_none_or(|(w, _)| over > *w) {
                    longest = Some((
                        over,
                        format!("case {case}: n {n}, eig {eig:?}, g {comps:?}, radius {radius}"),
                    ));
                }
            }
            if model > 0.0 {
                rises += 1;
                if worst.as_ref().is_none_or(|(w, _)| model > *w) {
                    worst = Some((
                        model,
                        format!("case {case}: n {n}, eig {eig:?}, g {comps:?}, radius {radius}"),
                    ));
                }
            }
        }
        assert!(
            worst.is_none() && longest.is_none(),
            "{rises} step(s) climb the model, worst {worst:?}; {long} step(s) longer than the \
             radius, longest {longest:?}"
        );
    }

    #[test]
    fn sellas_rule_sets_the_radius_from_the_last_step() {
        for order in [0, 1] {
            let trust = RsirfoTrust::for_saddle_order(order, None, None).with_rule(
                TrustRule::Sella,
                None,
                order,
            );
            assert!(trust.max.is_infinite());
            let metric = if order == 0 {
                StepMetric::Norm
            } else {
                StepMetric::LargestAtom
            };
            assert_eq!(trust.metric, metric);
            let mut opt = Rsirfo::new(trust);
            let (_, rho_dec, sigma_inc, sigma_dec) = sella_factors(order);
            // A nearly exact prediction: 1.15 times the last step, if that is larger.
            opt.last_metric = 0.3;
            opt.radius = 0.2;
            opt.adjust_trust_radius(-1.0, -1.01, 0.1, 1.0, order);
            assert!((opt.radius - sigma_inc * 0.3).abs() < 1e-12);
            opt.last_metric = 0.1;
            opt.adjust_trust_radius(-1.0, -1.0, 0.1, 1.0, order);
            assert!(
                (opt.radius - sigma_inc * 0.3).abs() < 1e-12,
                "kept, not shrunk"
            );
            // A moderate one keeps the radius.
            opt.adjust_trust_radius(-0.5, -1.0, 0.1, 1.0, order);
            assert!((opt.radius - sigma_inc * 0.3).abs() < 1e-12);
            // A rise of the energy: a fraction of the last step.
            opt.last_metric = 0.25;
            opt.adjust_trust_radius(0.2, -1.0, 0.1, 1.0, order);
            assert!((opt.radius - sigma_dec * 0.25).abs() < 1e-12);
            // Far above the prediction counts as far off as well.
            opt.last_metric = 0.2;
            opt.adjust_trust_radius(-(rho_dec + 1.0), -1.0, 0.1, 1.0, order);
            assert!((opt.radius - sigma_dec * 0.2).abs() < 1e-12);
        }
        // The thresholds of the two kinds of search differ: a ratio of 0.1 shrinks the radius
        // of a saddle search, not that of a minimization.
        let mut min = Rsirfo::new(RsirfoTrust::for_saddle_order(0, None, None).with_rule(
            TrustRule::Sella,
            None,
            0,
        ));
        let mut ts = Rsirfo::new(RsirfoTrust::for_saddle_order(1, None, None).with_rule(
            TrustRule::Sella,
            None,
            1,
        ));
        for opt in [&mut min, &mut ts] {
            opt.radius = 0.3;
            opt.last_metric = 0.3;
        }
        min.adjust_trust_radius(-0.1, -1.0, 0.1, 1.0, 0);
        ts.adjust_trust_radius(-0.1, -1.0, 0.1, 1.0, 1);
        assert_eq!(min.radius, 0.3);
        assert!((ts.radius - 0.65 * 0.3).abs() < 1e-12);
        // A user maximum bounds the radius.
        let mut capped = Rsirfo::new(RsirfoTrust::for_saddle_order(0, Some(0.2), None).with_rule(
            TrustRule::Sella,
            Some(0.2),
            0,
        ));
        capped.last_metric = 0.2;
        capped.adjust_trust_radius(-1.0, -1.0, 0.1, 1.0, 0);
        assert_eq!(capped.radius, 0.2);
    }

    #[test]
    fn a_saddle_step_under_sellas_rule_moves_no_atom_beyond_the_radius() {
        // Three atoms; the transition mode moves the first one, the gradient is large on it.
        let n = 9;
        let h = Mat::from_fn(n, n, |i, j| {
            if i != j {
                0.0
            } else if i == 0 {
                -0.05
            } else {
                0.3 + 0.1 * i as f64
            }
        });
        let g = Col::from_fn(n, |i| {
            [0.02, 0.05, -0.04, 0.01, 0.02, 0.0, -0.01, 0.005, 0.0][i]
        });
        let x = Col::zeros(n);
        let trust =
            RsirfoTrust::for_saddle_order(1, None, None).with_rule(TrustRule::Sella, None, 1);
        let mut opt = Rsirfo::new(trust);
        let s = opt.propose(&input(&x, &g, &h, 1)).unwrap();
        let largest = largest_atom_step(&s);
        // On the bound within the tolerance of the restricted-step search (1e-3 Bohr).
        assert!(
            (largest - SELLA_INITIAL_ATOM_STEP).abs() < 2e-3,
            "{largest}"
        );
        // The whole step is longer than the bound on one atom.
        assert!(col_norm(&s) > largest);
        // Uphill along the transition mode.
        assert!(s[0] * g[0] > 0.0);
    }

    #[test]
    fn method_options_are_read_and_unknown_ones_refused() {
        let o = RsirfoOptions::from_method("rsirfo_block_bofill").unwrap();
        assert_eq!(o.trust, TrustRule::MultiOptPy);
        assert!(o.refinement.is_none());
        let o = RsirfoOptions::from_method("rsirfo_block_bofill:sella:davidson").unwrap();
        assert_eq!(o.trust, TrustRule::Sella);
        assert!(o.refinement.is_some());
        let o = RsirfoOptions::from_method("rsirfo_block_fsb:multioptpy").unwrap();
        assert_eq!(o.trust, TrustRule::MultiOptPy);
        assert!(o.reject && o.molecular_frames);
        let o = RsirfoOptions::from_method("rsirfo_block_fsb:noreject:fixedframe").unwrap();
        assert!(!o.reject && !o.molecular_frames);
        assert!(RsirfoOptions::from_method("rsirfo_block_fsb:fast").is_err());
        // The sizes of the block update are not options of the step.
        let o = RsirfoOptions::from_method("rsirfo_block_fsb:pairs2:window6:sella").unwrap();
        assert!(o.reject && o.trust == TrustRule::Sella);
    }

    #[test]
    fn a_step_taken_back_is_not_rated_and_bounds_the_next_one() {
        let x = Col::zeros(2);
        let g = Col::from_fn(2, |i| [0.5, 0.5][i]);
        let h = Mat::from_fn(2, 2, |i, j| if i == j { 0.1 } else { 0.0 });
        let mut opt = Rsirfo::new(RsirfoTrust::for_saddle_order(0, None, Some(0.1)));
        let first = opt.propose(&input(&x, &g, &h, 0)).unwrap();
        assert!((col_norm(&first) - 0.5).abs() < 1e-4);
        opt.step_taken_back(0.1);
        let radius = opt.trust_radius();
        assert!((radius - 0.05).abs() < 1e-4);
        let second = opt.propose(&input(&x, &g, &h, 0)).unwrap();
        // Below the lower bound of the rule, and not rated by the energy of the same point.
        assert!((opt.trust_radius() - radius).abs() < 1e-12);
        assert!((col_norm(&second) - radius).abs() < 1e-4);
        // A step that does as the model foresaw brings the radius back to half of what it was.
        let mut good = opt.clone();
        good.adjust_trust_radius(-0.1, -0.1, 0.1, 1.0, 0);
        assert!(
            good.trust_radius() >= 0.25 - 1e-9,
            "{}",
            good.trust_radius()
        );
        // A bad ratio does not, nor does it take the radius up to the bound.
        opt.adjust_trust_radius(0.1, -0.1, 0.1, 1.0, 0);
        assert!(opt.trust_radius() <= radius);
    }

    #[test]
    fn saddle_step_goes_uphill_along_negative_mode() {
        let x = Col::zeros(2);
        let g = Col::from_fn(2, |i| [0.02, 0.02][i]);
        let h = Mat::from_fn(2, 2, |i, j| if i == j { [-1.0, 1.0][i] } else { 0.0 });
        let mut opt = Rsirfo::new(RsirfoTrust::for_saddle_order(1, None, None));
        let s = opt.propose(&input(&x, &g, &h, 1)).unwrap();
        // Along mode 0 (negative curvature) the step follows +g (uphill); along mode 1, -g.
        assert!(s[0] > 0.0 && s[1] < 0.0);
        assert!(col_norm(&s) <= 0.1 + 1e-9);
    }
}
