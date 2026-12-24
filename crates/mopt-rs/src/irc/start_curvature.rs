//! The transition vector from gradients where the exact Hessian of the start is not there.
//!
//! An IRC leaves the transition state along the mode of negative curvature of its
//! mass-weighted Hessian. Where that Hessian is not exact (a model or an estimate of it, one
//! handed in from another calculation, one whose SCF did not converge, or none), its lowest
//! eigenvector can be the wrong direction. The lowest mode alone needs a few gradients, not a
//! Hessian: the products `H v = (g(q + h v) - g(q - h v)) / 2 h` along the directions of a small
//! subspace that a preconditioned (Jacobi-Davidson) correction extends, until the residual of
//! the lowest pair is small ([`crate::opt::lowest_mode`]). The products replace the curvature of
//! the approximate Hessian within that subspace; a mode of it that is still negative without
//! having been measured is measured too, so that the number of imaginary modes counts measured
//! curvatures only. The path then starts as from an exact Hessian; its integrator updates the
//! corrected matrix along the path.
//!
//! The subspace works in the mass-weighted coordinates of the path, without the rigid-body
//! motion and the directions across the constraints.
//!
//! References: E. R. Davidson, J. Comput. Phys. 1975, 17, 87 (iterative lowest eigenpairs);
//! E. D. Hermes, K. Sargsyan, H. N. Najm, J. Zador, J. Chem. Theory Comput. 2019, 15, 6536
//! (from gradient differences, for saddle points).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use super::space::IrcSpace;
use super::types::PointValue;
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::symmetric_eigen;
use crate::opt::lowest_mode::{LowestModeSearch, LowestModeSettings};

/// Cartesian length (Bohr) of the displacements of the central differences.
const DISPLACEMENT: f64 = 5e-3;
/// Most directions that are measured (two gradients each).
const MOST_DIRECTIONS: usize = 30;
/// Relative residual at which the lowest mode counts as found.
const RESIDUAL: f64 = 0.05;
/// Share of a mode of the approximate Hessian that must lie in the measured directions for its
/// curvature to count as measured.
const MEASURED: f64 = 0.9;
/// The model Hessian that directs the search where there is no Hessian at all.
pub const MODEL: &str = "fischerd3";

/// Why the Hessian of a start is not taken as it is.
#[derive(Debug, Clone)]
pub(crate) struct Doubt {
    pub reason: String,
    /// It is a Hessian of this or a similar surface: its own lowest mode is measured first, and
    /// where the measurement agrees it is taken as it is. Otherwise (a model) the search starts
    /// from all of its modes: one that starts from a single mode of a symmetric structure finds
    /// the lowest mode of that symmetry only.
    pub near: bool,
}

/// How the transition vector was found from gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct StartCurvature {
    /// Why the Hessian of the start was not taken as it is.
    pub reason: String,
    /// Gradients at displaced structures.
    pub gradients: usize,
    /// The lowest measured curvature (mass-weighted, Hartree / (amu Bohr^2)).
    pub lowest: f64,
    /// Norm of its residual `H v - lambda v`.
    pub residual: f64,
    /// Whether the residual is within the tolerance (5 % of the curvature), and every negative
    /// curvature was measured.
    pub converged: bool,
}

/// The measurement of the lowest curvature at the start: ask/tell, one gradient at a time.
pub(crate) struct Refinement {
    doubt: Doubt,
    /// The surface at the start, with the approximate Hessian.
    value: PointValue,
    /// The mass-weighted, projected approximate Hessian of the surface that is followed.
    total: Mat<f64>,
    search: LowestModeSearch,
    threshold: f64,
    x: Col<f64>,
    direction: Col<f64>,
    /// Mass-weighted length of the displacement along `direction`.
    length: f64,
    /// The point to evaluate next, and the gradient at the first of the two.
    point: Col<f64>,
    ahead: Option<Col<f64>>,
    gradients: usize,
    /// All modes of a near Hessian were searched as well, since its lowest one is not negative.
    widened: bool,
}

/// The Hessian that directs the search where the surface gave none: of the model [`MODEL`] for
/// a structure, the unit matrix for plain variables.
pub(crate) fn model_hessian(
    space: &IrcSpace,
    x: &Col<f64>,
    gradient: &Col<f64>,
) -> MoptResult<Mat<f64>> {
    match space.atoms() {
        Some(atoms) if atoms.dof() == x.nrows() => {
            let sys = atoms.with_flat_coords_bohr(x)?;
            crate::model_hessian::resolve(MODEL)?.hessian(&sys, gradient)
        }
        _ => Ok(Mat::identity(x.nrows(), x.nrows())),
    }
}

/// An orthonormal basis of the directions that carry no motion of the path at `x`.
fn excluded(space: &IrcSpace, x: &Col<f64>) -> MoptResult<Option<Mat<f64>>> {
    let n = space.dimension();
    // The projector onto the internal motion: the projected unit matrix.
    let mut kept = space.project_hessian(&Mat::identity(n, n), x)?;
    if let Some(c) = space.constraints() {
        let q = c.normals(x)?;
        let p = Mat::<f64>::identity(n, n) - &q * q.transpose();
        kept = &p * &kept * &p;
    }
    let (values, vectors) = symmetric_eigen(&kept)?;
    let none: Vec<usize> = (0..n).filter(|&k| values[k] < 0.5).collect();
    Ok((!none.is_empty()).then(|| Mat::from_fn(n, none.len(), |i, j| vectors[(i, none[j])])))
}

impl Refinement {
    /// Start from the surface `value` at `x` with an approximate Hessian. `None`: there is no
    /// direction to measure.
    pub fn new(
        space: &IrcSpace,
        x: &Col<f64>,
        value: PointValue,
        doubt: Doubt,
        threshold: f64,
    ) -> MoptResult<Option<Self>> {
        let raw = value.hessian.as_ref().ok_or_else(|| {
            MoptError::calc("IRC: the starting structure has no Hessian to correct")
        })?;
        let total = match &value.bias_hessian {
            Some(b) => space.prepared_hessian(&(raw + b), x)?,
            None => space.prepared_hessian(raw, x)?,
        };
        let excluded = excluded(space, x)?;
        let free = space.dimension() - excluded.as_ref().map_or(0, Mat::ncols);
        let settings = LowestModeSettings {
            gamma: RESIDUAL,
            max_products: MOST_DIRECTIONS.min(free),
            all_modes: !doubt.near,
            ..LowestModeSettings::default()
        };
        let search = LowestModeSearch::new(settings, 1, &total, excluded)?;
        let fallback = Col::from_fn(space.dimension(), |i| 1.0 + 0.1 * (i % 7) as f64);
        let Some(direction) = search.first_direction(&fallback) else {
            return Ok(None);
        };
        let mut out = Self {
            doubt,
            value,
            total,
            search,
            threshold,
            x: x.clone(),
            direction: Col::zeros(0),
            length: 0.0,
            point: Col::zeros(0),
            ahead: None,
            gradients: 0,
            widened: false,
        };
        out.aim(space, direction);
        Ok(Some(out))
    }

    /// The point whose gradient is wanted.
    pub fn point(&self) -> &Col<f64> {
        &self.point
    }

    fn aim(&mut self, space: &IrcSpace, direction: Col<f64>) {
        let moved = space.from_mw(&direction);
        self.length = DISPLACEMENT / super::types::norm(&moved).max(1e-12);
        self.point = space.displaced(&self.x, &(&direction * self.length));
        self.direction = direction;
        self.ahead = None;
    }

    /// The surface at the point: `None` while more are wanted, then the start with the measured
    /// curvatures in its Hessian.
    pub fn tell(
        &mut self,
        space: &IrcSpace,
        value: &PointValue,
    ) -> MoptResult<Option<(PointValue, StartCurvature)>> {
        if value.gradient.nrows() != self.x.nrows() || value.gradient.iter().any(|g| !g.is_finite())
        {
            return Err(MoptError::calc(
                "IRC: the gradient of a structure displaced from the start is not finite or of \
                 another size",
            ));
        }
        self.gradients += 1;
        let g = space.gradient_to_mw(&value.gradient);
        let Some(ahead) = self.ahead.take() else {
            self.ahead = Some(g);
            self.point = space.displaced(&self.x, &(&self.direction * (-self.length)));
            return Ok(None);
        };
        let product = (ahead - g) * (0.5 / self.length);
        self.search.push(self.direction.clone(), product);
        let mut corrected = self.total.clone();
        self.search.update(&mut corrected);
        if let Some(next) = self.search.next_direction()? {
            self.aim(space, next);
            return Ok(None);
        }
        // The lowest mode of the given Hessian is not negative on the surface: the search goes on
        // from all of its modes, in case it has its lowest one wrong.
        let lowest = self.search.ritz()?.values.first().copied().unwrap_or(0.0);
        if self.doubt.near && !self.widened && lowest >= -self.threshold {
            self.widened = true;
            if self.search.len() < MOST_DIRECTIONS {
                if let Some(next) = self.search.soft_combination() {
                    self.aim(space, next);
                    return Ok(None);
                }
            }
        }
        // Negative curvatures of the corrected matrix that were not measured.
        let (values, vectors) = symmetric_eigen(&corrected)?;
        let stray = (0..values.nrows())
            .filter(|&k| values[k] < -self.threshold)
            .map(|k| vectors.col(k).to_owned())
            .find(|v| self.search.share(v) < MEASURED);
        if let Some(v) = &stray {
            if self.search.len() < MOST_DIRECTIONS {
                if let Some(next) = self.search.orthonormal(v) {
                    self.aim(space, next);
                    return Ok(None);
                }
            }
        }
        let ritz = self.search.ritz()?;
        let curvature = StartCurvature {
            reason: self.doubt.reason.clone(),
            gradients: self.gradients,
            lowest: ritz.values.first().copied().unwrap_or(0.0),
            residual: ritz.residuals.first().copied().unwrap_or(0.0),
            converged: self.search.converged(&ritz) && stray.is_none(),
        };
        if self.doubt.near && self.search.len() == 1 && curvature.converged {
            // Its lowest mode is that of the surface.
            return Ok(Some((self.value.clone(), curvature)));
        }
        let change = space.hessian_from_mw(&(&corrected - &self.total));
        let mut start = self.value.clone();
        start.hessian = start.hessian.map(|h| h + change);
        Ok(Some((start, curvature)))
    }
}
