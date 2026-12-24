//! Mode kill within the seam of two states: a search for a crossing point (`-mf opt_mesx`,
//! `-mf opt_meci`, the crossing searches of the mapper) can converge to a saddle point on the
//! seam, by symmetry or because no Hessian in use showed the curvature. The analysis within the
//! seam ([`crate::vib::seam_analysis`]) counts its imaginary modes there, and the structure is
//! moved along those beyond the order asked for, by the length of
//! [`crate::opt::mode_kill::ModeKillSettings::displacement`] each, to the side on which the
//! mean energy of the two states descends. The modes are orthogonal to the branching plane, so
//! the displaced structure is on the seam to first order; the search goes on from it with an
//! exact Hessian. The saddle point is kept beside the point the search ends at.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::path::PathBuf;

use faer::{Col, Mat};

use crate::core_infra::log::Logger;
use crate::domain::MolecularSystem;
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::col_norm;
use crate::opt::mode_kill::{downhill_step, ModeKillSettings, IMAGINARY_CURVATURE};
use crate::opt::state_machine::{GeometryOptimizer, IterationReport};
use crate::pes::calculator::Calculator;
use crate::vib::{seam_analysis, SeamAnalysis, SecondDirection};
use crate::workflow::mapper::LOWER_ON_THE_SEAM;
use crate::workflow::CalculatorSet;

/// The vibrations within the seam at the end `end` of the crossing search `opt` (its surface of
/// two states), as `freqmain` analyses a crossing: the Hessians of both states and, for a
/// conical intersection, the second direction of the branching plane from the gradients at
/// displaced structures ([`crate::cli::freqmain::probed_plane`]; from the Hessians where that
/// gives none; none where the two states cross without a cone, and where the search went on
/// without one). With the mean gradient of the two states (Hartree/Bohr).
pub fn seam_modes(
    calc: &dyn Calculator,
    opt: &GeometryOptimizer,
    end: &MolecularSystem,
) -> MoptResult<(SeamAnalysis, Col<f64>)> {
    let tasks = opt.hessian_tasks(end)?;
    let results = CalculatorSet::single(calc).evaluate(&tasks)?;
    let crossing = opt
        .crossing(end, results)?
        .ok_or_else(|| MoptError::calc("the surface is not a crossing of two states"))?;
    // The rigid-body motions are projected as the search projected them.
    let rigid = calc.is_rigid_body_invariant();
    let probed = crate::cli::freqmain::probed_plane(opt, calc, end, &crossing, rigid)?;
    let states = &crossing.states;
    let hessians = states
        .hessians
        .as_ref()
        .ok_or_else(|| MoptError::calc("the states of the crossing came without Hessians"))?;
    let (plane, second) = match &probed {
        Some(plane) => (&plane[..], SecondDirection::Given),
        None => (&crossing.plane[..], SecondDirection::FromHessians),
    };
    let seam = seam_analysis(
        end,
        [states.energies[0], states.energies[1]],
        [&states.gradients[0], &states.gradients[1]],
        [&hessians[0], &hessians[1]],
        plane,
        second,
        rigid,
    )?;
    let mean = Col::from_fn(end.dof(), |i| {
        0.5 * (states.gradients[0][i] + states.gradients[1][i])
    });
    Ok((seam, mean))
}

/// `end` moved by `displacement` (Bohr) along every imaginary mode within the seam beyond the
/// `order` lowest, to the side on which the mean gradient `mean` descends, with the wavenumbers
/// of the modes that are left (cm^-1, negative); `None` where there is none to leave.
pub fn off_the_saddle(
    seam: &SeamAnalysis,
    mean: &Col<f64>,
    end: &MolecularSystem,
    order: usize,
    displacement: f64,
) -> MoptResult<Option<(MolecularSystem, Vec<f64>)>> {
    let modes = &seam.modes;
    let mut imaginary: Vec<usize> = (0..modes.curvatures.len())
        .filter(|&k| modes.curvatures[k] < -IMAGINARY_CURVATURE)
        .collect();
    imaginary.sort_by(|&a, &b| modes.curvatures[a].total_cmp(&modes.curvatures[b]));
    let left = imaginary.split_off(order.min(imaginary.len()));
    if left.is_empty() {
        return Ok(None);
    }
    let units: Vec<Col<f64>> = left
        .iter()
        .map(|&k| {
            let d = &modes.displacements[k];
            let norm = col_norm(d).max(1e-300);
            Col::from_fn(d.nrows(), |i| d[i] / norm)
        })
        .collect();
    let directions = Mat::from_fn(end.dof(), units.len(), |i, c| units[c][i]);
    let columns: Vec<usize> = (0..units.len()).collect();
    let step = downhill_step(&directions, &columns, mean, displacement);
    let moved = end.with_flat_coords_bohr(&(&end.coords_flat_bohr() + &step))?;
    Ok(Some((
        moved,
        left.iter().map(|&k| modes.wavenumbers[k]).collect(),
    )))
}

/// Wavenumbers for a log.
pub fn wavenumbers_text(left: &[f64]) -> String {
    left.iter()
        .map(|w| format!("{w:.1}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The mode kill within the seam of one `optmain` run on the gradient projection of two states
/// (`-modekill`): it looks at every converged structure.
pub struct SeamKill<'a> {
    /// The calculator of the run.
    pub calc: &'a dyn Calculator,
    /// Its settings.
    pub settings: ModeKillSettings,
    /// The order asked for within the seam (`-order`).
    pub order: usize,
    /// Where the saddle points are written.
    pub directory: PathBuf,
    /// The log of the run.
    pub log: Logger,
    /// The energies of the saddle points left so far (Hartree).
    pub left: Vec<f64>,
}

impl SeamKill<'_> {
    /// The structure of `report`, where `opt` converged: send the search on if it is a saddle
    /// point on the seam of an order above the one asked for (`true`: it goes on).
    pub fn look(
        &mut self,
        opt: &mut GeometryOptimizer,
        report: &IterationReport,
    ) -> MoptResult<bool> {
        let end = &report.system;
        let energy = report.energy.value();
        let (seam, mean) = match seam_modes(self.calc, opt, end) {
            Ok(found) => found,
            Err(e) if e.is_interrupted() => return Err(e),
            Err(e) => {
                self.log.warn(&format!(
                    "Mode kill within the seam: the converged structure was not checked ({e})."
                ));
                return Ok(false);
            }
        };
        if seam.gap.abs() > crate::cli::mapper_settings::DEFAULT_CROSSING_GAP {
            self.log.warn(&format!(
                "Mode kill within the seam: the two states are {:.3e} Hartree apart at the \
                 converged structure, which is no crossing point; it is not checked.",
                seam.gap.abs()
            ));
            return Ok(false);
        }
        let imaginary = seam.modes.imaginary_modes();
        let Some((moved, left)) =
            off_the_saddle(&seam, &mean, end, self.order, self.settings.displacement)?
        else {
            self.log.info(&format!(
                "Mode kill within the seam: the converged structure has {imaginary} imaginary \
                 mode(s) within the seam (order {} was asked for).",
                self.order
            ));
            return Ok(false);
        };
        let found = format!(
            "Mode kill within the seam: the converged structure (E = {energy:.10} Hartree) has \
             {imaginary} imaginary mode(s) within the seam, order {} was asked for",
            self.order
        );
        if let Some(before) = self.left.last() {
            if energy > before - LOWER_ON_THE_SEAM {
                self.log.warn(&format!(
                    "{found}; it is not lower than the saddle point the search left, and the \
                     search ends at it."
                ));
                return Ok(false);
            }
        }
        if self.left.len() >= self.settings.max_rounds {
            self.log.warn(&format!(
                "{found}; the search ends at it after {} displacements.",
                self.left.len()
            ));
            return Ok(false);
        }
        if !opt.go_on_from(moved)? {
            self.log.warn(&format!(
                "{found}; no iteration is left to go on from it (-ns)."
            ));
            return Ok(false);
        }
        self.left.push(energy);
        let file = format!("seam_saddle_{}.xyz", self.left.len());
        crate::io::xyz::write_xyz_file(self.directory.join(&file), end, Some(report.energy))?;
        self.log.info(&format!(
            "{found}; it is written to {file}, and the search leaves it along {} mode(s) ({} \
             cm^-1) and goes on.",
            left.len(),
            wavenumbers_text(&left)
        ));
        Ok(true)
    }
}
