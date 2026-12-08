//! The refinement of the lowest modes in saddle-point searches (`rsirfo_<updater>:davidson`,
//! after Sella): the gradients at displaced structures are asked for through the optimizer's
//! ask/tell interface, they do not count as iterations, the Hessian that follows has the
//! curvature they found, and the search converges.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use faer::Mat;
use mopt_rs::domain::{MolecularSystem, SpinCharge};
use mopt_rs::io::xyz::parse_xyz_str;
use mopt_rs::math::linalg::symmetric_eigen;
use mopt_rs::math::projection::{build_tr_rot_basis, project_out_basis_mat};
use mopt_rs::opt::convergence::ConvergenceCriteria;
use mopt_rs::opt::state_machine::{GeometryOptimizer, IterationReport, OptimizerSettings};
use mopt_rs::pes::native::LennardJones;
use mopt_rs::workflow::{run_optimization, Observer};

/// Three argon atoms bent a little from the line: the line is a first-order saddle point of the
/// Lennard-Jones surface (the bend lowers the energy).
fn ar3_bent() -> MolecularSystem {
    parse_xyz_str(
        "3\n\nAr 0.0 0.0 0.0\nAr 3.8 0.35 0.0\nAr 7.6 0.05 0.1\n",
        SpinCharge::default(),
        None,
    )
    .unwrap()
}

#[derive(Default)]
struct Watch {
    reports: usize,
    products: usize,
    refined: usize,
    last_iteration: usize,
    /// Lowest curvature (rigid motions taken out) of the Hessian kept after a refinement.
    refined_lowest: Vec<f64>,
}

impl Observer for Watch {
    fn on_iteration(&mut self, _: &IterationReport) -> mopt_rs::error::MoptResult<()> {
        Ok(())
    }

    fn on_iteration_with_hessian(
        &mut self,
        r: &IterationReport,
        update: Option<(&str, &Mat<f64>)>,
    ) -> mopt_rs::error::MoptResult<()> {
        self.reports += 1;
        self.last_iteration = r.iteration;
        self.products += r
            .notes
            .iter()
            .filter(|n| n.starts_with("Lowest-mode refinement: gradient"))
            .count();
        if let Some((line, h)) = update {
            if line.contains("lowest modes refined") {
                self.refined += 1;
                let d = build_tr_rot_basis(&r.system, false);
                let (values, _) = symmetric_eigen(&project_out_basis_mat(&d, h)).unwrap();
                let lowest = values
                    .iter()
                    .copied()
                    .filter(|v| v.abs() > 1e-8)
                    .fold(f64::INFINITY, f64::min);
                self.refined_lowest.push(lowest);
            }
        }
        Ok(())
    }
}

fn search(method: &str) -> (Watch, mopt_rs::workflow::Outcome) {
    let settings = OptimizerSettings {
        methods: vec![method.to_string()],
        saddle_order: 1,
        max_iterations: 200,
        criteria: ConvergenceCriteria::TIGHT,
        dissociation_distance: None,
        ..OptimizerSettings::default()
    };
    let mut opt = GeometryOptimizer::new(settings, ar3_bent()).unwrap();
    let mut watch = Watch::default();
    let outcome = run_optimization(&mut opt, &LennardJones, &mut [&mut watch]).unwrap();
    (watch, outcome)
}

#[test]
fn the_first_iteration_refines_the_lowest_mode_and_the_search_converges() {
    let (w, outcome) = search("rsirfo_block_bofill:davidson");
    assert!(
        matches!(
            outcome.termination,
            Some(mopt_rs::opt::state_machine::Termination::Converged)
        ),
        "{:?}",
        outcome.termination
    );
    // The start has the unit matrix for its Hessian: the refinement at the first iteration
    // finds the negative curvature of the bend, which the unit matrix does not have.
    assert!(
        w.refined >= 1 && w.products >= 1,
        "{} refinements, {} products",
        w.refined,
        w.products
    );
    assert!(w.refined_lowest[0] < 0.0, "{:?}", w.refined_lowest);
    // The products are reports at the same iteration; the iterations count the steps only.
    assert_eq!(w.reports, outcome.iterations + w.products);
    assert_eq!(w.last_iteration + 1, outcome.iterations);
}

#[test]
fn without_the_option_nothing_is_refined() {
    let (w, _) = search("rsirfo_block_bofill");
    assert_eq!((w.refined, w.products), (0, 0));
}
