//! Steps that are taken back, and structures of several molecules followed in their own frames
//! (new in 2.2.1).
//!
//! This file is part of mopt-rs.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use faer::Col;
use mopt_rs::domain::{
    positions, Bohr, Element, EvalOutput, EvalRequest, Hartree, MolecularSystem, Quantity,
    SpinCharge,
};
use mopt_rs::error::MoptResult;
use mopt_rs::opt::convergence::ConvergenceCriteria;
use mopt_rs::opt::state_machine::{
    GeometryOptimizer, IterationReport, OptimizerSettings, Termination,
};
use mopt_rs::pes::native::muller_brown::MB_SADDLES;
use mopt_rs::pes::native::MullerBrown;
use mopt_rs::pes::Calculator;
use mopt_rs::workflow::{run_optimization, Observer};

/// Diatomic molecules (atoms `2k` and `2k + 1`, Morse bonds) with charges on their atoms, which
/// turn each other.
struct Diatomics;

impl Diatomics {
    /// Energy and derivative of a pair at the distance `r`.
    fn pair(i: usize, j: usize, r: f64) -> (f64, f64) {
        if i / 2 == j / 2 {
            let (d, a, r0) = (0.17, 1.03, 1.4);
            let u = 1.0 - libm::exp(-a * (r - r0));
            (d * (u * u - 1.0), 2.0 * d * a * u * (1.0 - u))
        } else {
            let sign = if (i + j).is_multiple_of(2) { 1.0 } else { -1.0 };
            let (q, c) = (0.02 * sign, 300.0);
            (q / r + c / r.powi(12), -q / (r * r) - 12.0 * c / r.powi(13))
        }
    }
}

impl Calculator for Diatomics {
    fn name(&self) -> &str {
        "diatomics"
    }

    fn evaluate(&self, sys: &MolecularSystem, _: &EvalRequest) -> MoptResult<EvalOutput> {
        let x = sys.coords_flat_bohr();
        let n = sys.n_atoms();
        let mut energy = 0.0;
        let mut g = Col::zeros(3 * n);
        for i in 0..n {
            for j in i + 1..n {
                let d: [f64; 3] = std::array::from_fn(|c| x[3 * i + c] - x[3 * j + c]);
                let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                let (e, de) = Self::pair(i, j, r);
                energy += e;
                for c in 0..3 {
                    g[3 * i + c] += de * d[c] / r;
                    g[3 * j + c] -= de * d[c] / r;
                }
            }
        }
        Ok(EvalOutput::energy_gradient(
            Quantity::<Hartree>::new(energy),
            g,
        ))
    }
}

fn molecules(seed: u64) -> MolecularSystem {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 33) as f64) / f64::from(1u32 << 31) - 0.5
    };
    let mut rows = Vec::new();
    for k in 0..3 {
        let centre = [6.0 * (k as f64), 1.5 * next(), 1.5 * next()];
        let mut u = [next(), next(), next()];
        let len = u.iter().map(|v| v * v).sum::<f64>().sqrt();
        let half = 0.7 + 0.2 * next();
        for v in &mut u {
            *v *= half / len;
        }
        rows.push([centre[0] - u[0], centre[1] - u[1], centre[2] - u[2]]);
        rows.push([centre[0] + u[0], centre[1] + u[1], centre[2] + u[2]]);
    }
    MolecularSystem::new(
        vec![Element::H; 6],
        &positions::<Bohr>(&rows),
        SpinCharge::default(),
        None,
    )
    .unwrap()
}

/// The reports of a run.
#[derive(Default)]
struct Reports(Vec<IterationReport>);

impl Observer for Reports {
    fn on_iteration(&mut self, r: &IterationReport) -> MoptResult<()> {
        self.0.push(r.clone());
        Ok(())
    }
}

impl Reports {
    fn largest_rise(&self) -> f64 {
        self.0
            .windows(2)
            .map(|w| (w[1].energy - w[0].energy).value())
            .fold(0.0, f64::max)
    }

    fn taken_back(&self) -> usize {
        self.0.iter().filter(|r| r.step_taken_back).count()
    }
}

fn run(method: &str, start: MolecularSystem) -> (Termination, f64, Reports) {
    let settings = OptimizerSettings {
        methods: vec![method.to_string()],
        max_iterations: 300,
        criteria: ConvergenceCriteria::NORMAL,
        dissociation_distance: None,
        ..OptimizerSettings::default()
    };
    let mut opt = GeometryOptimizer::new(settings, start).unwrap();
    let mut reports = Reports::default();
    let out = run_optimization(&mut opt, &Diatomics, &mut [&mut reports]).unwrap();
    (out.termination.unwrap(), out.energy.value(), reports)
}

#[test]
fn separate_molecules_relax_without_jumps() {
    let (mut new, mut old, mut back) = (0, 0, 0);
    for seed in 1..9 {
        let (t, e, r) = run("rsirfo_block_fsb", molecules(seed));
        assert_eq!(t, Termination::Converged, "seed {seed}");
        assert!(
            r.largest_rise() <= 1.0e-3 + 1e-9,
            "seed {seed}: {}",
            r.largest_rise()
        );
        back += r.taken_back();
        let (_, e_old, r_old) = run("rsirfo_block_fsb:noreject:fixedframe", molecules(seed));
        assert_eq!(r_old.taken_back(), 0);
        println!(
            "seed {seed}: {} iterations ({} taken back, {e:.6}), {} in the frame of space (largest rise {:.4}, {e_old:.6})",
            r.0.len(),
            r.taken_back(),
            r_old.0.len(),
            r_old.largest_rise()
        );
        new += r.0.len();
        old += r_old.0.len();
    }
    println!("{new} iterations against {old}, {back} steps taken back");
    assert!(new < old, "{new} {old}");
}

#[test]
fn a_step_that_is_taken_back_reports_the_structure_before_it() {
    // A bond pressed together far enough that the first steps fly apart or into the wall. With
    // the four pairs of 2.2.1 such steps are taken back; one pair (the default of 2.2.2) took
    // none of these starts back.
    let mut seen = 0;
    for seed in 1..9 {
        let mut start = molecules(seed).coords_flat_bohr();
        for c in 0..3 {
            let middle = 0.5 * (start[c] + start[3 + c]);
            start[c] = middle + 0.35 * (start[c] - middle);
            start[3 + c] = middle + 0.35 * (start[3 + c] - middle);
        }
        let start = molecules(seed).with_flat_coords_bohr(&start).unwrap();
        let (t, _, r) = run("rsirfo_block_fsb:pairs4", start);
        assert_eq!(t, Termination::Converged, "seed {seed}");
        for w in r.0.windows(2) {
            if w[1].step_taken_back {
                seen += 1;
                assert_eq!(
                    w[0].system.coords_flat_bohr(),
                    w[1].system.coords_flat_bohr()
                );
                assert_eq!(w[0].energy.value(), w[1].energy.value());
                assert!(w[1].notes.iter().any(|n| n.contains("taken back")));
            }
        }
    }
    println!("{seen} steps taken back");
    assert!(seen > 0);
}

#[test]
fn a_saddle_search_still_climbs() {
    let settings = OptimizerSettings {
        methods: vec!["rsirfo_block_bofill".to_string()],
        saddle_order: 1,
        max_iterations: 200,
        exact_hessian_interval: Some(5),
        rigid_body_invariant: false,
        dissociation_distance: None,
        ..OptimizerSettings::default()
    };
    let start = MolecularSystem::new(
        vec![Element::H],
        &positions::<Bohr>(&[[-0.7, 0.75, 0.0]]),
        SpinCharge::default(),
        None,
    )
    .unwrap();
    let mut opt = GeometryOptimizer::new(settings, start).unwrap();
    let calc = MullerBrown::default();
    let out = run_optimization(&mut opt, &calc, &mut []).unwrap();
    assert_eq!(out.termination, Some(Termination::Converged));
    let x = out.system.coords_flat_bohr();
    let nearest = MB_SADDLES
        .iter()
        .map(|s| ((x[0] - s[0]).powi(2) + (x[1] - s[1]).powi(2)).sqrt())
        .fold(f64::INFINITY, f64::min);
    assert!(nearest < 1e-2, "{nearest}");
}
