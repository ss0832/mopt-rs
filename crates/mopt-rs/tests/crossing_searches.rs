//! Searches for crossing points of two states (`-mf opt_mesx`, `-mf opt_meci`) at their edges:
//! the check of the branching plane that runs out of corrections, the check under
//! constraints, and two states whose gradients are the same everywhere (no direction that
//! closes the gap).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use mopt_rs::domain::{positions, AtomId, Bohr, EvalOutput, EvalRequest, Quantity};
use mopt_rs::domain::{Element, MolecularSystem, SpinCharge};
use mopt_rs::error::MoptResult;
use mopt_rs::math::ad::{eval_value_grad_hessian, HyperDual, Scalar};
use mopt_rs::opt::convergence::ConvergenceCriteria;
use mopt_rs::opt::crossing_check::CrossingCheckSettings;
use mopt_rs::opt::state_machine::{Action, GeometryOptimizer, OptimizerSettings, Termination};
use mopt_rs::pes::combine::{model_function, two_states, TaskSpec};
use mopt_rs::pes::constraint::{Constraint, ConstraintKind};
use mopt_rs::pes::Calculator;
use mopt_rs::workflow::CalculatorSet;

/// Two harmonic diabatic wells of the first atom, `V1 = k/2 |r - a|^2` and
/// `V2 = k/2 |r - b|^2 + c`, coupled by `lambda z`; the adiabatic states (by the root) meet
/// at a conical intersection on the line `x = 0.52`, `z = 0` for the values below. Every
/// further atom is tied to the first by a spring `s/2 |r_i - r_0 - (i, 0, 0)|^2` that both
/// states share. `parallel`: the second state is the first shifted by `c` (the same gradient
/// everywhere).
struct Wells {
    spring: f64,
    parallel: bool,
}

/// The diabatic wells of [`Wells`] by the multiplicity (singlet `V1`, triplet `V2`): two
/// states of different spin, which cross on the plane `x = 0.52` without coupling.
struct SpinWells;

impl Calculator for SpinWells {
    fn name(&self) -> &str {
        "spin_wells"
    }

    fn evaluate(&self, sys: &MolecularSystem, req: &EvalRequest) -> MoptResult<EvalOutput> {
        let triplet = sys.spin_charge.multiplicity == 3;
        let x: Vec<f64> = sys.coords_flat_bohr().iter().copied().collect();
        let (e, g, h) = eval_value_grad_hessian(&x, None, |r: &[HyperDual]| {
            let (at, shift) = if triplet { (B, C) } else { (A, 0.0) };
            (0..3).fold(HyperDual::from_f64(shift), |acc, i| {
                let d = r[i] - HyperDual::from_f64(at[i]);
                acc + HyperDual::from_f64(0.5 * K) * d * d
            })
        });
        Ok(EvalOutput {
            energy: Quantity::new(e),
            gradient_bohr: g,
            hessian_bohr: req.need_hessian.then_some(h),
            orbitals: None,
            stress: None,
            strain_hessian: None,
        })
    }

    fn is_rigid_body_invariant(&self) -> bool {
        false
    }
}

const K: f64 = 1.0;
const A: [f64; 3] = [0.0, 0.0, 0.0];
const B: [f64; 3] = [1.0, 0.0, 0.0];
const C: f64 = 0.02;
const LAMBDA: f64 = 0.1;

impl Wells {
    fn energy<T: Scalar>(&self, root: usize, r: &[T]) -> T {
        let half_k = T::from_f64(0.5 * K);
        let sq = |p: [f64; 3]| {
            (0..3).fold(T::zero(), |acc, i| {
                let d = r[i] - T::from_f64(p[i]);
                acc + d * d
            })
        };
        let mut springs = T::zero();
        for atom in 1..r.len() / 3 {
            for i in 0..3 {
                let rest = if i == 0 { atom as f64 } else { 0.0 };
                let d = r[3 * atom + i] - r[i] - T::from_f64(rest);
                springs += T::from_f64(0.5 * self.spring) * d * d;
            }
        }
        let v1 = half_k * sq(A);
        if self.parallel {
            return springs + v1 + T::from_f64(if root == 0 { 0.0 } else { C });
        }
        let v2 = half_k * sq(B) + T::from_f64(C);
        let mean = (v1 + v2) * T::from_f64(0.5);
        let half_gap = (v1 - v2) * T::from_f64(0.5);
        let v12 = r[2] * T::from_f64(LAMBDA);
        let root_term = (half_gap * half_gap + v12 * v12 + T::from_f64(1e-16)).sqrt();
        springs
            + if root == 0 {
                mean - root_term
            } else {
                mean + root_term
            }
    }
}

impl Calculator for Wells {
    fn name(&self) -> &str {
        "wells"
    }

    fn evaluate(&self, sys: &MolecularSystem, req: &EvalRequest) -> MoptResult<EvalOutput> {
        let root = if sys.spin_charge.multiplicity == 3 {
            1
        } else {
            req.excited_state
        };
        let x: Vec<f64> = sys.coords_flat_bohr().iter().copied().collect();
        let (e, g, h) = eval_value_grad_hessian(&x, None, |r: &[HyperDual]| self.energy(root, r));
        Ok(EvalOutput {
            energy: Quantity::new(e),
            gradient_bohr: g,
            hessian_bohr: req.need_hessian.then_some(h),
            orbitals: None,
            stress: None,
            strain_hessian: None,
        })
    }

    fn is_rigid_body_invariant(&self) -> bool {
        false
    }

    fn supports_excited_states(&self) -> bool {
        true
    }
}

fn structure(atoms: &[[f64; 3]]) -> MolecularSystem {
    MolecularSystem::new(
        vec![Element::H; atoms.len()],
        &positions::<Bohr>(atoms),
        SpinCharge::default(),
        None,
    )
    .unwrap()
}

fn settings() -> OptimizerSettings {
    OptimizerSettings {
        methods: vec!["rsirfo_bfgs".to_string()],
        max_iterations: 500,
        criteria: ConvergenceCriteria::TIGHT,
        rigid_body_invariant: false,
        dissociation_distance: None,
        ..OptimizerSettings::default()
    }
}

/// The surface of the conical intersection of the two roots.
fn meci() -> mopt_rs::pes::PesExpr {
    two_states(
        model_function("opt_meci", None, None).unwrap(),
        TaskSpec::whole("State2").excited_state(1),
    )
    .unwrap()
}

/// Run `opt` on `calc` to its end: the termination and every note of its iterations.
fn run(
    opt: &mut GeometryOptimizer,
    calc: &dyn Calculator,
) -> MoptResult<(Option<Termination>, Vec<String>)> {
    let mut notes = Vec::new();
    while let Action::Evaluate(tasks) = opt.ask() {
        let results = CalculatorSet::single(calc).evaluate(&tasks)?;
        let report = opt.tell(results)?;
        notes.extend(report.notes.iter().cloned());
    }
    Ok((opt.termination(), notes))
}

/// What a search cost: its termination, the evaluations of a state with a gradient, those
/// with an exact Hessian, and the end.
struct Cost {
    termination: Option<Termination>,
    gradients: usize,
    hessians: usize,
    end: MolecularSystem,
}

fn counted(mut opt: GeometryOptimizer, calc: &dyn Calculator) -> MoptResult<Cost> {
    let (mut gradients, mut hessians) = (0, 0);
    while let Action::Evaluate(tasks) = opt.ask() {
        gradients += tasks.len();
        hessians += tasks.iter().filter(|t| t.request.need_hessian).count();
        let results = CalculatorSet::single(calc).evaluate(&tasks)?;
        opt.tell(results)?;
    }
    Ok(Cost {
        termination: opt.termination(),
        gradients,
        hessians,
        end: opt.current().clone(),
    })
}

/// The settings of a crossing search that are compared for the defaults of `run_automecp`:
/// the method of the transition-state step of the mapper with its exact Hessians every five
/// iterations (what a crossing search took before), and the minimizers with and without them.
const COMPARED: [(&str, Option<usize>); 4] = [
    ("rsirfo_block_bofill", Some(5)),
    ("rsirfo_block_bofill", None),
    ("rsirfo_block_fsb", Some(5)),
    ("rsirfo_block_fsb", None),
];

#[test]
fn the_cost_of_crossing_searches_by_their_settings() {
    // MECI of the coupled wells and MESX of the spin wells, from three starts each, with the
    // normal and the tight criteria. Printed for docs/source/mapper.md ("Crossing points of
    // run_automecp"); the default must converge everywhere and cost no more than the old one.
    let starts = [[0.3, 0.2, 0.15], [0.7, -0.3, 0.25], [0.1, 0.5, -0.2]];
    let coupled = Wells {
        spring: 0.0,
        parallel: false,
    };
    let mut totals = [(0usize, 0usize, 0usize); COMPARED.len()];
    for (case, name) in [("MECI", "opt_meci"), ("MESX", "opt_mesx")] {
        for tight in [false, true] {
            for start in starts {
                for (k, (method, every)) in COMPARED.iter().enumerate() {
                    let mut s = settings();
                    s.methods = vec![method.to_string()];
                    s.exact_hessian_interval = *every;
                    s.criteria = if tight {
                        ConvergenceCriteria::TIGHT
                    } else {
                        ConvergenceCriteria::NORMAL
                    };
                    let second = if name == "opt_meci" {
                        TaskSpec::whole("State2").excited_state(1)
                    } else {
                        TaskSpec::whole("State2").spin_charge(SpinCharge::new(0, 3))
                    };
                    let surface =
                        two_states(model_function(name, None, None).unwrap(), second).unwrap();
                    let mut opt = GeometryOptimizer::new(s, structure(&[start])).unwrap();
                    opt.set_surface(surface).unwrap();
                    let calc: &dyn Calculator = if name == "opt_meci" {
                        &coupled
                    } else {
                        &SpinWells
                    };
                    let cost = counted(opt, calc).unwrap();
                    let p = position(&cost.end, 0);
                    // Both: x = 0.52 on the seam, and the mean of the wells lowest at y = 0
                    // (z = 0 on the seam of the coupled wells).
                    let target = [0.52, 0.0, 0.0];
                    let off = (0..3)
                        .map(|i| (p[i] - target[i]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let ok = cost.termination == Some(Termination::Converged) && off < 2e-2;
                    println!(
                        "{case} tight={tight} start={start:?} {method} every={every:?}: \
                         {:?}, {} gradients, {} Hessians, {off:.1e} from the point",
                        cost.termination, cost.gradients, cost.hessians
                    );
                    totals[k].0 += cost.gradients;
                    totals[k].1 += cost.hessians;
                    totals[k].2 += usize::from(!ok);
                }
            }
        }
    }
    for (k, (method, every)) in COMPARED.iter().enumerate() {
        println!(
            "total {method} every={every:?}: {} gradients, {} Hessians, {} failed",
            totals[k].0, totals[k].1, totals[k].2
        );
    }
    // The default of run_automecp (the last row) against the old one (the first).
    let (old, new) = (totals[0], totals[COMPARED.len() - 1]);
    assert_eq!(new.2, 0, "{totals:?}");
    assert!(new.0 <= old.0 && new.1 <= old.1, "{totals:?}");
}

fn position(sys: &MolecularSystem, atom: usize) -> [f64; 3] {
    sys.position(AtomId::new(atom)).value()
}

#[test]
fn a_meci_whose_check_runs_out_of_corrections_is_not_converged() {
    // From a start in the plane z = 0 the search never sees the coupling direction z and
    // stops off the minimum of the seam; the check finds the point not stationary. With no
    // correction allowed the search ends there, with its own reason and not as converged.
    let calc = Wells {
        spring: 0.0,
        parallel: false,
    };
    let mut s = settings();
    s.crossing_check = Some(CrossingCheckSettings {
        max_restarts: 0,
        ..CrossingCheckSettings::default()
    });
    let mut opt = GeometryOptimizer::new(s, structure(&[[0.3, 0.4, 0.0]])).unwrap();
    opt.set_surface(meci()).unwrap();
    let (termination, notes) = run(&mut opt, &calc).unwrap();
    assert_eq!(termination, Some(Termination::SeamCheckFailed), "{notes:?}");
    assert!(
        notes
            .iter()
            .any(|n| n.contains("not stationary on the seam") && n.contains("stops")),
        "{notes:?}"
    );
}

#[test]
fn the_check_of_the_branching_plane_holds_the_constraints() {
    // A frozen atom (`-fix`) tied to the first by a spring: its gradient is the force that
    // holds it, which is no part of the seam; the check must accept the converged point
    // without sending the search on. (The normal criteria: with the tight ones this search
    // stalls next to the cusp with or without the frozen atom, a matter of the steps, not of
    // the check.)
    let calc = Wells {
        spring: 0.2,
        parallel: false,
    };
    let mut s = settings();
    s.criteria = ConvergenceCriteria::NORMAL;
    s.constraints = vec![Constraint::at_start(ConstraintKind::Frozen(vec![
        AtomId::new(1),
    ]))];
    let mut opt =
        GeometryOptimizer::new(s, structure(&[[0.3, 0.4, 0.15], [1.3, 0.1, 0.0]])).unwrap();
    opt.set_surface(meci()).unwrap();
    let (termination, notes) = run(&mut opt, &calc).unwrap();
    assert_eq!(termination, Some(Termination::Converged), "{notes:?}");
    assert!(
        !notes
            .iter()
            .any(|n| n.contains("goes on with this branching plane")),
        "{notes:?}"
    );
    assert!(
        notes
            .iter()
            .any(|n| n.contains("second direction from gradients") && n.ends_with("converged.")),
        "the check did not run: {notes:?}"
    );
    let held = position(opt.current(), 1);
    assert!(
        (0..3).all(|i| (held[i] - [1.3, 0.1, 0.0][i]).abs() < 1e-9),
        "{held:?}"
    );
}

#[test]
fn states_with_the_same_gradient_everywhere_are_refused() {
    // The second state is the first shifted by C: their difference gradient is zero, and
    // no direction closes the gap. The search must not report its start as converged.
    let calc = Wells {
        spring: 0.0,
        parallel: true,
    };
    for (name, second) in [
        ("opt_meci", TaskSpec::whole("State2").excited_state(1)),
        (
            "opt_mesx",
            TaskSpec::whole("State2").spin_charge(SpinCharge::new(0, 3)),
        ),
    ] {
        let surface = two_states(model_function(name, None, None).unwrap(), second).unwrap();
        let mut opt = GeometryOptimizer::new(settings(), structure(&[[0.3, 0.4, 0.15]])).unwrap();
        opt.set_surface(surface).unwrap();
        match run(&mut opt, &calc) {
            Ok((termination, notes)) => {
                panic!("{name}: the search ended {termination:?} on parallel states: {notes:?}")
            }
            Err(e) => {
                let text = e.to_string();
                assert!(
                    text.contains("difference of the gradients") && text.contains("1e-8"),
                    "{name}: {text}"
                );
            }
        }
    }
}

/// Two diabatic wells of one atom by the root, without coupling: `V1 = k/2 |r - a|^2` and
/// `V2 = curvature/2 |r - b|^2 + c`. They cross on the surface `V1 = V2` (the plane
/// `x = 0.52` for the same curvature), whose lowest point lies on the axis `y = z = 0`.
struct RootWells {
    curvature: f64,
}

impl Calculator for RootWells {
    fn name(&self) -> &str {
        "root_wells"
    }

    fn evaluate(&self, sys: &MolecularSystem, req: &EvalRequest) -> MoptResult<EvalOutput> {
        let x: Vec<f64> = sys.coords_flat_bohr().iter().copied().collect();
        let (at, k, shift) = if req.excited_state == 0 {
            (A, K, 0.0)
        } else {
            (B, self.curvature, C)
        };
        let (e, g, h) = eval_value_grad_hessian(&x, None, |r: &[HyperDual]| {
            (0..3).fold(HyperDual::from_f64(shift), |acc, i| {
                let d = r[i] - HyperDual::from_f64(at[i]);
                acc + HyperDual::from_f64(0.5 * k) * d * d
            })
        });
        Ok(EvalOutput {
            energy: Quantity::new(e),
            gradient_bohr: g,
            hessian_bohr: req.need_hessian.then_some(h),
            orbitals: None,
            stress: None,
            strain_hessian: None,
        })
    }

    fn is_rigid_body_invariant(&self) -> bool {
        false
    }

    fn supports_excited_states(&self) -> bool {
        true
    }
}

#[test]
fn two_roots_without_coupling_end_at_the_lowest_point_of_their_seam() {
    // Branching plane updating takes the mean gradient within the seam for its second
    // direction and stops where the energy still falls along it. The check finds no cone (the
    // difference of the gradients changes linearly, or not at all for the same curvature),
    // and the search goes on with the difference gradient alone.
    for (curvature, lowest) in [(1.0, 0.52), (0.6, 0.462_14)] {
        for start in [[0.3, 0.4, 0.15], [0.7, -0.3, 0.25]] {
            for check in [true, false] {
                let mut s = settings();
                s.crossing_check = check.then(CrossingCheckSettings::default);
                let mut opt = GeometryOptimizer::new(s, structure(&[start])).unwrap();
                opt.set_surface(meci()).unwrap();
                let (termination, notes) = run(&mut opt, &RootWells { curvature }).unwrap();
                assert_eq!(termination, Some(Termination::Converged), "{notes:?}");
                let p = position(opt.current(), 0);
                let off_axis = p[1].hypot(p[2]);
                if check {
                    assert!(
                        notes
                            .iter()
                            .any(|n| n.contains("without a conical intersection")),
                        "{notes:?}"
                    );
                    assert!(off_axis < 1e-3 && (p[0] - lowest).abs() < 1e-3, "{p:?}");
                } else {
                    assert!(off_axis > 0.1, "{p:?}");
                }
            }
        }
    }
}

/// Two states of three atoms that do not interact, by the root (the model of the crossing
/// points of `cli_mapper_states`): `E_s = f_s(r12) + K (r23 - a_s)^2 + K (r13 - 4)^2`, with
/// the double well `f_0 = A (r - 2)^2 (r - 5.5)^2` and the single well
/// `f_1 = KC (r - 3.5)^2 + D`. They cross on a seam of 3N - 7 internal dimensions, with no
/// conical intersection.
struct UncoupledPairs;

impl UncoupledPairs {
    const K: f64 = 0.05;
    const AS: [f64; 2] = [2.5, 3.0];

    /// `f_s(r12)`.
    fn curve<T: Scalar>(root: usize, r: T) -> T {
        let c = T::from_f64;
        if root == 0 {
            let (p, q) = (r - c(2.0), r - c(5.5));
            c(0.004) * p * p * q * q
        } else {
            let p = r - c(3.5);
            c(0.02) * p * p + c(0.004)
        }
    }

    fn energy<T: Scalar>(root: usize, x: &[T]) -> T {
        let c = T::from_f64;
        let distance = |i: usize, j: usize| {
            (0..3)
                .fold(T::zero(), |acc, k| {
                    let d = x[3 * j + k] - x[3 * i + k];
                    acc + d * d
                })
                .sqrt()
        };
        let (r23, r13) = (distance(1, 2) - c(Self::AS[root]), distance(0, 2) - c(4.0));
        Self::curve(root, distance(0, 1)) + c(Self::K) * (r23 * r23 + r13 * r13)
    }

    /// The energy of the seam at `r12` (with `r13 = 4`): the gap is linear in `r23`.
    fn on_seam(r12: f64) -> f64 {
        let (f0, f1) = (Self::curve(0, r12), Self::curve(1, r12));
        let r23 = 0.5 * (Self::AS[0] + Self::AS[1])
            - (f0 - f1) / (2.0 * Self::K * (Self::AS[1] - Self::AS[0]));
        f0 + Self::K * (r23 - Self::AS[0]).powi(2)
    }
}

impl Calculator for UncoupledPairs {
    fn name(&self) -> &str {
        "uncoupled_pairs"
    }

    fn evaluate(&self, sys: &MolecularSystem, req: &EvalRequest) -> MoptResult<EvalOutput> {
        let x: Vec<f64> = sys.coords_flat_bohr().iter().copied().collect();
        let root = req.excited_state.min(1);
        let (e, g, h) = eval_value_grad_hessian(&x, None, |r: &[HyperDual]| Self::energy(root, r));
        Ok(EvalOutput {
            energy: Quantity::new(e),
            gradient_bohr: g,
            hessian_bohr: req.need_hessian.then_some(h),
            orbitals: None,
            stress: None,
            strain_hessian: None,
        })
    }

    fn supports_excited_states(&self) -> bool {
        true
    }
}

#[test]
fn a_crossing_without_a_cone_ends_at_the_minimum_of_its_seam() {
    // From the minimum of the double well at r12 = 5.5, turned as the mapper found it, the
    // branching plane updating takes a direction of the seam (r13) as the second direction of
    // the plane and converges where the energy still falls along it; before the convergence
    // was judged without rigid-body motions, the rotation that the second direction carried
    // held the search there until its limit of iterations. The check finds no cone, and the
    // search goes on with the difference gradient alone to the minimum of the seam.
    let start = [
        [-1.613507492451, -0.283191063962, 0.0],
        [1.296894843947, -0.302605654526, 0.0],
        [0.316612648504, 0.585796718487, 0.0],
    ];
    let sys = MolecularSystem::new(
        vec![Element::from_atomic_number(18).unwrap(); 3],
        &positions::<mopt_rs::domain::Angstrom>(&start),
        SpinCharge::default(),
        None,
    )
    .unwrap();
    // The minimum of the seam between r12 = 3.5 and 5.5 (golden sections).
    let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
    let (mut lo, mut hi) = (3.5, 5.5);
    for _ in 0..200 {
        let (a, b) = (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
        if UncoupledPairs::on_seam(a) < UncoupledPairs::on_seam(b) {
            hi = b;
        } else {
            lo = a;
        }
    }
    let seam_minimum = UncoupledPairs::on_seam(0.5 * (lo + hi));
    // The settings of the crossing searches of the mapper with exact Hessians.
    let search = |check: bool| {
        let s = OptimizerSettings {
            methods: vec!["rsirfo_block_bofill".to_string()],
            exact_hessian_interval: Some(1),
            max_iterations: 300,
            criteria: ConvergenceCriteria::TIGHT,
            rigid_body_invariant: true,
            dissociation_distance: None,
            crossing_check: check.then(CrossingCheckSettings::default),
            trust: mopt_rs::opt::trust::TrustSettings {
                max: Some(Quantity::<Bohr>::new(0.188_972_612_462_577_5)),
                ..Default::default()
            },
            ..OptimizerSettings::default()
        };
        let mut opt = GeometryOptimizer::new(s, sys.clone()).unwrap();
        opt.set_surface(meci()).unwrap();
        let (termination, notes) = run(&mut opt, &UncoupledPairs).unwrap();
        let x: Vec<f64> = opt.current().coords_flat_bohr().iter().copied().collect();
        let mean = 0.5 * (UncoupledPairs::energy(0, &x) + UncoupledPairs::energy(1, &x));
        let gap = UncoupledPairs::energy(0, &x) - UncoupledPairs::energy(1, &x);
        (termination, notes, mean, gap)
    };
    let (termination, notes, mean, gap) = search(true);
    assert_eq!(termination, Some(Termination::Converged), "{notes:?}");
    assert!(
        notes
            .iter()
            .any(|n| n.contains("without a conical intersection")
                && n.contains("goes on with the difference gradient alone")),
        "{notes:?}"
    );
    // (The tight criteria hold 2 (E_1 - E_2) below 1.5e-5.)
    assert!(gap.abs() < 1e-5, "{gap}");
    assert!(
        (mean - seam_minimum).abs() < 1e-6,
        "{mean} against {seam_minimum}"
    );
    // Without the check the search ends where the branching plane updating stood still,
    // above the minimum of the seam.
    let (termination, _, mean, _) = search(false);
    assert_eq!(termination, Some(Termination::Converged));
    assert!(mean > seam_minimum + 1e-4, "{mean} against {seam_minimum}");
}
