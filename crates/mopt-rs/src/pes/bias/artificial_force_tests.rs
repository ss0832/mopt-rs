//! Tests of the artificial forces: the analytic path against the definition, AFIR as a
//! special case, finite differences through the awkward places of every coordinate, periodic
//! images, schedules, and what `gamma` means on model barriers.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::f64::consts::PI;

use faer::Col;

use super::*;
use crate::core_infra::json::JsonValue;
use crate::domain::{
    positions, Angstrom, Element, PeriodicCell, Position, Quantity, SpinCharge, Vector3,
};
use crate::math::ad::angle_between;
use crate::math::linalg::symmetric_eigen;
use crate::pes::bias::afir::{afir_alpha, Afir};
use crate::pes::bias::coordinate::ANGLE_ROUNDING;
use crate::pes::bias::push::{Push, PushStrength};
use crate::pes::bias::restraints::KeepDistance;
use crate::pes::bias::Ramp;
use crate::pes::stress::{numerical_strain_hessian, numerical_term_stress};
use crate::pes::term_check::check_term;

const A2B: f64 = Units::ANGSTROM_TO_BOHR;
const DEG: f64 = Units::DEG_TO_RAD;
const KJ: f64 = Units::KJ_MOL_TO_HARTREE;

fn ids(v: &[usize]) -> Vec<AtomId> {
    v.iter().map(|&i| AtomId::new(i)).collect()
}

fn groups(v: &[&[usize]]) -> Vec<Vec<AtomId>> {
    v.iter().map(|g| ids(g)).collect()
}

const MOLECULE: [[f64; 3]; 6] = [
    [0.0, 0.0, 0.0],
    [1.1, 0.2, -0.1],
    [-0.6, 1.0, 0.3],
    [3.2, 0.4, 0.5],
    [3.9, 1.3, 0.2],
    [3.0, -1.1, 1.0],
];

/// Atoms near the faces of the skewed cell.
const AT_FACES: [[f64; 3]; 6] = [
    [0.2, 0.3, 0.4],
    [1.1, 0.5, 5.6],
    [4.6, 5.2, 0.6],
    [4.4, 0.1, 5.1],
    [0.5, 5.0, 5.4],
    [2.4, 2.7, 3.0],
];

fn system(pos: &[[f64; 3]], cell: Option<PeriodicCell>) -> MolecularSystem {
    let elements = [
        Element::C,
        Element::H,
        Element::O,
        Element::N,
        Element::H,
        Element::C,
    ];
    MolecularSystem::new(
        elements[..pos.len()].to_vec(),
        &positions::<Angstrom>(pos),
        SpinCharge::default(),
        cell,
    )
    .unwrap()
}

fn orthorhombic(l: [f64; 3]) -> PeriodicCell {
    PeriodicCell::orthorhombic(
        Quantity::<Angstrom>::new(l[0]),
        Quantity::<Angstrom>::new(l[1]),
        Quantity::<Angstrom>::new(l[2]),
    )
    .unwrap()
}

fn skewed(axes: [bool; 3]) -> PeriodicCell {
    PeriodicCell::from_lattice_vectors(
        Vector3::<Angstrom>::new([5.0, 0.0, 0.0]),
        Vector3::<Angstrom>::new([1.2, 5.5, 0.0]),
        Vector3::<Angstrom>::new([0.4, -0.6, 6.0]),
        axes,
    )
    .unwrap()
}

fn ctx(sys: &MolecularSystem) -> TermContext<'_> {
    TermContext::at_iteration(0, sys)
}

/// A component of `kind` on `atoms` with `gamma`.
fn pushed(kind: Kind, atoms: &[&[usize]], gamma: f64) -> ComponentSpec {
    let mut c = ComponentSpec::new(kind, groups(atoms));
    c.strength = Some(SpecStrength::Gamma(gamma, None));
    c
}

fn with_alpha(kind: Kind, atoms: &[&[usize]], alpha: f64) -> ComponentSpec {
    let mut c = ComponentSpec::new(kind, groups(atoms));
    c.strength = Some(SpecStrength::Alpha(alpha));
    c
}

fn spec(components: Vec<ComponentSpec>) -> ForceSpec {
    ForceSpec {
        name: "artificial_force",
        components,
        norm: None,
        schedule: None,
    }
}

fn term(component: ComponentSpec, sys: &MolecularSystem) -> ArtificialForce {
    spec(vec![component]).build(sys).unwrap()
}

fn energy(t: &dyn PesTerm, sys: &MolecularSystem) -> f64 {
    t.evaluate(sys, &ctx(sys), false).unwrap().energy.value()
}

/// The largest difference of two outputs (energy, gradient, Hessian, stress), relative to
/// the largest number of the first.
fn difference(a: &EvalOutput, b: &EvalOutput) -> f64 {
    let mut scale = a.energy.value().abs();
    let mut worst = (a.energy.value() - b.energy.value()).abs();
    for (x, y) in a.gradient_bohr.iter().zip(b.gradient_bohr.iter()) {
        scale = scale.max(x.abs());
        worst = worst.max((x - y).abs());
    }
    match (&a.hessian_bohr, &b.hessian_bohr) {
        (Some(ha), Some(hb)) => {
            for i in 0..ha.nrows() {
                for j in 0..ha.ncols() {
                    scale = scale.max(ha[(i, j)].abs());
                    worst = worst.max((ha[(i, j)] - hb[(i, j)]).abs());
                }
            }
        }
        (None, None) => {}
        _ => return f64::INFINITY,
    }
    match (a.stress, b.stress) {
        (Some(sa), Some(sb)) => {
            // The stress has its own size (an energy per volume).
            let size = sa.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (x, y) in sa.iter().flatten().zip(sb.iter().flatten()) {
                worst = worst.max((x - y).abs() * scale / size.max(1e-300));
            }
        }
        (None, None) => {}
        _ => return f64::INFINITY,
    }
    worst / scale.max(1e-300)
}

#[test]
fn the_weighted_mean_with_its_defaults_is_afir() {
    for (pos, cell) in [
        (&MOLECULE, None),
        (&MOLECULE, Some(orthorhombic([4.5, 6.0, 7.0]))),
        (&AT_FACES, Some(skewed([true, true, false]))),
        (&AT_FACES, Some(skewed([true, true, true]))),
    ] {
        let sys = system(pos, cell);
        for gamma in [150.0, -80.0] {
            let afir = Afir::new(gamma, ids(&[0, 1, 2]), ids(&[3, 4, 5])).unwrap();
            let af = term(
                pushed(Kind::WeightedMean, &[&[0, 1, 2], &[3, 4, 5]], gamma),
                &sys,
            );
            let (a, b) = (
                afir.evaluate(&sys, &ctx(&sys), true).unwrap(),
                af.evaluate(&sys, &ctx(&sys), true).unwrap(),
            );
            assert!(difference(&a, &b) < 1e-13, "{}", difference(&a, &b));
            match (&a.strain_hessian, &b.strain_hessian) {
                (Some(x), Some(y)) => {
                    let size = x
                        .strain
                        .iter()
                        .flatten()
                        .fold(0.0_f64, |m, v| m.max(v.abs()));
                    for (p, q) in x.strain.iter().flatten().zip(y.strain.iter().flatten()) {
                        assert!((p - q).abs() < 1e-12 * size, "{p} {q}");
                    }
                    for i in 0..sys.dof() {
                        for k in 0..9 {
                            let (p, q) = (x.mixed[(i, k)], y.mixed[(i, k)]);
                            assert!((p - q).abs() < 1e-12 * size.max(1.0), "{p} {q}");
                        }
                    }
                }
                (None, None) => assert!(sys.active_cell().is_none()),
                _ => panic!("one strain Hessian is missing"),
            }
            // The derivative in gamma and the third derivatives, by the definition.
            let (da, db) = (
                afir.constant_derivatives(&sys, &ctx(&sys), false)
                    .unwrap()
                    .unwrap(),
                af.constant_derivatives(&sys, &ctx(&sys), false)
                    .unwrap()
                    .unwrap(),
            );
            assert!((da.d_energy[0] - db.d_energy[0]).abs() < 1e-13 * da.d_energy[0].abs());
        }
    }
}

/// Components over atom pairs, with every option of the analytic path.
fn pair_components() -> Vec<(&'static str, ComponentSpec, bool)> {
    let two: &[&[usize]] = &[&[0, 1, 2], &[3, 4, 5]];
    let cut = Some([2.5 * A2B, 4.2 * A2B]);
    let mut out = Vec::new();
    for p in [4.0, 6.0, 8.5] {
        let mut c = pushed(Kind::WeightedMean, two, 120.0);
        c.p = p;
        out.push(("exponent", c, false));
    }
    let mut c = pushed(Kind::WeightedMean, two, 120.0);
    c.cut = cut;
    out.push(("cutoff", c.clone(), false));
    c.images = Images::All;
    out.push(("images", c.clone(), true));
    c.strength = Some(SpecStrength::Gamma(-90.0, Some(Calibration::Uff)));
    out.push(("per pair, images", c.clone(), true));
    c.wall = Some(Wall {
        lower: Some(2.9 * A2B),
        upper: None,
        k: 0.07,
        soft: 0.05 * A2B,
    });
    out.push(("per pair with a wall", c, true));
    let mut c = pushed(Kind::WeightedMean, two, 120.0);
    c.strength = Some(SpecStrength::Gamma(120.0, Some(Calibration::Uff)));
    out.push(("per pair", c, false));
    let mut c = pushed(Kind::WeightedMean, two, 120.0);
    c.target = Some(Target::Fixed(2.6 * A2B));
    out.push(("target", c.clone(), false));
    c.target = None;
    c.wall = Some(Wall {
        lower: Some(3.1 * A2B),
        upper: Some(3.0 * A2B),
        k: 0.1,
        soft: 0.04 * A2B,
    });
    out.push(("walls", c, false));
    let mut c = with_alpha(Kind::Coordination, two, -0.02);
    out.push(("coordination number", c.clone(), false));
    c.radius = CountRadius::Fixed(2.8 * A2B);
    c.beta = 3.0 / A2B;
    c.cut = cut;
    c.images = Images::All;
    c.strength = Some(SpecStrength::Gamma(40.0, Some(Calibration::Span(1.5))));
    c.target = Some(Target::Fixed(2.0));
    out.push(("coordination number, images", c, true));
    let mut c = ComponentSpec::new(Kind::Pairs, groups(two));
    c.wall = Some(Wall {
        lower: Some(2.4 * A2B),
        upper: None,
        k: 0.2,
        soft: 0.1 * A2B,
    });
    out.push(("pair walls", c.clone(), false));
    c.cut = cut;
    c.images = Images::All;
    out.push(("pair walls, images", c, true));
    out
}

#[test]
fn the_analytic_path_is_the_definition() {
    for (name, component, periodic_only) in pair_components() {
        let mut structures = vec![
            system(&AT_FACES, Some(skewed([true, true, true]))),
            system(&AT_FACES, Some(skewed([true, false, false]))),
            system(&MOLECULE, Some(orthorhombic([4.5, 6.0, 7.0]))),
        ];
        if !periodic_only {
            structures.push(system(&MOLECULE, None));
        }
        for sys in &structures {
            let analytic = term(component.clone(), sys);
            let by_ad = analytic.clone().by_automatic_differentiation();
            for hessian in [false, true] {
                let (a, b) = (
                    analytic.evaluate(sys, &ctx(sys), hessian).unwrap(),
                    by_ad.evaluate(sys, &ctx(sys), hessian).unwrap(),
                );
                let d = difference(&a, &b);
                assert!(d < 1e-11, "{name}: {d}");
            }
        }
    }
    // A schedule over the coordinate, and a bias of both kinds of component.
    let sys = system(&MOLECULE, None);
    let mut over = spec(vec![pushed(
        Kind::WeightedMean,
        &[&[0, 1, 2], &[3, 4, 5]],
        90.0,
    )]);
    over.schedule = Some((Schedule::parse("4.0:1,7.0:0.3").unwrap(), Over::Coordinate));
    let mixed = ForceSpec {
        norm: Some(Norm::Fragments),
        ..spec(vec![
            pushed(Kind::WeightedMean, &[&[0, 1], &[2, 3], &[4, 5]], 70.0),
            pushed(Kind::Centroid, &[&[0, 1], &[4, 5]], 50.0),
            pushed(Kind::Dihedral, &[&[0], &[1], &[3], &[4]], 20.0),
        ])
    };
    for s in [over, mixed] {
        let analytic = s.build(&sys).unwrap();
        let by_ad = analytic.clone().by_automatic_differentiation();
        let (a, b) = (
            analytic.evaluate(&sys, &ctx(&sys), true).unwrap(),
            by_ad.evaluate(&sys, &ctx(&sys), true).unwrap(),
        );
        assert!(difference(&a, &b) < 1e-11, "{}", difference(&a, &b));
    }
}

#[test]
fn pair_components_pass_the_term_checks_in_cells() {
    for (name, component, periodic_only) in pair_components() {
        for axes in [
            None,
            Some([true, false, false]),
            Some([true, true, false]),
            Some([true, true, true]),
        ] {
            if axes.is_none() && periodic_only {
                continue;
            }
            let sys = system(&AT_FACES, axes.map(skewed));
            let t = term(component.clone(), &sys);
            let c = check_term(&t, &sys, 1e-5).unwrap();
            // A minimum image may change within the step of the differences; with all
            // images or a cutoff below the width of the cell it cannot.
            assert!(c.passes(2e-6), "{name} {axes:?}: {c:?}");
            if axes.is_some() {
                let analytic = t.evaluate(&sys, &ctx(&sys), false).unwrap().stress.unwrap();
                let numeric = numerical_term_stress(&t, &sys, &ctx(&sys), 1e-5).unwrap();
                for a in 0..3 {
                    for b in 0..3 {
                        assert!(
                            (analytic[a][b] - numeric[a][b]).abs() < 1e-9,
                            "{name} {axes:?}: {} {}",
                            analytic[a][b],
                            numeric[a][b]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_strain_hessian_is_that_of_differences() {
    // Pairs away from a tie of two images, as in the test of AFIR.
    let pos = [
        [0.2, 0.3, 0.1],
        [1.1, 0.2, 0.4],
        [5.6, 0.5, 0.3],
        [4.9, 1.2, 0.6],
        [2.5, 2.9, 3.0],
        [3.3, 3.5, 2.2],
    ];
    let sys = system(&pos, Some(orthorhombic([6.0, 5.5, 5.0])));
    let mut all = pushed(Kind::WeightedMean, &[&[0, 1, 4], &[2, 3, 5]], 150.0);
    all.p = 5.0;
    all.cut = Some([4.0 * A2B, 6.5 * A2B]);
    all.images = Images::All;
    let mut walled = all.clone();
    walled.wall = Some(Wall {
        lower: Some(3.0 * A2B),
        upper: None,
        k: 0.05,
        soft: 0.1 * A2B,
    });
    for component in [all, walled] {
        let t = term(component, &sys);
        let analytic = t
            .evaluate(&sys, &ctx(&sys), true)
            .unwrap()
            .strain_hessian
            .unwrap();
        let numeric = numerical_strain_hessian(&sys, 2e-4, &|s| {
            let out = t.evaluate(s, &ctx(s), false)?;
            Ok((out.energy.value(), out.gradient_bohr))
        })
        .unwrap();
        let scale = numeric
            .strain
            .iter()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        for (a, b) in analytic
            .strain
            .iter()
            .flatten()
            .zip(numeric.strain.iter().flatten())
        {
            assert!((a - b).abs() < 1e-5 * scale, "{a} {b}");
        }
        for i in 0..sys.dof() {
            for k in 0..9 {
                let (a, b) = (analytic.mixed[(i, k)], numeric.mixed[(i, k)]);
                assert!((a - b).abs() < 1e-7, "({i}, {k}): {a} {b}");
            }
        }
    }
}

/// Two atoms in a cubic cell of 6 Angstrom, the second at `x` along the first axis.
fn two_in_a_box(x: f64) -> MolecularSystem {
    system(
        &[[0.4, 0.2, 0.3], [0.4 + x, 0.9, 0.5]],
        Some(orthorhombic([6.0, 6.0, 6.0])),
    )
}

#[test]
fn all_images_have_no_step_where_the_minimum_image_changes() {
    // The second atom crosses the middle of the cell: its minimum image jumps to the other
    // side, and the gradient of the minimum-image term with it. Two fragments of two atoms.
    let at = |x: f64| {
        system(
            &[
                [0.4, 0.2, 0.3],
                [1.0, 1.1, 0.2],
                [0.4 + x, 0.9, 0.5],
                [1.2 + x, 0.1, 1.4],
            ],
            Some(orthorhombic([6.0, 6.0, 6.0])),
        )
    };
    let minimum = pushed(Kind::WeightedMean, &[&[0, 1], &[2, 3]], 100.0);
    let mut all = minimum.clone();
    all.cut = Some([3.5 * A2B, 5.5 * A2B]);
    all.images = Images::All;
    let slope = |c: &ComponentSpec, x: f64| {
        let sys = at(x);
        let g = term(c.clone(), &sys)
            .evaluate(&sys, &ctx(&sys), false)
            .unwrap()
            .gradient_bohr;
        g[6]
    };
    let (before, after) = (3.0 - 1e-6, 3.0 + 1e-6);
    let jump = (slope(&minimum, after) - slope(&minimum, before)).abs();
    assert!(jump > 1e-5, "the control has no step: {jump}");
    // With all images the gradient changes by its curvature times the step, no more.
    let smooth = (slope(&all, after) - slope(&all, before)).abs();
    assert!(smooth < 1e-6 && jump > 100.0 * smooth, "{smooth} {jump}");
    // The energy across the middle agrees with the gradient there.
    let h = 1e-4;
    let e = |x: f64| {
        let sys = at(x);
        energy(&term(all.clone(), &sys), &sys)
    };
    let numeric = (e(3.0 + h) - e(3.0 - h)) / (2.0 * h * A2B);
    // Both atoms of the second fragment move with x.
    let sys = at(3.0);
    let g = term(all.clone(), &sys)
        .evaluate(&sys, &ctx(&sys), false)
        .unwrap()
        .gradient_bohr;
    assert!((numeric - (g[6] + g[9])).abs() < 1e-8, "{numeric}");
}

#[test]
fn the_images_are_those_of_a_cluster_written_out() {
    // One atom against one: every image of the second within the cutoff as an atom.
    let (on, off) = (3.0 * A2B, 7.5 * A2B);
    let sys = two_in_a_box(2.2);
    let mut c = with_alpha(Kind::WeightedMean, &[&[0], &[1]], 0.01);
    c.cut = Some([on, off]);
    c.images = Images::All;
    let found = energy(&term(c, &sys), &sys);
    let (a, b) = (
        sys.position(AtomId::new(0)).value(),
        sys.position(AtomId::new(1)).value(),
    );
    let l = 6.0 * A2B;
    let rho = crate::parameters::covalent::covalent_radius_bohr(Element::C)
        + crate::parameters::covalent::covalent_radius_bohr(Element::H);
    let (mut f, mut g, mut images) = (0.0, 0.0, 0);
    for i in -3..=3 {
        for j in -3..=3 {
            for k in -3..=3 {
                let d = [
                    a[0] - b[0] + f64::from(i) * l,
                    a[1] - b[1] + f64::from(j) * l,
                    a[2] - b[2] + f64::from(k) * l,
                ];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let w: f64 = weight(r, rho, 6.0, Some([on, off]));
                if w > 0.0 {
                    images += 1;
                }
                f += w * r;
                g += w;
            }
        }
    }
    assert!(images > 3, "{images}");
    assert!(
        (found - 0.01 * f / g).abs() < 1e-14,
        "{found} {}",
        0.01 * f / g
    );
    // With a cutoff below half the cell the minimum image is every image.
    let mut small = with_alpha(Kind::WeightedMean, &[&[0], &[1]], 0.01);
    small.cut = Some([1.5 * A2B, 2.9 * A2B]);
    let mut every = small.clone();
    every.images = Images::All;
    assert!((energy(&term(small, &sys), &sys) - energy(&term(every, &sys), &sys)).abs() < 1e-15);
}

#[test]
fn beyond_the_cutoff_the_nearest_pair_takes_over_continuously() {
    let at = |x: f64| system(&[[0.0, 0.0, 0.0], [-0.5, 1.0, 0.0], [x, 0.0, 0.0]], None);
    let mut c = with_alpha(Kind::WeightedMean, &[&[0, 1], &[2]], 0.02);
    c.cut = Some([3.0 * A2B, 4.0 * A2B]);
    // One pair alone: the weighted mean is its distance.
    let single = with_alpha(Kind::WeightedMean, &[&[0], &[2]], 0.02);
    let sys = at(2.0);
    assert!((energy(&term(single, &sys), &sys) - 0.02 * 2.0 * A2B).abs() < 1e-15);
    // The last pair (atoms 0 and 2) leaves the cutoff at x = 4: on both sides the
    // coordinate is its distance.
    for x in [4.0 - 1e-3, 4.0 + 1e-7, 5.5] {
        let sys = at(x);
        let t = term(c.clone(), &sys);
        let out = t.evaluate(&sys, &ctx(&sys), true).unwrap();
        // Atom 1 is farther from atom 2 than atom 0, and beyond the cutoff already.
        assert!((out.energy.value() - 0.02 * x * A2B).abs() < 1e-12, "{x}");
        assert!((out.gradient_bohr[6] - 0.02).abs() < 1e-9, "{x}");
        let by_ad = t.clone().by_automatic_differentiation();
        let d = difference(&out, &by_ad.evaluate(&sys, &ctx(&sys), true).unwrap());
        assert!(d < 1e-8, "{x}: {d}");
    }
}

#[test]
fn several_fragments_are_added_as_the_norm_says() {
    let sys = system(&MOLECULE, None);
    let three: &[&[usize]] = &[&[0, 1], &[2, 3], &[4, 5]];
    let all = |norm: Option<Norm>| {
        let s = ForceSpec {
            norm,
            ..spec(vec![pushed(Kind::WeightedMean, three, 100.0)])
        };
        s.build(&sys).map(|t| energy(&t, &sys))
    };
    // Three fragments need the word.
    let refused = all(None).unwrap_err().to_string();
    assert!(
        refused.contains("norm=") && refused.contains("fragments"),
        "{refused}"
    );
    let plain = all(Some(Norm::None)).unwrap();
    let pair = |a: &[usize], b: &[usize]| {
        energy(
            &term(pushed(Kind::WeightedMean, &[a, b], 100.0), &sys),
            &sys,
        )
    };
    let sum = pair(&[0, 1], &[2, 3]) + pair(&[0, 1], &[4, 5]) + pair(&[2, 3], &[4, 5]);
    assert!((plain - sum).abs() < 1e-14);
    assert!((all(Some(Norm::Fragments)).unwrap() - 0.5 * sum).abs() < 1e-14);
    assert!((all(Some(Norm::Weights)).unwrap() - sum / 3.0).abs() < 1e-14);
    // Two fragments: the three are the same, and none is needed.
    let two: &[&[usize]] = &[&[0, 1, 2], &[3, 4, 5]];
    let of = |norm: Option<Norm>| {
        let s = ForceSpec {
            norm,
            ..spec(vec![pushed(Kind::WeightedMean, two, 100.0)])
        };
        energy(&s.build(&sys).unwrap(), &sys)
    };
    for norm in [Norm::None, Norm::Fragments, Norm::Weights] {
        assert!((of(Some(norm)) - of(None)).abs() < 1e-15);
    }
    // Joined components with their own strengths and weights; the weights are normalized.
    let weighted = |scale: f64| {
        let mut a = pushed(Kind::WeightedMean, &[&[0, 1], &[2, 3]], 100.0);
        let mut b = pushed(Kind::Centroid, &[&[2, 3], &[4, 5]], 60.0);
        (a.weight, b.weight) = (2.0 * scale, scale);
        let s = ForceSpec {
            norm: Some(Norm::Weights),
            ..spec(vec![a, b])
        };
        energy(&s.build(&sys).unwrap(), &sys)
    };
    let centroid = energy(
        &term(pushed(Kind::Centroid, &[&[2, 3], &[4, 5]], 60.0), &sys),
        &sys,
    );
    let expected = (2.0 * pair(&[0, 1], &[2, 3]) + centroid) / 3.0;
    assert!((weighted(1.0) - expected).abs() < 1e-14);
    assert!((weighted(7.0) - expected).abs() < 1e-14);
    // A weight without the norm that reads it, and fragments that share an atom.
    let mut a = pushed(Kind::WeightedMean, two, 100.0);
    a.weight = 2.0;
    assert!(spec(vec![a]).validate().is_err());
    assert!(spec(vec![pushed(Kind::Centroid, &[&[0, 1], &[1, 2]], 1.0)])
        .validate()
        .is_err());
}

#[test]
fn strengths_and_what_gamma_means() {
    let sys = system(&MOLECULE, None);
    let r = sys.distance(AtomId::new(0), AtomId::new(3)).value();
    let pair: &[&[usize]] = &[&[0], &[3]];
    let e = |c: ComponentSpec| energy(&term(c, &sys), &sys);
    // The argon pair, alpha itself, and a span.
    assert!((e(pushed(Kind::Pair, pair, 100.0)) - afir_alpha(100.0) * r).abs() < 1e-14);
    assert!((e(with_alpha(Kind::Pair, pair, -0.03)) + 0.03 * r).abs() < 1e-15);
    let mut c = pushed(Kind::Centroid, pair, 100.0);
    c.strength = Some(SpecStrength::Gamma(100.0, Some(Calibration::Span(2.0))));
    assert!((e(c) - 0.5 * PI * 100.0 * KJ / 2.0 * r).abs() < 1e-14);
    // Per pair: the force of the parameters of carbon and nitrogen, not that of argon.
    let mut c = pushed(Kind::Pair, pair, 100.0);
    c.strength = Some(SpecStrength::Gamma(100.0, Some(Calibration::Uff)));
    let cn = AtomPair::new(&sys.elements, AtomId::new(0), AtomId::new(3)).unwrap();
    let per_pair: f64 = lj_alpha_of(100.0, cn.eps, cn.r0);
    assert!((e(c) - per_pair * r).abs() < 1e-14);
    assert!((per_pair / afir_alpha(100.0) - 1.0).abs() > 0.05);
    // A dihedral: n gamma / 2 per radian, on the turn from the structure (zero there).
    let four: &[&[usize]] = &[&[0], &[1], &[3], &[4]];
    let t = term(pushed(Kind::Dihedral, four, 20.0), &sys);
    assert!(energy(&t, &sys).abs() < 1e-15);
    let strength = t.bias().components()[0].strength.unwrap();
    assert_eq!(
        strength,
        Strength::Gamma {
            kj_mol: 20.0,
            calibration: Calibration::Multiplicity(3.0)
        }
    );
    let alpha: f64 = strength.alpha(20.0, 3.0);
    assert!((alpha - 30.0 * KJ).abs() < 1e-18);
    // An angle: the span is its distance from the line in the structure.
    let three: &[&[usize]] = &[&[1], &[0], &[2]];
    let t = term(pushed(Kind::Angle, three, -50.0), &sys);
    let theta = t.coordinates(&sys).unwrap()[0];
    match t.bias().components()[0].strength.unwrap() {
        Strength::Gamma {
            calibration: Calibration::Span(span),
            ..
        } => {
            assert!((span - (PI - theta)).abs() < 1e-14);
            let expected = -0.5 * PI * 50.0 * KJ / span * theta;
            assert!((energy(&t, &sys) - expected).abs() < 1e-14);
        }
        other => panic!("{other:?}"),
    }
    assert!(
        t.describe(&sys).contains("angle 2 1 3"),
        "{}",
        t.describe(&sys)
    );
    // gamma of a coordination number needs its span.
    assert!(
        spec(vec![pushed(Kind::Coordination, &[&[0, 1], &[3, 4]], 10.0)])
            .validate()
            .is_err()
    );
    // A target needs a force towards it.
    let mut c = pushed(Kind::Centroid, pair, -10.0);
    c.target = Some(Target::Fixed(3.0));
    assert!(spec(vec![c]).validate().is_err());
}

#[test]
fn schedules_over_the_iterations_and_over_the_coordinate() {
    let sys = system(&MOLECULE, None);
    let two: &[&[usize]] = &[&[0, 1, 2], &[3, 4, 5]];
    let ramp = ForceSpec {
        schedule: Some((Schedule::parse("0:0.25,300:1").unwrap(), Over::Iteration)),
        ..spec(vec![pushed(Kind::WeightedMean, two, 400.0)])
    };
    let t = ramp.build(&sys).unwrap();
    assert_eq!(t.history(), History::IterationRamp);
    // -ma 100,400 is this schedule.
    let afir = Afir::new(100.0, ids(&[0, 1, 2]), ids(&[3, 4, 5]))
        .unwrap()
        .ramp_to(400.0);
    for iteration in [0, 150, 300, 1000] {
        let at = TermContext::at_iteration(iteration, &sys);
        let (a, b) = (
            afir.evaluate(&sys, &at, false).unwrap().energy.value(),
            t.evaluate(&sys, &at, false).unwrap().energy.value(),
        );
        assert!((a - b).abs() < 1e-13 * a.abs(), "{iteration}: {a} {b}");
    }
    // Ramp, hold, ramp down: nothing is left at the factor zero.
    let down = ForceSpec {
        schedule: Some((
            Schedule::parse("0:0,100:1,200:1,300:0").unwrap(),
            Over::Iteration,
        )),
        ..spec(vec![with_alpha(Kind::Centroid, two, 0.01)])
    };
    let t = down.build(&sys).unwrap();
    let s = t.coordinates(&sys).unwrap()[0];
    for (iteration, factor) in [(0, 0.0), (50, 0.5), (150, 1.0), (250, 0.5), (300, 0.0)] {
        let e = t
            .evaluate(&sys, &TermContext::at_iteration(iteration, &sys), false)
            .unwrap();
        assert!((e.energy.value() - factor * 0.01 * s).abs() < 1e-15);
        if factor == 0.0 {
            assert!(e.gradient_bohr.iter().all(|g| *g == 0.0));
        }
    }
    // Over the coordinate: the force at s is that of gamma f(s), and the term is static.
    let schedule = Schedule::new(vec![(2.0 * A2B, 1.0), (3.5 * A2B, 0.2)]).unwrap();
    let over = ForceSpec {
        schedule: Some((schedule.clone(), Over::Coordinate)),
        ..spec(vec![pushed(Kind::Pair, &[&[0], &[3]], 80.0)])
    };
    assert_eq!(over.build(&sys).unwrap().history(), History::Static);
    for x in [1.5, 2.0, 2.7, 3.5, 4.4] {
        let sys = system(
            &[
                [0.0, 0.0, 0.0],
                [0.5, 9.0, 0.0],
                [9.0, 0.0, 9.0],
                [x, 0.0, 0.0],
            ],
            None,
        );
        let t = over.build(&sys).unwrap();
        let out = t.evaluate(&sys, &ctx(&sys), true).unwrap();
        let force = afir_alpha(80.0 * schedule.smooth(x * A2B));
        assert!(
            (out.gradient_bohr[9] - force).abs() < 1e-12 * force,
            "{x}: {} {force}",
            out.gradient_bohr[9]
        );
        let c = check_term(&t, &sys, 1e-5).unwrap();
        assert!(c.passes(1e-7), "{x}: {c:?}");
    }
    // The argon force does not fade with gamma: a factor of zero over the coordinate is
    // refused, and an alpha is taken.
    let fading = |c: ComponentSpec| ForceSpec {
        schedule: Some((Schedule::parse("2:1,3:0").unwrap(), Over::Coordinate)),
        ..spec(vec![c])
    };
    assert!(fading(pushed(Kind::Pair, &[&[0], &[3]], 80.0))
        .validate()
        .is_err());
    assert!(fading(with_alpha(Kind::Pair, &[&[0], &[3]], 0.01))
        .validate()
        .is_ok());
}

/// Four atoms `a-b-c-d` with the dihedral `phi` (radians) and the angle `bend` at `b`.
fn chain(phi: f64, bend: f64) -> MolecularSystem {
    let (r, s, c) = (1.4, phi.sin(), phi.cos());
    system(
        &[
            [1.4 * bend.cos(), 1.4 * bend.sin(), 0.0],
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5 + 0.5, r * c, r * s],
        ],
        None,
    )
}

const FOUR: &[&[usize]] = &[&[0], &[1], &[2], &[3]];

#[test]
fn the_turn_of_a_dihedral_is_smooth_all_the_way_round() {
    let start = chain(0.3, 1.9);
    let t = term(with_alpha(Kind::Dihedral, FOUR, 0.02), &start);
    let reference = t.bias().components()[0].reference;
    let edge = DEFAULT_EDGE_DEGREES * DEG;
    let turn_at = |phi: f64| t.coordinates(&chain(phi, 1.9)).unwrap()[0];
    // The sense of the dihedral of the chain, and zero at the start.
    let sense = (turn_at(0.4) - turn_at(0.3)).signum();
    assert!(turn_at(0.3).abs() < 1e-14 && (reference.abs() - 0.3).abs() < 1e-12);
    // Linear with the slope one up to the edge, on both sides, across the line of atan2.
    for delta in [-2.8, -1.0, 0.5, 2.0, PI - edge - 1e-9] {
        assert!(
            (turn_at(0.3 + sense * delta) - delta).abs() < 1e-11,
            "{delta}"
        );
    }
    // Odd about the reference and periodic.
    for delta in [0.7, 2.95, 3.1] {
        let (up, down) = (turn_at(0.3 + sense * delta), turn_at(0.3 - sense * delta));
        assert!((up + down).abs() < 1e-11, "{delta}");
        assert!((turn_at(0.3 + sense * delta + 2.0 * PI) - up).abs() < 1e-10);
    }
    // Zero at the opposite point, and the largest turn about 0.88 edge before it.
    assert!(turn_at(0.3 + PI).abs() < 1e-11);
    let mut best = (0.0, 0.0);
    for k in 0..4000 {
        let delta = PI - edge + edge * f64::from(k) / 4000.0;
        let s = turn_at(0.3 + sense * delta);
        if s > best.1 {
            best = (delta, s);
        }
    }
    assert!(((PI - best.0) / edge - 0.877).abs() < 0.002, "{best:?}");
    assert!((best.1 / DEG - 166.2).abs() < 0.1, "{best:?}");
    // Derivatives by differences in the linear part, where the polynomial starts, inside
    // it, just before and just after the opposite point, and on it.
    for delta in [
        1.0,
        PI - 0.5 * edge,
        PI - 1e-4,
        PI,
        PI + 1e-4,
        -(PI - 0.3 * edge),
    ] {
        let sys = chain(0.3 + sense * delta, 1.9);
        let c = check_term(&t, &sys, 1e-5).unwrap();
        assert!(c.passes(2e-7), "{delta}: {c:?}");
    }
    // Where the polynomial starts the third derivative has a step, so the differences of
    // the gradient across it are good to the step only: the second derivative is continuous.
    let c = check_term(&t, &chain(0.3 + sense * (PI - edge), 1.9), 1e-5).unwrap();
    assert!(c.passes(1e-4) && c.gradient_error < 2e-7, "{c:?}");
    // A start on the line of the arc tangent (an anti arrangement): the reference is the
    // dihedral itself, 180 degrees, not what the bent coordinate makes of it.
    for phi in [PI, -PI + 1e-3, 3.0] {
        let anti = chain(phi, 1.9);
        let t = term(with_alpha(Kind::Dihedral, FOUR, 0.02), &anti);
        let reference = t.bias().components()[0].reference;
        assert!(
            (reference.abs() - phi.abs()).abs() < 1e-9,
            "{phi}: {reference}"
        );
        assert!(t.coordinates(&anti).unwrap()[0].abs() < 1e-12);
        let turned = t.coordinates(&chain(phi + 0.5, 1.9)).unwrap()[0];
        assert!((turned.abs() - 0.5).abs() < 1e-9, "{phi}: {turned}");
    }
    // The force is alpha in the linear part: the gradient is that of the dihedral itself.
    let sys = chain(1.1, 1.9);
    let harmonic = term(with_alpha(Kind::Dihedral, FOUR, 0.02), &sys);
    let (a, b) = (
        t.evaluate(&sys, &ctx(&sys), false).unwrap().gradient_bohr,
        harmonic
            .evaluate(&sys, &ctx(&sys), false)
            .unwrap()
            .gradient_bohr,
    );
    assert!((&a - &b).norm_l2() < 1e-14);
}

#[test]
fn the_angle_is_smooth_through_the_line() {
    let three: &[&[usize]] = &[&[0], &[1], &[2]];
    let at = |theta: f64| chain(0.4, theta);
    let t = term(with_alpha(Kind::Angle, three, -0.03), &at(2.0));
    let rounded = |theta: f64| t.coordinates(&at(theta)).unwrap()[0];
    // The angle itself away from 0 and 180 degrees: to 0.1 degrees from 8 to 172, to 0.02
    // from 30 to 150.
    for (degrees, within) in [
        (8.0, 0.1),
        (30.0, 0.021),
        (109.5, 0.01),
        (150.0, 0.021),
        (172.0, 0.1),
    ] {
        let theta = degrees * DEG;
        assert!((rounded(theta) - theta).abs() < within * DEG, "{degrees}");
    }
    // Its largest value, on the line, where its gradient is zero and its Hessian finite.
    let top = PI - ANGLE_ROUNDING.atan();
    assert!((rounded(PI) - top).abs() < 1e-12);
    let line = t.evaluate(&at(PI), &ctx(&at(PI)), true).unwrap();
    assert!(line.gradient_bohr.norm_l2() < 1e-14);
    let h = line.hessian_bohr.unwrap();
    let largest = (0..12).fold(0.0_f64, |m, i| m.max(h[(i, i)].abs()));
    assert!(
        largest.is_finite() && largest > 0.0 && largest < 10.0,
        "{largest}"
    );
    // The slope sin(theta) / sqrt(sin^2 + e^2): within 1 % of one 8 degrees from the line.
    let slope = |theta: f64| (rounded(theta + 1e-6) - rounded(theta - 1e-6)) / 2e-6;
    assert!((slope(172.0 * DEG) - 1.0).abs() < 0.011);
    let e = ANGLE_ROUNDING;
    let near = 179.0 * DEG;
    assert!((slope(near) - near.sin() / (near.sin().powi(2) + e * e).sqrt()).abs() < 1e-6);
    for degrees in [1.0, 40.0, 175.0, 179.9, 180.0] {
        let c = check_term(&t, &at(degrees * DEG), 1e-5).unwrap();
        assert!(c.passes(5e-7), "{degrees}: {c:?}");
    }
    // Groups stand for their centroids.
    let grouped = term(
        with_alpha(Kind::Angle, &[&[0], &[1], &[2, 3]], 0.01),
        &at(2.0),
    );
    let c = check_term(&grouped, &at(2.0), 1e-5).unwrap();
    assert!(c.passes(1e-7), "{c:?}");
}

/// A centre at the height `h` (Angstrom) over three neighbours at 0.944 Angstrom from the
/// axis: ammonia for `h = 0.3642`.
fn pyramid(h: f64) -> MolecularSystem {
    let r = 0.944;
    let corner = |k: f64| {
        let a = 2.0 * PI * k / 3.0 + 0.2;
        [r * a.cos(), r * a.sin(), 0.0]
    };
    let mut pos = vec![[0.0, 0.0, h], corner(0.0), corner(1.0), corner(2.0)];
    // Tilt the plane a little so that nothing is along an axis.
    for p in &mut pos {
        *p = [p[0] + 0.1 * p[2], p[1] - 0.05 * p[2], p[2] + 0.07 * p[0]];
    }
    MolecularSystem::new(
        vec![Element::N, Element::H, Element::H, Element::H],
        &positions::<Angstrom>(&pos),
        SpinCharge::default(),
        None,
    )
    .unwrap()
}

#[test]
fn the_out_of_plane_coordinates_are_smooth_through_the_plane() {
    // Ammonia itself, untilted: N-H 1.012 Angstrom, H-N-H 107.8 degrees.
    let ammonia = MolecularSystem::new(
        vec![Element::N, Element::H, Element::H, Element::H],
        &positions::<Angstrom>(&[
            [0.0, 0.0, 0.3642],
            [0.9441, 0.0, 0.0],
            [-0.47205, 0.81762, 0.0],
            [-0.47205, -0.81762, 0.0],
        ]),
        SpinCharge::default(),
        None,
    )
    .unwrap();
    let centre: &[&[usize]] = &[&[0], &[1, 2, 3]];
    let height = term(with_alpha(Kind::OutOfPlane, centre, 0.01), &ammonia);
    let angle = term(with_alpha(Kind::OutOfPlaneAngle, centre, 0.01), &ammonia);
    let h = height.coordinates(&ammonia).unwrap()[0];
    let omega = angle.coordinates(&ammonia).unwrap()[0];
    assert!((h / A2B - 0.3642).abs() < 1e-4, "{}", h / A2B);
    assert!((omega / DEG - 21.09).abs() < 0.01, "{}", omega / DEG);
    // Two neighbours swapped: the other sign. Four groups: the same as one group of three.
    let swapped = term(
        with_alpha(Kind::OutOfPlane, &[&[0], &[2, 1, 3]], 0.01),
        &ammonia,
    );
    assert!((swapped.coordinates(&ammonia).unwrap()[0] + h).abs() < 1e-14);
    let four = term(
        with_alpha(Kind::OutOfPlane, &[&[0], &[1], &[2], &[3]], 0.01),
        &ammonia,
    );
    assert!((four.coordinates(&ammonia).unwrap()[0] - h).abs() < 1e-14);
    // gamma: the span is the height (the angle) of the structure.
    let pushed_down = term(pushed(Kind::OutOfPlane, centre, 30.0), &ammonia);
    assert_eq!(
        pushed_down.bias().components()[0].strength,
        Some(Strength::Gamma {
            kj_mol: 30.0,
            calibration: Calibration::Span(h)
        })
    );
    // A planar structure has no span of its own.
    let flat = pyramid(0.0);
    let refused = spec(vec![pushed(Kind::OutOfPlane, centre, 30.0)])
        .build(&flat)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("span="), "{refused}");
    // Derivatives above, in, and below the plane.
    for t in [&height, &angle] {
        for h in [0.36, 0.05, 0.0, -0.2] {
            let c = check_term(t, &pyramid(h), 1e-5).unwrap();
            assert!(c.passes(2e-7), "{} at {h}: {c:?}", t.describe(&ammonia));
        }
        let (above, below) = (
            t.coordinates(&pyramid(0.2)).unwrap()[0],
            t.coordinates(&pyramid(-0.2)).unwrap()[0],
        );
        assert!(above > 0.0 && below < 0.0);
        assert!(t.coordinates(&pyramid(0.0)).unwrap()[0].abs() < 1e-12);
    }
    // Collinear neighbours: no plane.
    let line = MolecularSystem::new(
        vec![Element::N, Element::H, Element::H, Element::H],
        &positions::<Angstrom>(&[
            [0.0, 0.5, 0.3],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]),
        SpinCharge::default(),
        None,
    )
    .unwrap();
    let why = height
        .evaluate(&line, &ctx(&line), false)
        .unwrap_err()
        .to_string();
    assert!(why.contains("collinear"), "{why}");
}

#[test]
fn the_small_coordinates_pass_the_term_checks_in_cells() {
    let components = [
        (
            "centroid",
            pushed(Kind::Centroid, &[&[0, 1, 2], &[3, 4, 5]], 100.0),
        ),
        ("pair", pushed(Kind::Pair, &[&[0], &[3]], -60.0)),
        (
            "angle",
            with_alpha(Kind::Angle, &[&[0], &[1], &[2, 3]], 0.02),
        ),
        (
            "dihedral",
            pushed(Kind::Dihedral, &[&[0], &[1], &[2], &[3]], 25.0),
        ),
        (
            "oop",
            with_alpha(Kind::OutOfPlane, &[&[5], &[0, 1, 2]], 0.01),
        ),
        (
            "oop_angle",
            with_alpha(Kind::OutOfPlaneAngle, &[&[5], &[0], &[1], &[2, 3]], 0.01),
        ),
    ];
    for (name, component) in components {
        let mut with_target = component.clone();
        with_target.strength = Some(SpecStrength::Alpha(0.02));
        with_target.target = Some(Target::Fixed(1.3));
        let mut walled = component.clone();
        walled.wall = Some(Wall {
            lower: Some(1.0),
            upper: Some(1.6),
            k: 0.05,
            soft: 0.1,
        });
        for c in [component, with_target, walled] {
            for axes in [None, Some([true, false, false]), Some([true, true, true])] {
                let sys = system(&AT_FACES, axes.map(skewed));
                let t = term(c.clone(), &sys);
                assert_eq!(t.frame(), Frame::Invariant);
                assert_eq!(t.history(), History::Static);
                let check = check_term(&t, &sys, 1e-5).unwrap();
                assert!(check.passes(1e-6), "{name} {axes:?}: {check:?}");
                if axes.is_some() {
                    let out = t.evaluate(&sys, &ctx(&sys), false).unwrap();
                    let numeric = numerical_term_stress(&t, &sys, &ctx(&sys), 1e-5).unwrap();
                    let analytic = out.stress.unwrap();
                    for a in 0..3 {
                        for b in 0..3 {
                            assert!((analytic[a][b] - numeric[a][b]).abs() < 1e-9, "{name}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn rigid_motions_do_not_change_any_coordinate() {
    let sys = system(&MOLECULE, None);
    let (s, c) = 0.7_f64.sin_cos();
    let mut moved = sys.clone();
    for a in sys.atoms() {
        let p = sys.position(a).value();
        moved.set_position(
            a,
            Position::new([
                c * p[0] - s * p[1] + 1.3,
                s * p[0] + c * p[1] - 0.7,
                p[2] + 2.1,
            ]),
        );
    }
    let two: &[&[usize]] = &[&[0, 1, 2], &[3, 4, 5]];
    let components = [
        pushed(Kind::WeightedMean, two, 100.0),
        pushed(Kind::Centroid, two, 100.0),
        with_alpha(Kind::Coordination, two, 0.01),
        with_alpha(Kind::Angle, &[&[0], &[1], &[3]], 0.01),
        with_alpha(Kind::Dihedral, &[&[0], &[1], &[3], &[4]], 0.01),
        with_alpha(Kind::OutOfPlane, &[&[0], &[1, 3, 4]], 0.01),
        with_alpha(Kind::OutOfPlaneAngle, &[&[0], &[1, 3, 4]], 0.01),
    ];
    for component in components {
        // Built on the first structure: the reference of the dihedral is its angle there.
        let t = term(component, &sys);
        let (a, b) = (
            t.coordinates(&sys).unwrap()[0],
            t.coordinates(&moved).unwrap()[0],
        );
        assert!((a - b).abs() < 1e-12, "{}: {a} {b}", t.describe(&sys));
        assert!((energy(&t, &sys) - energy(&t, &moved)).abs() < 1e-13);
    }
}

#[test]
fn the_third_derivatives_are_those_of_the_hessian() {
    let sys = system(&MOLECULE, None);
    let mut cut = pushed(Kind::WeightedMean, &[&[0, 1, 2], &[3, 4, 5]], 150.0);
    cut.p = 4.0;
    cut.cut = Some([3.0 * A2B, 5.0 * A2B]);
    let components = [
        cut,
        with_alpha(Kind::Angle, &[&[0], &[1], &[3]], 0.03),
        pushed(Kind::Dihedral, &[&[0], &[1], &[3], &[4]], 30.0),
        with_alpha(Kind::OutOfPlaneAngle, &[&[0], &[1, 3, 4]], 0.03),
    ];
    let patterns: Vec<Col<f64>> = (0..3)
        .map(|k| Col::from_fn(18, |i| (0.7 * (i + 1) as f64 + 1.9 * f64::from(k)).sin()))
        .collect();
    let triples = [[0, 0, 2], [0, 1, 2], [1, 1, 1]];
    for component in components {
        let t = term(component, &sys);
        let found = t
            .cubic_contractions(&sys, &ctx(&sys), &patterns, &triples)
            .unwrap()
            .unwrap();
        let x = sys.coords_flat_bohr();
        let hessian = |shift: f64, along: &Col<f64>| {
            let moved = Col::from_fn(18, |i| x[i] + shift * along[i]);
            let s = sys.with_flat_coords_bohr(&moved).unwrap();
            t.evaluate(&s, &ctx(&s), true)
                .unwrap()
                .hessian_bohr
                .unwrap()
        };
        let h = 1e-4;
        for (tr, value) in triples.iter().zip(&found) {
            let (up, down) = (hessian(h, &patterns[tr[2]]), hessian(-h, &patterns[tr[2]]));
            let mut expected = 0.0;
            for i in 0..18 {
                for j in 0..18 {
                    expected += patterns[tr[0]][i] * (up[(i, j)] - down[(i, j)]) / (2.0 * h)
                        * patterns[tr[1]][j];
                }
            }
            assert!(
                (value - expected).abs() <= 1e-5 * expected.abs().max(1e-5),
                "{}: {value} {expected}",
                t.describe(&sys)
            );
        }
    }
}

/// Model surfaces with one barrier along a coordinate, for what `gamma` means.
#[derive(Debug, Clone)]
enum Model {
    /// `B/2 (1 - cos(n (phi - phi0)))` of the dihedral of four atoms.
    Torsion { b: f64, n: f64, phi0: f64 },
    /// `B (h^2 / h0^2 - 1)^2` of the height of atom 0 over atoms 1, 2, 3.
    Height { b: f64, h0: f64 },
    /// The same of the out-of-plane angle.
    PlaneAngle { b: f64, w0: f64 },
    /// `B ((pi - theta)^2 / d0^2 - 1)^2` of the angle of atoms 0, 1, 2 at atom 1.
    Bend { b: f64, d0: f64 },
}

impl GeometricBias for Model {
    fn name(&self) -> &str {
        "model"
    }
    fn atoms(&self) -> Vec<AtomId> {
        match self {
            Self::Bend { .. } => ids(&[0, 1, 2]),
            _ => ids(&[0, 1, 2, 3]),
        }
    }
    fn energy<T: Scalar>(&self, g: &Geom<'_, T>, _clock: Clock) -> T {
        let at = AtomId::new;
        let neighbours = [ids(&[1]), ids(&[2]), ids(&[3])];
        let well = |s: T, b: f64, s0: f64| {
            let x = s * s / T::from_f64(s0 * s0) - T::one();
            T::from_f64(b) * x * x
        };
        match self {
            Self::Torsion { b, n, phi0 } => {
                let (phi, _) = dihedral(g.d(at(1), at(0)), g.d(at(2), at(1)), g.d(at(3), at(2)));
                T::from_f64(0.5 * b)
                    * (T::one() - (T::from_f64(*n) * (phi - T::from_f64(*phi0))).cos())
            }
            Self::Height { b, h0 } => {
                well(out_of_plane_height(g, &ids(&[0]), &neighbours), *b, *h0)
            }
            Self::PlaneAngle { b, w0 } => {
                well(out_of_plane_angle(g, &ids(&[0]), &neighbours), *b, *w0)
            }
            Self::Bend { b, d0 } => {
                let theta = angle_between(g.d(at(0), at(1)), g.d(at(2), at(1)));
                well(T::from_f64(PI) - theta, *b, *d0)
            }
        }
    }
    fn frame(&self) -> Frame {
        Frame::Invariant
    }
    fn history(&self) -> History {
        History::Static
    }
}

fn spring(a: usize, b: usize, sys: &MolecularSystem) -> AdBias<KeepDistance> {
    let r = sys.distance(AtomId::new(a), AtomId::new(b)).value();
    AdBias::new(KeepDistance {
        a: ids(&[a]),
        b: ids(&[b]),
        k: Ramp::constant(2.0),
        r0: Ramp::constant(r),
    })
}

/// The minimum of the sum of `terms` that `start` runs down to: Newton steps with the
/// absolute curvatures (downhill along every direction, also past the top of a barrier) of
/// at most 0.05 Bohr, so that no barrier is jumped.
fn relaxed(terms: &[&dyn PesTerm], start: &MolecularSystem) -> MolecularSystem {
    let mut x = start.coords_flat_bohr();
    let n = x.nrows();
    for _ in 0..50_000 {
        let sys = start.with_flat_coords_bohr(&x).unwrap();
        let mut gradient = Col::<f64>::zeros(n);
        let mut hessian = faer::Mat::<f64>::zeros(n, n);
        for t in terms {
            let out = t.evaluate(&sys, &ctx(&sys), true).unwrap();
            gradient += &out.gradient_bohr;
            hessian += out.hessian_bohr.unwrap();
        }
        if gradient.iter().all(|g| g.abs() < 1e-10) {
            return sys;
        }
        let (values, vectors) = symmetric_eigen(&hessian).unwrap();
        let mut step = Col::<f64>::zeros(n);
        for (k, value) in values.iter().enumerate() {
            let along: f64 = (0..n).map(|i| vectors[(i, k)] * gradient[i]).sum();
            let curvature = value.abs().max(1e-3);
            for (i, moved) in step.iter_mut().enumerate() {
                *moved -= along / curvature * vectors[(i, k)];
            }
        }
        let length = step.norm_l2();
        if length > 0.05 {
            step *= faer::Scale(0.05 / length);
        }
        x += &step;
    }
    panic!("the model did not relax");
}

#[test]
fn gamma_is_the_barrier_of_a_torsion_that_the_force_removes() {
    // A threefold torsion with the barrier B, the chain held by springs; the start is in the
    // well at phi = 0.3 (the phase of the model is put there).
    let barrier = 12.0 * KJ;
    let start = chain(0.3, 1.9);
    let phi_start = dihedral_of(&start);
    let model = AdBias::new(Model::Torsion {
        b: barrier,
        n: 3.0,
        phi0: phi_start,
    });
    let springs: Vec<AdBias<KeepDistance>> = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]
        .iter()
        .map(|&(a, b)| spring(a, b, &start))
        .collect();
    let run = |component: ComponentSpec| {
        let force = term(component, &start);
        let mut terms: Vec<&dyn PesTerm> = vec![&model, &force];
        terms.extend(springs.iter().map(|s| s as &dyn PesTerm));
        let end = relaxed(&terms, &start);
        force.coordinates(&end).unwrap()[0] / DEG
    };
    // The well ends 60 degrees from its minimum; the largest slope of the model is 30.
    for (factor, crossed) in [(0.5, false), (0.99, false), (1.01, true), (2.0, true)] {
        let turned = run(pushed(Kind::Dihedral, FOUR, factor * 12.0));
        eprintln!("torsion, n = 3: gamma = {factor} B turns the dihedral by {turned:.2} degrees");
        if crossed {
            // Nothing holds it after the barrier: it is turned to where the coordinate
            // bends back, 165 to 167 degrees from the start.
            assert!((-167.0..-150.0).contains(&turned), "{factor}: {turned}");
        } else {
            assert!((-30.5..0.0).contains(&turned), "{factor}: {turned}");
        }
        // The other sense with the other sign.
        let back = run(pushed(Kind::Dihedral, FOUR, -factor * 12.0));
        assert!((back + turned).abs() < 0.05, "{factor}: {back} {turned}");
    }
    // The proposal's work rule, alpha = gamma / span, leaves the barrier at gamma = B: it
    // goes at pi/2 times that.
    let work = |gamma: f64| run(with_alpha(Kind::Dihedral, FOUR, gamma * KJ / (60.0 * DEG)));
    assert!(work(12.0) > -25.0);
    assert!(work(1.5 * 12.0) > -30.5 && work(1.62 * 12.0) < -150.0);
    // With a target one barrier further the force ends in the next well.
    let mut aimed = pushed(Kind::Dihedral, FOUR, 1.5 * 12.0);
    aimed.target = Some(Target::Fixed(-120.0 * DEG));
    let turned = run(aimed);
    assert!((turned + 120.0).abs() < 1.5, "{turned}");
    // A twofold torsion (alpha = gamma per radian) and the multiplicity as a key.
    let model2 = AdBias::new(Model::Torsion {
        b: barrier,
        n: 2.0,
        phi0: phi_start,
    });
    let run2 = |gamma: f64| {
        let mut c = pushed(Kind::Dihedral, FOUR, gamma);
        c.strength = Some(SpecStrength::Gamma(
            gamma,
            Some(Calibration::Multiplicity(2.0)),
        ));
        let force = term(c, &start);
        let mut terms: Vec<&dyn PesTerm> = vec![&model2, &force];
        terms.extend(springs.iter().map(|s| s as &dyn PesTerm));
        force.coordinates(&relaxed(&terms, &start)).unwrap()[0] / DEG
    };
    let (below, above) = (run2(0.99 * 12.0), run2(1.01 * 12.0));
    eprintln!("torsion, n = 2: {below:.2} degrees at 0.99 B, {above:.2} at 1.01 B");
    assert!(below > -45.5 && above < -150.0);
}

/// The dihedral of the four atoms of a chain.
fn dihedral_of(sys: &MolecularSystem) -> f64 {
    let (atoms, x) = local_coordinates(ids(&[0, 1, 2, 3]), sys).unwrap();
    let g = Geom::new(&atoms, &x, &x, None);
    let at = AtomId::new;
    dihedral(g.d(at(1), at(0)), g.d(at(2), at(1)), g.d(at(3), at(2))).0
}

#[test]
fn gamma_is_the_barrier_of_an_inversion_within_two_percent() {
    // A quartic double well in the height (or the angle) of the centre, the neighbours held
    // by springs. The cosine rule removes its barrier at gamma = 0.980 B.
    let barrier = 24.0 * KJ;
    let start = pyramid(0.3642);
    let centre: &[&[usize]] = &[&[0], &[1, 2, 3]];
    let springs: Vec<AdBias<KeepDistance>> = [(1, 2), (1, 3), (2, 3)]
        .iter()
        .map(|&(a, b)| spring(a, b, &start))
        .collect();
    for kind in [Kind::OutOfPlane, Kind::OutOfPlaneAngle] {
        let probe = term(with_alpha(kind, centre, 1.0), &start);
        let s0 = probe.coordinates(&start).unwrap()[0];
        let model = AdBias::new(match kind {
            Kind::OutOfPlane => Model::Height { b: barrier, h0: s0 },
            _ => Model::PlaneAngle { b: barrier, w0: s0 },
        });
        let run = |component: ComponentSpec| {
            let force = term(component, &start);
            let mut terms: Vec<&dyn PesTerm> = vec![&model, &force];
            terms.extend(springs.iter().map(|s| s as &dyn PesTerm));
            probe.coordinates(&relaxed(&terms, &start)).unwrap()[0] / s0
        };
        for (factor, crossed) in [(0.5, false), (0.97, false), (0.99, true), (2.0, true)] {
            let end = run(pushed(kind, centre, factor * 24.0));
            eprintln!("double well, {kind:?}: gamma = {factor} B ends at {end:.3} of the well");
            // It stays above the inflection of the well, or ends in the other well, which
            // the tilt has made deeper and a little wider.
            if crossed {
                assert!((-1.4..-1.0).contains(&end), "{kind:?} {factor}: {end}");
            } else {
                assert!((0.57..1.0).contains(&end), "{kind:?} {factor}: {end}");
            }
        }
        // A negative gamma raises the centre: it stays on its side.
        assert!(run(pushed(kind, centre, -48.0)) > 1.0);
        // The work rule of the proposal, alpha = gamma / h0: the barrier is still there at
        // gamma = B and goes at 1.54 B.
        let work = |gamma: f64| run(with_alpha(kind, centre, gamma * KJ / s0));
        assert!(work(24.0) > 0.57 && work(1.5 * 24.0) > 0.57 && work(1.58 * 24.0) < -1.0);
    }
}

#[test]
fn a_force_on_an_angle_brings_it_to_the_line_and_holds_it_there() {
    // A double well about the linear arrangement with the barrier B: the angle is the
    // distance from the line, so the force takes the atoms to the top and no further.
    let barrier = 40.0 * KJ;
    let start = chain(0.4, 115.0 * DEG);
    let three: &[&[usize]] = &[&[0], &[1], &[2]];
    let true_angle = |sys: &MolecularSystem| {
        let (atoms, x) = local_coordinates(ids(&[0, 1, 2]), sys).unwrap();
        let g = Geom::new(&atoms, &x, &x, None);
        angle_between(
            g.d(AtomId::new(0), AtomId::new(1)),
            g.d(AtomId::new(2), AtomId::new(1)),
        )
    };
    let d0 = PI - true_angle(&start);
    assert!((d0 / DEG - 65.0).abs() < 1e-9);
    let model = AdBias::new(Model::Bend { b: barrier, d0 });
    let springs = [spring(0, 1, &start), spring(1, 2, &start)];
    let run = |gamma: f64| {
        let force = term(pushed(Kind::Angle, three, gamma), &start);
        let terms: Vec<&dyn PesTerm> = vec![&model, &force, &springs[0], &springs[1]];
        true_angle(&relaxed(&terms, &start)) / DEG
    };
    // Opening needs a negative gamma. Below the barrier the angle opens a little.
    let (low, near) = (run(-20.0), run(-0.97 * 40.0));
    eprintln!("bend: {low:.2} degrees at -0.5 B, {near:.2} at -0.97 B");
    assert!(
        low > 115.0 && low < near && near < 180.0 - 0.577 * 65.0 + 1.0,
        "{low} {near}"
    );
    // Above it the atoms come to the line, to within the rounding of the coordinate.
    for factor in [0.99, 2.0] {
        let end = run(-factor * 40.0);
        eprintln!("bend: {end:.3} degrees at -{factor} B");
        assert!(end > 179.0, "{factor}: {end}");
    }
    // A positive gamma closes the angle against the outer wall of the well.
    assert!(run(40.0) < 115.0);
}

#[test]
fn a_push_keeps_its_term_in_the_parameters_of_a_task() {
    let sys = system(&MOLECULE, None);
    let pushes = [
        Push::new(
            Kind::Dihedral,
            groups(&[&[0], &[1], &[3], &[4]]),
            PushStrength::Gamma(15.0),
        ),
        Push::new(
            Kind::Angle,
            groups(&[&[1], &[0], &[2]]),
            PushStrength::Gamma(-40.0),
        ),
        Push::new(
            Kind::OutOfPlane,
            groups(&[&[0], &[1, 3, 4]]),
            PushStrength::Gamma(30.0),
        ),
        Push::new(
            Kind::OutOfPlaneAngle,
            groups(&[&[0], &[1], &[3], &[4]]),
            PushStrength::Alpha(0.01),
        ),
        Push::new(
            Kind::Centroid,
            groups(&[&[0, 1], &[3, 4]]),
            PushStrength::Gamma(100.0),
        ),
        Push::new(
            Kind::WeightedMean,
            groups(&[&[0, 1], &[3, 4]]),
            PushStrength::Gamma(-80.0),
        ),
    ];
    let other = system(&AT_FACES, None);
    for push in pushes {
        let term = push.term(&sys).unwrap();
        // Resolved on its start, the push gives the same term from any structure, also
        // after it went through the text of a task.
        let kept = push.resolved(&sys).unwrap();
        let text = kept.to_json().to_string_compact();
        let read = Push::from_json(&JsonValue::parse(&text).unwrap()).unwrap();
        assert_eq!(read, kept, "{text}");
        let again = read.term(&other).unwrap();
        let (a, b) = (
            term.evaluate(&sys, &ctx(&sys), true).unwrap(),
            again.evaluate(&sys, &ctx(&sys), true).unwrap(),
        );
        assert!(difference(&a, &b) < 1e-14, "{text}");
        assert!(push.describe().starts_with("artificial force on the"));
        assert!(push.key().starts_with("af:"), "{}", push.key());
    }
    let dihedral = Push::new(
        Kind::Dihedral,
        groups(&[&[2], &[0], &[1], &[5]]),
        PushStrength::Gamma(15.0),
    );
    assert_eq!(dihedral.key(), "af:dihedral:3-1-2-6:+15");
    assert_eq!(
        dihedral.describe(),
        "artificial force on the dihedral 3 1 2 6 (15 kJ/mol, lowers it)"
    );
    assert!(Push::from_json(&JsonValue::parse("{\"coordinate\": \"angle\"}").unwrap()).is_err());
}

fn terms_of(flag: &str, args: &[&str], sys: &MolecularSystem) -> Vec<Arc<dyn PesTerm>> {
    let tokens: Vec<String> = args.iter().map(ToString::to_string).collect();
    crate::cli::bias::parse_bias_option(flag, &tokens)
        .unwrap()
        .iter()
        .map(|s| s.build(sys).unwrap())
        .collect()
}

#[test]
fn a_pull_stretches_a_lennard_jones_dimer_to_where_its_slope_is_the_force() {
    use crate::pes::native::LennardJones;
    use crate::pes::term::CalculatorTerm;
    let dimer = |r: f64| {
        MolecularSystem::new(
            vec![Element::from_atomic_number(18).unwrap(); 2],
            &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [r, 0.1, -0.2]]),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    };
    let lj = CalculatorTerm::new(Arc::new(LennardJones));
    // Argon as the calculator has it (UFF): the minimum at 3.817 Angstrom, 0.237 kcal/mol
    // deep. V = 4 eps ((sigma/r)^12 - (sigma/r)^6).
    let sigma = 3.817 * A2B / 2.0_f64.powf(1.0 / 6.0);
    let eps = 0.237 * Units::KCAL_MOL_TO_HARTREE;
    let slope = |r: f64| 4.0 * eps * (6.0 * (sigma / r).powi(6) - 12.0 * (sigma / r).powi(12)) / r;
    // The largest slope, at the inflection (26/7)^(1/6) sigma: 2.3964 eps / sigma.
    let largest = slope((26.0_f64 / 7.0).powf(1.0 / 6.0) * sigma);
    assert!((largest - 2.3964 * eps / sigma).abs() < 1e-4 * largest);
    let length = |sys: &MolecularSystem| sys.distance(AtomId::new(0), AtomId::new(1)).value();
    let start = dimer(3.9);
    let free = length(&relaxed(&[&lj], &start));
    assert!((free - 3.817 * A2B).abs() < 1e-7, "{free}");
    // One nanonewton in atomic units, from the SI values of the units.
    let nano_newton = 1e-9 * Units::BOHR_TO_METER / Units::HARTREE_TO_JOULE;
    assert!((nano_newton - 0.012_137_80).abs() < 1e-8);
    for fraction in [0.3, 0.7, -0.5] {
        let force = fraction * largest;
        let written = format!("{:e}", force / nano_newton);
        let pull = terms_of("-pull", &[&written, "1", "2"], &start);
        assert_eq!(pull[0].name(), "pulling_force");
        let r = length(&relaxed(&[&lj, pull[0].as_ref()], &start));
        // To the gradient that the relaxation stops at.
        assert!(
            (slope(r) - force).abs() < 2e-10,
            "{fraction}: {} {force}",
            slope(r)
        );
        assert_eq!(r > free, fraction > 0.0, "{fraction}: {r} {free}");
    }
}

#[test]
fn pull_is_the_force_of_lmefp_in_nanonewton_and_shares_it_over_a_centroid() {
    let sys = system(&MOLECULE, None);
    let total = |flag: &str, args: &[&str]| {
        let mut out = empty_output(&sys, true);
        for t in terms_of(flag, args, &sys) {
            add_output(&mut out, &t.evaluate(&sys, &ctx(&sys), true).unwrap());
        }
        out
    };
    // One pair: -lmefpv2 in pN; two pairs: -lmefp gives each half the force.
    let d = difference(
        &total("-lmefpv2", &["1500", "1,4"]),
        &total("-pull", &["1.5", "1", "4"]),
    );
    assert!(d < 1e-14, "{d}");
    let d = difference(
        &total("-lmefp", &["1500", "1,4", "2,5"]),
        &total("-pull", &["0.75", "1", "4", "0.75", "2", "5"]),
    );
    assert!(d < 1e-14, "{d}");
    // E = -F r: a positive force lowers the energy as the atoms part.
    let out = total("-pull", &["1.5", "1", "4"]);
    let r = sys.distance(AtomId::new(0), AtomId::new(3)).value();
    let force = 1.5 * 1000.0 * Units::PN_TO_AU_FORCE;
    assert!((out.energy.value() + force * r).abs() < 1e-15);
    // Between a centroid of three atoms and an atom: each of the three carries a third.
    let out = total("-pull", &["1.5", "1-3", "4"]);
    let on = |atom: usize| {
        (0..3)
            .map(|c| out.gradient_bohr[3 * atom + c].powi(2))
            .sum::<f64>()
            .sqrt()
    };
    for atom in 0..3 {
        assert!((on(atom) - force / 3.0).abs() < 1e-15, "{atom}");
    }
    assert!((on(3) - force).abs() < 1e-15);
    // A force of zero is no term; a schedule ramps it.
    assert!(terms_of("-pull", &["0", "1", "4"], &sys).is_empty());
    let ramped = terms_of("-pull", &["1.5", "1", "4", "sched=0:0,100:1"], &sys);
    assert_eq!(ramped[0].history(), History::IterationRamp);
    let half = ramped[0]
        .evaluate(&sys, &TermContext::at_iteration(50, &sys), false)
        .unwrap();
    assert!((half.energy.value() + 0.5 * force * r).abs() < 1e-15);
}

#[test]
fn a_moving_target_takes_the_coordinate_along_while_the_barrier_is_below_gamma() {
    // The inversion model again, with the target going from the well to the other one.
    let barrier = 24.0 * KJ;
    let start = pyramid(0.3642);
    let centre: &[&[usize]] = &[&[0], &[1, 2, 3]];
    let probe = term(with_alpha(Kind::OutOfPlane, centre, 1.0), &start);
    let h0 = probe.coordinates(&start).unwrap()[0];
    let model = AdBias::new(Model::Height { b: barrier, h0 });
    let springs: Vec<AdBias<KeepDistance>> = [(1, 2), (1, 3), (2, 3)]
        .iter()
        .map(|&(a, b)| spring(a, b, &start))
        .collect();
    let run = |gamma: f64| {
        let mut c = pushed(Kind::OutOfPlane, centre, gamma);
        c.target = Some(Target::Moving(
            Schedule::new(vec![(0.0, h0), (40.0, -h0)]).unwrap(),
        ));
        let force = term(c, &start);
        assert_eq!(force.history(), History::IterationRamp);
        // Relax at every iteration of the schedule, as an optimization follows it.
        let mut sys = start.clone();
        for iteration in 0..=40 {
            let at = TermContext::at_iteration(iteration, &start);
            sys = relaxed_at(&model, &force, &springs, &sys, &at);
        }
        probe.coordinates(&sys).unwrap()[0] / h0
    };
    // Above the barrier the centre follows the target to the other well and stops there;
    // below it stays behind on its side.
    let followed = run(1.5 * 24.0);
    assert!((followed + 1.0).abs() < 0.05, "{followed}");
    let left = run(0.5 * 24.0);
    assert!(left > 0.57, "{left}");
}

/// [`relaxed`] for the model, a force, and springs at the iteration of `at`.
fn relaxed_at(
    model: &AdBias<Model>,
    force: &ArtificialForce,
    springs: &[AdBias<KeepDistance>],
    start: &MolecularSystem,
    at: &TermContext<'_>,
) -> MolecularSystem {
    struct At<'a>(&'a ArtificialForce, usize);
    impl PesTerm for At<'_> {
        fn name(&self) -> &str {
            "at"
        }
        fn evaluate(
            &self,
            sys: &MolecularSystem,
            ctx: &TermContext<'_>,
            need_hessian: bool,
        ) -> MoptResult<EvalOutput> {
            self.0.evaluate(
                sys,
                &TermContext::at_iteration(self.1, ctx.initial),
                need_hessian,
            )
        }
    }
    let force = At(force, at.iteration);
    let mut terms: Vec<&dyn PesTerm> = vec![model, &force];
    terms.extend(springs.iter().map(|s| s as &dyn PesTerm));
    relaxed(&terms, start)
}

/// The cost of one evaluation with a Hessian of the weighted mean of two fragments of fifty
/// atoms: `-ma`, the analytic path of `-af`, and automatic differentiation alone. Run with
/// `--ignored --nocapture`; the numbers are in `docs/source/bias_potentials.md`.
#[test]
#[ignore = "a measurement, not a check"]
fn timing_of_a_weighted_mean_of_two_fragments_of_fifty_atoms() {
    use std::time::Instant;
    let rows: Vec<[f64; 3]> = (0..100)
        .map(|k| {
            let (i, j, l) = (k % 5, (k / 5) % 5, k / 25);
            let w = 0.2 * (f64::from(k)).sin();
            [
                1.5 * f64::from(i) + w,
                1.5 * f64::from(j) - 0.5 * w,
                1.6 * f64::from(l) + 0.3 * w + if k >= 50 { 2.0 } else { 0.0 },
            ]
        })
        .collect();
    let sys = MolecularSystem::new(
        vec![Element::C; 100],
        &positions::<Angstrom>(&rows),
        SpinCharge::default(),
        None,
    )
    .unwrap();
    let (a, b): (Vec<usize>, Vec<usize>) = ((0..50).collect(), (50..100).collect());
    let afir = Afir::new(100.0, ids(&a), ids(&b)).unwrap();
    let analytic = term(
        pushed(Kind::WeightedMean, &[a.as_slice(), b.as_slice()], 100.0),
        &sys,
    );
    let by_ad = analytic.clone().by_automatic_differentiation();
    let time = |t: &dyn PesTerm, hessian: bool, repeats: u32| {
        let start = Instant::now();
        for _ in 0..repeats {
            t.evaluate(&sys, &ctx(&sys), hessian).unwrap();
        }
        start.elapsed().as_secs_f64() * 1e3 / f64::from(repeats)
    };
    eprintln!(
        "50 x 50 atoms, energy, gradient, and Hessian (ms): -ma {:.2}, -af wmean {:.2}, by \
         automatic differentiation {:.0}",
        time(&afir, true, 5),
        time(&analytic, true, 20),
        time(&by_ad, true, 1)
    );
    eprintln!(
        "50 x 50 atoms, energy and gradient (ms): -ma {:.3}, -af wmean {:.3}, by automatic \
         differentiation {:.1}",
        time(&afir, false, 50),
        time(&analytic, false, 50),
        time(&by_ad, false, 2)
    );
    let (x, y) = (
        analytic.evaluate(&sys, &ctx(&sys), true).unwrap(),
        by_ad.evaluate(&sys, &ctx(&sys), true).unwrap(),
    );
    assert!(difference(&x, &y) < 1e-10);
}
