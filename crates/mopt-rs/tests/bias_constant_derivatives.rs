//! The exact derivatives in the constants of the bias options (`cli::bias_constants`,
//! `pes::bias_response`): for every built-in option, `dE/dp`, `dg/dp`, `dH/dp`, and
//! `d^2 E / dp dp'` agree with central differences of the terms built again with a constant
//! moved, and the constants without an exact derivative are named instead of differenced.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use faer::{Col, Mat};
use mopt_rs::cli::bias::BiasRegistry;
use mopt_rs::cli::bias_constants::{constant_results, option_terms, BiasConstant};
use mopt_rs::domain::{positions, Angstrom, Element, MolecularSystem, SpinCharge};
use mopt_rs::pes::bias_response::{default_step, difference_derivative};
use mopt_rs::pes::{PesTerm, TermContext};

/// Bias options with arguments for six atoms.
fn table() -> Vec<(&'static str, Vec<&'static str>)> {
    let far = "0.05,0.1,0.15,0.2";
    let near = "0.9,1.2,1.5,1.9";
    vec![
        ("-ma", vec!["100", "1,2", "3,4"]),
        ("-ma", vec!["-60", "1,2", "3,4"]),
        ("-ma", vec!["100,200", "1,2", "3,4"]),
        ("-rp", vec!["1.3", "0.9", "1,2", "3,4", "scale"]),
        ("-rp", vec!["0.7", "1.6", "1,2", "3,4", "value"]),
        (
            "-rpv2",
            vec![
                "1.2", "0.8", "1.1", "1.5", "0.7", "12", "6", "1,2", "3,4", "scale",
            ],
        ),
        (
            "-rpv2",
            vec![
                "1.2", "0.8", "1.1", "1.5", "0.7", "12", "6", "1,2", "3,4", "value",
            ],
        ),
        (
            "-rpg",
            vec!["1.0", "2.0", "0.5", "2.0", "1.0", "1,2", "3,4"],
        ),
        ("-cp", vec!["1.0", "1.0", "100", "1", "2,3,4", "5,6"]),
        ("-cp", vec!["2.5", "1.4", "40", "1", "2,3,4", "5,6"]),
        (
            "-fp",
            vec!["0.01,0.02,0.03", "2,2,3", "0.1,0.2,-0.1", "1,2"],
        ),
        ("-kp", vec!["0.1", "1.2", "1,2"]),
        ("-kp", vec!["0.1,0.2", "1.2,1.4", "1,2"]),
        ("-kpv2", vec!["0.1", "1.5", "1,2", "3,4"]),
        ("-akp", vec!["0.1", "0.3", "1.2", "1,2"]),
        ("-ka", vec!["0.1", "100", "1,2,3"]),
        ("-kav2", vec!["0.1", "100", "1", "2", "3,4"]),
        ("-up", vec!["1.0", "1,2,3"]),
        ("-kda", vec!["0.1", "30", "1,2,3,4"]),
        ("-kda", vec!["0.1", "30,60", "1,2,3,4"]),
        ("-kopa", vec!["0.1", "10", "1,2,3,4"]),
        ("-kdav2", vec!["0.1", "30", "1", "2", "3", "4,5"]),
        ("-kdac", vec!["0.1", "2", "30", "1", "2", "3", "4"]),
        ("-kopav2", vec!["0.1", "10", "1", "2", "3", "4,5"]),
        ("-vpp", vec!["0.1", "0.2", "0.1,-0.2,0.3", "1,2", "2"]),
        ("-brp", vec!["1.0", "1.0", "1.0", "0.8", "1", "2"]),
        ("-wp", vec!["1.0", "1", "2", far]),
        ("-wp", vec!["1.0", "1", "2", near]),
        ("-wwp", vec!["1.0", "z", far, "1,2"]),
        ("-vpwp", vec!["1.0", "0.1,-0.2,0.3", near, "1,2"]),
        ("-awp", vec!["1.0", "1,2", near, "3,4"]),
        ("-lmefp", vec!["100", "1,2", "3,4"]),
        ("-lmefpv2", vec!["100", "1,2"]),
        // Ellipsoids: their rotation about the bond is relaxed inside, and its response counts.
        (
            "-aerp",
            vec!["0.5", "1.3,1.1,1.2,1.0,1.4,1.2", "1.1", "1,2", "0"],
        ),
        (
            "-aerpv2",
            vec!["0.4", "0.9,0.7,1.2,0.8,1.0,0.6", "0.8", "2,1", "6"],
        ),
        // Soft bodies of two ligands: a site that is partly vacant, and one body on another.
        (
            "-softbody",
            vec![
                "1.5", "2.0", "3.0", "1.2", "0.8", "1.4", "1.3", "1,2", "6", "4", "0.7", "1.0", "0.5",
                "0.9", "0.6", "0.8", "1.6", "3,5", "0", "0",
            ],
        ),
        // Artificial forces on coordinates: every written constant of every kind.
        (
            "-af",
            vec!["wmean", "1,2", "3,4", "gamma=100", "p=8", "cut=3.0,5.0"],
        ),
        (
            "-af",
            vec![
                "wmean", "1,2", "3,4", "gamma=-60", "calib=uff", "min=1.5", "k=0.2", "soft=0.1",
            ],
        ),
        (
            "-af",
            vec![
                "centroid", "1,2", "3,4", "gamma=80", "span=1.5", "target=1.2", "width=0.1",
            ],
        ),
        (
            "-af",
            vec!["cn", "1,2", "3,4", "alpha=-0.02", "r0=1.6", "beta=4.0"],
        ),
        (
            "-af",
            vec!["cn", "1,2", "3,4", "gamma=20", "span=1.0", "r0scale=1.2"],
        ),
        (
            "-af",
            vec!["angle", "2", "1", "3", "gamma=-30", "max=150", "k=0.1"],
        ),
        (
            "-af",
            vec![
                "dihedral", "2", "1", "3", "4", "gamma=15", "n=2", "ref=20", "edge=20",
            ],
        ),
        ("-af", vec!["oop", "1", "2,3,4", "gamma=30", "span=0.4"]),
        (
            "-af",
            vec!["oop_angle", "1", "2,3,4", "alpha=0.02", "target=5"],
        ),
        (
            "-af",
            vec![
                "wmean", "1,2", "3,4", "gamma=100", "+", "centroid", "1,2", "5,6", "gamma=50",
                "weight=2", "norm=weights",
            ],
        ),
        ("-pull", vec!["1.5", "1", "4"]),
        (
            "-orient",
            vec!["cone", "0.5", "40", "1", "2", "3", "2", "soft=3"],
        ),
        ("-orient", vec!["axis", "0.3", "1", "2", "3", "2"]),
        // Terms of the user with named parameters: a coupling of two stretches and of a
        // stretch with a bend, and an anharmonic stretch.
        (
            "-ubias",
            vec![
                "kc*(dist(1,2)-r1*ang)*(dist(1,3)-r2*ang) + ka*(angle(2,1,3)-a0*deg)*(dist(1,2)-r1*ang) + k3*(dist(1,2)-r1*ang)^3",
                "kc=0.05",
                "r1=1.2",
                "r2=1.3",
                "ka=0.02",
                "a0=100",
                "k3=0.01",
            ],
        ),
        // Without exact derivatives in their constants.
        ("-smp", vec!["0.5", "1.0", "1.5", "2", "1,2"]),
        ("-metad", vec!["bond", "1.0", "0.1", "1,2"]),
        ("-nrp", vec!["0.5", "1.0", "1.5", "0.5", "1.0", "0.5"]),
        ("-ubias", vec!["0.1 * (dist(1,2) - 2)^2 + angle(1,2,3)"]),
    ]
}

/// Six atoms without symmetry.
fn six() -> MolecularSystem {
    MolecularSystem::new(
        vec![
            Element::C,
            Element::H,
            Element::O,
            Element::N,
            Element::H,
            Element::C,
        ],
        &positions::<Angstrom>(&[
            [0.31, 0.22, 0.41],
            [1.42, 0.35, 0.18],
            [0.05, 1.47, 0.63],
            [0.83, -0.21, 1.52],
            [-0.61, -0.32, -0.35],
            [2.12, 1.41, 0.97],
        ]),
        SpinCharge::default(),
        None,
    )
    .unwrap()
}

fn owned(args: &[&str]) -> Vec<String> {
    args.iter().map(|s| s.to_string()).collect()
}

/// `tokens` with the constant `c` at `value`.
fn moved(tokens: &[String], c: &BiasConstant, value: f64) -> Vec<String> {
    let mut out = tokens.to_vec();
    let mut fields: Vec<String> = tokens[c.argument].split(',').map(str::to_string).collect();
    // A named parameter `name=value` keeps its name.
    let name = fields[c.field].find('=').map_or(0, |eq| eq + 1);
    fields[c.field] = format!("{}{value}", &fields[c.field][..name]);
    out[c.argument] = fields.join(",");
    out
}

/// The sum of the energies, gradients, and Hessians of `terms`.
fn sum(
    terms: &[Arc<dyn PesTerm>],
    sys: &MolecularSystem,
    ctx: &TermContext<'_>,
) -> (f64, Col<f64>, Mat<f64>) {
    let n = sys.dof();
    let (mut e, mut g, mut h) = (0.0, Col::<f64>::zeros(n), Mat::<f64>::zeros(n, n));
    for t in terms {
        let out = t.evaluate(sys, ctx, true).unwrap();
        e += out.energy.value();
        g += &out.gradient_bohr;
        h += out.hessian_bohr.as_ref().unwrap();
    }
    (e, g, h)
}

/// Whether `a` and `b` agree to the error of a central difference.
fn close(a: f64, b: f64, scale: f64) -> bool {
    (a - b).abs() <= 3e-5 * scale.max(a.abs()).max(b.abs()) + 1e-10
}

#[test]
fn the_exact_derivatives_agree_with_differences_for_every_option() {
    let sys = six();
    let ctx = TermContext::at_iteration(7, &sys);
    let registry = BiasRegistry::new();
    let mut checked = 0;
    for (flag, args) in table() {
        let tokens = owned(&args);
        let options = vec![(flag.to_string(), tokens.clone())];
        let all = constant_results(&registry, &options, &sys, &ctx, None, true)
            .unwrap_or_else(|e| panic!("{flag} {args:?}: {e}"));
        let label = |c: &BiasConstant| format!("{flag} {args:?}, {}", c.name());
        for (i, r) in all.results.iter().enumerate() {
            let c = &r.constant;
            let h = default_step(c.value);
            let build = |v: f64| option_terms(&registry, flag, &moved(&tokens, c, v), &sys);
            // The energy and the gradient.
            let by = difference_derivative(&build, c.value, h, &sys, &ctx).unwrap();
            let d = &r.derivative;
            assert!(
                close(d.d_energy, by.d_energy, 0.0),
                "{}: dE/dp {} against {}",
                label(c),
                d.d_energy,
                by.d_energy
            );
            let scale = d.d_gradient.norm_max();
            for k in 0..sys.dof() {
                assert!(
                    close(d.d_gradient[k], by.d_gradient[k], scale),
                    "{}: dg/dp[{k}] {} against {}",
                    label(c),
                    d.d_gradient[k],
                    by.d_gradient[k]
                );
            }
            // The Hessian.
            let (_, _, up) = sum(&build(c.value + h).unwrap(), &sys, &ctx);
            let (_, _, down) = sum(&build(c.value - h).unwrap(), &sys, &ctx);
            let dh = r.d_hessian.as_ref().unwrap();
            let scale = dh.norm_max();
            for a in 0..sys.dof() {
                for b in 0..sys.dof() {
                    let want = (up[(a, b)] - down[(a, b)]) / (2.0 * h);
                    assert!(
                        close(dh[(a, b)], want, scale),
                        "{}: dH/dp[{a},{b}] {} against {want}",
                        label(c),
                        dh[(a, b)]
                    );
                }
            }
            // The second derivatives: the exact first ones with another constant moved.
            for (j, other) in all.results.iter().enumerate() {
                let o = &other.constant;
                let step = default_step(o.value);
                let first = |v: f64| {
                    let options = vec![(flag.to_string(), moved(&tokens, o, v))];
                    let at =
                        constant_results(&registry, &options, &sys, &ctx, None, false).unwrap();
                    at.results[i].derivative.d_energy
                };
                let want = (first(o.value + step) - first(o.value - step)) / (2.0 * step);
                assert!(
                    close(all.d2_energy[(i, j)], want, 0.0),
                    "{} and {}: d2E {} against {want}",
                    label(c),
                    o.name(),
                    all.d2_energy[(i, j)]
                );
                assert_eq!(all.d2_energy[(i, j)], all.d2_energy[(j, i)]);
            }
            checked += 1;
        }
    }
    assert!(checked >= 95, "{checked} constants were checked");
}

/// The third derivatives of the terms of every option along displacement patterns (what the
/// derivative of a free energy takes, `PesTerm::cubic_contractions`) are the change of their
/// Hessian along the third pattern.
#[test]
fn the_third_derivatives_agree_with_differences_of_the_hessian_for_every_option() {
    let sys = six();
    let ctx = TermContext::at_iteration(7, &sys);
    let registry = BiasRegistry::new();
    let dof = sys.dof();
    let patterns: Vec<Col<f64>> = (0..3)
        .map(|k| Col::from_fn(dof, |i| (0.9 * (i + 1) as f64 + 1.7 * k as f64).sin()))
        .collect();
    let triples = [[0, 0, 2], [0, 1, 2], [2, 1, 0], [1, 1, 1]];
    let x = sys.coords_flat_bohr();
    let h = 1e-4;
    let (mut with, mut without) = (0, Vec::new());
    for (flag, args) in table() {
        let terms = option_terms(&registry, flag, &owned(&args), &sys).unwrap();
        let mut found = vec![0.0; triples.len()];
        let mut all = true;
        for t in &terms {
            match t
                .cubic_contractions(&sys, &ctx, &patterns, &triples)
                .unwrap()
            {
                Some(part) => {
                    for (f, p) in found.iter_mut().zip(part) {
                        *f += p;
                    }
                }
                None => all = false,
            }
        }
        if !all {
            without.push(flag);
            continue;
        }
        with += 1;
        let hessian = |shift: f64, along: &Col<f64>| -> Mat<f64> {
            let moved = Col::from_fn(dof, |i| x[i] + shift * along[i]);
            let s = sys.with_flat_coords_bohr(&moved).unwrap();
            sum(&terms, &s, &TermContext::at_iteration(7, &s)).2
        };
        for (tr, value) in triples.iter().zip(&found) {
            let (up, down) = (hessian(h, &patterns[tr[2]]), hessian(-h, &patterns[tr[2]]));
            let mut want = 0.0;
            for i in 0..dof {
                for j in 0..dof {
                    want += patterns[tr[0]][i] * (up[(i, j)] - down[(i, j)]) / (2.0 * h)
                        * patterns[tr[1]][j];
                }
            }
            assert!(
                (value - want).abs() <= 2e-5 * want.abs().max(value.abs()) + 1e-9,
                "{flag} {args:?}, {tr:?}: {value} against {want}"
            );
        }
        // The order of the three patterns does not matter.
        assert!(
            (found[1] - found[2]).abs() <= 1e-10 * found[1].abs().max(1e-10),
            "{flag} {args:?}: {} and {}",
            found[1],
            found[2]
        );
    }
    eprintln!("third derivatives: {with} options with, without: {without:?}");
    // Only the options that are relaxed inside or keep a history have none.
    assert!(with >= 30, "{with}");
    for flag in &without {
        assert!(
            ["-smp", "-aerp", "-aerpv2", "-metad", "-nrp"].contains(flag),
            "{flag} has no third derivatives"
        );
    }
}

#[test]
fn the_constants_with_and_without_exact_derivatives_are_told_apart() {
    let sys = six();
    let ctx = TermContext::at_iteration(0, &sys);
    let registry = BiasRegistry::new();
    let counts = |flag: &str, args: &[&str]| {
        let options = vec![(flag.to_string(), owned(args))];
        let all = constant_results(&registry, &options, &sys, &ctx, None, false).unwrap();
        (all.results.len(), all.skipped.len())
    };
    // The collision energy; the force constant and the distance; the well depth, the
    // distance, and the angle of the cone.
    assert_eq!(counts("-ma", &["100", "1,2", "3,4"]), (1, 0));
    assert_eq!(counts("-kp", &["0.1", "1.2", "1,2"]), (2, 0));
    assert_eq!(
        counts("-cp", &["1.0", "1.0", "100", "1", "2,3,4", "5,6"]),
        (3, 0)
    );
    // The collision energy and the two ends of the cutoff of -af; its exponent is none.
    assert_eq!(
        counts(
            "-af",
            &["wmean", "1,2", "3,4", "gamma=100", "p=8", "cut=3.0,5.0"]
        ),
        (3, 1)
    );
    // The force of -pull; the constant, the angle, and the softness of a cone.
    assert_eq!(counts("-pull", &["1.5", "1", "4"]), (1, 0));
    assert_eq!(
        counts(
            "-orient",
            &["cone", "0.5", "40", "1", "2", "3", "2", "soft=3"]
        ),
        (3, 0)
    );
    // The two exponents of -rpv2 and the multiplicity of -kdac are no constants of the energy.
    let rpv2 = [
        "1.2", "0.8", "1.1", "1.5", "0.7", "12", "6", "1,2", "3,4", "scale",
    ];
    assert_eq!(counts("-rpv2", &rpv2), (5, 2));
    assert_eq!(
        counts("-kdac", &["0.1", "2", "30", "1", "2", "3", "4"]),
        (2, 1)
    );
    // A bias that is relaxed inside without derivatives in its constants, one that keeps a history, one that follows the time.
    // The named parameters of an expression are constants; its bare numbers are not found.
    assert_eq!(
        counts(
            "-ubias",
            &[
                "kc*(dist(1,2)-1.2*ang)*(dist(1,3)-r2*ang)",
                "kc=0.05",
                "r2=1.3"
            ]
        ),
        (2, 0)
    );
    assert_eq!(counts("-smp", &["0.5", "1.0", "1.5", "2", "1,2"]).0, 0);
    assert_eq!(counts("-metad", &["bond", "1.0", "0.1", "1,2"]).0, 0);
    assert_eq!(
        counts("-nrp", &["0.5", "1.0", "1.5", "0.5", "1.0", "0.5"]).0,
        0
    );
    // The reason is given.
    let options = vec![(
        "-kdac".to_string(),
        owned(&["0.1", "2", "30", "1", "2", "3", "4"]),
    )];
    let all = constant_results(&registry, &options, &sys, &ctx, None, false).unwrap();
    assert_eq!(all.skipped[0].0.argument, 1);
    assert!(
        all.skipped[0].1.contains("no derivative"),
        "{}",
        all.skipped[0].1
    );
}
