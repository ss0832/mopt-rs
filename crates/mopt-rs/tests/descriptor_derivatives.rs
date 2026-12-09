//! The differentiable descriptors of `mopt-descriptors` on real molecules and at the symmetric
//! structures where they are least smooth: benzene (planar, all bonds equal), the chair of
//! cyclohexane, a metal over the centre of a cyclopentadienyl ring, the sandwich, the parallel
//! displaced and the T-shaped benzene dimers, a C-H bond on the axis of a ring, PMe3 on nickel,
//! toluene and tert-butylbenzene, ammonia and planar BH3, methane, and biphenyl.
//!
//! - Every descriptor of the automatic inputs of a structure (and the chain of `bla`) has a
//!   finite value and finite gradients (`-desc_gradients`), and away from the points where a
//!   descriptor is not differentiable its gradients are those of central differences.
//! - Every function of the expressions of `-ubias` has finite values, gradients and Hessians at
//!   those points, and exact gradients and Hessians (central differences) elsewhere.
//! - Values of known structures: HOMA, the puckering amplitude of the chair, the distances of
//!   the sandwich and of the metal over the ring, the moment ratios of benzene and methane,
//!   the cone angle of PMe3 and the Sterimol parameters of methyl and tert-butyl against the
//!   same definitions computed apart with sharp extrema.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use mopt_rs::analysis::geometric_descriptors::{auto_tasks, bond_graph, evaluate_task, Task};
use mopt_rs::domain::{positions, Angstrom, Element, MolecularSystem, SpinCharge, Units};
use mopt_rs::pes::bias::ExpressionBias;
use mopt_rs::pes::term_check::check_term;
use mopt_rs::pes::TermContext;

type V = [f64; 3];

fn el(z: u8) -> Element {
    Element::from_atomic_number(z).unwrap()
}

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: V) -> V {
    mul(a, 1.0 / dot(a, a).sqrt())
}
/// Two unit vectors perpendicular to `a` and to each other.
fn frame(a: V) -> (V, V) {
    let t = if a[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let b1 = unit(cross(a, t));
    (b1, cross(unit(a), b1))
}

/// A molecule (elements and positions in Angstrom) being built.
#[derive(Default, Clone)]
struct Mol {
    el: Vec<Element>,
    pos: Vec<V>,
}

impl Mol {
    fn put(&mut self, e: Element, p: V) -> usize {
        self.el.push(e);
        self.pos.push(p);
        self.pos.len() - 1
    }
    /// Three atoms on `center` at `len`, at the tetrahedral angle to the bond from `from`,
    /// turned by `phase` (rad) about that bond.
    fn umbrella(&mut self, e: Element, center: usize, from: V, len: f64, phase: f64) -> Vec<usize> {
        let c = self.pos[center];
        let axis = unit(sub(c, from));
        let (b1, b2) = frame(axis);
        let (ca, sa) = (1.0 / 3.0, (8.0f64 / 9.0).sqrt());
        (0..3)
            .map(|k| {
                let t = phase + 2.0 * PI / 3.0 * k as f64;
                let d = add(
                    mul(axis, ca),
                    mul(add(mul(b1, t.cos()), mul(b2, t.sin())), sa),
                );
                self.put(e, add(c, mul(d, len)))
            })
            .collect()
    }
    /// A ring of `n` atoms `e` of radius `r` about `c` in the plane of `u`, `v` (heights `h`
    /// along their normal), with hydrogen atoms outside at `rh` (none for 0). Returns the ring
    /// atoms.
    #[allow(clippy::too_many_arguments)]
    fn ring(
        &mut self,
        e: Element,
        n: usize,
        r: f64,
        c: V,
        u: V,
        v: V,
        h: &[f64],
        rh: f64,
    ) -> Vec<usize> {
        let w = cross(u, v);
        let atoms: Vec<usize> = (0..n)
            .map(|j| {
                let t = 2.0 * PI / n as f64 * j as f64;
                let p = add(
                    c,
                    add(
                        mul(add(mul(u, t.cos()), mul(v, t.sin())), r),
                        mul(w, h[j % h.len()]),
                    ),
                );
                self.put(e, p)
            })
            .collect();
        if rh > 0.0 {
            for j in 0..n {
                let t = 2.0 * PI / n as f64 * j as f64;
                self.put(
                    Element::H,
                    add(c, mul(add(mul(u, t.cos()), mul(v, t.sin())), rh)),
                );
            }
        }
        atoms
    }
    fn system(&self) -> MolecularSystem {
        MolecularSystem::new(
            self.el.clone(),
            &positions::<Angstrom>(&self.pos),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    }
}

const X: V = [1.0, 0.0, 0.0];
const Y: V = [0.0, 1.0, 0.0];

fn benzene_at(m: &mut Mol, c: V, u: V, v: V) -> Vec<usize> {
    m.ring(Element::C, 6, 1.39, c, u, v, &[0.0], 2.48)
}

/// Benzene, D6h, every bond 1.39 Angstrom (atoms 1-6 the ring, 7-12 hydrogen).
fn benzene() -> Mol {
    let mut m = Mol::default();
    benzene_at(&mut m, [0.0; 3], X, Y);
    m
}

/// The chair of cyclohexane: carbon atoms 0.25 Angstrom above and below their mean plane in
/// turn, bonds of 1.54 Angstrom (atoms 1-6; no hydrogen).
fn chair() -> Mol {
    let mut m = Mol::default();
    let r = (1.54f64 * 1.54 - 0.25).sqrt();
    m.ring(Element::C, 6, r, [0.0; 3], X, Y, &[0.25, -0.25], 0.0);
    m
}

/// A cyclopentadienyl ring (1-5, hydrogen 6-10) and an iron atom (11) on its axis 1.65
/// Angstrom above its centre, or moved off it by `off`.
fn half_sandwich(off: V) -> Mol {
    let mut m = Mol::default();
    m.ring(Element::C, 5, 1.20, [0.0; 3], X, Y, &[0.0], 2.28);
    m.put(el(26), add([0.0, 0.0, 1.65], off));
    m
}

/// Two benzene rings (1-6 with 7-12, 13-18 with 19-24): the second `height` above the first,
/// moved by `offset` in its plane, its plane turned by `tilt` (rad) about x.
fn dimer(height: f64, offset: f64, tilt: f64) -> Mol {
    let mut m = benzene();
    let v = [0.0, tilt.cos(), tilt.sin()];
    benzene_at(&mut m, [offset, 0.0, height], X, v);
    m
}

/// Benzene (1-12) and methane above it, its carbon (13) on the axis of the ring 3.6 Angstrom
/// above it and a hydrogen (14) pointing at the ring, the methane turned by `tilt` (rad).
fn ch_pi(tilt: f64) -> Mol {
    let mut m = benzene();
    let c = m.put(Element::C, [0.0, 0.0, 3.6]);
    let down = [tilt.sin(), 0.0, -tilt.cos()];
    m.put(Element::H, add([0.0, 0.0, 3.6], mul(down, 1.09)));
    m.umbrella(
        Element::H,
        c,
        add([0.0, 0.0, 3.6], mul(down, 1.09)),
        1.09,
        0.3,
    );
    m
}

/// PMe3 on nickel: Ni 1, P 2 2.28 Angstrom from it, the methyl carbon atoms 3, 7, 11 with
/// their hydrogen atoms, Ni-P-C 117 degrees, P-C 1.84 Angstrom.
fn pme3_ni() -> Mol {
    let mut m = Mol::default();
    m.put(el(28), [0.0; 3]);
    let p = m.put(el(15), [0.0, 0.0, 2.28]);
    let pp = m.pos[p];
    let tilt = (180.0f64 - 117.0).to_radians();
    for k in 0..3 {
        let phi = 2.0 * PI / 3.0 * k as f64;
        let d = [tilt.sin() * phi.cos(), tilt.sin() * phi.sin(), tilt.cos()];
        let c = m.put(Element::C, add(pp, mul(d, 1.84)));
        m.umbrella(Element::H, c, pp, 1.09, PI / 3.0);
    }
    m
}

/// Toluene (ring 1-6, hydrogen 7-11 on atoms 2-6, methyl carbon 12 on atom 1 and its
/// hydrogen 13-15), or tert-butylbenzene (quaternary carbon 12 and its methyl groups).
fn substituted(tert_butyl: bool) -> Mol {
    let mut m = Mol::default();
    let ring = m.ring(Element::C, 6, 1.39, [0.0; 3], X, Y, &[0.0], 0.0);
    for &a in &ring[1..] {
        let p = m.pos[a];
        m.put(Element::H, mul(p, 2.48 / 1.39));
    }
    let len = if tert_butyl { 1.54 } else { 1.51 };
    let c = m.put(Element::C, [1.39 + len, 0.0, 0.0]);
    let ipso = m.pos[ring[0]];
    if tert_butyl {
        for me in m.umbrella(Element::C, c, ipso, 1.54, PI / 2.0) {
            let pc = m.pos[c];
            m.umbrella(Element::H, me, pc, 1.09, PI / 3.0);
        }
    } else {
        m.umbrella(Element::H, c, ipso, 1.09, PI / 2.0);
    }
    m
}

/// Ammonia (N 1, H 2-4; H-N-H about 107 degrees) or planar BH3.
fn three_neighbours(planar: bool) -> Mol {
    let mut m = Mol::default();
    let (e, len, down): (Element, f64, f64) = if planar {
        (el(5), 1.19, 0.0)
    } else {
        (Element::N, 1.012, 0.381)
    };
    m.put(e, [0.0; 3]);
    let r = (len * len - down * down).sqrt();
    for k in 0..3 {
        let t = 2.0 * PI / 3.0 * k as f64;
        m.put(Element::H, [r * t.cos(), r * t.sin(), -down]);
    }
    m
}

/// Methane, Td (C 1, H 2-5).
fn methane() -> Mol {
    let mut m = Mol::default();
    m.put(Element::C, [0.0; 3]);
    let s = 1.09 / 3f64.sqrt();
    for p in [[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]] {
        m.put(Element::H, p);
    }
    m
}

/// Biphenyl (rings 1-6 and 12-17) with its rings turned by `torsion` (rad) about the bond.
fn biphenyl(torsion: f64) -> Mol {
    let mut m = Mol::default();
    let a = m.ring(Element::C, 6, 1.39, [0.0; 3], X, Y, &[0.0], 0.0);
    for &k in &a[1..] {
        let p = m.pos[k];
        m.put(Element::H, mul(p, 2.48 / 1.39));
    }
    let v = [0.0, torsion.cos(), torsion.sin()];
    // The second ring: its atom 13 bonded to atom 1 (1.48 Angstrom), atom 13 nearest.
    let c2 = [1.39 + 1.48 + 1.39, 0.0, 0.0];
    let b = m.ring(Element::C, 6, 1.39, c2, mul(X, -1.0), v, &[0.0], 0.0);
    for &k in &b[1..] {
        let p = m.pos[k];
        m.put(Element::H, add(c2, mul(sub(p, c2), 2.48 / 1.39)));
    }
    m
}

/// A copy of `m` with every atom moved by a few hundredths of an Angstrom (deterministic),
/// away from the symmetric structure.
fn shaken(m: &Mol) -> Mol {
    let mut out = m.clone();
    for (i, p) in out.pos.iter_mut().enumerate() {
        for (c, x) in p.iter_mut().enumerate() {
            let s = ((i * 7 + c * 13) as f64 * 1.37).sin();
            *x += 0.03 * s;
        }
    }
    out
}

/// The tasks of the automatic inputs of every geometric descriptor (and Sterimol on `sterimol`).
fn tasks(sys: &MolecularSystem, sterimol: &[(usize, usize)]) -> Vec<Task> {
    let all: Vec<_> = mopt_descriptors::registry::geometric().collect();
    let graph = bond_graph(sys).unwrap();
    auto_tasks(sys, &graph, &all, sterimol)
}

/// Light grids for the derivatives of the descriptors on grids (as the tests of the crate).
fn light() -> Vec<(String, f64)> {
    vec![("points".into(), 300.0), ("spacing".into(), 0.4)]
}

/// Every task of `sys` has finite values and gradients; with `exact`, the gradients agree with
/// central differences of the values. Returns the number of components checked.
fn check_tasks(
    label: &str,
    sys: &MolecularSystem,
    tasks: &[Task],
    exact: bool,
    failures: &mut Vec<String>,
) -> usize {
    let o = light();
    let h = 1e-5;
    let mut checked = 0;
    for t in tasks {
        let at = evaluate_task(sys, t, &o, true);
        let name = format!("{label}: {}({})", t.descriptor.name, t.atoms_label());
        let values = match &at.values {
            Ok(v) => v.clone(),
            Err(e) => {
                failures.push(format!("{name}: no value: {e}"));
                continue;
            }
        };
        if let Some(k) = values.iter().position(|v| !v.is_finite()) {
            failures.push(format!("{name}: component {k} is {}", values[k]));
            continue;
        }
        let grads = at.gradients.unwrap();
        for (k, g) in grads.iter().enumerate() {
            checked += 1;
            if g.iter().any(|(_, d)| d.iter().any(|x| !x.is_finite())) {
                failures.push(format!(
                    "{name} [{k}]: a gradient that is not finite: {g:?}"
                ));
                continue;
            }
            if !exact {
                continue;
            }
            let scale = g
                .iter()
                .flat_map(|(_, d)| d.iter())
                .fold(1e-8f64, |m, x| m.max(x.abs()));
            let mut worst = 0.0f64;
            for &(a, d) in g {
                for c in 0..3 {
                    let moved = |s: f64| {
                        let mut x = sys.coords_flat_bohr();
                        x[3 * a + c] += s;
                        let y = sys.with_flat_coords_bohr(&x).unwrap();
                        evaluate_task(&y, t, &o, false).values.unwrap()[k]
                    };
                    let fd = (moved(h) - moved(-h)) / (2.0 * h);
                    worst = worst.max((fd - d[c]).abs());
                }
            }
            if worst > 1e-5 * scale + 1e-9 {
                failures.push(format!("{name} [{k}]: gradient off central differences by {worst:.3e} (largest {scale:.3e})"));
            }
        }
    }
    checked
}

/// The bias `source` at `sys`: its value, and whether the gradient and Hessian are finite and
/// (with `exact`) those of central differences.
fn check_expression(
    label: &str,
    sys: &MolecularSystem,
    source: &str,
    exact: bool,
    failures: &mut Vec<String>,
) -> f64 {
    let term = ExpressionBias::parse(source)
        .unwrap_or_else(|e| panic!("{source}: {e}"))
        .into_term();
    let out = match term.evaluate(sys, &TermContext::at_iteration(0, sys), true) {
        Ok(o) => o,
        Err(e) => {
            failures.push(format!("{label}: {source}: {e}"));
            return f64::NAN;
        }
    };
    let e = out.energy.value();
    let hess = out.hessian_bohr.as_ref().unwrap();
    let g = &out.gradient_bohr;
    let finite = e.is_finite()
        && (0..g.nrows()).all(|i| g[i].is_finite())
        && (0..hess.nrows()).all(|i| (0..hess.ncols()).all(|j| hess[(i, j)].is_finite()));
    if !finite {
        failures.push(format!(
            "{label}: {source}: value {e}, a gradient or Hessian element not finite"
        ));
        return e;
    }
    if exact {
        let gmax = (0..g.nrows()).fold(1e-8f64, |m, i| m.max(g[i].abs()));
        let hmax = (0..hess.nrows())
            .flat_map(|i| (0..hess.ncols()).map(move |j| (i, j)))
            .fold(1e-8f64, |m, (i, j)| m.max(hess[(i, j)].abs()));
        let c = check_term(term.as_ref(), sys, 1e-5).unwrap();
        if c.gradient_error > 1e-5 * gmax + 1e-9
            || c.hessian_error > 1e-4 * hmax + 1e-7
            || c.asymmetry > 1e-8 * hmax
        {
            failures.push(format!(
                "{label}: {source}: gradient off by {:.2e} (largest {gmax:.2e}), Hessian off by {:.2e} (largest {hmax:.2e}), asymmetry {:.2e}",
                c.gradient_error, c.hessian_error, c.asymmetry
            ));
        }
    }
    e
}

const DEG: f64 = 180.0 / PI;

fn close(failures: &mut Vec<String>, what: &str, value: f64, want: f64, tol: f64) {
    eprintln!("{what}: {value:.6} (expected {want} +- {tol})");
    if (value - want).abs() > tol || !value.is_finite() {
        failures.push(format!(
            "{what}: {value} where {want} +- {tol} was expected"
        ));
    }
}

#[test]
fn the_descriptors_have_finite_and_exact_derivatives_on_real_and_symmetric_structures() {
    let mut failures = Vec::new();
    let bohr = Units::ANGSTROM_TO_BOHR;
    let mut count = 0;

    // The automatic inputs of every structure, at the symmetric structure (finite values and
    // gradients) and shaken off it (gradients against central differences).
    let structures: Vec<(&str, Mol, Vec<(usize, usize)>)> = vec![
        ("benzene", benzene(), vec![]),
        ("chair", chair(), vec![]),
        ("half sandwich", half_sandwich([0.0; 3]), vec![]),
        ("sandwich dimer", dimer(3.5, 0.0, 0.0), vec![]),
        ("parallel displaced dimer", dimer(3.4, 1.6, 0.0), vec![]),
        ("T-shaped dimer", dimer(5.0, 0.0, PI / 2.0), vec![]),
        ("C-H on the ring axis", ch_pi(0.0), vec![]),
        ("PMe3 on Ni", pme3_ni(), vec![]),
        ("toluene", substituted(false), vec![(0, 11)]),
        ("tert-butylbenzene", substituted(true), vec![(0, 11)]),
        ("ammonia", three_neighbours(false), vec![]),
        ("BH3", three_neighbours(true), vec![]),
        ("methane", methane(), vec![]),
        ("biphenyl 40", biphenyl(40f64.to_radians()), vec![]),
        ("biphenyl 0", biphenyl(0.0), vec![]),
    ];
    for (label, m, sterimol) in &structures {
        let sys = m.system();
        let mut t = tasks(&sys, sterimol);
        let names: std::collections::BTreeSet<&str> = t.iter().map(|t| t.descriptor.name).collect();
        eprintln!("{label}: {} tasks of {} descriptors", t.len(), names.len());
        if *label == "toluene" {
            t.push(Task {
                descriptor: mopt_descriptors::find("bla").unwrap(),
                args: vec![vec![11, 0, 1, 2, 3]],
            });
        }
        count += check_tasks(label, &sys, &t, false, &mut failures);
        let off = shaken(m).system();
        count += check_tasks(&format!("{label} (shaken)"), &off, &t, true, &mut failures);
    }
    eprintln!("{count} components checked");

    // The functions of -ubias: finite at the symmetric structures, exact off them.
    let ring = "[1-6]";
    let calls: Vec<(&str, Mol, Vec<String>)> = vec![
        (
            "benzene",
            benzene(),
            [
                "ring_planarity",
                "ring_max_deviation",
                "ring_inertia_planarity",
                "homa",
                "homa_en",
                "homa_geo",
                "bird_index",
                "julg_index",
                "ring_bla",
                "cp_amplitude",
                "cp_theta",
                "cp_phi",
            ]
            .iter()
            .map(|f| format!("{f}({ring})"))
            .chain([
                "poav(1, [2,6,7])".to_string(),
                "radius_of_gyration([1-12])".into(),
                "npr1([1-12])".into(),
                "npr2([1-12])".into(),
                "asphericity([1-12])".into(),
            ])
            .collect(),
        ),
        (
            "chair",
            chair(),
            [
                "ring_planarity",
                "ring_max_deviation",
                "cp_amplitude",
                "cp_theta",
                "cp_phi",
                "ring_inertia_planarity",
            ]
            .iter()
            .map(|f| format!("{f}({ring})"))
            .collect(),
        ),
        (
            "half sandwich",
            half_sandwich([0.0; 3]),
            [
                "metal_ring_distance",
                "metal_ring_height",
                "metal_ring_slip",
                "metal_ring_mean",
                "metal_ring_spread",
                "cation_pi_distance",
                "cation_pi_angle",
            ]
            .iter()
            .map(|f| format!("{f}([1-5], 11)"))
            .collect(),
        ),
        (
            "sandwich dimer",
            dimer(3.5, 0.0, 0.0),
            [
                "ring_plane_angle",
                "stack_distance",
                "stack_height",
                "stack_offset",
                "stack_slip_angle",
            ]
            .iter()
            .map(|f| format!("{f}([1-6], [13-18])"))
            .collect(),
        ),
        (
            "T-shaped dimer",
            dimer(5.0, 0.0, PI / 2.0),
            [
                "ring_plane_angle",
                "stack_height",
                "stack_offset",
                "stack_slip_angle",
            ]
            .iter()
            .map(|f| format!("{f}([1-6], [13-18])"))
            .collect(),
        ),
        (
            "C-H on the ring axis",
            ch_pi(0.0),
            ["ch_pi_distance", "ch_pi_height", "ch_pi_angle"]
                .iter()
                .map(|f| format!("{f}([1-6], 13, 14)"))
                .collect(),
        ),
        (
            "PMe3 on Ni",
            pme3_ni(),
            vec!["cone_angle(1, 2, [2-14])".to_string()],
        ),
        (
            "toluene",
            substituted(false),
            vec![
                "substituent_torsion([1-6], 12, 13)".to_string(),
                "ipso_angle([1-6], 12)".into(),
                "sterimol_l(1, 12, [12-15])".into(),
                "sterimol_b1(1, 12, [12-15])".into(),
                "sterimol_b5(1, 12, [12-15])".into(),
                "bla([12,1,2,3,4])".into(),
            ],
        ),
        (
            "methane",
            methane(),
            ["radius_of_gyration", "npr1", "npr2", "asphericity"]
                .iter()
                .map(|f| format!("{f}([1-5])"))
                .collect(),
        ),
        (
            "ammonia",
            three_neighbours(false),
            vec!["poav(1, [2-4])".to_string()],
        ),
        (
            "BH3",
            three_neighbours(true),
            vec!["poav(1, [2-4])".to_string()],
        ),
        (
            "biphenyl 0",
            biphenyl(0.0),
            vec![
                "biaryl_torsion([1-6], [12-17])".to_string(),
                "ring_plane_angle([1-6], [12-17])".into(),
            ],
        ),
    ];
    for (label, m, sources) in &calls {
        let sys = m.system();
        let off = shaken(m).system();
        for s in sources {
            let v = check_expression(label, &sys, s, false, &mut failures);
            eprintln!("{label}: {s} = {v:.6}");
            check_expression(&format!("{label} (shaken)"), &off, s, true, &mut failures);
        }
    }
    // The grid descriptors as functions (their default grids): finite at PMe3 on Ni.
    let ni = pme3_ni().system();
    for s in [
        "solid_cone_angle(1, [2-14])",
        "shielding_g(1, [2-14])",
        "buried_volume(1, [2-14])",
    ] {
        let v = check_expression("PMe3 on Ni", &ni, s, false, &mut failures);
        eprintln!("PMe3 on Ni: {s} = {v:.6}");
    }

    // Values of known structures.
    let value = |m: &Mol, s: &str| -> f64 {
        let sys = m.system();
        let term = ExpressionBias::parse(s).unwrap().into_term();
        term.evaluate(&sys, &TermContext::at_iteration(0, &sys), false)
            .unwrap()
            .energy
            .value()
    };
    // The numbering of a ring does not change the descriptors of the ring as a whole: its first
    // atom and its direction (theta goes to 180 - theta with the sign of q3, the alternation
    // changes its sign).
    for (label, m) in [
        ("benzene (shaken)", shaken(&benzene())),
        ("chair (shaken)", shaken(&chair())),
    ] {
        let orders = [
            "[2,3,4,5,6,1]",
            "[3,4,5,6,1,2]",
            "[6,5,4,3,2,1]",
            "[4,3,2,1,6,5]",
        ];
        for f in [
            "ring_planarity",
            "ring_max_deviation",
            "ring_inertia_planarity",
            "homa",
            "homa_en",
            "homa_geo",
            "bird_index",
            "julg_index",
            "cp_amplitude",
            "cp_theta",
            "ring_bla",
        ] {
            let a = value(&m, &format!("{f}([1-6])"));
            for order in orders {
                let b = value(&m, &format!("{f}({order})"));
                let same = match f {
                    "cp_theta" => (a - b).abs().min((PI - a - b).abs()),
                    "ring_bla" => (a.abs() - b.abs()).abs(),
                    _ => (a - b).abs(),
                };
                if same > 1e-9 * (1.0 + a.abs()) {
                    failures.push(format!("{label}: {f} is {a} for [1-6] and {b} for {order}"));
                }
            }
        }
    }
    let b = benzene();
    // HOMA of the CC bonds (R_opt 1.388 Angstrom, alpha 257.7): 1 - 257.7 (0.002)^2.
    close(
        &mut failures,
        "HOMA of benzene (1.39)",
        value(&b, "homa([1-6])"),
        1.0 - 257.7 * 0.002f64.powi(2),
        1e-6,
    );
    close(
        &mut failures,
        "HOMA GEO of benzene",
        value(&b, "homa_geo([1-6])"),
        0.0,
        1e-12,
    );
    close(
        &mut failures,
        "Bird I6 of benzene",
        value(&b, "bird_index([1-6])"),
        100.0,
        1e-6,
    );
    close(
        &mut failures,
        "Julg index of benzene",
        value(&b, "julg_index([1-6])"),
        1.0,
        1e-12,
    );
    close(
        &mut failures,
        "planarity of benzene",
        value(&b, "ring_planarity([1-6])"),
        0.0,
        1e-12,
    );
    close(
        &mut failures,
        "npr1 of benzene",
        value(&b, "npr1([1-12])"),
        0.5,
        1e-9,
    );
    close(
        &mut failures,
        "npr2 of benzene",
        value(&b, "npr2([1-12])"),
        0.5,
        1e-9,
    );
    close(
        &mut failures,
        "asphericity of benzene",
        value(&b, "asphericity([1-12])"),
        0.25,
        1e-9,
    );
    let ch4 = methane();
    close(
        &mut failures,
        "npr1 of methane",
        value(&ch4, "npr1([1-5])"),
        1.0,
        1e-9,
    );
    close(
        &mut failures,
        "asphericity of methane",
        value(&ch4, "asphericity([1-5])"),
        0.0,
        1e-9,
    );
    let c = chair();
    close(
        &mut failures,
        "Q of the chair (Angstrom)",
        value(&c, "cp_amplitude([1-6])") / bohr,
        (6.0f64 * 0.0625).sqrt(),
        1e-9,
    );
    let theta = value(&c, "cp_theta([1-6])") * DEG;
    close(
        &mut failures,
        "theta of the chair (deg, 0 or 180)",
        theta.min(180.0 - theta),
        0.0,
        1e-6,
    );
    let s = dimer(3.5, 0.0, 0.0);
    close(
        &mut failures,
        "sandwich: centroid distance",
        value(&s, "stack_distance([1-6], [13-18])") / bohr,
        3.5,
        1e-9,
    );
    close(
        &mut failures,
        "sandwich: offset",
        value(&s, "stack_offset([1-6], [13-18])") / bohr,
        0.0,
        1e-9,
    );
    let pd = dimer(3.4, 1.6, 0.0);
    close(
        &mut failures,
        "displaced: offset",
        value(&pd, "stack_offset([1-6], [13-18])") / bohr,
        1.6,
        1e-9,
    );
    close(
        &mut failures,
        "displaced: height",
        value(&pd, "stack_height([1-6], [13-18])") / bohr,
        3.4,
        1e-9,
    );
    let t = dimer(5.0, 0.0, PI / 2.0);
    close(
        &mut failures,
        "T-shape: plane angle (deg)",
        value(&t, "ring_plane_angle([1-6], [13-18])") * DEG,
        90.0,
        1e-6,
    );
    let hs = half_sandwich([0.0; 3]);
    close(
        &mut failures,
        "Fe over Cp: height",
        value(&hs, "metal_ring_height([1-5], 11)") / bohr,
        1.65,
        1e-9,
    );
    close(
        &mut failures,
        "Fe over Cp: slip",
        value(&hs, "metal_ring_slip([1-5], 11)") / bohr,
        0.0,
        1e-9,
    );
    close(
        &mut failures,
        "Fe over Cp: mean Fe-C",
        value(&hs, "metal_ring_mean([1-5], 11)") / bohr,
        (1.2f64.powi(2) + 1.65f64.powi(2)).sqrt(),
        1e-9,
    );
    let off = half_sandwich([0.3, 0.0, 0.0]);
    close(
        &mut failures,
        "Fe off Cp: slip",
        value(&off, "metal_ring_slip([1-5], 11)") / bohr,
        0.3,
        1e-9,
    );
    close(
        &mut failures,
        "C-H on the axis: angle (deg)",
        value(&ch_pi(0.0), "ch_pi_angle([1-6], 13, 14)") * DEG,
        180.0,
        1e-6,
    );
    close(
        &mut failures,
        "planar BH3: POAV (deg)",
        value(&three_neighbours(true), "poav(1, [2-4])") * DEG,
        0.0,
        1e-6,
    );
    close(
        &mut failures,
        "biphenyl 40: torsion (deg)",
        value(
            &biphenyl(40f64.to_radians()),
            "biaryl_torsion([1-6], [12-17])",
        )
        .abs()
            * DEG,
        40.0,
        1e-6,
    );
    // The cone of the Bondi radii about the axis Ni-P at Ni-P 2.28 Angstrom, Ni-P-C 117 degrees,
    // computed apart with sharp maxima: 132.008 degrees (Tolman's 118 degrees for PMe3 is that of
    // his models; the smooth maximum adds at most 0.3 degrees).
    close(
        &mut failures,
        "cone angle of PMe3 (deg)",
        value(&pme3_ni(), "cone_angle(1, 2, [2-14])") * DEG,
        132.008,
        0.5,
    );
    // Sterimol of the Bondi radii from the ring carbon, computed apart with sharp extrema (B1
    // over 3600 directions): methyl 3.210, 1.714, 2.228; tert-butyl 4.214, 2.858, 3.353
    // Angstrom (Verloop's tables, methyl 2.87, 1.52, 2.04 and tert-butyl 4.11, 2.59, 3.17, have
    // their own radii and bond lengths; the smooth extrema move them by at most 0.015).
    let me = substituted(false);
    let tb = substituted(true);
    let tb_all = format!("[12-{}]", tb.el.len());
    for (what, m, atoms, want) in [
        ("methyl", &me, "[12-15]".to_string(), [3.210, 1.714, 2.228]),
        ("tert-butyl", &tb, tb_all, [4.214, 2.858, 3.353]),
    ] {
        for (k, f) in ["sterimol_l", "sterimol_b1", "sterimol_b5"]
            .iter()
            .enumerate()
        {
            let v = value(m, &format!("{f}(1, 12, {atoms})")) / bohr;
            close(
                &mut failures,
                &format!("{f} of {what} (Angstrom)"),
                v,
                want[k],
                0.02,
            );
        }
    }

    assert!(
        failures.is_empty(),
        "{} failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}
