//! The numbers of `-ma` (AFIR) as they were in 2.3.0, bit for bit: energy, gradient, Hessian,
//! stress, strain Hessian, and the derivatives in `gamma`, for molecules and cells, a pull, and
//! a ramp, and one whole optimization of `optmain`. The numbers below were printed by
//! `print_the_reference` (ignored; `cargo test --test afir_reference -- --ignored --nocapture`)
//! from the unmodified 2.3.0 code on x86-64 Linux. There every number must be the same in
//! every bit (a hash over the bits of all of them); on other platforms, where `powf` comes
//! from another C library, the energy and the norms are compared to `1e-13`.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use mopt_rs::cli::bias::parse_bias_option;
use mopt_rs::cli::optmain::{config_from_cli, run_with};
use mopt_rs::domain::{
    positions, Angstrom, Element, MolecularSystem, PeriodicCell, Quantity, SpinCharge, Vector3,
};
use mopt_rs::pes::registry::CalculatorRegistry;
use mopt_rs::pes::TermContext;

/// FNV-1a over the bits of `values`.
fn hash(values: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in values {
        for byte in v.to_bits().to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum::<f64>().sqrt()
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

fn system(pos: &[[f64; 3]; 6], cell: Option<PeriodicCell>) -> MolecularSystem {
    MolecularSystem::new(
        vec![
            Element::C,
            Element::H,
            Element::O,
            Element::N,
            Element::H,
            Element::C,
        ],
        &positions::<Angstrom>(pos),
        SpinCharge::default(),
        cell,
    )
    .unwrap()
}

fn orthorhombic() -> PeriodicCell {
    PeriodicCell::orthorhombic(
        Quantity::<Angstrom>::new(4.5),
        Quantity::<Angstrom>::new(6.0),
        Quantity::<Angstrom>::new(7.0),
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

/// The cases: name, structure, the arguments of `-ma`, the iteration.
fn cases() -> Vec<(&'static str, MolecularSystem, [&'static str; 3], usize)> {
    vec![
        (
            "molecule",
            system(&MOLECULE, None),
            ["150", "1-3", "4-6"],
            0,
        ),
        (
            "orthorhombic",
            system(&MOLECULE, Some(orthorhombic())),
            ["150", "1-3", "4-6"],
            0,
        ),
        ("pull", system(&MOLECULE, None), ["-80", "1,3", "5"], 0),
        (
            "ramp",
            system(&MOLECULE, None),
            ["100,400", "1-3", "4-6"],
            150,
        ),
        (
            "chain",
            system(&AT_FACES, Some(skewed([true, false, false]))),
            ["150", "1-3", "4-6"],
            0,
        ),
        (
            "slab",
            system(&AT_FACES, Some(skewed([true, true, false]))),
            ["150", "1-3", "4-6"],
            0,
        ),
        (
            "crystal",
            system(&AT_FACES, Some(skewed([true, true, true]))),
            ["150", "1-3", "4-6"],
            0,
        ),
    ]
}

/// Everything `-ma` gives at a structure, in a fixed order: (all numbers, energy, norm of the
/// gradient, norm of the Hessian).
fn numbers(sys: &MolecularSystem, args: &[&str; 3], iteration: usize) -> (Vec<f64>, f64, f64, f64) {
    let tokens: Vec<String> = args.iter().map(ToString::to_string).collect();
    let specs = parse_bias_option("-ma", &tokens).unwrap();
    assert_eq!(specs.len(), 1);
    let term = specs[0].build(sys).unwrap();
    let ctx = TermContext::at_iteration(iteration, sys);
    let plain = term.evaluate(sys, &ctx, false).unwrap();
    let out = term.evaluate(sys, &ctx, true).unwrap();
    let n = sys.dof();
    let mut all = vec![plain.energy.value(), out.energy.value()];
    all.extend(plain.gradient_bohr.iter());
    let gradient: Vec<f64> = out.gradient_bohr.iter().copied().collect();
    all.extend(&gradient);
    let h = out.hessian_bohr.as_ref().unwrap();
    let mut hessian = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            hessian.push(h[(i, j)]);
        }
    }
    all.extend(&hessian);
    if let Some(stress) = out.stress {
        all.extend(stress.iter().flatten());
    }
    if let Some(sh) = &out.strain_hessian {
        all.extend(sh.strain.iter().flatten());
        for i in 0..sh.mixed.nrows() {
            for k in 0..sh.mixed.ncols() {
                all.push(sh.mixed[(i, k)]);
            }
        }
    }
    all.extend(term.constants(&ctx));
    let d = term.constant_derivatives(sys, &ctx, true).unwrap().unwrap();
    all.extend(&d.d_energy);
    all.push(d.d2_energy[(0, 0)]);
    all.extend(d.d_gradient[0].iter());
    let dh = &d.d_hessian.as_ref().unwrap()[0];
    for i in 0..dh.nrows() {
        for j in 0..dh.ncols() {
            all.push(dh[(i, j)]);
        }
    }
    (all, out.energy.value(), norm(&gradient), norm(&hessian))
}

const ARGON: &str = "4\nargon\nAr 0.00 0.00 0.00\nAr 3.90 0.20 0.10\nAr 0.30 4.10 -0.20\n\
Ar 3.60 4.30 3.70\n";

/// One optimization of `optmain` with `-ma`: the iterations, and the two energies and the
/// positions of its last structure.
fn optimization() -> (usize, Vec<f64>) {
    let dir = std::env::temp_dir().join(format!("mopt_afir_reference_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("start.xyz");
    std::fs::write(&file, ARGON).unwrap();
    let args = [
        file.to_str().unwrap(),
        "-os",
        "lj",
        "-opt",
        "rsirfo_bfgs",
        "-ns",
        "25",
        // The start of 2.3.0.
        "-modelhess",
        "identity",
        "-ma",
        "50",
        "1,2",
        "3,4",
    ];
    let config = config_from_cli(&args).unwrap();
    let out = run_with(&config, &dir, None, &CalculatorRegistry::native())
        .unwrap()
        .remove(0);
    let summary = out.summary.unwrap();
    let mut values = vec![summary.energy.value(), summary.biased_energy.value()];
    values.extend(summary.system.coords_flat_bohr().iter());
    let _ = std::fs::remove_dir_all(&dir);
    (summary.iterations, values)
}

/// name, hash of all numbers, energy, norm of the gradient, norm of the Hessian.
const REFERENCE: &[(&str, u64, f64, f64, f64)] = &[
    (
        "molecule",
        0x2b93_e32c_e89d_8397,
        0.18179306410317006,
        0.05038895431693944,
        0.07215128155007582,
    ),
    (
        "orthorhombic",
        0xeec1_3905_d925_eb2f,
        0.020229505824358125,
        0.0544613168497639,
        0.20316277427889282,
    ),
    (
        "pull",
        0x4afe_5d12_44d9_373d,
        -0.1603262823014626,
        0.027070973026588178,
        0.011189873295892877,
    ),
    (
        "ramp",
        0xe280_e1ed_1d58_d585,
        0.2743112023670532,
        0.07603290429635892,
        0.10887051655113147,
    ),
    (
        "chain",
        0xcf96_0fb3_7cb1_fc49,
        0.13323475905184223,
        0.08413752439817465,
        0.060710505726022455,
    ),
    (
        "slab",
        0x917b_da21_f68e_2a02,
        0.13582414300624127,
        0.08681998123707517,
        0.059781136102777625,
    ),
    (
        "crystal",
        0x0f97_50c5_b1a1_3e4c,
        0.10840439566644933,
        0.03433605546818679,
        0.1174389220935132,
    ),
];

/// Iterations, hash, energy without and with the bias of the last structure.
const OPTIMIZATION: (usize, u64, f64, f64) = (
    25,
    0xf86f_342e_43dc_334c,
    0.0064643216546425705,
    0.0862195242043786,
);

#[test]
#[ignore = "prints the reference numbers; run it on unmodified code only"]
fn print_the_reference() {
    println!("const REFERENCE: &[(&str, u64, f64, f64, f64)] = &[");
    for (name, sys, args, iteration) in cases() {
        let (all, e, g, h) = numbers(&sys, &args, iteration);
        println!(
            "    (\"{name}\", 0x{:016x}, {e:?}, {g:?}, {h:?}),",
            hash(&all)
        );
    }
    println!("];");
    let (iterations, values) = optimization();
    println!(
        "const OPTIMIZATION: (usize, u64, f64, f64) = ({iterations}, 0x{:016x}, {:?}, {:?});",
        hash(&values),
        values[0],
        values[1]
    );
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-13 * a.abs().max(b.abs())
}

#[test]
fn the_numbers_of_ma_are_those_of_2_3_0() {
    let exact = cfg!(all(target_os = "linux", target_arch = "x86_64"));
    let found = cases();
    assert_eq!(found.len(), REFERENCE.len());
    for ((name, sys, args, iteration), reference) in found.iter().zip(REFERENCE) {
        assert_eq!(*name, reference.0);
        let (all, e, g, h) = numbers(sys, args, *iteration);
        if exact {
            assert_eq!(hash(&all), reference.1, "{name}: a bit of -ma changed");
            assert_eq!(e.to_bits(), reference.2.to_bits(), "{name}");
        }
        assert!(close(e, reference.2), "{name}: energy {e:?}");
        assert!(close(g, reference.3), "{name}: gradient {g:?}");
        assert!(close(h, reference.4), "{name}: Hessian {h:?}");
    }
}

#[test]
fn an_optimization_with_ma_is_that_of_2_3_0() {
    let (iterations, values) = optimization();
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        assert_eq!(iterations, OPTIMIZATION.0);
        assert_eq!(hash(&values), OPTIMIZATION.1, "a bit of the run changed");
    }
    assert!(
        (values[0] - OPTIMIZATION.2).abs() < 1e-9,
        "energy {:?}",
        values[0]
    );
    assert!(
        (values[1] - OPTIMIZATION.3).abs() < 1e-9,
        "energy with the bias {:?}",
        values[1]
    );
}
