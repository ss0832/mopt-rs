//! Tests of GFN2-xTB: the multipole integrals (against quadrature, and their first and second
//! derivatives against differences), the kernels of the multipoles and the dispersion at fixed
//! charges, the gradient against central differences of the energy (closed and open shells,
//! ions, transition metals, heavy elements), the analytic Hessian against central differences
//! of the analytic gradient (closed and open shells, ions, halogens, a d-block complex, heavy
//! elements) and against second differences of the energy, the starts of the SCC, the
//! physical solution of BF4-, and the refused elements.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used)]

use faer::Col;

use super::multipole::QUAD_AXES;
use super::*;
use crate::domain::{Element, SpinCharge};

fn system(symbols: &[&str], x: &[f64], charge: i32, multiplicity: u32) -> MolecularSystem {
    let el: Vec<Element> = symbols
        .iter()
        .map(|s| Element::parse_token(s).unwrap())
        .collect();
    MolecularSystem::from_flat_bohr(
        el,
        &Col::from_fn(x.len(), |i| x[i]),
        SpinCharge {
            charge,
            multiplicity,
        },
        None,
    )
    .unwrap()
}

fn check_gradient(sys: &MolecularSystem) {
    let calc = Gfn2Xtb {
        guess: SccGuess::Sad,
        charge_tolerance: 1e-12,
        ..Gfn2Xtb::default()
    };
    let r = calc.compute(sys).unwrap();
    let x0 = sys.coords_flat_bohr();
    let h = 1.0e-4;
    let mut worst = 0.0_f64;
    let mut at = 0;
    for k in 0..x0.nrows() {
        let mut xp = x0.clone();
        xp[k] += h;
        let mut xm = x0.clone();
        xm[k] -= h;
        let ep = calc
            .compute(&sys.with_flat_coords_bohr(&xp).unwrap())
            .unwrap()
            .energy
            .total;
        let em = calc
            .compute(&sys.with_flat_coords_bohr(&xm).unwrap())
            .unwrap()
            .energy
            .total;
        let fd = (ep - em) / (2.0 * h);
        let d = (fd - r.gradient[k]).abs();
        if d > worst {
            worst = d;
            at = k;
        }
    }
    assert!(
        worst < 2.0e-7,
        "max |analytic - difference| = {worst:.3e} at {at} ({:?})",
        r.energy
    );
}

#[test]
fn gradient_of_a_closed_shell_matches_differences() {
    // Formaldehyde with a thiol (S d shells), slightly distorted.
    let sys = system(
        &["C", "O", "H", "H", "S", "H"],
        &[
            0.0, 0.0, 0.0, 0.0, 0.1, 2.28, 1.77, 0.0, -1.05, -1.75, 0.2, -1.1, 0.3, 4.9, -3.0, 1.2,
            5.6, -1.0,
        ],
        0,
        1,
    );
    check_gradient(&sys);
}

#[test]
fn gradient_of_open_shells_and_ions_matches_differences() {
    // NH2 radical, hydroxide, ammonium with water.
    let nh2 = system(
        &["N", "H", "H"],
        &[0.0, 0.0, 0.2, 0.0, 1.5, -0.9, 0.1, -1.6, -0.8],
        0,
        2,
    );
    check_gradient(&nh2);
    let oh = system(&["O", "H"], &[0.0, 0.1, 0.0, 0.2, 0.0, 1.85], -1, 1);
    check_gradient(&oh);
    let nh4 = system(
        &["N", "H", "H", "H", "H", "O", "H", "H"],
        &[
            0.0, 0.0, 0.0, 1.1, 1.1, 1.2, -1.2, -1.0, 1.1, -1.1, 1.2, -1.0, 1.15, -1.1, -1.2, 3.1,
            3.0, 3.3, 4.6, 3.2, 2.4, 2.9, 4.7, 3.9,
        ],
        1,
        1,
    );
    check_gradient(&nh4);
}

#[test]
fn gradient_with_transition_metals_and_heavy_elements_matches_differences() {
    // A high-spin iron(II) fragment with carbonyl and chloride, and molecules with I, Cs, Pb.
    let fe = system(
        &["Fe", "C", "O", "Cl", "H"],
        &[
            0.0, 0.0, 0.0, 0.1, 0.05, 3.4, 0.2, 0.1, 5.55, 4.1, 0.2, -0.3, -0.2, 3.0, -0.4,
        ],
        0,
        5,
    );
    check_gradient(&fe);
    let heavy = system(
        &["I", "C", "H", "H", "H", "Cs", "Pb", "H"],
        &[
            0.0, 0.0, 0.0, 0.1, 0.0, 4.05, 2.0, 0.1, 4.7, -1.0, 1.7, 4.8, -0.9, -1.8, 4.7, -0.3,
            0.2, -6.5, 6.0, 1.0, 0.5, 7.0, 3.9, 0.9,
        ],
        0,
        1,
    );
    check_gradient(&heavy);
}

/// `int (x - a)^i (x - b)^j (x - o)^k exp(-p (x - a)^2 - q (x - b)^2) dx` by the trapezoidal
/// rule (exact to rounding for these Gaussians on this grid).
#[allow(clippy::too_many_arguments)]
fn quadrature(i: usize, j: usize, k: usize, a: f64, b: f64, o: f64, p: f64, q: f64) -> f64 {
    let (lo, hi) = (a.min(b) - 16.0, a.max(b) + 16.0);
    let n = ((hi - lo) / 0.01).ceil() as usize;
    let h = (hi - lo) / n as f64;
    (0..=n)
        .map(|s| {
            let x = lo + h * s as f64;
            (x - a).powi(i as i32)
                * (x - b).powi(j as i32)
                * (x - o).powi(k as i32)
                * (-p * (x - a).powi(2) - q * (x - b).powi(2)).exp()
        })
        .sum::<f64>()
        * h
}

/// `<mu| prod_axis (r_axis - o_axis)^powers[axis] |nu>` of the shells `a`, `b` by quadrature.
fn by_quadrature(
    basis: &Basis,
    a: usize,
    b: usize,
    ca: [f64; 3],
    cb: [f64; 3],
    origin: [f64; 3],
    powers: [usize; 3],
) -> Vec<f64> {
    let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
    let mut out = vec![0.0; sa.nao * sb.nao];
    for row in 0..sa.nao {
        for col in 0..sb.nao {
            let mut v = 0.0;
            for pa in &sa.primitives {
                for pb in &sb.primitives {
                    for ac in &basis.components[sa.first_ao + row] {
                        for bc in &basis.components[sb.first_ao + col] {
                            let mut product =
                                pa.coefficient * pb.coefficient * ac.coefficient * bc.coefficient;
                            for axis in 0..3 {
                                product *= quadrature(
                                    ac.power[axis],
                                    bc.power[axis],
                                    powers[axis],
                                    ca[axis],
                                    cb[axis],
                                    origin[axis],
                                    pa.exponent,
                                    pb.exponent,
                                );
                            }
                            v += product;
                        }
                    }
                }
            }
            out[row * sb.nao + col] = v;
        }
    }
    out
}

fn basis_of(symbols: &[&str]) -> Basis {
    let el: Vec<&'static Gfn2Element> = symbols
        .iter()
        .map(|s| params::element(Element::parse_token(s).unwrap()).unwrap())
        .collect();
    hamiltonian::basis(&el).unwrap()
}

#[test]
fn multipole_integrals_match_quadrature() {
    // Fe (d, s, p shells) and S (s, p, d), off the axes.
    let basis = basis_of(&["Fe", "S"]);
    let x = [[0.1, -0.2, 0.05], [0.8, 0.6, 2.4]];
    let m = multipole::moment_integrals(&basis, &x);
    let ns = basis.shells.len();
    let mut worst = 0.0_f64;
    for a in 0..ns {
        for b in 0..ns {
            let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
            let (ca, cb) = (x[sa.atom], x[sb.atom]);
            // About the atom of the first shell (the column of the matrices).
            for k in 0..3 {
                let mut powers = [0; 3];
                powers[k] = 1;
                let q = by_quadrature(&basis, a, b, ca, cb, ca, powers);
                for row in 0..sa.nao {
                    for col in 0..sb.nao {
                        let (mu, nu) = (sa.first_ao + row, sb.first_ao + col);
                        let ours = m.dipole[k][(nu, mu)];
                        worst = worst.max((ours - q[row * sb.nao + col]).abs());
                    }
                }
            }
            let second: Vec<Vec<f64>> = QUAD_AXES
                .iter()
                .map(|&(p, r)| {
                    let mut powers = [0; 3];
                    powers[p] += 1;
                    powers[r] += 1;
                    by_quadrature(&basis, a, b, ca, cb, ca, powers)
                })
                .collect();
            for row in 0..sa.nao {
                for col in 0..sb.nao {
                    let (mu, nu) = (sa.first_ao + row, sb.first_ao + col);
                    let cart: [f64; 6] = std::array::from_fn(|c| second[c][row * sb.nao + col]);
                    let theta = multipole::traceless(cart);
                    for (c, t) in theta.iter().enumerate() {
                        worst = worst.max((m.quadrupole[c][(nu, mu)] - t).abs());
                    }
                }
            }
        }
    }
    assert!(worst < 1e-8, "largest difference {worst:e}");
}

#[test]
fn derivatives_of_the_multipole_integrals_match_differences() {
    // Random weights on every moment of a d-p and an s-d pair: the contracted derivative
    // against central differences of the contracted integrals.
    let basis = basis_of(&["Fe", "Cl"]);
    let x0 = [[0.1, -0.2, 0.05], [1.3, 0.9, 3.4]];
    let ns = basis.shells.len();
    for a in 0..ns {
        for b in 0..ns {
            let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
            if sa.atom != 0 || sb.atom != 1 {
                continue;
            }
            let weights: Vec<MomentWeights> = (0..sa.nao * sb.nao)
                .map(|k| {
                    let mut w = MomentWeights::default();
                    for m in 0..9 {
                        w.about_a[m] = ((7 * k + 3 * m) % 11) as f64 / 11.0 - 0.4;
                        w.about_b[m] = ((5 * k + 2 * m) % 13) as f64 / 13.0 - 0.6;
                    }
                    w
                })
                .collect();
            let contracted = |x: &[[f64; 3]; 2]| -> f64 {
                let m = multipole::moment_integrals(&basis, x);
                let mut sum = 0.0;
                for row in 0..sa.nao {
                    for col in 0..sb.nao {
                        let (mu, nu) = (sa.first_ao + row, sb.first_ao + col);
                        let w = &weights[row * sb.nao + col];
                        // Back from the traceless integrals to the Cartesian moments is not
                        // unique; contract the dipoles and the traceless quadrupoles with
                        // weights made traceless-consistent below.
                        for k in 0..3 {
                            sum += w.about_a[k] * m.dipole[k][(nu, mu)];
                            sum += w.about_b[k] * m.dipole[k][(mu, nu)];
                        }
                        let wa: [f64; 6] = std::array::from_fn(|c| w.about_a[3 + c]);
                        let wb: [f64; 6] = std::array::from_fn(|c| w.about_b[3 + c]);
                        for c in 0..6 {
                            sum += wa[c] * m.quadrupole[c][(nu, mu)];
                            sum += wb[c] * m.quadrupole[c][(mu, nu)];
                        }
                    }
                }
                sum
            };
            // The derivative routine takes the weights of the Cartesian moments: those of the
            // traceless ones mapped by the (symmetric) traceless map.
            let cart: Vec<MomentWeights> = weights
                .iter()
                .map(|w| {
                    let mut c = *w;
                    let ta = multipole::traceless(std::array::from_fn(|k| w.about_a[3 + k]));
                    let tb = multipole::traceless(std::array::from_fn(|k| w.about_b[3 + k]));
                    c.about_a[3..].copy_from_slice(&ta);
                    c.about_b[3..].copy_from_slice(&tb);
                    c
                })
                .collect();
            let g = pair_moment_gradient(&basis, a, b, x0[0], x0[1], &cart);
            let h = 1e-5;
            for k in 0..3 {
                let mut xp = x0;
                xp[0][k] += h;
                let mut xm = x0;
                xm[0][k] -= h;
                let fd = (contracted(&xp) - contracted(&xm)) / (2.0 * h);
                assert!(
                    (fd - g[k]).abs() < 1e-8 * (1.0 + fd.abs()),
                    "shells {a} {b}, axis {k}: {} vs {fd}",
                    g[k]
                );
            }
        }
    }
}

fn water_dimer_with_sulfur() -> MolecularSystem {
    system(
        &["O", "H", "H", "S", "H", "H"],
        &[
            0.0, 0.0, 0.0, 1.8, 0.1, 0.0, -0.5, 1.75, 0.1, 5.4, 0.3, 0.2, 6.0, 2.7, 0.0, 6.2, -0.4,
            2.4,
        ],
        0,
        1,
    )
}

#[test]
fn kernels_at_fixed_multipoles_and_dispersion_at_fixed_charges_match_differences() {
    let sys = water_dimer_with_sulfur();
    let calc = Gfn2Xtb::default();
    let scc = calc.scc(&sys).unwrap();
    let m = scc.multipoles.clone();
    let model = &scc.model;
    let n = model.atoms();
    // E_AES at fixed multipoles: positions and radii (through the coordination numbers).
    let aes_energy = |x: &[[f64; 3]]| -> f64 {
        let coord = Coordination::new(&model.el, x);
        let aes = Aes::new(&model.el, x, &coord.cn);
        aes.energy(&m).0
    };
    let mut grad = vec![0.0; 3 * n];
    let mut de_dcn = vec![0.0; n];
    model.aes.gradient(&m, &mut grad, &mut de_dcn);
    model.coord.contract(&de_dcn, &mut grad);
    // D4 at fixed charges, two- and three-body.
    let numbers: Vec<u8> = model.el.iter().map(|e| e.z).collect();
    let disp_energy = |x: &[[f64; 3]]| -> f64 {
        let d4 = SelfConsistentD4::new(&numbers, x).unwrap();
        let mut dummy = vec![0.0; 3 * n];
        d4.energy_potential(&m.charge).0 + d4.three_body(x, &mut dummy)
    };
    let mut dgrad = vec![0.0; 3 * n];
    model.d4.gradient(&m.charge, &mut dgrad);
    model.d4.three_body(&model.x, &mut dgrad);
    let h = 1e-5;
    for k in 0..3 * n {
        let mut xp = model.x.clone();
        xp[k / 3][k % 3] += h;
        let mut xm = model.x.clone();
        xm[k / 3][k % 3] -= h;
        let fd = (aes_energy(&xp) - aes_energy(&xm)) / (2.0 * h);
        assert!((fd - grad[k]).abs() < 1e-9, "AES {k}: {} vs {fd}", grad[k]);
        let fd = (disp_energy(&xp) - disp_energy(&xm)) / (2.0 * h);
        assert!(
            (fd - dgrad[k]).abs() < 1e-10,
            "D4 {k}: {} vs {fd}",
            dgrad[k]
        );
    }
}

#[test]
fn the_potentials_are_the_derivatives_of_the_energy_in_the_state() {
    // The Fock matrix is the derivative of the electronic energy in the density: check the
    // potentials of the multipoles and of the charges against differences of the energy in
    // the state vector.
    let sys = water_dimer_with_sulfur();
    let calc = Gfn2Xtb::default();
    let scc = calc.scc(&sys).unwrap();
    let model = &scc.model;
    let v0 = scc.state.clone();
    let energy = |v: &[f64]| -> f64 {
        let m = model.multipoles(v);
        let ns = model.shells();
        let mut e = 0.0;
        for a in 0..ns {
            for b in 0..ns {
                e += 0.5 * v[a] * model.gamma[(a, b)] * v[b];
            }
            e += model.gamma3[a] * v[a] * v[a] * v[a] / 3.0;
        }
        let (aes, axc) = model.aes.energy(&m);
        e + aes + axc + model.d4.energy_potential(&m.charge).0
    };
    let pot = model.potential(&v0);
    let (n, ns) = (model.atoms(), model.shells());
    let h = 1e-6;
    for k in 0..model.len() {
        let mut vp = v0.clone();
        vp[k] += h;
        let mut vm = v0.clone();
        vm[k] -= h;
        let fd = (energy(&vp) - energy(&vm)) / (2.0 * h);
        let ours = if k < ns {
            pot.shell[k]
        } else if k < ns + 3 * n {
            let j = k - ns;
            pot.dipole[j / 3][j % 3]
        } else {
            let j = k - ns - 3 * n;
            pot.quadrupole[j / 6][j % 6]
        };
        assert!((fd - ours).abs() < 1e-8, "component {k}: {ours} vs {fd}");
    }
}

#[test]
fn second_derivatives_of_the_multipole_integrals_match_differences() {
    // The raw derivatives against the contracted gradient, and the contracted second
    // derivatives against central differences of the contracted gradient (d-p, s-d, p-p).
    let basis = basis_of(&["Fe", "Cl"]);
    let x0 = [[0.1, -0.2, 0.05], [1.3, 0.9, 3.4]];
    let ns = basis.shells.len();
    for a in 0..ns {
        for b in 0..ns {
            let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
            if sa.atom != 0 || sb.atom != 1 {
                continue;
            }
            let weights: Vec<MomentWeights> = (0..sa.nao * sb.nao)
                .map(|k| {
                    let mut w = MomentWeights::default();
                    for m in 0..9 {
                        w.about_a[m] = ((7 * k + 3 * m) % 11) as f64 / 11.0 - 0.4;
                        w.about_b[m] = ((5 * k + 2 * m) % 13) as f64 / 13.0 - 0.6;
                    }
                    w
                })
                .collect();
            let g = pair_moment_gradient(&basis, a, b, x0[0], x0[1], &weights);
            let raw = multipole::pair_moment_derivatives(&basis, a, b, x0[0], x0[1]);
            for k in 0..3 {
                let mut sum = 0.0;
                for (w, d) in weights.iter().zip(&raw) {
                    for m in 0..9 {
                        sum += w.about_a[m] * d[m][k] + w.about_b[m] * d[9 + m][k];
                    }
                }
                assert!(
                    (sum - g[k]).abs() < 1e-12 * (1.0 + g[k].abs()),
                    "{sum} vs {}",
                    g[k]
                );
            }
            let hm = multipole::pair_moment_hessian(&basis, a, b, x0[0], x0[1], &weights);
            let h = 1e-5;
            for k in 0..3 {
                let mut xp = x0;
                xp[0][k] += h;
                let mut xm = x0;
                xm[0][k] -= h;
                let gp = pair_moment_gradient(&basis, a, b, xp[0], xp[1], &weights);
                let gm = pair_moment_gradient(&basis, a, b, xm[0], xm[1], &weights);
                for l in 0..3 {
                    let fd = (gp[l] - gm[l]) / (2.0 * h);
                    assert!(
                        (fd - hm[l][k]).abs() < 1e-7 * (1.0 + fd.abs()),
                        "shells {a} {b} ({l}, {k}): {} vs {fd}",
                        hm[l][k]
                    );
                }
            }
        }
    }
}

/// The analytic Hessian against central differences (step 5e-4 Bohr) of the analytic
/// gradient, with the SCC converged tightly: as tight as the check of GFN1-xTB's. And against
/// the Richardson extrapolation `(4 H(h/2) - H(h)) / 3` of the differences with the steps
/// 2e-3 and 1e-3 Bohr, whose error falls as the fourth power of the step: what remains of the
/// plain differences is their error of the second order, not one of the analytic Hessian.
fn check_hessian(sys: &MolecularSystem) {
    let step = 5e-4;
    let calc = Gfn2Xtb {
        charge_tolerance: 1e-12,
        hessian_step_bohr: step,
        ..Gfn2Xtb::default()
    };
    let analytic = calc.analytic_hessian_at(sys).unwrap();
    let numerical = calc.numerical_hessian_at(sys).unwrap();
    let with_step = |h: f64| {
        Gfn2Xtb {
            hessian_step_bohr: h,
            ..calc.clone()
        }
        .numerical_hessian_at(sys)
        .unwrap()
    };
    let (coarse, fine) = (with_step(2e-3), with_step(1e-3));
    let dim = analytic.nrows();
    let mut worst = 0.0_f64;
    let mut extrapolated = 0.0_f64;
    let mut at = (0, 0);
    for i in 0..dim {
        for j in 0..dim {
            let d = (analytic[(i, j)] - numerical[(i, j)]).abs();
            if d > worst {
                worst = d;
                at = (i, j);
            }
            let r = (4.0 * fine[(i, j)] - coarse[(i, j)]) / 3.0;
            extrapolated = extrapolated.max((analytic[(i, j)] - r).abs());
        }
    }
    println!(
        "max |analytic - differences| = {worst:.3e}, extrapolated {extrapolated:.3e} ({dim} \
         coordinates)"
    );
    assert!(
        extrapolated < 1e-8,
        "max |analytic - extrapolated differences| = {extrapolated:.3e}"
    );
    if worst >= 2e-6 {
        let fine = Gfn2Xtb {
            hessian_step_bohr: 0.2 * step,
            ..calc.clone()
        };
        let finer = fine.numerical_hessian_at(sys).unwrap();
        panic!(
            "max |analytic - differences| = {worst:.3e} at {at:?}: {} vs {} (step {step:e}), {} \
             (step {:e})",
            analytic[at],
            numerical[at],
            finer[at],
            0.2 * step
        );
    }
}

#[test]
fn the_analytic_hessian_of_closed_shells_matches_differences() {
    // Water, and formaldehyde with a thiol (S d shells).
    check_hessian(&system(
        &["O", "H", "H"],
        &[0.0, 0.0, 0.2, 0.0, 1.45, -0.9, 0.1, -1.5, -0.85],
        0,
        1,
    ));
    check_hessian(&system(
        &["C", "O", "H", "H", "S", "H"],
        &[
            0.0, 0.0, 0.0, 0.0, 0.1, 2.28, 1.77, 0.0, -1.05, -1.75, 0.2, -1.1, 0.3, 4.9, -3.0, 1.2,
            5.6, -1.0,
        ],
        0,
        1,
    ));
}

#[test]
fn the_analytic_hessian_of_open_shells_and_ions_matches_differences() {
    // NH2 radical, hydroxide, ammonium with water.
    check_hessian(&system(
        &["N", "H", "H"],
        &[0.0, 0.0, 0.2, 0.0, 1.5, -0.9, 0.1, -1.6, -0.8],
        0,
        2,
    ));
    check_hessian(&system(
        &["O", "H"],
        &[0.0, 0.1, 0.0, 0.2, 0.0, 1.85],
        -1,
        1,
    ));
    check_hessian(&system(
        &["N", "H", "H", "H", "H", "O", "H", "H"],
        &[
            0.0, 0.0, 0.0, 1.1, 1.1, 1.2, -1.2, -1.0, 1.1, -1.1, 1.2, -1.0, 1.15, -1.1, -1.2, 3.1,
            3.0, 3.3, 4.6, 3.2, 2.4, 2.9, 4.7, 3.9,
        ],
        1,
        1,
    ));
}

#[test]
fn the_analytic_hessian_with_halogens_and_metals_matches_differences() {
    // Chloromethane with a bromine acceptor (halogens), a high-spin iron(II) fragment with
    // carbonyl and chloride (a d-block complex, Broyden mixing), and I, Cs, Pb.
    check_hessian(&system(
        &["C", "Cl", "H", "H", "H", "Br"],
        &[
            0.0, 0.0, 0.0, 0.1, 0.05, 3.35, 1.9, 0.1, -0.7, -1.0, 1.7, -0.6, -0.9, -1.8, -0.7, 0.3,
            -0.2, 8.1,
        ],
        0,
        1,
    ));
    check_hessian(&system(
        &["Fe", "C", "O", "Cl", "H"],
        &[
            0.0, 0.0, 0.0, 0.1, 0.05, 3.4, 0.2, 0.1, 5.55, 4.1, 0.2, -0.3, -0.2, 3.0, -0.4,
        ],
        0,
        5,
    ));
    check_hessian(&system(
        &["I", "C", "H", "H", "H", "Cs", "Pb", "H"],
        &[
            0.0, 0.0, 0.0, 0.1, 0.0, 4.05, 2.0, 0.1, 4.7, -1.0, 1.7, 4.8, -0.9, -1.8, 4.7, -0.3,
            0.2, -6.5, 6.0, 1.0, 0.5, 7.0, 3.9, 0.9,
        ],
        0,
        1,
    ));
}

#[test]
fn the_hessian_matches_second_differences_of_the_energy() {
    // Water: the analytic Hessian against second differences of the energy; and symmetric.
    let sys = system(
        &["O", "H", "H"],
        &[0.0, 0.0, 0.2, 0.0, 1.45, -0.9, 0.1, -1.5, -0.85],
        0,
        1,
    );
    let calc = Gfn2Xtb {
        guess: SccGuess::Sad,
        charge_tolerance: 1e-12,
        ..Gfn2Xtb::default()
    };
    let hess = calc.hessian(&sys).unwrap();
    let x0 = sys.coords_flat_bohr();
    let e = |x: &Col<f64>| -> f64 {
        calc.compute(&sys.with_flat_coords_bohr(x).unwrap())
            .unwrap()
            .energy
            .total
    };
    let e0 = e(&x0);
    let h = 5e-3;
    let dim = x0.nrows();
    let mut worst = 0.0_f64;
    for i in 0..dim {
        for j in 0..dim {
            worst = worst.max((hess[(i, j)] - hess[(j, i)]).abs());
        }
        // The diagonal by the three-point second difference of the energy.
        let mut xp = x0.clone();
        xp[i] += h;
        let mut xm = x0.clone();
        xm[i] -= h;
        let fd = (e(&xp) - 2.0 * e0 + e(&xm)) / (h * h);
        assert!(
            (fd - hess[(i, i)]).abs() < 2e-5 * (1.0 + fd.abs()),
            "H[{i},{i}] = {} vs {fd}",
            hess[(i, i)]
        );
    }
    assert!(worst < 1e-6, "asymmetry {worst:e}");
}

#[test]
fn both_starts_give_the_same_energy() {
    let sys = water_dimer_with_sulfur();
    let calc = Gfn2Xtb {
        guess: SccGuess::Sad,
        ..Gfn2Xtb::default()
    };
    let first = calc.compute(&sys).unwrap();
    let again = calc.compute(&sys).unwrap();
    assert_eq!(first.energy.total.to_bits(), again.energy.total.to_bits());
    let calc = Gfn2Xtb::default();
    let cold = calc.compute(&sys).unwrap();
    let warm = calc.compute(&sys).unwrap();
    assert!((cold.energy.total - first.energy.total).abs() < 1.0e-11);
    assert!((cold.energy.total - warm.energy.total).abs() < 1.0e-11);
    assert!(
        warm.iterations < cold.iterations,
        "{} vs {}",
        warm.iterations,
        cold.iterations
    );
}

#[test]
fn the_anion_bf4_stays_on_the_physical_solution() {
    let r = 1.403 / 0.529_177_210_903;
    let c = r / 3f64.sqrt();
    let sys = system(
        &["B", "F", "F", "F", "F"],
        &[0.0, 0.0, 0.0, c, c, c, -c, -c, c, -c, c, -c, c, -c, -c],
        -1,
        1,
    );
    let out = Gfn2Xtb::default().compute(&sys).unwrap();
    assert!(out.charges[0] > 0.0, "{:?}", out.charges);
    assert!(
        out.charges[1..].iter().all(|q| *q < 0.0),
        "{:?}",
        out.charges
    );
    assert!((out.charges.iter().sum::<f64>() + 1.0).abs() < 1e-8);
}

#[test]
fn elements_without_parameters_are_refused() {
    let sys = system(&["Fr", "H"], &[0.0, 0.0, 0.0, 0.0, 0.0, 4.0], 0, 1);
    let err = Gfn2Xtb::default().compute(&sys).unwrap_err().to_string();
    assert!(err.contains("H to Rn"), "{err}");
}

#[test]
fn every_element_from_h_to_rn_has_parameters() {
    let symbols = element_symbols();
    assert_eq!(symbols.len(), 86);
    assert_eq!(symbols.first(), Some(&"H"));
    assert_eq!(symbols.last(), Some(&"Rn"));
    for (k, e) in params::ELEMENTS.iter().enumerate() {
        assert_eq!(usize::from(e.z), k + 1);
        // One shell per angular momentum, the valence electrons of a neutral atom.
        let mut seen = [false; 3];
        for s in e.shells {
            assert!(!seen[s.l], "Z = {}", e.z);
            seen[s.l] = true;
        }
        assert!(e.valence_electrons() > 0.0);
    }
}
