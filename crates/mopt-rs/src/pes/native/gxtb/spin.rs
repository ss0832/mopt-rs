//! Spin polarization (spec §4.10) for collinear and non-collinear magnetizations, and the
//! spin-rotation algebra of the G reference.
//!
//! `E_spin = 1/2 sum_A sum_{l, l' in A} W_ll'(A) m_l . m_l'`, `W = pa_wll_scale_A W0_ll'(Z_A)`
//! (`spin_constants_wb97mv`, by angular momenta), `m_l` the shell magnetization vectors of
//! [`super::density`]. For R the term is zero; for U and RO only `m^z` is non-zero and the form
//! is that of the program; for G the dot product makes the energy invariant under global
//! spin rotations (gxtb-rs's non-collinear form; without spin-orbit coupling no direction is
//! preferred). The potential is `w_l = sum_l' W_ll' m_l'` (a vector per shell). gxtb-rs
//! 0.5.2: `integrals/charge_stage.rs` (spin stage, `spin_coupling_value`), `m` the Mulliken
//! spin populations of `P^a - P^b` with the SCF metric ([`super::density::scf_metric`]).
//!
//! Reference key: `spin` (checked at the U densities of O2, OH, CH3).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Index loops over Cartesian components and spin indices read clearer here.
#![allow(clippy::needless_range_loop)]

use faer::{c64, Mat};

use super::basis::BasisLayout;
use super::coulomb::PopulationTerm;
use super::density::{Populations, Potentials};
use super::params::GxtbParams;
use super::scalar::GxtbScalar;

/// The spin-polarization term.
#[derive(Debug, Clone, PartialEq)]
pub struct SpinPolarization {
    /// Per atom the `n_shells(A) x n_shells(A)` matrix `W_ll'(A)` (Hartree).
    pub blocks: Vec<Mat<f64>>,
    /// The shells of every atom (global indices).
    pub atom_shells: Vec<std::ops::Range<usize>>,
}

impl SpinPolarization {
    /// Build for `layout` (geometry independent).
    ///
    /// Test (WP6): energy at the program's densities of O2 and \[CuCl4\]2- (4e-16 Eh).
    pub fn new(params: &GxtbParams, layout: &BasisLayout) -> Self {
        let blocks = layout
            .atom_shells
            .iter()
            .map(|shells| {
                let ss: Vec<_> = shells.clone().map(|s| layout.shells[s]).collect();
                let z = layout.numbers[ss.first().map_or(0, |s| s.atom)];
                let scale = params.spin_scale(z);
                Mat::from_fn(ss.len(), ss.len(), |i, j| {
                    scale * params.spin_constant(z, ss[i].l, ss[j].l)
                })
            })
            .collect();
        Self {
            blocks,
            atom_shells: layout.atom_shells.clone(),
        }
    }
}

impl PopulationTerm for SpinPolarization {
    fn label(&self) -> &'static str {
        "spin"
    }

    fn energy<T: GxtbScalar>(&self, pop: &Populations<T>) -> T {
        let mut e = T::zero();
        for (w, shells) in self.blocks.iter().zip(&self.atom_shells) {
            for (i, si) in shells.clone().enumerate() {
                for (j, sj) in shells.clone().enumerate() {
                    let (a, b) = (&pop.shell_magnetization[si], &pop.shell_magnetization[sj]);
                    e += T::from_f64(0.5 * w[(i, j)]) * (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
                }
            }
        }
        e
    }

    fn add_potentials<T: GxtbScalar>(&self, pop: &Populations<T>, out: &mut Potentials<T>) {
        for (w, shells) in self.blocks.iter().zip(&self.atom_shells) {
            for (i, si) in shells.clone().enumerate() {
                for (j, sj) in shells.clone().enumerate() {
                    let m = pop.shell_magnetization[sj];
                    for k in 0..3 {
                        out.magnetization[si][k] += T::from_f64(w[(i, j)]) * m[k];
                    }
                }
            }
        }
    }
}

/// The Pauli matrices `sigma_x, sigma_y, sigma_z` as `[[s_aa, s_ab], [s_ba, s_bb]]`.
pub fn pauli() -> [[[c64; 2]; 2]; 3] {
    let o = c64::new(0.0, 0.0);
    let one = c64::new(1.0, 0.0);
    let i = c64::new(0.0, 1.0);
    [
        [[o, one], [one, o]],
        [[o, -i], [i, o]],
        [[one, o], [o, -one]],
    ]
}

/// A per-atom initial spin texture of the G reference: unit directions of the atomic
/// magnetization, applied to the collinear guess by rotating each atom's spin blocks
/// (`-calc_opt spin_texture=...`; atoms not given keep `+z`). The Hamiltonian stays free of
/// any spin field: the texture only selects the branch the SCF converges to.
#[derive(Debug, Clone, PartialEq)]
pub struct SpinTexture {
    /// Per atom the unit direction.
    pub directions: Vec<[f64; 3]>,
}

impl SpinTexture {
    /// All atoms along `+z` (the collinear guess).
    pub fn collinear(n_atoms: usize) -> Self {
        Self {
            directions: vec![[0.0, 0.0, 1.0]; n_atoms],
        }
    }
}

/// The occupied-virtual projections of the three global spin-rotation generators
/// `-i/2 sigma_k (x) 1` of a G solution: the zero modes of its orbital Hessian, removed from
/// the response problem ([`super::response`]). Each generator is returned in the real
/// parameter layout of the G rotation space.
///
/// Spinors are the columns of `occupied` (`2n x n_occ`) and `virtual_orbitals`
/// (`2n x n_virt`), rows the `n` alpha AOs then the `n` beta AOs, orthonormal in the metric
/// `1 (x) S` (`overlap`, the metric of the SCF). The amplitude of the generator `G_k` is
/// `kappa_ai = c_a^dagger (1 (x) S) G_k c_i = -i/2 c_a^dagger (sigma_k (x) S) c_i`, the
/// first-order change of the occupied spinors being `sum_a c_a kappa_ai`; the layout is
/// `[Re kappa, Im kappa]`, each `a`-major (`index = a n_occ + i`). Not orthonormalized
/// (the rotation space does that).
///
/// Test: against the projection of the finite rotation `exp(theta G_k) c_i` (differences);
/// the `z` mode of a collinear state along `z` vanishes.
pub fn spin_rotation_modes(
    occupied: &Mat<c64>,
    virtual_orbitals: &Mat<c64>,
    overlap: &Mat<f64>,
) -> crate::error::MoptResult<Vec<Vec<f64>>> {
    let n = overlap.nrows();
    if occupied.nrows() != 2 * n || virtual_orbitals.nrows() != 2 * n {
        return Err(crate::error::MoptError::calc(format!(
            "g-xTB spin-rotation modes: spinors of {} and {} rows for {n} AOs",
            occupied.nrows(),
            virtual_orbitals.nrows()
        )));
    }
    let (n_occ, n_virt) = (occupied.ncols(), virtual_orbitals.ncols());
    // (1 (x) S) c_i per spin block.
    let s_occ = Mat::from_fn(2 * n, n_occ, |row, i| {
        let (spin, mu) = (row / n, row % n);
        let mut acc = c64::new(0.0, 0.0);
        for nu in 0..n {
            acc += occupied[(spin * n + nu, i)] * overlap[(mu, nu)];
        }
        acc
    });
    let sigma = pauli();
    Ok(sigma
        .iter()
        .map(|s| {
            let mut mode = vec![0.0; 2 * n_virt * n_occ];
            for a in 0..n_virt {
                for i in 0..n_occ {
                    // c_a^dagger (sigma (x) 1) (1 (x) S) c_i
                    let mut acc = c64::new(0.0, 0.0);
                    for t in 0..2 {
                        for u in 0..2 {
                            if s[t][u] == c64::new(0.0, 0.0) {
                                continue;
                            }
                            for mu in 0..n {
                                acc += virtual_orbitals[(t * n + mu, a)].conj()
                                    * s[t][u]
                                    * s_occ[(u * n + mu, i)];
                            }
                        }
                    }
                    let kappa = c64::new(0.0, -0.5) * acc;
                    mode[a * n_occ + i] = kappa.re;
                    mode[n_virt * n_occ + a * n_occ + i] = kappa.im;
                }
            }
            mode
        })
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::needless_range_loop)]
mod tests {
    use super::super::density::tests::{check_potentials, open_shell_fixtures, su2, Rng};
    use super::*;

    fn params() -> &'static GxtbParams {
        GxtbParams::get().unwrap()
    }

    /// The spin energy at gxtb-rs's U densities against its `spin` term (tightly converged
    /// `single_point`, the densities of its orbitals).
    #[test]
    fn the_spin_energy_is_that_of_gxtb_rs() {
        let mut worst = 0.0_f64;
        for f in open_shell_fixtures() {
            let term = SpinPolarization::new(params(), &f.s.layout);
            let pop = f.populations("spin");
            let e = term.energy(&pop);
            let dev = (e - f.breakdown("spin")).abs();
            println!(
                "{}: spin {e:.12} {:.12} {dev:.1e}",
                f.name(),
                f.breakdown("spin")
            );
            worst = worst.max(dev);
        }
        assert!(worst <= 1e-9, "{worst:e}");
    }

    /// Potentials against AD of the energy at a non-collinear magnetization; the energy is
    /// invariant under a global rotation of all magnetizations.
    #[test]
    fn the_spin_potential_and_invariance() {
        let mut rng = Rng(5);
        for f in open_shell_fixtures() {
            let l = &f.s.layout;
            let term = SpinPolarization::new(params(), l);
            let mut pop = f.populations("spin");
            for m in pop.shell_magnetization.iter_mut() {
                m[0] += 0.3 * rng.next();
                m[1] += 0.3 * rng.next();
            }
            let dev = check_potentials(&term, l, &pop);
            assert!(dev <= 1e-11, "{}: {dev:e}", f.name());
            let (_, r) = su2([0.0, 0.6, 0.8], 2.1);
            let mut rotated = pop.clone();
            for m in rotated.shell_magnetization.iter_mut() {
                let v = *m;
                *m = std::array::from_fn(|k| (0..3).map(|j| r[k][j] * v[j]).sum());
            }
            let (a, b) = (term.energy(&pop), term.energy(&rotated));
            assert!((a - b).abs() <= 1e-14, "{}: {a} {b}", f.name());
        }
    }

    /// Random spinors orthonormal in the metric `1 (x) S`.
    fn spinors(rng: &mut Rng, s: &Mat<f64>, count: usize) -> Mat<c64> {
        let n = s.nrows();
        let inner = |a: &Mat<c64>, i: usize, b: &Mat<c64>, j: usize| {
            let mut acc = c64::new(0.0, 0.0);
            for spin in 0..2 {
                for mu in 0..n {
                    for nu in 0..n {
                        acc += a[(spin * n + mu, i)].conj() * s[(mu, nu)] * b[(spin * n + nu, j)];
                    }
                }
            }
            acc
        };
        let full = rng.complex(2 * n);
        let mut c = Mat::from_fn(2 * n, count, |i, j| full[(i, j)]);
        for j in 0..count {
            for k in 0..j {
                let p = inner(&c, k, &c, j);
                for i in 0..2 * n {
                    let v = c[(i, k)];
                    c[(i, j)] -= p * v;
                }
            }
            let norm = inner(&c, j, &c, j).re.sqrt();
            for i in 0..2 * n {
                c[(i, j)] /= c64::new(norm, 0.0);
            }
        }
        c
    }

    #[test]
    fn the_spin_rotation_modes_are_the_projected_generators() {
        let mut rng = Rng(11);
        let n = 4;
        let s = Mat::from_fn(n, n, |i, j| {
            if i == j {
                1.0
            } else {
                0.1 / (1.0 + (i + j) as f64)
            }
        });
        let all = spinors(&mut rng, &s, 2 * n);
        let n_occ = 3;
        let occ = Mat::from_fn(2 * n, n_occ, |i, j| all[(i, j)]);
        let virt = Mat::from_fn(2 * n, 2 * n - n_occ, |i, j| all[(i, j + n_occ)]);
        let modes = spin_rotation_modes(&occ, &virt, &s).unwrap();
        let sigma = pauli();
        let h = 1e-5;
        let n_virt = 2 * n - n_occ;
        for k in 0..3 {
            // exp(-i t/2 sigma_k) applied to the spin index.
            let rotated = |t: f64| {
                let (sn, cs) = (0.5 * t).sin_cos();
                Mat::from_fn(2 * n, n_occ, |row, i| {
                    let (spin, mu) = (row / n, row % n);
                    let mut acc = c64::new(cs, 0.0) * occ[(row, i)];
                    for u in 0..2 {
                        acc += c64::new(0.0, -sn) * sigma[k][spin][u] * occ[(u * n + mu, i)];
                    }
                    acc
                })
            };
            let (p, m) = (rotated(h), rotated(-h));
            for a in 0..n_virt {
                for i in 0..n_occ {
                    let mut acc = c64::new(0.0, 0.0);
                    for spin in 0..2 {
                        for mu in 0..n {
                            for nu in 0..n {
                                let d = (p[(spin * n + nu, i)] - m[(spin * n + nu, i)])
                                    / c64::new(2.0 * h, 0.0);
                                acc += virt[(spin * n + mu, a)].conj() * s[(mu, nu)] * d;
                            }
                        }
                    }
                    let re = modes[k][a * n_occ + i];
                    let im = modes[k][n_virt * n_occ + a * n_occ + i];
                    assert!((acc.re - re).abs() < 1e-9 && (acc.im - im).abs() < 1e-9);
                }
            }
        }
        // A collinear state along z: pure alpha and pure beta spinors.
        let coll = Mat::from_fn(2 * n, 2 * n, |i, j| {
            let (spin, mu) = (i / n, i % n);
            if spin == j / n && mu == j % n {
                c64::new(1.0, 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        });
        let one = Mat::<f64>::identity(n, n);
        let occ = Mat::from_fn(2 * n, n_occ, |i, j| coll[(i, j)]);
        let virt = Mat::from_fn(2 * n, n_virt, |i, j| coll[(i, j + n_occ)]);
        let modes = spin_rotation_modes(&occ, &virt, &one).unwrap();
        assert!(modes[2].iter().all(|x| x.abs() < 1e-15));
        assert!(modes[0].iter().any(|x| x.abs() > 0.1));
    }
}
