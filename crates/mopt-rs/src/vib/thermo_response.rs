//! How the Gibbs free energy of [`thermochemistry`](super::thermochemistry) changes when the
//! Hessian and the structure of a stationary point change: the derivative of its vibrational
//! and rotational parts.
//!
//! The vibrational part is a sum over the modes of a function of the wavenumber (zero-point
//! energy, thermal energy, entropy, with the quasi-harmonic treatments of the settings).
//! That function is written here once more over [`Scalar`], term by term as in
//! `thermochemistry`, so that its derivative in the wavenumber is exact (a dual number); a
//! test holds the two together. A wavenumber follows the eigenvalue `lambda_k` of the
//! mass-weighted Hessian, and to first order `d lambda_k = d_k . dH d_k` with the Cartesian
//! displacement `d_k` of the mode (its eigenvector over the roots of the masses), for a
//! degenerate set as well since the free energy is a symmetric function of it. So
//!
//! `dG_vib = sum_k g'(w_k) w_k / (2 lambda_k) d_k . dH d_k`.
//!
//! The rotational part depends on the structure through the moments of inertia `I_i` with
//! axes `u_i`: `dG_rot = -(k T / 2) sum_i u_i . dI u_i / I_i` over the axes that have a moment.
//! The translational and electronic parts do not change.
//!
//! With Grimme's entropy and the bound of its free rotor taken from the molecule
//! (`RotorMoment::Molecule`, `-freq_bav molecule`), the bound `B` is the mean moment of the
//! `n` axes that have one, so the vibrational part depends on the structure through it as
//! well: `dG_vib += (sum_k dg_k/dB) (1/n) sum_i u_i . dI u_i` ([`ThermalResponse::of_bound`];
//! `dg_k/dB` from a dual number in the bound). With the global bound (the default) the term is
//! zero.
//!
//! `dH` of a stationary point that moves with a parameter `p` has two parts: the change of
//! the Hessian at the fixed structure, and `sum_i dH/dx_i dx_i/dp`, third derivatives of the
//! surface along the response of the structure. [`ThermalResponse::of_hessian`] takes any
//! `dH`; [`ThermalResponse::of_curvatures`] takes `d lambda_k` directly, for third
//! derivatives that a calculator gives contracted with the modes
//! ([`ThermalResponse::patterns`]).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::f64::consts::PI;

use faer::{Col, Mat};

use super::normal_modes::NormalModes;
use super::thermo::{
    counted_vibrations, rotor_type, EnthalpyTreatment, QuasiHarmonic, RotorMoment, RotorType,
    ThermoChoices, ThermoSettings, AVERAGE_MOMENT,
};
use crate::domain::{MolecularSystem, Units};
use crate::error::{MoptError, MoptResult};
use crate::math::ad::{Dual, Scalar};
use crate::math::linalg::symmetric_eigen;

/// Entropy (in units of `k`) and thermal energy (in units of `k T`) of a harmonic oscillator
/// with `x = theta / T > 0`, over a differentiable scalar.
fn oscillator<T: Scalar>(x: T) -> (T, T) {
    let decay = (-x).exp();
    let gap = T::one() - decay;
    let thermal = x * decay / gap;
    (thermal - gap.ln(), thermal)
}

/// The contribution of a vibration of the wavenumber `wavenumber` (cm^-1, positive) to the
/// Gibbs free energy (Hartree): zero-point energy, thermal energy, and `-T S`, with the
/// treatments of `settings`, as in `thermochemistry`. `moment_bound` is the bound of the
/// moment of the free rotor of Grimme's entropy (kg m^2).
pub fn mode_gibbs<T: Scalar>(wavenumber: T, settings: &ThermoSettings, moment_bound: f64) -> T {
    mode_gibbs_bounded(wavenumber, settings, T::from_f64(moment_bound))
}

/// [`mode_gibbs`] with the bound of the free rotor a scalar too: its derivative in the bound,
/// which moves with the structure when it is the mean moment of the molecule.
fn mode_gibbs_bounded<T: Scalar>(wavenumber: T, settings: &ThermoSettings, bound: T) -> T {
    let k = Units::BOLTZMANN_HARTREE_PER_K;
    let t = settings.temperature;
    let kt = Units::BOLTZMANN_J_PER_K * t;
    let to_theta = Units::HC_OVER_KB_CM_K;
    let scale = settings.frequency_scale;
    let zero_point_scale = settings.zero_point_scale.unwrap_or(scale);
    let entropy_cutoff = settings.cutoff * to_theta;
    let energy_cutoff = settings.enthalpy_cutoff.unwrap_or(settings.cutoff) * to_theta;
    let energy_treatment = settings.enthalpy.unwrap_or(match settings.quasi_harmonic {
        QuasiHarmonic::None => EnthalpyTreatment::None,
        QuasiHarmonic::Truhlar => EnthalpyTreatment::Truhlar,
        QuasiHarmonic::Grimme => EnthalpyTreatment::HeadGordon,
    });
    let zero_point = wavenumber * T::from_f64(k * 0.5 * to_theta * zero_point_scale);
    let theta = wavenumber * T::from_f64(scale * to_theta);
    let x = theta / T::from_f64(t);
    let (entropy, thermal) = oscillator(x);
    // A wavenumber raised to the cutoff does not move with the wavenumber.
    let raised = |cutoff: f64| {
        if theta.val() < cutoff {
            T::from_f64(cutoff / t)
        } else {
            x
        }
    };
    let weight = |cutoff: f64| T::one() / (T::one() + (T::from_f64(cutoff) / theta).powi(4));
    let s = match settings.quasi_harmonic {
        QuasiHarmonic::None => entropy,
        QuasiHarmonic::Truhlar => oscillator(raised(entropy_cutoff)).0,
        QuasiHarmonic::Grimme => {
            let w = weight(entropy_cutoff);
            let h = Units::PLANCK_J_S;
            let moment = T::from_f64(h * h / (8.0 * PI * PI * Units::BOLTZMANN_J_PER_K)) / theta;
            let reduced = moment * bound / (moment + bound);
            let factor = reduced * T::from_f64(8.0 * PI.powi(3) * kt / (h * h));
            let factor = if factor.val() < 1e-10 {
                T::from_f64(1e-10)
            } else {
                factor
            };
            let free_rotor = T::from_f64(0.5) + T::from_f64(0.5) * factor.ln();
            w * entropy + (T::one() - w) * free_rotor
        }
    };
    let e = match energy_treatment {
        EnthalpyTreatment::None => thermal,
        EnthalpyTreatment::Truhlar => oscillator(raised(energy_cutoff)).1,
        EnthalpyTreatment::HeadGordon => {
            let w = weight(energy_cutoff);
            w * thermal + (T::one() - w) * T::from_f64(0.5)
        }
    };
    zero_point + T::from_f64(k * t) * e - T::from_f64(k * t) * s
}

/// The derivative of the Gibbs free energy of a stationary point in its Hessian and its
/// structure.
#[derive(Debug, Clone)]
pub struct ThermalResponse {
    /// For every vibration that enters the thermochemistry: `dG / d lambda_k` (Hartree per
    /// Hartree / (Bohr^2 amu)).
    slopes: Vec<f64>,
    /// Their Cartesian displacements `d_k` (the eigenvector over the roots of the masses).
    patterns: Vec<Col<f64>>,
    /// The vibrational Gibbs free energy as this module computes it (for the check against
    /// `thermochemistry`).
    pub vibrational: f64,
    /// `-(k T / 2) sum_i u_i u_i^T / I_i` over the axes with a moment (Hartree per amu
    /// Bohr^2), the positions about the centre of mass, and the masses.
    rotation: Mat<f64>,
    /// `(sum_k dg_k/dB) (1/n) sum_i u_i u_i^T` over the `n` axes with a moment (Hartree per
    /// amu Bohr^2): how the vibrational part moves with the moments through the bound `B` of
    /// Grimme's free rotor; zero unless the bound is that of the molecule.
    bound: Mat<f64>,
    arms: Vec<[f64; 3]>,
    masses: Vec<f64>,
}

/// The response of the thermochemistry of `sys` with the normal modes `modes` under
/// `settings` (the same that `thermochemistry` is called with).
pub fn thermal_response(
    sys: &MolecularSystem,
    modes: &NormalModes,
    settings: &ThermoSettings,
) -> MoptResult<ThermalResponse> {
    thermal_response_keeping(sys, modes, settings, None)
}

/// [`thermal_response`] of [`thermochemistry_keeping`](super::thermochemistry_keeping) with
/// the same `choices`: the rotor and the number of vibrations of the choices (the symmetry
/// number does not enter the derivative).
pub fn thermal_response_keeping(
    sys: &MolecularSystem,
    modes: &NormalModes,
    settings: &ThermoSettings,
    choices: Option<&ThermoChoices>,
) -> MoptResult<ThermalResponse> {
    let masses = settings.masses.masses(sys)?;
    let total: f64 = masses.iter().sum();
    if !(total > 0.0 && settings.temperature > 0.0) {
        return Err(MoptError::config(
            "the response of the thermochemistry needs masses and a positive temperature",
        ));
    }
    // The rotor: the moments about the centre of mass and their axes.
    let com: [f64; 3] = std::array::from_fn(|c| {
        sys.atoms()
            .zip(&masses)
            .map(|(a, m)| m * sys.position(a).value()[c])
            .sum::<f64>()
            / total
    });
    let arms: Vec<[f64; 3]> = sys
        .atoms()
        .map(|a| {
            let r = sys.position(a).value();
            [r[0] - com[0], r[1] - com[1], r[2] - com[2]]
        })
        .collect();
    let mut inertia = Mat::<f64>::zeros(3, 3);
    for (d, m) in arms.iter().zip(&masses) {
        let square = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        for i in 0..3 {
            inertia[(i, i)] += m * square;
            for j in 0..3 {
                inertia[(i, j)] -= m * d[i] * d[j];
            }
        }
    }
    let (moments, axes) = symmetric_eigen(&inertia)?;
    let largest = moments.iter().fold(0.0_f64, |a, v| a.max(*v));
    let kt = Units::BOLTZMANN_HARTREE_PER_K * settings.temperature;
    // The axes of the rotor, as `thermochemistry` takes them: none of an atom, the two of the
    // largest moments of a linear rotor (its moment is their geometric mean), all three of
    // any other; never an axis without a moment.
    let rotor = choices.map_or_else(|| rotor_type(sys), |c| c.rotor);
    let mut order: Vec<usize> = (0..3).collect();
    order.sort_by(|&a, &b| moments[b].total_cmp(&moments[a]));
    let axes_of_rotor = match rotor {
        RotorType::Atom => 0,
        RotorType::Linear => 2,
        RotorType::Regular => 3,
    };
    let present: Vec<usize> = order
        .into_iter()
        .take(axes_of_rotor)
        .filter(|&i| moments[i] > 1e-8 * largest.max(f64::MIN_POSITIVE))
        .collect();
    let mut rotation = Mat::<f64>::zeros(3, 3);
    for &i in &present {
        for a in 0..3 {
            for b in 0..3 {
                rotation[(a, b)] -= 0.5 * kt * axes[(a, i)] * axes[(b, i)] / moments[i];
            }
        }
    }
    // The bound of the moment of Grimme's free rotor, as `thermochemistry` takes it: the
    // global one, or the mean moment of the molecule (that of a linear rotor: the geometric
    // mean of its two), which moves with its structure; with `dB/dI_i` of its axes.
    let unit = Units::AMU_TO_KG * Units::BOHR_TO_METER * Units::BOHR_TO_METER;
    let molecular = settings.rotor_moment == RotorMoment::Molecule && !present.is_empty();
    let (moment_bound, bound_weights) = match (molecular, present.as_slice()) {
        (false, _) => (AVERAGE_MOMENT, Vec::new()),
        (true, &[a, b]) if rotor == RotorType::Linear => {
            let mean = (moments[a] * moments[b]).sqrt();
            (
                mean * unit,
                vec![mean / (2.0 * moments[a]), mean / (2.0 * moments[b])],
            )
        }
        (true, _) => {
            let n = present.len() as f64;
            (
                present.iter().map(|&i| moments[i]).sum::<f64>() / n * unit,
                vec![1.0 / n; present.len()],
            )
        }
    };
    // sum_k dg_k / dB (Hartree per kg m^2).
    let mut bound_slope = 0.0;
    let (mut slopes, mut patterns, mut vibrational) = (Vec::new(), Vec::new(), 0.0);
    // The vibrations of `thermochemistry`: real ones above the lowest wavenumber, and
    // imaginary ones up to the limit, if one is set, as real ones (or as many as the choices
    // keep).
    for (k, used) in counted_vibrations(&modes.wavenumbers, settings, choices.map(|c| c.vibrations))
    {
        let g = mode_gibbs(Dual::variable(used), settings, moment_bound);
        vibrational += g.re;
        if molecular {
            bound_slope +=
                mode_gibbs_bounded(Dual::constant(used), settings, Dual::variable(moment_bound))
                    .eps;
        }
        // w = c sqrt(|lambda|): d w_used / d lambda = w_used / (2 lambda), also for a
        // negative lambda taken as real.
        let curvature = modes.curvatures[k];
        if curvature == 0.0 {
            continue;
        }
        slopes.push(g.eps * used / (2.0 * curvature));
        patterns.push(modes.displacements[k].clone());
    }
    // dB = unit sum_i (dB/dI_i) u_i . dI u_i over the axes of the rotor.
    let mut bound = Mat::<f64>::zeros(3, 3);
    for (&i, weight) in present.iter().zip(&bound_weights) {
        let scale = bound_slope * unit * weight;
        for a in 0..3 {
            for b in 0..3 {
                bound[(a, b)] += scale * axes[(a, i)] * axes[(b, i)];
            }
        }
    }
    Ok(ThermalResponse {
        slopes,
        patterns,
        vibrational,
        rotation,
        bound,
        arms,
        masses,
    })
}

impl ThermalResponse {
    /// The Cartesian displacements of the vibrations (Bohr amu^-1/2 per unit of the normal
    /// coordinate), in the order of [`Self::of_curvatures`]: the patterns a calculator
    /// contracts its third derivatives with.
    pub fn patterns(&self) -> &[Col<f64>] {
        &self.patterns
    }

    /// `dG_vib` for the changes `d lambda_k` of the eigenvalues of the mass-weighted Hessian
    /// (in the order of [`Self::patterns`]).
    pub fn of_curvatures(&self, d_curvatures: &[f64]) -> MoptResult<f64> {
        if d_curvatures.len() != self.slopes.len() {
            return Err(MoptError::config(format!(
                "{} changes of curvature for {} vibrations",
                d_curvatures.len(),
                self.slopes.len()
            )));
        }
        Ok(self
            .slopes
            .iter()
            .zip(d_curvatures)
            .map(|(s, d)| s * d)
            .sum())
    }

    /// `d lambda_k = d_k . dH d_k` of every vibration for the change `d_hessian` of the
    /// Cartesian Hessian (Hartree/Bohr^2 per unit of the parameter).
    pub fn curvature_changes(&self, d_hessian: &Mat<f64>) -> Vec<f64> {
        self.patterns
            .iter()
            .map(|d| d.transpose() * &(d_hessian * d))
            .collect()
    }

    /// `dG_vib` for the change `d_hessian` of the Cartesian Hessian.
    pub fn of_hessian(&self, d_hessian: &Mat<f64>) -> MoptResult<f64> {
        self.of_curvatures(&self.curvature_changes(d_hessian))
    }

    /// `dG_rot` for the change `d_structure` of the Cartesian coordinates (Bohr per unit of
    /// the parameter): through the moments of inertia.
    pub fn of_structure(&self, d_structure: &Col<f64>) -> f64 {
        self.through_inertia(&self.rotation, d_structure)
    }

    /// The change of the vibrational part for the change `d_structure` of the Cartesian
    /// coordinates through the bound of Grimme's free rotor, where that bound is the mean
    /// moment of the molecule (`-freq_bav molecule`); zero otherwise. It comes on top of
    /// [`Self::of_curvatures`], which holds the bound fixed.
    pub fn of_bound(&self, d_structure: &Col<f64>) -> f64 {
        self.through_inertia(&self.bound, d_structure)
    }

    /// `sum_ij dI_ij matrix_ij` for the change `dI` of the inertia tensor about the centre of
    /// mass that `d_structure` makes.
    fn through_inertia(&self, matrix: &Mat<f64>, d_structure: &Col<f64>) -> f64 {
        let total: f64 = self.masses.iter().sum();
        let shift: [f64; 3] = std::array::from_fn(|c| {
            self.masses
                .iter()
                .enumerate()
                .map(|(a, m)| m * d_structure[3 * a + c])
                .sum::<f64>()
                / total
        });
        let mut out = 0.0;
        for (a, (r, m)) in self.arms.iter().zip(&self.masses).enumerate() {
            let dr: [f64; 3] = std::array::from_fn(|c| d_structure[3 * a + c] - shift[c]);
            let along = r[0] * dr[0] + r[1] * dr[1] + r[2] * dr[2];
            // dI = m (2 r . dr 1 - r dr^T - dr r^T), contracted with the matrix.
            for i in 0..3 {
                out += m * 2.0 * along * matrix[(i, i)];
                for j in 0..3 {
                    out -= m * (r[i] * dr[j] + dr[i] * r[j]) * matrix[(i, j)];
                }
            }
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::{positions, Angstrom, Element, SpinCharge};
    use crate::vib::{normal_modes, thermochemistry};

    /// A bent triatomic with a model Hessian of three springs.
    fn water() -> (MolecularSystem, Mat<f64>) {
        let sys = MolecularSystem::new(
            vec![Element::O, Element::H, Element::H],
            &positions::<Angstrom>(&[[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47]]),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        (sys.clone(), springs(&sys, [0.5, 0.5, 0.12]))
    }

    /// The Hessian of harmonic springs of the constants `k` between the pairs (0,1), (0,2),
    /// (1,2), at their rest lengths.
    fn springs(sys: &MolecularSystem, k: [f64; 3]) -> Mat<f64> {
        let mut h = Mat::<f64>::zeros(9, 9);
        for (&(a, b), kk) in [(0, 1), (0, 2), (1, 2)].iter().zip(k) {
            let (pa, pb) = (
                sys.position(crate::domain::AtomId::new(a)).value(),
                sys.position(crate::domain::AtomId::new(b)).value(),
            );
            let d = [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            for i in 0..3 {
                for j in 0..3 {
                    let v = kk * d[i] * d[j] / (r * r);
                    h[(3 * a + i, 3 * a + j)] += v;
                    h[(3 * b + i, 3 * b + j)] += v;
                    h[(3 * a + i, 3 * b + j)] -= v;
                    h[(3 * b + i, 3 * a + j)] -= v;
                }
            }
        }
        h
    }

    fn all_settings() -> Vec<ThermoSettings> {
        let base = ThermoSettings::default();
        vec![
            base,
            ThermoSettings {
                quasi_harmonic: QuasiHarmonic::None,
                ..base
            },
            ThermoSettings {
                quasi_harmonic: QuasiHarmonic::Truhlar,
                cutoff: 2000.0,
                ..base
            },
            ThermoSettings {
                quasi_harmonic: QuasiHarmonic::Grimme,
                cutoff: 1500.0,
                rotor_moment: RotorMoment::Molecule,
                temperature: 450.0,
                frequency_scale: 0.97,
                zero_point_scale: Some(0.99),
                ..base
            },
        ]
    }

    #[test]
    fn the_vibrational_free_energy_is_that_of_the_thermochemistry() {
        let (sys, h) = water();
        let modes = normal_modes(&sys, &h, true).unwrap();
        for settings in all_settings() {
            let thermo = thermochemistry(&sys, &modes, -76.0, &settings).unwrap();
            let response = thermal_response(&sys, &modes, &settings).unwrap();
            assert_eq!(response.patterns().len(), thermo.vibrations);
            let want = thermo.gibbs.vibrational;
            assert!(
                (response.vibrational - want).abs() < 1e-12 * want.abs().max(1e-3),
                "{} against {want} with {settings:?}",
                response.vibrational
            );
        }
    }

    #[test]
    fn the_derivatives_agree_with_differences_of_the_thermochemistry() {
        let (sys, h) = water();
        // A change of the Hessian (other spring constants) and of the structure.
        let dh = springs(&sys, [0.07, -0.03, 0.05]);
        let dx = Col::from_fn(9, |i| {
            [0.03, -0.02, 0.05, 0.01, 0.04, -0.03, -0.02, 0.0, 0.06][i]
        });
        for settings in all_settings() {
            let modes = normal_modes(&sys, &h, true).unwrap();
            let response = thermal_response(&sys, &modes, &settings).unwrap();
            let step = 1e-5;
            let gibbs = |hessian: &Mat<f64>, sys: &MolecularSystem| {
                let modes = normal_modes(sys, hessian, true).unwrap();
                thermochemistry(sys, &modes, 0.0, &settings).unwrap().gibbs
            };
            let up = gibbs(&(&h + &dh * faer::Scale(step)), &sys);
            let down = gibbs(&(&h - &dh * faer::Scale(step)), &sys);
            let want = (up.vibrational - down.vibrational) / (2.0 * step);
            let got = response.of_hessian(&dh).unwrap();
            assert!(
                (got - want).abs() < 1e-7 * want.abs().max(1e-6),
                "vibrational {got} against {want} with {settings:?}"
            );
            // The rotational part with the structure moved (the Hessian is not asked).
            let moved = |sign: f64| {
                let mut out = sys.clone();
                for a in sys.atoms() {
                    let p = sys.position(a).value();
                    out.set_position(
                        a,
                        crate::domain::Position::new(std::array::from_fn(|c| {
                            p[c] + sign * step * dx[a.dof(c)]
                        })),
                    );
                }
                out
            };
            let rotational = |s: &MolecularSystem| {
                let modes = normal_modes(s, &Mat::zeros(9, 9), true).unwrap();
                thermochemistry(s, &modes, 0.0, &settings)
                    .unwrap()
                    .gibbs
                    .rotational
            };
            let want = (rotational(&moved(1.0)) - rotational(&moved(-1.0))) / (2.0 * step);
            let got = response.of_structure(&dx);
            assert!(
                (got - want).abs() < 1e-7 * want.abs().max(1e-8),
                "rotational {got} against {want}"
            );
        }
    }

    /// With the bound of Grimme's free rotor taken from the molecule, the vibrational part
    /// changes with the structure at a fixed Hessian (through the moments of inertia), and
    /// [`ThermalResponse::of_bound`] is that change; with the global bound it is zero.
    #[test]
    fn the_bound_of_the_free_rotor_follows_the_moments_of_the_molecule() {
        let (sys, h) = water();
        let dx = Col::from_fn(9, |i| {
            [0.03, -0.02, 0.05, 0.01, 0.04, -0.03, -0.02, 0.0, 0.06][i]
        });
        let step = 1e-5;
        let moved = |sign: f64| {
            let mut out = sys.clone();
            for a in sys.atoms() {
                let p = sys.position(a).value();
                out.set_position(
                    a,
                    crate::domain::Position::new(std::array::from_fn(|c| {
                        p[c] + sign * step * dx[a.dof(c)]
                    })),
                );
            }
            out
        };
        let mut molecular = 0;
        for settings in all_settings() {
            let modes = normal_modes(&sys, &h, true).unwrap();
            let response = thermal_response(&sys, &modes, &settings).unwrap();
            // The Hessian held: the vibrations do not move to first order (its rigid motions
            // are those of the structure), the bound does.
            let vibrational = |s: &MolecularSystem| {
                let modes = normal_modes(s, &h, true).unwrap();
                thermochemistry(s, &modes, 0.0, &settings)
                    .unwrap()
                    .gibbs
                    .vibrational
            };
            let want = (vibrational(&moved(1.0)) - vibrational(&moved(-1.0))) / (2.0 * step);
            let got = response.of_bound(&dx);
            eprintln!(
                "{:?}: of_bound {got:.6e}, differences {want:.6e}",
                settings.rotor_moment
            );
            // The differences carry the rounding of G (about 1e-2 Hartree) over the step:
            // some 1e-12, the zero of the global bound shows.
            if settings.rotor_moment == RotorMoment::Global {
                assert_eq!(got, 0.0);
                assert!(want.abs() < 2e-12, "{want} with {settings:?}");
            } else {
                molecular += 1;
                assert!(got.abs() > 1e-9, "{got}: the term is there");
                assert!(
                    (got - want).abs() < 1e-5 * want.abs() + 2e-12,
                    "bound {got} against {want} with {settings:?}"
                );
            }
        }
        assert_eq!(molecular, 1);
    }
}
