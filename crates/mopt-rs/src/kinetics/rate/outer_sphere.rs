//! The parts of a bimolecular electron transfer in solution that no calculation of the two
//! molecules alone gives, by the usual continuum expressions for two charged spheres: the work
//! that brings the reactants together, the outer-sphere reorganization energy, the change of the
//! solvation free energy, the constant of the precursor complex, and the adiabaticity factor of
//! Landau and Zener. Atomic units unless stated.
//!
//! References: R. A. Marcus, J. Chem. Phys. 1956, 24, 966; R. A. Marcus, N. Sutin, Biochim.
//! Biophys. Acta 1985, 811, 265; N. Sutin, Prog. Inorg. Chem. 1983, 30, 441.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::f64::consts::PI;

use crate::domain::Units;
use crate::error::{MoptError, MoptResult};

/// The thickness (Bohr) of the shell of distances that react (0.8 Angstrom, Sutin 1983).
pub const REACTION_SHELL: f64 = 0.8 * Units::ANGSTROM_TO_BOHR;

/// Solvents by name: the static dielectric constant (298 K), the refractive index (293 K), and the
/// viscosity (mPa s, 298 K).
///
/// Where the values are from:
/// - the dielectric constants and the refractive indices: the Minnesota Solvent Descriptor Database,
///   as used by SMD (A. V. Marenich, C. J. Cramer, D. G. Truhlar, J. Phys. Chem. B 2009, 113, 6378),
///   compared with the table of `pyscf.solvent.smd`;
/// - the viscosities: compared to two decimals with the table of liquids at 25 degrees Celsius of
///   Diversified Enterprises (<https://accudynetest.com/visc_table.html>); a solvent without a value
///   there is not in this list;
/// - water is not in it: [`Medium::parse`] has the values of this module from before the list.
const SOLVENTS: &[(&str, f64, f64, f64)] = &[
    ("acetone", 20.493, 1.3588, 0.306),
    ("acetonitrile", 35.688, 1.3442, 0.369),
    ("benzene", 2.2706, 1.5011, 0.604),
    ("benzonitrile", 25.592, 1.5289, 1.267),
    ("chloroform", 4.7113, 1.4459, 0.537),
    ("cyclohexane", 2.0165, 1.4266, 0.894),
    ("dichloroethane", 10.125, 1.4448, 0.779),
    ("dichloromethane", 8.93, 1.4242, 0.413),
    ("diethylether", 4.24, 1.3526, 0.224),
    ("dimethylformamide", 37.219, 1.4305, 0.794),
    ("dimethylsulfoxide", 46.826, 1.4783, 1.987),
    ("ethanol", 24.852, 1.3611, 1.074),
    ("ethylacetate", 5.9867, 1.3723, 0.423),
    ("formamide", 108.94, 1.4472, 3.343),
    ("methanol", 32.613, 1.3288, 0.544),
    ("nitromethane", 36.562, 1.3817, 0.630),
    ("pyridine", 12.978, 1.5095, 0.879),
    ("tetrahydrofuran", 7.4257, 1.405, 0.456),
    ("toluene", 2.3741, 1.4961, 0.560),
];

/// Other names of the solvents of [`SOLVENTS`].
const SYNONYMS: &[(&str, &str)] = &[
    ("mecn", "acetonitrile"),
    ("ch3cn", "acetonitrile"),
    ("phcn", "benzonitrile"),
    ("chcl3", "chloroform"),
    ("dce", "dichloroethane"),
    ("1,2-dichloroethane", "dichloroethane"),
    ("dcm", "dichloromethane"),
    ("ch2cl2", "dichloromethane"),
    ("ether", "diethylether"),
    ("dmf", "dimethylformamide"),
    ("dmso", "dimethylsulfoxide"),
    ("etoh", "ethanol"),
    ("meoh", "methanol"),
    ("thf", "tetrahydrofuran"),
];

/// A solvent as a continuum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Medium {
    /// The static dielectric constant.
    pub dielectric: f64,
    /// The optical dielectric constant (the square of the refractive index).
    pub optical: f64,
    /// The ionic strength (mol/L).
    pub ionic_strength: f64,
    /// The viscosity (Pa s), for the diffusion limit (`None`: no limit).
    pub viscosity: Option<f64>,
}

impl Medium {
    /// The names [`Medium::parse`] knows.
    pub fn names() -> impl Iterator<Item = &'static str> {
        std::iter::once("water").chain(SOLVENTS.iter().map(|s| s.0))
    }

    /// The name of a solvent (`water`, `acetonitrile`, `dmf`, ...) at 25 degrees Celsius or
    /// `EPS_STATIC,EPS_OPTICAL[,VISCOSITY]` (mPa s).
    pub fn parse(text: &str) -> MoptResult<Self> {
        let t = text.trim().to_ascii_lowercase();
        if t == "water" {
            return Ok(Self {
                dielectric: 78.36,
                optical: 1.776,
                ionic_strength: 0.0,
                viscosity: Some(0.890e-3),
            });
        }
        let name = SYNONYMS
            .iter()
            .find(|(other, _)| *other == t)
            .map_or(t.as_str(), |(_, name)| *name);
        if let Some(&(_, dielectric, index, viscosity)) = SOLVENTS.iter().find(|s| s.0 == name) {
            // A solvent without a dipole has the two constants the same within their errors.
            let optical = (index * index).min(dielectric);
            return Ok(Self {
                dielectric,
                optical,
                ionic_strength: 0.0,
                viscosity: Some(viscosity * 1e-3),
            });
        }
        let values: Vec<f64> = t
            .split([',', ' '])
            .filter(|v| !v.is_empty())
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| unknown(text))?;
        match values[..] {
            [dielectric, optical] if dielectric >= optical && optical >= 1.0 => Ok(Self {
                dielectric,
                optical,
                ionic_strength: 0.0,
                viscosity: None,
            }),
            [dielectric, optical, viscosity]
                if dielectric >= optical && optical >= 1.0 && viscosity > 0.0 =>
            {
                Ok(Self {
                    dielectric,
                    optical,
                    ionic_strength: 0.0,
                    viscosity: Some(viscosity * 1e-3),
                })
            }
            _ => Err(unknown(text)),
        }
    }

    /// The inverse Debye length (1/Bohr) at `temperature` (K).
    pub fn inverse_debye_length(&self, temperature: f64) -> f64 {
        let kt = Units::BOLTZMANN_HARTREE_PER_K * temperature;
        // Ions per cubic Bohr of each sign of a 1:1 electrolyte.
        let bohr_dm = Units::BOHR_TO_METER * 10.0;
        let density = self.ionic_strength * Units::AVOGADRO * bohr_dm.powi(3);
        (8.0 * PI * density / (self.dielectric * kt)).sqrt()
    }

    /// The work that brings the charges `z` to the distance `r` (Debye and Hueckel).
    pub fn work(&self, z: [f64; 2], r: f64, temperature: f64) -> f64 {
        z[0] * z[1] / (self.dielectric * r * (1.0 + self.inverse_debye_length(temperature) * r))
    }

    /// The outer-sphere reorganization energy of the transfer of one electron between spheres of
    /// the radii `a` at the distance `r` (Marcus); not below zero.
    pub fn reorganization(&self, a: [f64; 2], r: f64) -> f64 {
        let geometry = 0.5 / a[0] + 0.5 / a[1] - 1.0 / r;
        (geometry * (1.0 / self.optical - 1.0 / self.dielectric)).max(0.0)
    }

    /// The change of the solvation free energy (Born) of a sphere of the radius `a` whose charge
    /// goes from `from` to `to`.
    pub fn solvation_change(&self, a: f64, from: f64, to: f64) -> f64 {
        -0.5 * (1.0 - 1.0 / self.dielectric) * (to * to - from * from) / a
    }
}

fn unknown(text: &str) -> MoptError {
    MoptError::parse(format!(
        "solvent '{text}': one of {}, or the static and the optical dielectric constant and, for \
         the diffusion limit, the viscosity in mPa s (78.36,1.776,0.89)",
        Medium::names().collect::<Vec<_>>().join(", ")
    ))
}

/// The free energy (Hartree) at which the two states of a solvent with the reorganization energy
/// `reorganization` cross when its reaction free energy is `delta`: `(lambda + dG)^2 / 4 lambda`
/// (the reaction free energy, if above zero, without a reorganization).
pub fn solvent_barrier(reorganization: f64, delta: f64) -> f64 {
    if reorganization > 1e-12 {
        (reorganization + delta).powi(2) / (4.0 * reorganization)
    } else {
        delta.max(0.0)
    }
}

/// `4 pi N_A r^2 dr` (L/mol): the constant of the precursor complex at the distance `r` (Bohr)
/// without its work term.
pub fn precursor_volume(r: f64) -> f64 {
    let dm = Units::BOHR_TO_METER * 10.0;
    4.0 * PI * Units::AVOGADRO * r * r * REACTION_SHELL * dm.powi(3)
}

/// The electronic transmission coefficient of Landau and Zener for the coupling `v`, the
/// reorganization energy `reorganization`, and the attempt frequency `k_B T / h`:
/// `kappa = 2 P / (1 + P)`, `P = 1 - exp(-V^2 / (h nu) sqrt(pi^3 / (lambda k_B T)))`.
pub fn transmission(v: f64, reorganization: f64, kt: f64) -> f64 {
    let exponent = v * v / kt * (PI.powi(3) / (reorganization.max(1e-12) * kt)).sqrt();
    let p = -(-exponent).exp_m1();
    2.0 * p / (1.0 + p)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    const A: f64 = Units::ANGSTROM_TO_BOHR;

    #[test]
    fn solvents_have_names() {
        for name in Medium::names() {
            let m = Medium::parse(name).unwrap();
            assert!(
                m.dielectric >= m.optical && m.optical > 1.5,
                "{name}: {m:?}"
            );
        }
        for (other, name) in SYNONYMS {
            assert_eq!(Medium::parse(other).unwrap(), Medium::parse(name).unwrap());
        }
        // The solvent factor 1 / n^2 - 1 / eps: 0.525 in acetonitrile, near zero in benzene.
        let factor = |name: &str| {
            let m = Medium::parse(name).unwrap();
            1.0 / m.optical - 1.0 / m.dielectric
        };
        assert!((factor("MeCN") - 0.525).abs() < 2e-3, "{}", factor("MeCN"));
        assert!(factor("benzene") < 0.01);
        let e = Medium::parse("watr").unwrap_err().to_string();
        assert!(e.contains("acetonitrile"), "{e}");
    }

    #[test]
    fn the_continuum_terms_have_their_textbook_values() {
        let mut water = Medium::parse("water").unwrap();
        // e^2 (1 / n^2 - 1 / eps) = 14.40 eV A x 0.5503 = 7.92 eV A: two spheres of 3.5 A in
        // contact (7 A) have 7.92 / 7 = 1.13 eV.
        let l = water.reorganization([3.5 * A, 3.5 * A], 7.0 * A) * Units::HARTREE_TO_EV;
        assert!((l - 1.132).abs() < 2e-3, "{l}");
        // 3+ and 2+ at 7 A: 6 x 332.06 / (78.36 x 7) = 3.63 kcal/mol without other ions.
        let w = water.work([3.0, 2.0], 7.0 * A, 298.15) * Units::HARTREE_TO_KCAL_MOL;
        assert!((w - 3.632).abs() < 5e-3, "{w}");
        // The Debye length of a 0.1 mol/L 1:1 electrolyte in water is 9.6 A.
        water.ionic_strength = 0.1;
        let d = 1.0 / (water.inverse_debye_length(298.15) * A);
        assert!((d - 9.62).abs() < 0.05, "{d}");
        assert!(water.work([3.0, 2.0], 7.0 * A, 298.15) * Units::HARTREE_TO_KCAL_MOL < w);
        // K_A at 7 A: 4 pi N r^2 dr = 0.297 L/mol.
        assert!((precursor_volume(7.0 * A) - 0.2967).abs() < 1e-3);
        // Born: a 1+ ion of 2 A goes into water with -81 kcal/mol.
        let b = Medium::parse("water")
            .unwrap()
            .solvation_change(2.0 * A, 0.0, 1.0);
        assert!((b * Units::HARTREE_TO_KCAL_MOL + 81.96).abs() < 0.1, "{b}");
        let same = Medium::parse("78.36,1.776,0.89").unwrap();
        assert!((same.viscosity.unwrap() - 0.89e-3).abs() < 1e-12);
        assert!(Medium::parse("78.36,1.776,0").is_err());
        assert!(Medium::parse("2,5").is_err() && Medium::parse("oil").is_err());
    }

    #[test]
    fn the_transmission_goes_from_the_square_of_the_coupling_to_one() {
        let kt = Units::BOLTZMANN_HARTREE_PER_K * 298.15;
        let ev = Units::EV_TO_HARTREE;
        let small = transmission(1e-5 * ev, ev, kt);
        assert!((transmission(2e-5 * ev, ev, kt) / small - 4.0).abs() < 1e-3);
        let large = transmission(0.2 * ev, ev, kt);
        assert!(large > 0.999 && large <= 1.0);
        // Symmetric: a quarter of the reorganization energy.
        assert!((solvent_barrier(0.04, 0.0) - 0.01).abs() < 1e-15);
    }
}
