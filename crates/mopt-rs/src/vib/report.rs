//! A vibrational analysis from a structure and its Hessian, and its reports: the table of
//! normal modes and the thermochemistry in MultiOptPy's formats (`normal_modes.txt`,
//! `thermochemistry.txt`). The modes themselves go to a Molden file (`<stem>.molden`,
//! [`crate::io::molden`], written by `cli::freqmain::write_mode_file`), which viewers animate;
//! the HTML reports animate them with [`crate::io::molden::mode_frames`]: the atom that moves
//! most is displaced by [`FrequencySettings::amplitude`] Angstrom at the turning points.
//! (MultiOptPy wrote one xyz animation per mode, the unnormalized mode times 3 added to the
//! coordinates in Bohr, which gives another amplitude for every mode.)
//!
//! MultiOptPy: `Thermo/normal_mode_analyzer.py:MolecularVibrations.print_normal_modes`,
//!  `print_thermochemistry`, `_VibrationalModeAnimator`,
//!  `optimization.py:Optimize._perform_vibrational_analysis`.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt::Write as _;

use faer::Mat;

use super::{
    counted_vibrations, normal_modes_with_masses, point_group, rotor_type, thermochemistry_keeping,
    transverse_modes_with_masses, Direction, NormalModes, Parts, PointGroup, ThermoChoices,
    ThermoSettings, Thermochemistry,
};
use crate::domain::MolecularSystem;
use crate::error::MoptResult;

/// Choices of a vibrational analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrequencySettings {
    /// Conditions and low-frequency treatment; the symmetry number is taken from the point
    /// group unless `symmetry_tolerance` is `None`.
    pub thermo: ThermoSettings,
    /// Tolerance (Bohr) of the point-group analysis; `None` skips it (`-nosymm`: `C1`, and
    /// the symmetry number of `thermo`).
    pub symmetry_tolerance: Option<f64>,
    /// Project translations and rotations out of the Hessian (not for a surface in a fixed
    /// frame).
    pub project_rigid: bool,
    /// Modes below this wavenumber in magnitude (cm^-1) are left out of the table: 0.1.
    pub table_cutoff: f64,
    /// Modes below this wavenumber in magnitude (cm^-1) are not written to the Molden file
    /// (nor animated): 10.
    pub animation_cutoff: f64,
    /// Frames of an animation in an HTML report: 20.
    pub frames: usize,
    /// Largest displacement of an atom in an animation of an HTML report (Angstrom): 0.3.
    pub amplitude: f64,
    /// The modes within the null space of the directions taken out (the constraints, the rigid
    /// motions): the Hessian is diagonalized there ([`crate::vib::transverse_modes`]), so only
    /// the vibrations within the constraints are listed (`-constraint_method nullspace`; 2.5.0).
    /// Otherwise the directions are projected out and listed as modes of zero.
    pub null_space: bool,
    /// Infrared intensities from differences of the dipole moment
    /// ([`crate::vib::dipole_derivatives`]; `-ir`).
    pub infrared: bool,
    /// Write the Hessian of the analysis to `hessian.npy` (`-save_hessian`).
    pub save_hessian: bool,
    /// The structure has model atoms in place of substituents (`-mlig`, `-calc_opt caps=...`):
    /// the thermochemistry is not that of the ligand, and its report says so.
    pub model_atoms: bool,
}

impl Default for FrequencySettings {
    fn default() -> Self {
        Self {
            thermo: ThermoSettings::default(),
            symmetry_tolerance: Some(1e-2),
            project_rigid: true,
            table_cutoff: 0.1,
            animation_cutoff: 10.0,
            frames: 20,
            amplitude: 0.3,
            null_space: false,
            infrared: false,
            save_hessian: false,
            model_atoms: false,
        }
    }
}

/// Normal modes, point group, and thermochemistry of a structure.
#[derive(Debug, Clone)]
pub struct VibrationalAnalysis {
    /// Normal modes.
    pub modes: NormalModes,
    /// Point group.
    pub point_group: PointGroup,
    /// Thermodynamic functions.
    pub thermo: Thermochemistry,
}

/// Vibrational analysis of `sys` with its Cartesian Hessian and electronic energy.
pub fn analyze(
    sys: &MolecularSystem,
    hessian: &Mat<f64>,
    electronic_energy: f64,
    settings: &FrequencySettings,
) -> MoptResult<VibrationalAnalysis> {
    analyze_without(sys, hessian, electronic_energy, settings, &[])
}

/// [`analyze`] with `directions` projected out of the modes as well (the tangent of a
/// reaction path).
pub fn analyze_without(
    sys: &MolecularSystem,
    hessian: &Mat<f64>,
    electronic_energy: f64,
    settings: &FrequencySettings,
    directions: &[Direction],
) -> MoptResult<VibrationalAnalysis> {
    analysis(sys, hessian, electronic_energy, settings, directions, None).map(|(a, _)| a)
}

/// [`analyze`] with the symmetry number, the kind of rotor, and the number of vibrations of
/// `choices` in the thermochemistry (where given), and the choices that the structure itself
/// gives (its point group, its rotor, the vibrations above the lowest wavenumber).
pub fn analyze_keeping(
    sys: &MolecularSystem,
    hessian: &Mat<f64>,
    electronic_energy: f64,
    settings: &FrequencySettings,
    choices: Option<&ThermoChoices>,
) -> MoptResult<(VibrationalAnalysis, ThermoChoices)> {
    analysis(sys, hessian, electronic_energy, settings, &[], choices)
}

fn analysis(
    sys: &MolecularSystem,
    hessian: &Mat<f64>,
    electronic_energy: f64,
    settings: &FrequencySettings,
    directions: &[Direction],
    choices: Option<&ThermoChoices>,
) -> MoptResult<(VibrationalAnalysis, ThermoChoices)> {
    let masses = settings.thermo.masses.masses(sys)?;
    let modes = if settings.null_space {
        transverse_modes_with_masses(sys, hessian, settings.project_rigid, directions, &masses)?
    } else {
        normal_modes_with_masses(sys, hessian, settings.project_rigid, directions, &masses)?
    };
    let mut thermo_settings = settings.thermo;
    let group = match settings.symmetry_tolerance {
        Some(tolerance) => {
            let group = point_group(sys, tolerance);
            thermo_settings.symmetry_number = group.symmetry_number;
            group
        }
        None => PointGroup::c1(),
    };
    let found = ThermoChoices {
        symmetry_number: thermo_settings.symmetry_number,
        rotor: rotor_type(sys),
        vibrations: counted_vibrations(&modes.wavenumbers, &thermo_settings, None).len(),
    };
    let thermo =
        thermochemistry_keeping(sys, &modes, electronic_energy, &thermo_settings, choices)?;
    Ok((
        VibrationalAnalysis {
            modes,
            point_group: group,
            thermo,
        },
        found,
    ))
}

/// The table of normal modes, three to a block: imaginary frequencies first (negative
/// wavenumbers), then the others in ascending order.
pub fn normal_modes_text(sys: &MolecularSystem, modes: &NormalModes, cutoff: f64) -> String {
    normal_modes_table(sys, modes, cutoff, None)
}

/// [`normal_modes_text`] with a row of the infrared intensities (km/mol) of all modes, where
/// they are known.
pub fn normal_modes_table(
    sys: &MolecularSystem,
    modes: &NormalModes,
    cutoff: f64,
    infrared: Option<&[f64]>,
) -> String {
    let shown = modes.vibrations(cutoff, true);
    let mut text = String::new();
    for block in shown.chunks(3) {
        let first = shown.iter().position(|k| *k == block[0]).unwrap_or(0);
        let row = |label: &str, value: &dyn Fn(usize) -> f64| {
            let cells: String = block
                .iter()
                .map(|&k| format!("{:20.4}", value(k)))
                .collect();
            format!("{label}{cells}\n")
        };
        let numbers: String = (first..first + block.len())
            .map(|i| format!("{i:20}"))
            .collect();
        let _ = writeln!(text, "Mode              {numbers}");
        text += &row("Freq [cm^-1]          ", &|k| modes.wavenumbers[k]);
        text += &row("Reduced mass [amu]    ", &|k| modes.reduced_masses[k]);
        text += &row("Force const [mDyne/A] ", &|k| modes.force_constants[k]);
        text += &row("Char temp [K]         ", &|k| modes.temperatures[k]);
        if let Some(intensities) = infrared {
            text += &row("IR intens [km/mol]    ", &|k| intensities[k]);
        }
        let _ = writeln!(
            text,
            "Normal mode            {}",
            "       x         y         z     ".repeat(block.len())
        );
        for (a, element) in sys.elements.iter().enumerate() {
            let cells: Vec<String> = block
                .iter()
                .map(|&k| {
                    let d = &modes.displacements[k];
                    format!(
                        "{:9.5}  {:9.5}  {:9.5}",
                        d[3 * a],
                        d[3 * a + 1],
                        d[3 * a + 2]
                    )
                })
                .collect();
            let _ = writeln!(
                text,
                "    {:>4}               {}",
                element.symbol(),
                cells.join("  ")
            );
        }
        text.push('\n');
    }
    text
}

/// The thermochemistry report.
pub fn thermochemistry_text(analysis: &VibrationalAnalysis) -> String {
    let t = &analysis.thermo;
    let mut text = String::new();
    let _ = writeln!(text, "Point group: {}", analysis.point_group.label);
    let _ = writeln!(text, "Temperature {:.4} [K]", t.temperature);
    let _ = writeln!(text, "Pressure {:.2} [Pa]", t.pressure);
    let _ = writeln!(text, "{}", t.masses.describe());
    if let Some(concentration) = t.concentration {
        let _ = writeln!(
            text,
            "Concentration {concentration} [mol/L] (translational entropy)"
        );
    }
    if t.scale != (1.0, 1.0) {
        let _ = writeln!(
            text,
            "Frequency scale factors: {} (thermal terms), {} (zero-point energy)",
            t.scale.0, t.scale.1
        );
    }
    let c = t.rotational_constants_ghz;
    let _ = writeln!(
        text,
        "Rotational constants [GHz] {:.5} {:.5} {:.5}",
        c[0], c[1], c[2]
    );
    let _ = writeln!(text, "Symmetry number {}", t.symmetry_number);
    let _ = writeln!(
        text,
        "Zero-point energy (ZPE) {:.10} [Eh]",
        t.zero_point_energy
    );
    let heads: Vec<String> = ["tot", "elec", "trans", "rot", "vib"]
        .iter()
        .map(|h| format!("{h:>20}"))
        .collect();
    let _ = writeln!(text, "                    {}", heads.join(" "));
    let values = |p: &Parts| {
        [
            p.total,
            p.electronic,
            p.translational,
            p.rotational,
            p.vibrational,
        ]
    };
    for (title, parts) in [
        ("Entropy [Eh/K]", &t.entropy),
        ("Cv [Eh/K]", &t.cv),
        ("Cp [Eh/K]", &t.cp),
    ] {
        let cells: Vec<String> = values(parts).iter().map(|v| format!("{v:20.10}")).collect();
        let _ = writeln!(text, "{title:<20} {}", cells.join(" "));
    }
    let wide = |parts: &Parts| -> String {
        let cells: Vec<String> = values(parts).iter().map(|v| format!("{v:20.10}")).collect();
        cells.join("    ")
    };
    let _ = writeln!(
        text,
        "Internal energy [Eh]     {}",
        wide(&t.internal_energy)
    );
    let _ = writeln!(
        text,
        "Total internal energy [Eh]  {:.10}",
        t.internal_energy.total
    );
    let _ = writeln!(
        text,
        "Electronic energy [Eh]      {:.10}",
        t.electronic_energy
    );
    let _ = writeln!(text, "Enthalpy [Eh]           {}", wide(&t.enthalpy));
    let _ = writeln!(text, "Total enthalpy [Eh]        {:.10}", t.enthalpy.total);
    let _ = writeln!(text, "Gibbs free energy [Eh]  {}", wide(&t.gibbs));
    let _ = writeln!(text, "Total Gibbs free energy [Eh]  {:.10}", t.gibbs.total);
    if let Some([s, h, g]) = t.uncorrected_vibration {
        let _ = writeln!(
            text,
            "Vibration without the low-frequency correction: S {s:.10} [Eh/K], H {h:.10} [Eh], \
             G {g:.10} [Eh]"
        );
    }
    if t.imaginary > 0 {
        let _ = writeln!(
            text,
            "Imaginary frequencies (not included): {}",
            t.imaginary
        );
    }
    if t.inverted > 0 {
        let _ = writeln!(text, "Imaginary frequencies taken as real: {}", t.inverted);
    }
    text
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::{positions, Angstrom, Element, SpinCharge, Units};

    /// Water with a diagonal-dominant model Hessian: three vibrations.
    fn water() -> (MolecularSystem, Mat<f64>) {
        let sys = MolecularSystem::new(
            vec![Element::O, Element::H, Element::H],
            &positions::<Angstrom>(&[
                [0.0, 0.0, 0.117],
                [0.0, 0.757, -0.469],
                [0.0, -0.757, -0.469],
            ]),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        // Springs along the two bonds and between the hydrogens.
        let mut h = Mat::<f64>::zeros(9, 9);
        for (i, j, k) in [(0, 1, 0.5), (0, 2, 0.5), (1, 2, 0.1)] {
            let d = sys
                .delta(crate::domain::AtomId::new(i), crate::domain::AtomId::new(j))
                .value();
            for a in 0..3 {
                for b in 0..3 {
                    let v = k * d[a] * d[b];
                    h[(3 * i + a, 3 * i + b)] += v;
                    h[(3 * j + a, 3 * j + b)] += v;
                    h[(3 * i + a, 3 * j + b)] -= v;
                    h[(3 * j + a, 3 * i + b)] -= v;
                }
            }
        }
        (sys, h)
    }

    #[test]
    fn reports_have_the_layout_of_multioptpy() {
        let (sys, h) = water();
        let analysis = analyze(&sys, &h, -76.4, &FrequencySettings::default()).unwrap();
        assert_eq!(analysis.point_group.label, "C2v");
        assert_eq!(analysis.thermo.symmetry_number, 2);
        assert_eq!(analysis.thermo.vibrations, 3);
        let table = normal_modes_text(&sys, &analysis.modes, 0.1);
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(
            lines[0],
            "Mode                                 0                   1                   2"
        );
        assert!(lines[1].starts_with("Freq [cm^-1]          "));
        assert!(lines[5].starts_with("Normal mode                   x         y         z"));
        assert!(lines[6].starts_with("       O               "));
        assert_eq!(lines.len(), 10);
        let report = thermochemistry_text(&analysis);
        assert!(report
            .starts_with("Point group: C2v\nTemperature 298.1500 [K]\nPressure 101325.00 [Pa]\n"));
        assert!(report.contains("Symmetry number 2\n"));
        assert!(report.contains("Total Gibbs free energy [Eh]  -76."));
        // Without the point-group analysis: C1 and the symmetry number given.
        let plain = FrequencySettings {
            symmetry_tolerance: None,
            ..FrequencySettings::default()
        };
        let c1 = analyze(&sys, &h, -76.4, &plain).unwrap();
        assert_eq!(
            (c1.point_group.label.as_str(), c1.thermo.symmetry_number),
            ("C1", 1)
        );
        // Symmetry number 2 lowers the rotational entropy by k ln 2.
        let k = Units::BOLTZMANN_HARTREE_PER_K;
        let difference = c1.thermo.entropy.rotational - analysis.thermo.entropy.rotational;
        assert!((difference - k * 2.0_f64.ln()).abs() < 1e-15);
    }
}
