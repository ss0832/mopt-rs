//! The constants of the bias options of a command line and the derivatives in them
//! (`optmain -bias_derivatives`; the numbers are those of [`crate::pes::bias_response`]).
//!
//! A constant is a number among the arguments of a bias option that the option still reads
//! when it is moved a little: `-kp 0.5 1.5 1,2` has the force constant 0.5 and the distance
//! 1.5; an argument with commas (the limits of a well, the two ends of a ramp) has a constant
//! per field. Atom numbers read only as whole numbers and are no constants, nor are words.
//! A derivative is per unit of the option as it is written (kJ/mol for the AFIR collision
//! energy, Angstrom for distances, degrees for angles, atomic units for spring constants;
//! MultiOptPy's units of each option). The numbers inside the expression of `-ubias` are not
//! found (the expression is one argument).
//!
//! The derivatives are exact (2.2.0; central differences before): the terms give them in
//! their own constants, and the slope of each of those in a written constant, the factor of a
//! unit, is read from the option itself (`written_slopes`). A written constant that the
//! energy has no derivative in (an exponent, a time, a constant of a bias that is relaxed
//! inside) is reported with the reason, not differenced.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use faer::{Col, Mat};

use super::bias::BiasRegistry;
use crate::core_infra::log::Logger;
use crate::domain::{MolecularSystem, Units};
use crate::error::{MoptError, MoptResult};
use crate::pes::bias_response::{
    default_step, stationary_response, stationary_second_derivatives, terms_derivatives,
    ConstantDerivative, StationaryResponse,
};
use crate::pes::term::{PesTerm, TermContext};

/// The name that stands for the option in a constant of the calculator: a parameter
/// ([`crate::pes::native::gxtb::caps::CapParameter`], the field) of a kind of model substituents
/// of g-xTB (the argument).
pub const CAPS_FLAG: &str = "caps";

/// A constant of a bias option.
#[derive(Debug, Clone, PartialEq)]
pub struct BiasConstant {
    /// The option (`-kp`).
    pub flag: String,
    /// Its argument (from 0).
    pub argument: usize,
    /// The field of the argument (from 0; arguments without commas have one).
    pub field: usize,
    /// The fields of the argument.
    pub fields: usize,
    /// Its value as it is written.
    pub value: f64,
}

impl BiasConstant {
    /// `-kp argument 2` or `-wp argument 2, field 3` (from 1).
    pub fn name(&self) -> String {
        if self.flag == CAPS_FLAG {
            let parameter = crate::pes::native::gxtb::caps::CapParameter::ALL
                .get(self.field)
                .map_or("?", |p| p.name());
            format!("caps {}, {parameter}", self.argument + 1)
        } else if self.fields > 1 {
            format!(
                "{} argument {}, field {}",
                self.flag,
                self.argument + 1,
                self.field + 1
            )
        } else {
            format!("{} argument {}", self.flag, self.argument + 1)
        }
    }
}

/// The length of a prefix `name=` of `field` (a named parameter, as after the expression of
/// `-ubias`): 0 when the field has none.
pub(super) fn named_prefix(field: &str) -> usize {
    let Some(eq) = field.find('=') else { return 0 };
    let name = field[..eq].trim();
    let identifier = !name.is_empty()
        && name
            .chars()
            .enumerate()
            .all(|(i, c)| c == '_' || c.is_ascii_alphabetic() || (i > 0 && c.is_ascii_digit()));
    if identifier {
        eq + 1
    } else {
        0
    }
}

/// The byte ranges of the values of the comma-separated fields of `token`; of a field
/// `name=value`, the range of the value.
fn field_ranges(token: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut push = |start: usize, end: usize| {
        out.push((start + named_prefix(&token[start..end]), end));
    };
    for (i, c) in token.char_indices() {
        if c == ',' {
            push(start, i);
            start = i + 1;
        }
    }
    push(start, token.len());
    out
}

/// `tokens` with field `range` of argument `argument` set to `value`.
fn replaced(tokens: &[String], argument: usize, range: (usize, usize), value: f64) -> Vec<String> {
    let mut out = tokens.to_vec();
    let t = &tokens[argument];
    out[argument] = format!("{}{value}{}", &t[..range.0], &t[range.1..]);
    out
}

/// The constants of option `flag` with its arguments `tokens`.
pub fn bias_constants(registry: &BiasRegistry, flag: &str, tokens: &[String]) -> Vec<BiasConstant> {
    let mut out = Vec::new();
    for (argument, token) in tokens.iter().enumerate() {
        let ranges = field_ranges(token);
        for (field, &range) in ranges.iter().enumerate() {
            let Ok(value) = token[range.0..range.1].trim().parse::<f64>() else {
                continue;
            };
            if !value.is_finite() {
                continue;
            }
            let h = default_step(value);
            let reads = |v: f64| {
                registry
                    .parse_option(flag, &replaced(tokens, argument, range, v))
                    .is_ok()
            };
            // A strength that may not be negative is a constant at zero, too.
            if reads(value + h) && (value == 0.0 || reads(value - h)) {
                out.push(BiasConstant {
                    flag: flag.to_string(),
                    argument,
                    field,
                    fields: ranges.len(),
                    value,
                });
            }
        }
    }
    out
}

/// The terms of option `flag` with `tokens` for `sys`.
pub fn option_terms(
    registry: &BiasRegistry,
    flag: &str,
    tokens: &[String],
    sys: &MolecularSystem,
) -> MoptResult<Vec<Arc<dyn PesTerm>>> {
    registry
        .parse_option(flag, tokens)?
        .iter()
        .map(|s| s.build(sys))
        .collect()
}

/// The derivatives in one constant, and the response of the stationary point where it was
/// computed.
#[derive(Debug, Clone)]
pub struct ConstantResult {
    /// The constant.
    pub constant: BiasConstant,
    /// The derivatives of the bias energy and its gradient.
    pub derivative: ConstantDerivative,
    /// `dH/dp` of the bias at the fixed structure (`None` when it was not asked for).
    pub d_hessian: Option<Mat<f64>>,
    /// How the stationary point moves (`None` when it was not computed).
    pub response: Option<StationaryResponse>,
}

/// The exact derivatives in the constants of bias options at a structure.
#[derive(Debug, Clone)]
pub struct ConstantResults {
    /// The constants with exact derivatives, in the order of the options.
    pub results: Vec<ConstantResult>,
    /// The constants without them, each with the reason (an exponent, a time, a constant that
    /// enters its option otherwise than linearly, a bias that is relaxed inside).
    pub skipped: Vec<(BiasConstant, String)>,
    /// `d^2 E / dp dp'` of the bias energy at the fixed structure, over `results`.
    pub d2_energy: Mat<f64>,
    /// `d^2 E* / dp dp'` of the energy with the bias of the stationary point, over `results`
    /// (`None` without the data of a stationary point).
    pub d2_stationary: Option<Mat<f64>>,
    /// The number of negative curvatures of the stationary point (the eigenvalues of its
    /// Hessian below zero, the removed directions taken out); `None` without its data.
    pub negative_curvatures: Option<usize>,
    /// The Gibbs free energy of the stationary point with its derivatives, when it was asked
    /// for.
    pub free_energy: Option<FreeEnergy>,
}

/// The Gibbs free energy of a stationary point of the surface with the bias (the
/// thermochemistry of `-freq`: rigid rotor, harmonic oscillators with the quasi-harmonic
/// treatment of the settings) and its derivatives in the constants of the bias options.
///
/// `dG/dp = dE*/dp + dG_vib/dp + dG_rot/dp`. The rotational part follows the response of the
/// structure and is exact. The vibrational part follows the change of the Hessian of the
/// stationary point, `dH*/dp = dH/dp + sum_i dH/dx_i dx_i*/dp`: the first term, the change of
/// the bias at the fixed structure, is always there and exact; the second, third derivatives
/// of the whole surface along the response of the structure, only with `third_derivatives`
/// (it is expensive, and needs a calculator that has them). With `-freq_bav molecule` the
/// vibrational part also follows the response of the structure through the bound of Grimme's
/// free rotor (the mean moment of inertia), exactly.
#[derive(Debug, Clone)]
pub struct FreeEnergy {
    /// `G` (Hartree).
    pub gibbs: f64,
    /// `G - E`, the thermal correction with the zero-point energy.
    pub correction: f64,
    /// Temperature (K).
    pub temperature: f64,
    /// `dG/dp` of every constant of [`ConstantResults::results`].
    pub d_gibbs: Vec<f64>,
    /// Its vibrational part.
    pub d_vibrational: Vec<f64>,
    /// Its rotational part.
    pub d_rotational: Vec<f64>,
    /// Whether the third derivatives of the surface along the response of the structure are
    /// in the vibrational part.
    pub third_derivatives: bool,
    /// Why they are not, where they were asked for as [`CubicTerm::Auto`] and the surface has
    /// none.
    pub third_missing: Option<String>,
    /// The point group found at this structure.
    pub point_group: String,
    /// The symmetry number, the rotor, and the number of vibrations that `G` was computed
    /// with: those asked for (kept from the start of a run), or else those of the structure.
    pub choices: crate::vib::ThermoChoices,
    /// Those that the structure itself gives (its point group, its rotor, the vibrations
    /// above the lowest wavenumber).
    pub found: crate::vib::ThermoChoices,
}

/// What the free energy of [`write_bias_derivatives`] is asked with: the settings of the
/// thermochemistry, whether the third derivatives of the surface are taken, and the
/// symmetry number, rotor, and number of vibrations to keep (from the start of a run; none:
/// those of the structure).
#[derive(Debug, Clone, Copy)]
pub struct FreeEnergyRequest<'a> {
    /// The settings of `-freq`.
    pub settings: &'a crate::vib::FrequencySettings,
    /// The third derivatives of the surface along the response of the structure.
    pub third: CubicTerm,
    /// The choices to keep.
    pub choices: Option<crate::vib::ThermoChoices>,
}

/// The file of the free energy and its derivatives.
pub const FREE_ENERGY_FILE: &str = "bias_free_energy.csv";

/// Where the third derivatives of the surface come from: its calculator and its terms.
struct Surface<'a> {
    calc: &'a dyn crate::pes::calculator::Calculator,
    terms: &'a [Arc<dyn PesTerm>],
    ctx: &'a TermContext<'a>,
}

impl Surface<'_> {
    /// The third derivatives of the whole surface at `sys` contracted with `patterns` for
    /// `triples`: analytic ones of the calculator plus the exact ones of every term, or (the
    /// inner error) which of them has none.
    fn cubic(
        &self,
        sys: &MolecularSystem,
        patterns: &[Col<f64>],
        triples: &[[usize; 3]],
    ) -> MoptResult<Result<Vec<f64>, String>> {
        let Some(mut total) = self.calc.cubic_contractions(sys, patterns, triples)? else {
            return Ok(Err(format!(
                "the calculator '{}' has no analytic third derivatives",
                self.calc.name()
            )));
        };
        for term in self.terms {
            let Some(part) = term.cubic_contractions(sys, self.ctx, patterns, triples)? else {
                return Ok(Err(format!(
                    "the term '{}' has no third derivatives",
                    term.name()
                )));
            };
            for (t, p) in total.iter_mut().zip(part) {
                *t += p;
            }
        }
        Ok(Ok(total))
    }
}

/// Whether the derivative of a free energy takes in the third derivatives of the surface along
/// the response of the structure (`"free_energy_third_derivatives"` of `run_biasopt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CubicTerm {
    /// Where the calculator and every bias term have them analytically (the default); else
    /// left out, with a note.
    Auto,
    /// Always; a calculator or a term without them is refused with the reason.
    On,
    /// Never (faster; the derivative at a frozen shape of the surface).
    Off,
}

impl CubicTerm {
    /// `true`, `false`, or `"auto"`.
    pub fn parse(v: &crate::core_infra::json::JsonValue) -> MoptResult<Self> {
        match (v.as_bool(), v.as_str()) {
            (Some(true), _) => Ok(Self::On),
            (Some(false), _) => Ok(Self::Off),
            (_, Some(s)) if s.eq_ignore_ascii_case("auto") => Ok(Self::Auto),
            _ => Err(MoptError::config(
                "free_energy_third_derivatives is true, false, or \"auto\"",
            )),
        }
    }
}

/// [`FreeEnergy`] of `sys` with the energy `energy` and the Hessian `hessian` of the whole
/// surface, for the constants of `results` (which have their `dH/dp` and responses). The third
/// derivatives of `surface` along the response of the structure are in the vibrational part as
/// `third` says ([`CubicTerm`]). With `choices`, the symmetry number, the rotor, and the
/// number of vibrations are those (in the value and in its derivatives alike).
#[allow(clippy::too_many_arguments)]
fn free_energy(
    sys: &MolecularSystem,
    energy: f64,
    hessian: &Mat<f64>,
    settings: &crate::vib::FrequencySettings,
    project_rigid: bool,
    results: &[ConstantResult],
    surface: &Surface<'_>,
    third: CubicTerm,
    choices: Option<&crate::vib::ThermoChoices>,
) -> MoptResult<FreeEnergy> {
    let mut settings = *settings;
    settings.project_rigid = project_rigid;
    settings.thermo.multiplicity = sys.spin_charge.multiplicity.max(1);
    // The whole surface, no constraints: the method of keeping them changes nothing (2.5.0).
    settings.null_space = false;
    let (analysis, found) = crate::vib::analyze_keeping(sys, hessian, energy, &settings, choices)?;
    let used = choices.copied().unwrap_or(found);
    let response =
        crate::vib::thermal_response_keeping(sys, &analysis.modes, &settings.thermo, Some(&used))?;
    let (mut d_gibbs, mut d_vibrational, mut d_rotational) = (Vec::new(), Vec::new(), Vec::new());
    // T(d_k, d_k, dx*/dp) of every vibration k and constant p: one call for all of them.
    let modes = response.patterns().len();
    let moving: Vec<&ConstantResult> = results.iter().filter(|r| r.response.is_some()).collect();
    // `auto` takes them where the calculator and the terms answer with them; `true` refuses a
    // surface that does not, with the reason.
    let mut third_missing = None;
    let cubic = if third != CubicTerm::Off && modes > 0 && !moving.is_empty() {
        let mut patterns: Vec<Col<f64>> = response.patterns().to_vec();
        patterns.extend(
            moving
                .iter()
                .filter_map(|r| r.response.as_ref().map(|s| s.d_structure.clone())),
        );
        let triples: Vec<[usize; 3]> = (0..moving.len())
            .flat_map(|j| (0..modes).map(move |k| [k, k, modes + j]))
            .collect();
        match surface.cubic(sys, &patterns, &triples)? {
            Ok(values) => Some(values),
            Err(why) if third == CubicTerm::On => {
                return Err(MoptError::config(format!(
                    "free_energy_third_derivatives true: {why}; the derivative of the free \
                     energy is available without them (\"auto\" takes them where they exist, \
                     false never)"
                )))
            }
            Err(why) => {
                third_missing = Some(why);
                None
            }
        }
    } else {
        None
    };
    let mut moved = 0;
    for r in results {
        let mut curvatures = match &r.d_hessian {
            Some(dh) => response.curvature_changes(dh),
            None => vec![0.0; modes],
        };
        if r.response.is_some() {
            if let Some(values) = &cubic {
                for (k, c) in curvatures.iter_mut().enumerate() {
                    *c += values[moved * modes + k];
                }
            }
            moved += 1;
        }
        // With `-freq_bav molecule` the bound of Grimme's free rotor moves with the moments
        // of inertia, so the vibrational part follows the structure that way too.
        let vibrational = response.of_curvatures(&curvatures)?
            + r.response
                .as_ref()
                .map_or(0.0, |s| response.of_bound(&s.d_structure));
        let rotational = r
            .response
            .as_ref()
            .map_or(0.0, |s| response.of_structure(&s.d_structure));
        d_gibbs.push(r.derivative.d_energy + vibrational + rotational);
        d_vibrational.push(vibrational);
        d_rotational.push(rotational);
    }
    let gibbs = analysis.thermo.gibbs.total;
    Ok(FreeEnergy {
        gibbs,
        correction: gibbs - energy,
        temperature: settings.thermo.temperature,
        d_gibbs,
        d_vibrational,
        d_rotational,
        third_derivatives: cubic.is_some(),
        third_missing,
        point_group: analysis.point_group.label.clone(),
        choices: used,
        found,
    })
}

/// The choices of a thermochemistry in words: `symmetry number 10, linear rotor, 15
/// vibrations`.
pub fn choices_text(c: &crate::vib::ThermoChoices) -> String {
    let rotor = match c.rotor {
        crate::vib::RotorType::Atom => "an atom",
        crate::vib::RotorType::Linear => "linear rotor",
        crate::vib::RotorType::Regular => "nonlinear rotor",
    };
    format!(
        "symmetry number {}, {rotor}, {} vibrations",
        c.symmetry_number, c.vibrations
    )
}

/// [`FREE_ENERGY_FILE`] and the lines of the log.
fn write_free_energy(
    f: &FreeEnergy,
    results: &[ConstantResult],
    dir: &Path,
    log: &Logger,
) -> MoptResult<()> {
    let kcal = Units::HARTREE_TO_KCAL_MOL;
    let mut csv = format!(
        "# G = {:.10} Hartree at {} K (G - E = {:.10} Hartree); the vibrational part of dG/dp \
         {} the third derivatives of the surface along the response of the structure\n",
        f.gibbs,
        f.temperature,
        f.correction,
        if f.third_derivatives {
            "has"
        } else {
            "is without"
        }
    );
    // The symmetry number, rotor, and vibrations it was computed with, where they are not
    // those of this structure (kept from the start of a run).
    let kept = (f.choices != f.found).then(|| {
        format!(
            "{} kept; this structure (point group {}) gives {}",
            choices_text(&f.choices),
            f.point_group,
            choices_text(&f.found)
        )
    });
    if let Some(kept) = &kept {
        let _ = writeln!(csv, "# {kept}");
    }
    if let Some(why) = &f.third_missing {
        let _ = writeln!(csv, "# the third derivatives are left out: {why}");
    }
    csv.push_str(
        "constant,dG_dp_hartree,dG_dp_kcal_mol,dE_dp_hartree,vibrational_hartree,\
         rotational_hartree\n",
    );
    let mut text = format!(
        "Gibbs free energy of the stationary point with the bias: {:.10} Hartree at {} K (G - E \
         = {:.4} kcal/mol). dG/dp ({}):",
        f.gibbs,
        f.temperature,
        f.correction * kcal,
        if f.third_derivatives {
            "with the third derivatives of the surface"
        } else {
            "the change of the Hessian of the bias at the fixed structure and the rotation; \
             without the third derivatives of the surface"
        }
    );
    if let Some(kept) = &kept {
        let _ = write!(text, "\n  ({kept})");
    }
    if let Some(why) = &f.third_missing {
        let _ = write!(
            text,
            "\n  (the third derivatives of the surface are left out: {why})"
        );
    }
    for (i, r) in results.iter().enumerate() {
        let _ = writeln!(
            csv,
            "\"{}\",{:.10e},{:.10e},{:.10e},{:.10e},{:.10e}",
            r.constant.name(),
            f.d_gibbs[i],
            f.d_gibbs[i] * kcal,
            r.derivative.d_energy,
            f.d_vibrational[i],
            f.d_rotational[i]
        );
        let _ = write!(
            text,
            "\n  {}: {:+.6e} kcal/mol per unit (dE/dp {:+.6e})",
            r.constant.name(),
            f.d_gibbs[i] * kcal,
            r.derivative.d_energy * kcal
        );
    }
    log.info(&text);
    std::fs::write(dir.join(FREE_ENERGY_FILE), csv)
        .map_err(|e| MoptError::config(format!("cannot write {FREE_ENERGY_FILE}: {e}")))
}

/// The constants of the terms of an option at `ctx`, and what the option parsed to (as text,
/// to tell whether a written constant changed anything at all).
fn internal_constants(
    registry: &BiasRegistry,
    flag: &str,
    tokens: &[String],
    sys: &MolecularSystem,
    ctx: &TermContext<'_>,
) -> MoptResult<(Vec<Vec<f64>>, String)> {
    let specs = registry.parse_option(flag, tokens)?;
    let constants = specs
        .iter()
        .map(|s| s.build(sys).map(|term| term.constants(ctx)))
        .collect::<MoptResult<Vec<_>>>()?;
    Ok((constants, format!("{specs:?}")))
}

/// The slopes `d c_j / dp` of the constants of every term of option `flag` in its written
/// constant `constant` (per term, in the order of `PesTerm::constants`), or why the constant
/// has no exact derivative.
///
/// A written constant reaches the constants of the terms by a linear map (the factor of a
/// unit, the two ends of a ramp), and the slope of a linear map is exact from two of its
/// values: the option is parsed with the constant moved up and down by an eighth of its value
/// (less where the option does not read that), and the map is checked to be linear with the
/// value in between. At zero, where an option may refuse a negative value, both values are above.
/// A constant that moves no constant of a term and still changes what the
/// option parses to (an exponent, a time) is refused, as is one that enters otherwise than
/// linearly.
fn written_slopes(
    registry: &BiasRegistry,
    flag: &str,
    tokens: &[String],
    constant: &BiasConstant,
    sys: &MolecularSystem,
    ctx: &TermContext<'_>,
) -> MoptResult<Result<Vec<Vec<f64>>, String>> {
    let range = field_ranges(&tokens[constant.argument])[constant.field];
    let (base, base_text) = internal_constants(registry, flag, tokens, sys, ctx)?;
    let scale = constant.value.abs().max(1e-3);
    for power in [3, 6, 9, 12, 15] {
        let h = scale * 0.5_f64.powi(power);
        let moved = |v: f64| {
            internal_constants(
                registry,
                flag,
                &replaced(tokens, constant.argument, range, v),
                sys,
                ctx,
            )
        };
        // The two values as the option reads them (their difference is exact), and the constants
        // in the middle of them.
        let (above, mut below) = (constant.value + h, constant.value - h);
        let (Ok((up, up_text)), mut low) = (moved(above), moved(below)) else {
            continue;
        };
        let mut middle = base.clone();
        if low.is_err() && constant.value == 0.0 {
            below = 0.0;
            low = Ok((base.clone(), base_text.clone()));
            let Ok((half, _)) = moved(0.5 * h) else {
                continue;
            };
            middle = half;
        }
        let Ok((down, _)) = low else {
            continue;
        };
        let same_shape = |other: &[Vec<f64>]| {
            other.len() == base.len() && other.iter().zip(&base).all(|(a, b)| a.len() == b.len())
        };
        if !same_shape(&up) || !same_shape(&down) || !same_shape(&middle) {
            return Ok(Err(
                "the terms of the option change with it (a term appears or goes)".to_string(),
            ));
        }
        let mut slopes = Vec::with_capacity(base.len());
        let mut moves_any = false;
        for ((b, u), d) in middle.iter().zip(&up).zip(&down) {
            let mut of_term = Vec::with_capacity(b.len());
            for ((&c0, &cu), &cd) in b.iter().zip(u).zip(d) {
                let size = c0.abs() + cu.abs() + cd.abs();
                if (cu + cd - 2.0 * c0).abs() > 1e-11 * size {
                    return Ok(Err(
                        "it does not enter the constants of the energy linearly".to_string(),
                    ));
                }
                let slope = (cu - cd) / (above - below);
                moves_any |= slope != 0.0;
                of_term.push(slope);
            }
            slopes.push(of_term);
        }
        if !moves_any && up_text != base_text {
            return Ok(Err(
                "the energy has no derivative in it (an exponent, a time, a constant of a \
                 bias that is relaxed inside or keeps a history)"
                    .to_string(),
            ));
        }
        return Ok(Ok(slopes));
    }
    Ok(Err(
        "the option does not read it when it is moved".to_string()
    ))
}

/// The Hessian of the whole surface at a stationary point, the gradient there without the
/// bias, and the directions taken out (rigid motions, constraints).
pub struct StationaryData<'a> {
    /// Hessian of the whole surface (Hartree / Bohr^2).
    pub hessian: &'a Mat<f64>,
    /// Gradient of the surface without the bias.
    pub unbiased_gradient: &'a Col<f64>,
    /// Orthonormal directions taken out.
    pub removed: Option<&'a Mat<f64>>,
}

/// The eigenvalues and eigenvectors of the Hessian of `stationary` with its removed directions
/// taken out, and the size below which an eigenvalue belongs to those directions.
fn curvatures(stationary: &StationaryData<'_>) -> MoptResult<(Vec<f64>, Mat<f64>, f64)> {
    let n = stationary.hessian.nrows();
    let h = match stationary.removed {
        Some(r) => {
            let p = Mat::<f64>::identity(n, n) - r * r.transpose();
            &p * stationary.hessian * &p
        }
        None => stationary.hessian.clone(),
    };
    let sym = Mat::from_fn(n, n, |i, j| 0.5 * (h[(i, j)] + h[(j, i)]));
    let (values, vectors) = crate::math::linalg::symmetric_eigen(&sym)?;
    let largest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let cutoff = crate::pes::bias_response::RESPONSE_CUTOFF * largest.max(f64::MIN_POSITIVE);
    Ok((values.iter().copied().collect(), vectors, cutoff))
}

/// A curvature (Hartree/Bohr^2) above which, below zero, a direction counts as a downhill one
/// of a stationary point: smaller ones are those of motions the surface barely depends on, at
/// the accuracy of a converged optimization.
pub const NEGATIVE_CURVATURE: f64 = 1e-5;

/// The number of negative curvatures of the stationary point of `stationary`.
fn negative_curvatures(stationary: &StationaryData<'_>) -> MoptResult<usize> {
    let (values, _, cutoff) = curvatures(stationary)?;
    let floor = cutoff.max(NEGATIVE_CURVATURE);
    Ok(values.iter().filter(|v| **v < -floor).count())
}

/// The exact derivatives in every constant of `options` (flags with their arguments) at `sys`
/// (with `need_hessian` also those of the Hessian of the bias), with the response of the
/// stationary point when `stationary` is given. A constant without an exact derivative is
/// listed in [`ConstantResults::skipped`] with the reason; none is replaced by a difference.
pub fn constant_results(
    registry: &BiasRegistry,
    options: &[(String, Vec<String>)],
    sys: &MolecularSystem,
    ctx: &TermContext<'_>,
    stationary: Option<&StationaryData<'_>>,
    need_hessian: bool,
) -> MoptResult<ConstantResults> {
    let mut results: Vec<ConstantResult> = Vec::new();
    let mut skipped = Vec::new();
    // The second derivatives of each option, a block of the whole matrix.
    let mut blocks: Vec<(usize, Mat<f64>)> = Vec::new();
    for (flag, tokens) in options {
        let mut constants = Vec::new();
        let mut slopes = Vec::new();
        for constant in bias_constants(registry, flag, tokens) {
            match written_slopes(registry, flag, tokens, &constant, sys, ctx)
                .map_err(|e| e.context(constant.name()))?
            {
                Ok(s) => {
                    constants.push(constant);
                    slopes.push(s);
                }
                Err(why) => skipped.push((constant, why)),
            }
        }
        if constants.is_empty() {
            continue;
        }
        let terms = option_terms(registry, flag, tokens, sys)?;
        let d = terms_derivatives(&terms, &slopes, sys, ctx, need_hessian)
            .map_err(|e| e.context(flag.clone()))?;
        blocks.push((results.len(), d.d2_energy));
        let mut hessians = d.d_hessian.map(Vec::into_iter);
        for (constant, derivative) in constants.into_iter().zip(d.first) {
            results.push(ConstantResult {
                constant,
                derivative,
                d_hessian: hessians.as_mut().and_then(Iterator::next),
                response: None,
            });
        }
    }
    let n = results.len();
    let mut d2_energy = Mat::<f64>::zeros(n, n);
    for (offset, block) in &blocks {
        for i in 0..block.nrows() {
            for j in 0..block.ncols() {
                d2_energy[(offset + i, offset + j)] = block[(i, j)];
            }
        }
    }
    let d2_stationary = match stationary {
        Some(s) => {
            for r in &mut results {
                r.response = Some(stationary_response(
                    s.hessian,
                    &r.derivative,
                    s.unbiased_gradient,
                    s.removed,
                )?);
            }
            let first: Vec<ConstantDerivative> =
                results.iter().map(|r| r.derivative.clone()).collect();
            let responses: Vec<StationaryResponse> =
                results.iter().filter_map(|r| r.response.clone()).collect();
            Some(stationary_second_derivatives(
                &d2_energy, &first, &responses,
            )?)
        }
        None => None,
    };
    let negative_curvatures = match stationary {
        Some(s) => Some(negative_curvatures(s)?),
        None => None,
    };
    Ok(ConstantResults {
        results,
        skipped,
        d2_energy,
        d2_stationary,
        negative_curvatures,
        free_energy: None,
    })
}

/// Add the constants `own` of the calculator to `all`, with the response of the stationary point
/// where there is one.
/// They belong to the surface without the bias, and their second derivatives and those of the
/// Hessian are not there: the second derivatives of `all` are left out with them.
pub(super) fn add_calculator_constants(
    all: &mut ConstantResults,
    own: Vec<crate::pes::calculator::ParameterDerivative>,
    stationary: Option<&StationaryData<'_>>,
) -> MoptResult<()> {
    if own.is_empty() {
        return Ok(());
    }
    let fields = own.iter().map(|p| p.parameter + 1).max().unwrap_or(1);
    for p in own {
        let derivative = ConstantDerivative {
            d_energy: p.d_energy,
            d_gradient: p.d_gradient,
        };
        let response = stationary
            .map(|s| stationary_response(s.hessian, &derivative, s.unbiased_gradient, s.removed))
            .transpose()?
            .map(|mut r| {
                r.d_unbiased_energy += p.d_energy;
                r
            });
        all.results.push(ConstantResult {
            constant: BiasConstant {
                flag: CAPS_FLAG.to_string(),
                argument: p.group,
                field: p.parameter,
                fields,
                value: p.value,
            },
            derivative,
            d_hessian: None,
            response,
        });
    }
    let n = all.results.len();
    let block = std::mem::replace(&mut all.d2_energy, Mat::zeros(0, 0));
    all.d2_energy = Mat::from_fn(n, n, |i, j| {
        if i < block.nrows() && j < block.ncols() {
            block[(i, j)]
        } else {
            f64::NAN
        }
    });
    all.d2_stationary = None;
    Ok(())
}

/// The largest displacement of an atom in `dx` (Bohr).
fn largest_shift(dx: &Col<f64>) -> f64 {
    (0..dx.nrows() / 3)
        .map(|i| (dx[3 * i].powi(2) + dx[3 * i + 1].powi(2) + dx[3 * i + 2].powi(2)).sqrt())
        .fold(0.0, f64::max)
}

/// The file of the second derivatives.
pub const SECOND_FILE: &str = "bias_second_derivatives.csv";
/// The file of the derivatives of the curvatures.
pub const CURVATURE_FILE: &str = "bias_curvature_derivatives.csv";

/// A square table of `matrix` over the constants of `results`, in Hartree per unit squared.
fn matrix_csv(title: &str, results: &[ConstantResult], matrix: &Mat<f64>) -> String {
    let mut out = format!("\"{title}\"");
    for r in results {
        let _ = write!(out, ",\"{}\"", r.constant.name());
    }
    out.push('\n');
    for (i, r) in results.iter().enumerate() {
        let _ = write!(out, "\"{}\"", r.constant.name());
        for j in 0..results.len() {
            let _ = write!(out, ",{:.10e}", matrix[(i, j)]);
        }
        out.push('\n');
    }
    out
}

/// The derivatives of the curvatures of the stationary point at the fixed structure: for every
/// eigenvector `v` of the Hessian of `stationary` (the removed directions taken out) with
/// eigenvalue `lambda`, `d lambda / dp = v . dH/dp v` of every constant with `dH/dp`.
fn curvature_csv(
    results: &[ConstantResult],
    stationary: &StationaryData<'_>,
) -> MoptResult<Option<String>> {
    if results.iter().all(|r| r.d_hessian.is_none()) {
        return Ok(None);
    }
    let (values, vectors, cutoff) = curvatures(stationary)?;
    let mut out = String::from("mode,curvature_hartree_bohr2");
    for r in results.iter().filter(|r| r.d_hessian.is_some()) {
        let _ = write!(out, ",\"d curvature / dp {}\"", r.constant.name());
    }
    out.push('\n');
    let mut mode = 0;
    for (k, value) in values.iter().enumerate() {
        if value.abs() <= cutoff {
            continue;
        }
        mode += 1;
        let v = vectors.col(k);
        let _ = write!(out, "{mode},{value:.10e}");
        for dh in results.iter().filter_map(|r| r.d_hessian.as_ref()) {
            let along = v.transpose() * &(dh * v);
            let _ = write!(out, ",{along:.10e}");
        }
        out.push('\n');
    }
    Ok(Some(out))
}

/// Write `all` to `bias_derivatives.csv` in `dir` and to the log; the second derivatives to
/// [`SECOND_FILE`]; with the derivatives of the Hessian and `stationary`, the derivatives of
/// the curvatures to [`CURVATURE_FILE`].
pub fn write_constant_results(
    all: &ConstantResults,
    stationary: Option<&StationaryData<'_>>,
    dir: &Path,
    log: &Logger,
) -> MoptResult<()> {
    let results = &all.results;
    for (constant, why) in &all.skipped {
        log.info(&format!(
            "Bias derivatives: {} = {} has no exact derivative: {why}.",
            constant.name(),
            constant.value
        ));
    }
    if results.is_empty() {
        log.info("Bias derivatives: the bias options have no constants with derivatives.");
        return Ok(());
    }
    let kcal = Units::HARTREE_TO_KCAL_MOL;
    let mut csv = String::from(
        "constant,option,argument,field,value,dE_bias_dp_hartree,dE_bias_dp_kcal_mol,\
         dE_unbiased_dp_hartree,dE_unbiased_dp_kcal_mol,largest_atom_shift_angstrom,\
         rigid_or_constraints_removed,smallest_curvature\n",
    );
    let mut text = String::from(
        "Derivatives in the constants of the bias options (exact; per unit of the option as \
         written; the stationary point moves by dx/dp = -H^+ dg/dp):",
    );
    for r in results {
        let c = &r.constant;
        let d = &r.derivative;
        let (de0, shift, removed, curvature) = match &r.response {
            Some(s) => (
                Some(s.d_unbiased_energy),
                Some(largest_shift(&s.d_structure) * Units::BOHR_TO_ANGSTROM),
                Some(s.rigid_removed),
                Some(s.smallest_curvature),
            ),
            None => (None, None, None, None),
        };
        let opt = |v: Option<f64>| v.map_or_else(String::new, |v| format!("{v:.10e}"));
        let _ = writeln!(
            csv,
            "\"{}\",{},{},{},{},{:.10e},{:.10e},{},{},{},{},{}",
            c.name(),
            c.flag,
            c.argument + 1,
            c.field + 1,
            c.value,
            d.d_energy,
            d.d_energy * kcal,
            opt(de0),
            opt(de0.map(|v| v * kcal)),
            opt(shift),
            removed.map_or_else(String::new, |b| b.to_string()),
            opt(curvature)
        );
        let _ = write!(
            text,
            "\n  {} = {}: dE(bias)/dp {:+.6e} kcal/mol",
            c.name(),
            c.value,
            d.d_energy * kcal
        );
        if let (Some(de0), Some(shift)) = (de0, shift) {
            let _ = write!(
                text,
                "; the optimized structure: dE(without bias)/dp {:+.6e} kcal/mol, largest atom \
                 shift {shift:.4e} Angstrom per unit",
                de0 * kcal
            );
        }
    }
    log.info(&text);
    let write = |name: &str, body: String| {
        std::fs::write(dir.join(name), body)
            .map_err(|e| MoptError::config(format!("cannot write {name}: {e}")))
    };
    write("bias_derivatives.csv", csv)?;
    let mut second = matrix_csv(
        "d2E_bias/dp dp' at the fixed structure (Hartree per unit squared)",
        results,
        &all.d2_energy,
    );
    if let Some(m) = &all.d2_stationary {
        second.push('\n');
        second.push_str(&matrix_csv(
            "d2E*/dp dp' of the energy with the bias of the stationary point (Hartree per unit \
             squared)",
            results,
            m,
        ));
        let mut line = String::from(
            "Second derivatives of the energy with the bias of the stationary point, \
             d2E*/dp2 (kcal/mol per unit squared):",
        );
        for (i, r) in results.iter().enumerate() {
            let _ = write!(line, "\n  {}: {:+.6e}", r.constant.name(), m[(i, i)] * kcal);
        }
        log.info(&line);
    }
    write(SECOND_FILE, second)?;
    if let Some(s) = stationary {
        if let Some(body) = curvature_csv(results, s)? {
            write(CURVATURE_FILE, body)?;
        }
    }
    Ok(())
}

/// The file of the derivatives of the bias energy at every iteration.
pub const ITERATIONS_FILE: &str = "bias_derivatives_iterations.csv";

/// `dE_bias/dp` of every constant at every iteration of an optimization, appended to
/// [`ITERATIONS_FILE`] (MultiOptPy writes `dE_bias_pot/d_param` of every bias at every
/// iteration).
pub struct IterationDerivatives {
    registry: BiasRegistry,
    options: Vec<(String, Vec<String>)>,
    constants: Vec<BiasConstant>,
    start: MolecularSystem,
    path: std::path::PathBuf,
}

impl IterationDerivatives {
    /// For the bias `options` of a run from `start` in the run directory `dir` (the file is
    /// written anew).
    pub fn new(
        options: &[(String, Vec<String>)],
        start: &MolecularSystem,
        dir: &Path,
    ) -> MoptResult<Self> {
        let registry = BiasRegistry::new();
        let constants: Vec<BiasConstant> = options
            .iter()
            .flat_map(|(flag, tokens)| bias_constants(&registry, flag, tokens))
            .collect();
        let path = dir.join(ITERATIONS_FILE);
        let mut head = String::from("iteration");
        for c in &constants {
            let _ = write!(head, ",\"dE/dp {} (Hartree per unit)\"", c.name());
        }
        head.push('\n');
        std::fs::write(&path, head)?;
        Ok(Self {
            registry,
            options: options.to_vec(),
            constants,
            start: start.clone(),
            path,
        })
    }
}

impl crate::workflow::Observer for IterationDerivatives {
    fn on_iteration(
        &mut self,
        report: &crate::opt::state_machine::IterationReport,
    ) -> MoptResult<()> {
        use std::io::Write as _;
        if self.constants.is_empty() {
            return Ok(());
        }
        let sys = &report.system;
        let ctx = TermContext::at_iteration(report.iteration, &self.start);
        let all = constant_results(&self.registry, &self.options, sys, &ctx, None, false)?;
        let mut line = report.iteration.to_string();
        for c in &self.constants {
            // A constant without an exact derivative leaves its column empty.
            match all.results.iter().find(|r| r.constant == *c) {
                Some(r) => {
                    let _ = write!(line, ",{:.10e}", r.derivative.d_energy);
                }
                None => line.push(','),
            }
        }
        line.push('\n');
        std::fs::OpenOptions::new()
            .append(true)
            .open(&self.path)?
            .write_all(line.as_bytes())?;
        Ok(())
    }
}

/// Whether the surface with the Hessian `hessian` does not depend on the rigid motions `r` of
/// the structure at `x`: their curvature vanishes against that of the vibrations, but for what
/// the gradient `residual` that the optimization left makes. A surface that turns with the
/// structure has `H (w x x) = w x g` for a rotation `w`, so that a unit displacement along it has
/// a curvature of up to `|w| |g|`.
fn rigid_free(hessian: &Mat<f64>, r: &Mat<f64>, x: &Col<f64>, residual: &Col<f64>) -> bool {
    let atoms = x.nrows() / 3;
    let distance = |v: &dyn Fn(usize) -> f64, i: usize, j: usize| -> f64 {
        (0..3)
            .map(|c| (v(3 * i + c) - v(3 * j + c)).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    // `|w|` of a column: how much the atoms move against each other per distance (at least that,
    // and equal to it for two atoms across the axis; twice it is taken).
    let mut turn = 0.0_f64;
    for k in 0..r.ncols() {
        for i in 0..atoms {
            for j in 0..i {
                let apart = distance(&|m| x[m], i, j);
                if apart > 0.0 {
                    turn = turn.max(distance(&|m| r[(m, k)], i, j) / apart);
                }
            }
        }
    }
    let left = 2.0 * turn * residual.norm_l2();
    let along = r.transpose() * hessian * r;
    let largest = (0..hessian.nrows())
        .flat_map(|i| (0..hessian.ncols()).map(move |j| (i, j)))
        .fold(0.0_f64, |m, (i, j)| m.max(hessian[(i, j)].abs()));
    let rigid = (0..along.nrows())
        .flat_map(|i| (0..along.ncols()).map(move |j| (i, j)))
        .fold(0.0_f64, |m, (i, j)| m.max(along[(i, j)].abs()));
    rigid <= 1e-5 * largest.max(f64::MIN_POSITIVE) + left
}

/// `optmain -bias_derivatives`: at the converged structure `sys` of `opt` (started from
/// `start`, `iterations` iterations), the Hessian of the whole surface, and the derivatives in
/// every constant of `options` with the response of the stationary point (constraints and,
/// where the surface does not depend on them, the rigid motions taken out), to
/// `bias_derivatives.csv` in `dir` and the log. With `thermo` ([`FreeEnergyRequest`]), also
/// the Gibbs free energy of the stationary point and its derivatives ([`FreeEnergy`],
/// [`FREE_ENERGY_FILE`]).
#[allow(clippy::too_many_arguments)]
pub fn write_bias_derivatives(
    opt: &mut crate::opt::state_machine::GeometryOptimizer,
    calc: &dyn crate::pes::calculator::Calculator,
    sys: &MolecularSystem,
    start: &MolecularSystem,
    iterations: usize,
    options: &[(String, Vec<String>)],
    constraints: &[crate::pes::constraint::Constraint],
    thermo: Option<FreeEnergyRequest<'_>>,
    dir: &Path,
    log: &Logger,
) -> MoptResult<Option<ConstantResults>> {
    let own = calc.parameter_derivatives(sys)?;
    if options.is_empty() && own.is_empty() {
        log.info("-bias_derivatives: no bias option was given.");
        return Ok(None);
    }
    if !own.is_empty() && thermo.is_some() {
        return Err(MoptError::unsupported(
            "the derivatives of a free energy in the parameters of model substituents (caps): the \
             derivative of the Hessian in them is not available; use the energies",
        ));
    }
    log.info("Derivatives in the constants of the bias options (Hessian of the whole surface)...");
    let registry = BiasRegistry::new();
    let ctx = TermContext::at_iteration(iterations, start);
    let tasks = opt.hessian_tasks(sys)?;
    let results = crate::workflow::driver::CalculatorSet::single(calc).evaluate(&tasks)?;
    let (energy, gradient, mut hessian) = opt.surface_hessian(sys, results)?;
    // The gradient without the bias: that of the whole surface less that of the options.
    let mut terms = Vec::new();
    for (flag, tokens) in options {
        terms.extend(option_terms(&registry, flag, tokens, sys)?);
    }
    let (_, bias_gradient) = crate::pes::bias_response::terms_value(&terms, sys, &ctx)?;
    let unbiased = &gradient - &bias_gradient;
    let mut columns: Vec<Col<f64>> = Vec::new();
    let mut rigid_allowed = true;
    if !constraints.is_empty() {
        let set = crate::pes::constraint::ConstraintSet::new(constraints, start, None)?;
        let frame = set.frame(sys, &gradient)?;
        for k in 0..frame.jacobian.nrows() {
            columns.push(frame.jacobian.row(k).transpose().to_owned());
        }
        // The Hessian of the Lagrangian in the space the constraints leave.
        hessian = &hessian - &frame.curvature;
        rigid_allowed = !set.breaks_rigid_body();
    }
    if rigid_allowed && calc.is_rigid_body_invariant() && !sys.has_pbc() {
        let r = crate::math::projection::build_tr_rot_basis(sys, false);
        // The gradient the optimization left, without the forces of the constraints.
        let mut residual = gradient.clone();
        if !columns.is_empty() {
            let m = Mat::from_fn(residual.nrows(), columns.len(), |i, j| columns[j][i]);
            if let Some(q) = crate::pes::bias_response::orthonormal_columns(&m) {
                let held = &q * (q.transpose() * &residual);
                residual -= held;
            }
        }
        if rigid_free(&hessian, &r, &sys.coords_flat_bohr(), &residual) {
            columns.extend((0..r.ncols()).map(|k| r.col(k).to_owned()));
        }
    }
    let removed = if columns.is_empty() {
        None
    } else {
        let m = Mat::from_fn(sys.n_atoms() * 3, columns.len(), |i, j| columns[j][i]);
        crate::pes::bias_response::orthonormal_columns(&m)
    };
    let data = StationaryData {
        hessian: &hessian,
        unbiased_gradient: &unbiased,
        removed: removed.as_ref(),
    };
    let mut results = constant_results(&registry, options, sys, &ctx, Some(&data), true)?;
    add_calculator_constants(&mut results, own, Some(&data))?;
    write_constant_results(&results, Some(&data), dir, log)?;
    if let Some(request) = thermo {
        if !constraints.is_empty() || sys.has_pbc() {
            log.info(
                "Free energy: not computed with constraints or in a periodic cell (the \
                 thermochemistry of a molecule does not apply).",
            );
        } else {
            let surface = Surface {
                calc,
                terms: &terms,
                ctx: &ctx,
            };
            let f = free_energy(
                sys,
                energy.value(),
                &hessian,
                request.settings,
                removed.is_some(),
                &results.results,
                &surface,
                request.third,
                request.choices.as_ref(),
            )?;
            write_free_energy(&f, &results.results, dir, log)?;
            results.free_energy = Some(f);
        }
    }
    Ok(Some(results))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn tokens(t: &[&str]) -> Vec<String> {
        t.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn constants_are_the_numbers_an_option_still_reads_when_moved() {
        let r = BiasRegistry::new();
        // -kp k r0 atoms: the atoms are no constants.
        let c = bias_constants(&r, "-kp", &tokens(&["0.5", "1.5", "1,2"]));
        assert_eq!(
            c.iter().map(|c| (c.argument, c.value)).collect::<Vec<_>>(),
            vec![(0, 0.5), (1, 1.5)]
        );
        // -ma gamma atoms atoms.
        let c = bias_constants(&r, "-ma", &tokens(&["100", "1", "2"]));
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].argument, c[0].value), (0, 100.0));
        assert_eq!(c[0].name(), "-ma argument 1");
        // A ramp has two fields.
        let c = bias_constants(&r, "-kp", &tokens(&["0.5,1.0", "1.5", "1,2"]));
        assert_eq!(c.len(), 3);
        assert_eq!(c[0].name(), "-kp argument 1, field 1");
    }

    #[test]
    fn a_moved_field_keeps_the_rest_of_its_argument() {
        let t = tokens(&["0.5,1.0", "1.5"]);
        let r = field_ranges(&t[0]);
        assert_eq!(r, vec![(0, 3), (4, 7)]);
        assert_eq!(replaced(&t, 0, r[1], 2.25), tokens(&["0.5,2.25", "1.5"]));
    }
}
