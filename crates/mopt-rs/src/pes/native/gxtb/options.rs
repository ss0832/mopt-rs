//! Settings of the g-xTB calculator (`-calc_opt key=value`) and the choice of the reference.
//!
//! | key | values | default |
//! |---|---|---|
//! | `reference` | `r`, `u`, `ro`, `g` (only with `gxtb`, or agreeing with the name) | R for singlets (U with `-u`), U otherwise |
//! | `eeqbc` | `switching`, `fragment`, `original` | `switching` |
//! | `eeqbc_s` | stiffness of `switching` (> 0) | 1e6 |
//! | `eeqbc_fragments` | `1-5,8/6,7,9-12` (1-based atoms; `/` separates fragments) | bonds of the first structure |
//! | `eeqbc_fragment_charges` | `0,1,-1` (one integer per fragment, summing to the charge) | `Q/N` per atom |
//! | `spin_texture` | `ATOM:x,y,z/ATOM:x,y,z` initial atomic spin directions (G only) | all `+z` |
//! | `spin_search` | how many other starting arrangements of the spins the first structure is solved from, the lowest solution kept ([`super::spin_search`]; G only) | 0 |
//! | `broken_symmetry` | `true`/`false`: broken-symmetry guess of a U singlet | false |
//! | `guess` | `previous`, `eeqbc` (G: `previous` only) | `previous` |
//! | `accuracy` | scale of the SCF thresholds (> 0) | 1 |
//! | `max_iterations` | SCF iteration limit | 250 |
//! | `etemp` | electronic temperature (K, >= 0; not with RO) | 0 |
//! | `caps` | `ATOMS@FILE.json` or `ATOMS@level=-0.02,sigma=0.9`, separated by `;`: atoms (1-based, written as hydrogen) that are model substituents, with their parameters ([`super::caps`]) | none |
//! | `hessian_memory` | memory budget of the analytic Hessian (GiB) | half of the free memory |
//! | `eeqbc_hessian` | how the analytic Hessian and the third derivatives have the derivatives of the EEQ-BC charges: `stored` (Jacobians over all coordinates), `adjoint` (one solve of the charge equations per displacement, no Jacobian), `auto` (`adjoint` from [`super::tangent::EEQBC_ADJOINT_FROM`] atoms on); the results are the same ([`super::tangent::ChargeForm`]) | `auto` |
//! | `scf` | `auto`, `diis`, `second_order` ([`super::scf::ScfAlgorithm`]) | `auto` |
//! | `scf_precondition` | `auto` (the charge preconditioner where the mixer shows charge sloshing), `charge` (`(1 - chi K)^-1` on the shell charges in every iteration), `none` ([`super::scf::Precondition`]) | `auto` |
//! | `scf_trust_radius` | initial and largest trust radius of the Newton-CG (rad) | 0.5 |
//! | `scf_micro_iterations` | CG iterations per Newton step | 40 |
//! | `scf_stability` | `off`, `first` (analyse the first solution of a run; the table goes to the notes), `report` (every solution; nothing is changed), `follow` (also go on from an unstable solution) ([`super::stability`]; etemp = 0) | `first` for RO and G, `off` for R and U |
//! | `scf_log` | `quiet` (the run log has a line on an SCF only where the mixer stalled and the second-order method took over or an instability was followed, and one line for the first Hessian and the first third derivatives of a reference), `all` (a line for every SCF, Hessian, and third derivative) | `quiet` |
//!
//! The command options `-stability N` (analyse the solution of every `N`-th evaluation and go
//! on from an unstable one) and `-stability_external off|report|switch` (what is done about an
//! instability towards another kind of wavefunction) reach this calculator as they reach the
//! PySCF engine ([`super::stability::StabilitySettings`]). Without them the SCF of `scf=auto`
//! does not follow instabilities, as the official program does not; `scf=second_order` does
//! inside its own reference.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use super::caps::Caps;
use super::eeqbc::{EeqbcModel, EeqbcSetup, Fragments, DEFAULT_STIFFNESS};
use super::scf::{Precondition, ScfAlgorithm, ScfSettings};
use super::spin::SpinTexture;
use super::stability::{ExternalMode, StabilityMode, StabilitySettings};
use super::tangent::ChargeForm;
use crate::domain::{MolecularSystem, SpinCharge};
use crate::error::{MoptError, MoptResult};
use crate::pes::registry::CalculatorOptions;

/// The settings this calculator knows.
pub const KNOWN: &str = "reference, eeqbc, eeqbc_s, eeqbc_fragments, eeqbc_fragment_charges, \
                         spin_texture, spin_search, broken_symmetry, guess, accuracy, max_iterations, \
                         etemp, caps, hessian_memory, eeqbc_hessian, scf, scf_precondition, \
                         scf_trust_radius, scf_micro_iterations, scf_stability, scf_log";

/// The reference of the wavefunction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reference {
    /// Restricted closed shell.
    Restricted,
    /// Unrestricted.
    Unrestricted,
    /// Restricted open shell (high-spin ROKS).
    RestrictedOpen,
    /// Generalized (non-collinear two-component).
    Generalized,
}

impl Reference {
    /// Parse `r`, `u`, `ro`, `g`.
    pub fn parse(text: &str) -> MoptResult<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "r" => Ok(Self::Restricted),
            "u" => Ok(Self::Unrestricted),
            "ro" => Ok(Self::RestrictedOpen),
            "g" => Ok(Self::Generalized),
            other => Err(MoptError::config(format!(
                "gxtb: reference must be r, u, ro, or g, got '{other}'"
            ))),
        }
    }

    /// `R`, `U`, `RO`, `G`.
    pub fn letter(self) -> &'static str {
        match self {
            Self::Restricted => "R",
            Self::Unrestricted => "U",
            Self::RestrictedOpen => "RO",
            Self::Generalized => "G",
        }
    }

    /// The registry name that fixes this reference.
    pub fn calculator_name(self) -> &'static str {
        match self {
            Self::Restricted => "rgxtb",
            Self::Unrestricted => "ugxtb",
            Self::RestrictedOpen => "rogxtb",
            Self::Generalized => "ggxtb",
        }
    }

    /// The reference fixed by a registry name (`None` for `gxtb`).
    pub fn of_name(name: &str) -> MoptResult<Option<Self>> {
        match name.to_ascii_lowercase().as_str() {
            "gxtb" => Ok(None),
            "rgxtb" => Ok(Some(Self::Restricted)),
            "ugxtb" => Ok(Some(Self::Unrestricted)),
            "rogxtb" => Ok(Some(Self::RestrictedOpen)),
            "ggxtb" => Ok(Some(Self::Generalized)),
            other => Err(MoptError::config(format!(
                "'{other}' is not a g-xTB calculator (gxtb, rgxtb, ugxtb, rogxtb, ggxtb)"
            ))),
        }
    }
}

/// How the reference is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceChoice {
    /// Fixed by the name or by `reference=`.
    Fixed(Reference),
    /// From the multiplicity of each structure: R for singlets (U with `-u`), U otherwise.
    Auto {
        /// `-u`: U also for singlets.
        unrestricted_singlets: bool,
    },
}

/// The settings of one g-xTB calculator.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOptions {
    /// The registry name (`gxtb`, `rgxtb`, ...).
    pub name: &'static str,
    /// The reference.
    pub reference: ReferenceChoice,
    /// The EEQ-BC model.
    pub eeqbc: EeqbcModel,
    /// `eeqbc_fragments`, as written.
    pub fragments: Option<String>,
    /// `eeqbc_fragment_charges`, as written.
    pub fragment_charges: Option<String>,
    /// `spin_texture`: 0-based atoms and their (normalized) directions.
    pub spin_texture: Vec<(usize, [f64; 3])>,
    /// `spin_search`: the other starting arrangements of the first structure of G.
    pub spin_search: usize,
    /// A broken-symmetry guess for U singlets.
    pub broken_symmetry: bool,
    /// Start every SCF but the first from the previous structure's.
    pub guess_previous: bool,
    /// SCF settings.
    pub scf: ScfSettings,
    /// `caps`: the model substituents.
    pub caps: Caps,
    /// Memory budget of the analytic Hessian (GiB).
    pub hessian_memory_gib: Option<f64>,
    /// `eeqbc_hessian`: the form of the derivatives of the charges (`None`: by the number of
    /// atoms, [`ChargeForm::of`]).
    pub eeqbc_hessian: Option<ChargeForm>,
    /// The stability analysis (`-stability`, `-stability_external`, `scf_stability`).
    pub stability: StabilitySettings,
    /// `scf_log=all`: a line of the run log for every SCF, Hessian and third derivative.
    pub log_all: bool,
}

fn number(key: &str, value: &str) -> MoptResult<f64> {
    value
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| MoptError::config(format!("gxtb: {key} must be a number, got '{value}'")))
}

fn positive(key: &str, value: &str) -> MoptResult<f64> {
    let v = number(key, value)?;
    if v > 0.0 {
        Ok(v)
    } else {
        Err(MoptError::config(format!(
            "gxtb: {key} must be positive, got '{value}'"
        )))
    }
}

fn boolean(key: &str, value: &str) -> MoptResult<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(MoptError::config(format!(
            "gxtb: {key} must be true or false, got '{value}'"
        ))),
    }
}

/// `ATOM:x,y,z/ATOM:x,y,z` (1-based atoms).
fn texture(value: &str) -> MoptResult<Vec<(usize, [f64; 3])>> {
    let bad = |why: String| {
        MoptError::config(format!(
            "gxtb: spin_texture: {why} (expected ATOM:x,y,z/ATOM:x,y,z with 1-based atoms)"
        ))
    };
    let mut out: Vec<(usize, [f64; 3])> = Vec::new();
    for item in value
        .split(['/', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let (atom, dir) = item
            .split_once(':')
            .ok_or_else(|| bad(format!("'{item}' has no ':'")))?;
        let atom: usize = atom
            .trim()
            .parse()
            .ok()
            .filter(|&a| a >= 1)
            .ok_or_else(|| bad(format!("'{atom}' is not an atom number")))?;
        let parts: Vec<f64> = dir
            .split(',')
            .map(|c| c.trim().parse::<f64>())
            .collect::<Result<_, _>>()
            .map_err(|_| bad(format!("'{dir}' is not a direction x,y,z")))?;
        let [x, y, z] = parts[..] else {
            return Err(bad(format!("'{dir}' is not a direction x,y,z")));
        };
        let n = (x * x + y * y + z * z).sqrt();
        if !(n.is_finite() && n > 0.0) {
            return Err(bad(format!("the direction of atom {atom} has no length")));
        }
        if out.iter().any(|(a, _)| *a == atom - 1) {
            return Err(bad(format!("atom {atom} is given twice")));
        }
        out.push((atom - 1, [x / n, y / n, z / n]));
    }
    Ok(out)
}

impl GxtbOptions {
    /// The settings of calculator `name` from the program-independent `options`.
    pub fn parse(name: &str, options: &CalculatorOptions) -> MoptResult<Self> {
        let fixed = Reference::of_name(name)?;
        let name = fixed.map_or("gxtb", Reference::calculator_name);
        let mut requested: Option<Reference> = None;
        let mut model = None;
        let mut stiffness = None;
        let mut out = Self {
            name,
            reference: ReferenceChoice::Auto {
                unrestricted_singlets: options.unrestricted,
            },
            eeqbc: EeqbcModel::default(),
            fragments: None,
            fragment_charges: None,
            spin_texture: Vec::new(),
            spin_search: 0,
            log_all: false,
            broken_symmetry: false,
            guess_previous: true,
            scf: ScfSettings::default(),
            caps: Caps::none(),
            hessian_memory_gib: None,
            eeqbc_hessian: None,
            stability: StabilitySettings {
                every: options.stability,
                external: ExternalMode::parse(&options.stability_external)?,
                mode: None,
            },
        };
        if let Some((kind, solvent)) = &options.solvation {
            return Err(MoptError::unsupported(format!(
                "{name}: no implicit solvation ({kind} {solvent}): g-xTB here is for molecules \
                 in the gas phase; -os gxtb_rs has solvents"
            )));
        }
        for (key, value) in &options.extra {
            match key.as_str() {
                "reference" => requested = Some(Reference::parse(value)?),
                "eeqbc" => {
                    model = Some(match value.trim().to_ascii_lowercase().as_str() {
                        "switching" => "switching",
                        "fragment" => "fragment",
                        "original" => "original",
                        other => {
                            return Err(MoptError::config(format!(
                                "{name}: eeqbc must be switching, fragment, or original, got \
                                 '{other}'"
                            )))
                        }
                    })
                }
                "eeqbc_s" => stiffness = Some(positive(key, value)?),
                "eeqbc_fragments" => out.fragments = Some(value.trim().to_string()),
                "eeqbc_fragment_charges" => out.fragment_charges = Some(value.trim().to_string()),
                "spin_texture" => out.spin_texture = texture(value)?,
                "spin_search" => {
                    out.spin_search = value.trim().parse::<usize>().map_err(|_| {
                        MoptError::config(format!(
                            "{name}: spin_search is a number of starts (0, the default: \
                             none), got '{value}'"
                        ))
                    })?;
                }
                "broken_symmetry" => out.broken_symmetry = boolean(key, value)?,
                "guess" => {
                    out.guess_previous = match value.trim().to_ascii_lowercase().as_str() {
                        "previous" => true,
                        "eeqbc" => false,
                        other => {
                            return Err(MoptError::config(format!(
                                "{name}: guess must be previous or eeqbc, got '{other}'"
                            )))
                        }
                    }
                }
                "accuracy" => out.scf.accuracy = positive(key, value)?,
                "max_iterations" => {
                    let v = positive(key, value)?;
                    if v.fract() != 0.0 {
                        return Err(MoptError::config(format!(
                            "{name}: max_iterations must be a whole number, got '{value}'"
                        )));
                    }
                    out.scf.max_iterations = v as usize;
                }
                "etemp" => {
                    let v = number(key, value)?;
                    if v < 0.0 {
                        return Err(MoptError::config(format!(
                            "{name}: etemp must be at least 0 K, got '{value}'"
                        )));
                    }
                    out.scf.temperature = v;
                }
                "caps" => out.caps = Caps::parse(value).map_err(|e| e.context(name))?,
                "hessian_memory" => out.hessian_memory_gib = Some(positive(key, value)?),
                "eeqbc_hessian" => {
                    out.eeqbc_hessian = match value.trim().to_ascii_lowercase().as_str() {
                        "auto" => None,
                        "stored" => Some(ChargeForm::Stored),
                        "adjoint" => Some(ChargeForm::Adjoint),
                        other => {
                            return Err(MoptError::config(format!(
                                "{name}: eeqbc_hessian must be auto, stored, or adjoint, got \
                                 '{other}'"
                            )))
                        }
                    }
                }
                "scf_stability" => out.stability.mode = Some(StabilityMode::parse(value)?),
                "scf_log" => {
                    out.log_all = match value.trim().to_ascii_lowercase().as_str() {
                        "quiet" => false,
                        "all" => true,
                        other => {
                            return Err(MoptError::config(format!(
                                "{name}: scf_log must be quiet or all, got '{other}'"
                            )))
                        }
                    }
                }
                "scf" => {
                    out.scf.algorithm = match value.trim().to_ascii_lowercase().as_str() {
                        "auto" => ScfAlgorithm::Auto,
                        "diis" => ScfAlgorithm::Diis,
                        "second_order" => ScfAlgorithm::SecondOrder,
                        other => {
                            return Err(MoptError::config(format!(
                                "{name}: scf must be auto, diis, or second_order, got '{other}'"
                            )))
                        }
                    }
                }
                "scf_precondition" => {
                    out.scf.precondition = match value.trim().to_ascii_lowercase().as_str() {
                        "auto" => Precondition::Auto,
                        "charge" => Precondition::Charge,
                        "none" => Precondition::None,
                        other => {
                            return Err(MoptError::config(format!(
                                "{name}: scf_precondition must be auto, charge, or none, got \
                                 '{other}'"
                            )))
                        }
                    }
                }
                "scf_trust_radius" => out.scf.second_order.trust_radius = positive(key, value)?,
                "scf_micro_iterations" => {
                    let v = positive(key, value)?;
                    if v.fract() != 0.0 {
                        return Err(MoptError::config(format!(
                            "{name}: scf_micro_iterations must be a whole number, got '{value}'"
                        )));
                    }
                    out.scf.second_order.micro_iterations = v as usize;
                }
                other => {
                    return Err(MoptError::config(format!(
                        "{name}: unknown setting '{other}' (known: {KNOWN})"
                    )))
                }
            }
        }
        out.reference = match (fixed, requested) {
            (Some(f), Some(r)) if f != r => {
                return Err(MoptError::config(format!(
                    "{name} fixes the {} reference; reference={} contradicts it (use \
                     {} or gxtb with reference={})",
                    f.letter(),
                    r.letter().to_ascii_lowercase(),
                    r.calculator_name(),
                    r.letter().to_ascii_lowercase()
                )))
            }
            (Some(f), _) | (None, Some(f)) => ReferenceChoice::Fixed(f),
            (None, None) => out.reference,
        };
        if let ReferenceChoice::Fixed(r) = out.reference {
            if options.unrestricted && r != Reference::Unrestricted {
                return Err(MoptError::config(format!(
                    "{name}: -u asks for the unrestricted reference, the {} reference is fixed \
                     here",
                    r.letter()
                )));
            }
        }
        out.eeqbc = match (model, stiffness) {
            (Some("fragment"), None) => EeqbcModel::Fragment,
            (Some("original"), None) => EeqbcModel::Original,
            (Some("fragment" | "original"), Some(_)) => {
                return Err(MoptError::config(format!(
                    "{name}: eeqbc_s is the stiffness of eeqbc=switching"
                )))
            }
            (_, s) => EeqbcModel::Switching {
                stiffness: s.unwrap_or(DEFAULT_STIFFNESS),
            },
        };
        if out.eeqbc == EeqbcModel::Original
            && (out.fragments.is_some() || out.fragment_charges.is_some())
        {
            return Err(MoptError::config(format!(
                "{name}: eeqbc=original has one charge constraint for the whole system; \
                 eeqbc_fragments and eeqbc_fragment_charges belong to fragment or switching"
            )));
        }
        let only = |what: &str, reference: Reference| {
            MoptError::config(format!(
                "{name}: {what} needs the {} reference ({} or reference={})",
                reference.letter(),
                reference.calculator_name(),
                reference.letter().to_ascii_lowercase()
            ))
        };
        let fixed_reference = match out.reference {
            ReferenceChoice::Fixed(r) => Some(r),
            ReferenceChoice::Auto {
                unrestricted_singlets: true,
            } => Some(Reference::Unrestricted),
            ReferenceChoice::Auto { .. } => None,
        };
        if !out.spin_texture.is_empty() && fixed_reference != Some(Reference::Generalized) {
            return Err(only("spin_texture", Reference::Generalized));
        }
        if out.spin_search > 0 && fixed_reference != Some(Reference::Generalized) {
            return Err(only("spin_search", Reference::Generalized));
        }
        if out.broken_symmetry && fixed_reference != Some(Reference::Unrestricted) {
            return Err(only("broken_symmetry", Reference::Unrestricted));
        }
        if fixed_reference == Some(Reference::Generalized) && !out.guess_previous {
            return Err(MoptError::config(format!(
                "{name}: the G reference always starts from the previous structure's density \
                 (it follows its branch of solutions); guess=eeqbc is not available"
            )));
        }
        if out
            .stability
            .mode
            .is_some_and(|mode| mode != StabilityMode::Off)
            && out.scf.temperature > 0.0
        {
            return Err(MoptError::unsupported(format!(
                "{name}: scf_stability needs integer occupations (etemp = 0)"
            )));
        }
        if fixed_reference == Some(Reference::RestrictedOpen) && out.scf.temperature > 0.0 {
            return Err(MoptError::unsupported(format!(
                "{name}: the RO reference has no Fermi smearing (etemp > 0); use U or G"
            )));
        }
        Ok(out)
    }

    /// The reference for a structure with `spin`: an R reference for an open shell is an
    /// error that names the references that can describe it.
    pub fn reference_for(&self, spin: SpinCharge) -> MoptResult<Reference> {
        let reference = match self.reference {
            ReferenceChoice::Fixed(r) => r,
            ReferenceChoice::Auto {
                unrestricted_singlets,
            } => {
                if spin.multiplicity == 1 && !unrestricted_singlets {
                    Reference::Restricted
                } else {
                    Reference::Unrestricted
                }
            }
        };
        if reference == Reference::Restricted && spin.multiplicity > 1 {
            return Err(MoptError::config(format!(
                "{}: the restricted closed-shell reference (R) cannot describe spin \
                 multiplicity {} (an open shell); use the unrestricted (U: ugxtb or \
                 reference=u), restricted open-shell (RO: rogxtb or reference=ro), or \
                 generalized (G: ggxtb or reference=g) reference",
                self.name, spin.multiplicity
            )));
        }
        if reference == Reference::RestrictedOpen && self.scf.temperature > 0.0 {
            return Err(MoptError::unsupported(format!(
                "{}: the RO reference has no Fermi smearing (etemp > 0); use U or G",
                self.name
            )));
        }
        Ok(reference)
    }

    /// The charge model for a run starting at `sys` (fragments from its bonds where they
    /// are needed and not given; frozen for the run).
    pub fn eeqbc_setup(&self, sys: &MolecularSystem) -> MoptResult<EeqbcSetup> {
        let n = sys.n_atoms();
        let total = sys.spin_charge.charge;
        let needs = self.eeqbc == EeqbcModel::Fragment || self.fragment_charges.is_some();
        let mut fragments = match (&self.fragments, needs) {
            (Some(text), _) => Fragments::parse(text, n)?,
            (None, true) => Fragments::from_topology(sys),
            (None, false) => Fragments::whole(n),
        };
        if let Some(text) = &self.fragment_charges {
            fragments = fragments.with_charges(text, total)?;
        } else if self.eeqbc == EeqbcModel::Fragment {
            if fragments.count > 1 && total != 0 {
                return Err(MoptError::config(format!(
                    "{}: eeqbc=fragment with {} fragments and total charge {total}: give \
                     eeqbc_fragment_charges (one integer per fragment, in the order of their \
                     first atoms)",
                    self.name, fragments.count
                )));
            }
            let mut charges = vec![0; fragments.count];
            if let Some(first) = charges.first_mut() {
                *first = total;
            }
            fragments.charges = Some(charges);
        }
        Ok(EeqbcSetup {
            model: self.eeqbc,
            fragments,
        })
    }

    /// Whether the settings name atoms of the first structure (`eeqbc_fragments`,
    /// `eeqbc_fragment_charges`, `spin_texture`), so that they say nothing about other atoms.
    pub fn name_atoms(&self) -> bool {
        self.fragments.is_some()
            || self.fragment_charges.is_some()
            || !self.spin_texture.is_empty()
            || !self.caps.is_empty()
    }

    /// The form of the derivatives of the charges in a Hessian of `n_atoms` atoms
    /// (`eeqbc_hessian`).
    pub fn charge_form(&self, n_atoms: usize) -> ChargeForm {
        self.eeqbc_hessian
            .unwrap_or_else(|| ChargeForm::of(n_atoms))
    }

    /// The initial spin texture of G for `n` atoms (atoms not given along `+z`).
    pub fn texture(&self, n: usize) -> MoptResult<SpinTexture> {
        let mut t = SpinTexture::collinear(n);
        for &(atom, dir) in &self.spin_texture {
            if atom >= n {
                return Err(MoptError::config(format!(
                    "{}: spin_texture names atom {}, the structure has {n}",
                    self.name,
                    atom + 1
                )));
            }
            t.directions[atom] = dir;
        }
        Ok(t)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn with(extra: &[(&str, &str)]) -> CalculatorOptions {
        CalculatorOptions {
            extra: extra
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
            ..CalculatorOptions::default()
        }
    }

    fn spin(multiplicity: u32) -> SpinCharge {
        SpinCharge {
            charge: 0,
            multiplicity,
        }
    }

    #[test]
    fn the_reference_follows_the_name_the_setting_and_the_multiplicity() {
        let auto = GxtbOptions::parse("gxtb", &with(&[])).unwrap();
        assert_eq!(auto.reference_for(spin(1)).unwrap(), Reference::Restricted);
        assert_eq!(
            auto.reference_for(spin(3)).unwrap(),
            Reference::Unrestricted
        );
        let u = CalculatorOptions {
            unrestricted: true,
            ..with(&[])
        };
        let auto_u = GxtbOptions::parse("gxtb", &u).unwrap();
        assert_eq!(
            auto_u.reference_for(spin(1)).unwrap(),
            Reference::Unrestricted
        );
        for (name, r) in [
            ("rgxtb", Reference::Restricted),
            ("ugxtb", Reference::Unrestricted),
            ("rogxtb", Reference::RestrictedOpen),
            ("ggxtb", Reference::Generalized),
        ] {
            let o = GxtbOptions::parse(name, &with(&[])).unwrap();
            assert_eq!(o.reference_for(spin(1)).unwrap(), r);
            assert_eq!(o.name, name);
            // The same reference by the setting agrees; another contradicts the name.
            let letter = r.letter().to_ascii_lowercase();
            assert!(GxtbOptions::parse(name, &with(&[("reference", &letter)])).is_ok());
            let other = if r == Reference::Generalized {
                "u"
            } else {
                "g"
            };
            let e = GxtbOptions::parse(name, &with(&[("reference", other)]))
                .err()
                .unwrap()
                .to_string();
            assert!(e.contains("contradicts"), "{e}");
        }
        let ro = GxtbOptions::parse("gxtb", &with(&[("reference", "ro")])).unwrap();
        assert_eq!(
            ro.reference_for(spin(2)).unwrap(),
            Reference::RestrictedOpen
        );
        assert!(GxtbOptions::parse("rgxtb", &u).is_err());
    }

    #[test]
    fn an_open_shell_with_the_restricted_reference_names_the_others() {
        for options in [
            GxtbOptions::parse("rgxtb", &with(&[])).unwrap(),
            GxtbOptions::parse("gxtb", &with(&[("reference", "r")])).unwrap(),
        ] {
            let e = options.reference_for(spin(2)).err().unwrap().to_string();
            for name in ["ugxtb", "rogxtb", "ggxtb", "(U", "(RO", "(G"] {
                assert!(e.contains(name), "{e}");
            }
        }
    }

    #[test]
    fn unknown_and_misplaced_settings_are_refused() {
        let e = GxtbOptions::parse("gxtb", &with(&[("scc_guess", "sad")]))
            .err()
            .unwrap()
            .to_string();
        assert!(
            e.contains("unknown setting 'scc_guess'") && e.contains("eeqbc_s"),
            "{e}"
        );
        assert!(GxtbOptions::parse("gxtb", &with(&[("reference", "x")])).is_err());
        assert!(GxtbOptions::parse("gxtb", &with(&[("eeqbc", "best")])).is_err());
        assert!(GxtbOptions::parse("gxtb", &with(&[("eeqbc_s", "-1")])).is_err());
        assert!(
            GxtbOptions::parse("gxtb", &with(&[("eeqbc", "original"), ("eeqbc_s", "10")])).is_err()
        );
        assert!(GxtbOptions::parse("ugxtb", &with(&[("spin_texture", "1:1,0,0")])).is_err());
        assert!(GxtbOptions::parse("rgxtb", &with(&[("broken_symmetry", "true")])).is_err());
        assert!(GxtbOptions::parse("ugxtb", &with(&[("broken_symmetry", "true")])).is_ok());
        assert!(GxtbOptions::parse("ggxtb", &with(&[("guess", "eeqbc")])).is_err());
        assert!(GxtbOptions::parse("rogxtb", &with(&[("etemp", "300")])).is_err());
        assert!(GxtbOptions::parse("gxtb", &with(&[("max_iterations", "2.5")])).is_err());
        let solvated = CalculatorOptions {
            solvation: Some(("alpb".to_string(), "water".to_string())),
            ..with(&[])
        };
        assert!(GxtbOptions::parse("gxtb", &solvated).is_err());
    }

    #[test]
    fn settings_are_read() {
        let o = GxtbOptions::parse(
            "ggxtb",
            &with(&[
                ("eeqbc_s", "1e8"),
                ("spin_texture", "2:0,0,-2/1:1,0,0"),
                ("accuracy", "0.01"),
                ("etemp", "300"),
                ("hessian_memory", "4"),
            ]),
        )
        .unwrap();
        assert_eq!(o.eeqbc, EeqbcModel::Switching { stiffness: 1e8 });
        assert_eq!(
            o.spin_texture,
            vec![(1, [0.0, 0.0, -1.0]), (0, [1.0, 0.0, 0.0])]
        );
        assert_eq!(o.scf.accuracy, 0.01);
        assert_eq!(o.scf.temperature, 300.0);
        assert_eq!(o.hessian_memory_gib, Some(4.0));
        // The form of the derivatives of the charges: by the number of atoms, or as asked for.
        for (value, small, large) in [
            (None, ChargeForm::Stored, ChargeForm::Adjoint),
            (Some("auto"), ChargeForm::Stored, ChargeForm::Adjoint),
            (Some("stored"), ChargeForm::Stored, ChargeForm::Stored),
            (Some("adjoint"), ChargeForm::Adjoint, ChargeForm::Adjoint),
        ] {
            let extra: Vec<(&str, &str)> =
                value.map(|v| ("eeqbc_hessian", v)).into_iter().collect();
            let o = GxtbOptions::parse("gxtb", &with(&extra)).unwrap();
            assert_eq!(o.charge_form(1), small);
            assert_eq!(o.charge_form(499), small);
            assert_eq!(o.charge_form(500), large);
            assert_eq!(o.charge_form(5000), large);
        }
        assert!(GxtbOptions::parse("gxtb", &with(&[("eeqbc_hessian", "dense")])).is_err());
        let t = o.texture(3).unwrap();
        assert_eq!(t.directions[2], [0.0, 0.0, 1.0]);
        assert!(o.texture(1).is_err());
        assert!(GxtbOptions::parse("ggxtb", &with(&[("spin_texture", "1:0,0,0")])).is_err());
        assert!(GxtbOptions::parse("ugxtb", &with(&[("spin_search", "4")])).is_err());
        assert!(GxtbOptions::parse("ggxtb", &with(&[("spin_search", "many")])).is_err());
        let o = GxtbOptions::parse("ggxtb", &with(&[("spin_search", "6")])).unwrap();
        assert_eq!(o.spin_search, 6);
        let f = GxtbOptions::parse("gxtb", &with(&[("eeqbc", "fragment")])).unwrap();
        assert_eq!(f.eeqbc, EeqbcModel::Fragment);
        let s = GxtbOptions::parse(
            "ggxtb",
            &with(&[
                ("scf", "second_order"),
                ("scf_trust_radius", "0.3"),
                ("scf_micro_iterations", "20"),
            ]),
        )
        .unwrap();
        assert_eq!(s.scf.algorithm, ScfAlgorithm::SecondOrder);
        assert_eq!(s.scf.second_order.trust_radius, 0.3);
        assert_eq!(s.scf.second_order.micro_iterations, 20);
        assert!(GxtbOptions::parse("gxtb", &with(&[("scf", "fast")])).is_err());
        assert_eq!(s.scf.precondition, Precondition::Auto);
        let charge = GxtbOptions::parse("gxtb", &with(&[("scf_precondition", "charge")])).unwrap();
        assert_eq!(charge.scf.precondition, Precondition::Charge);
        let none = GxtbOptions::parse("gxtb", &with(&[("scf_precondition", "none")])).unwrap();
        assert_eq!(none.scf.precondition, Precondition::None);
        assert!(GxtbOptions::parse("gxtb", &with(&[("scf_precondition", "x")])).is_err());
    }

    /// The stability analysis: off by default, the command options and `scf_stability`.
    #[test]
    fn the_stability_settings_are_read() {
        let o = GxtbOptions::parse("gxtb", &with(&[])).unwrap();
        assert_eq!(o.stability, StabilitySettings::default());
        assert_eq!(o.stability.mode, None);
        assert_eq!(o.stability.every, 0);
        // The first solution of RO and G is analysed unless it is said otherwise.
        use Reference::{Generalized, Restricted, RestrictedOpen, Unrestricted};
        for (reference, mode) in [
            (Restricted, StabilityMode::Off),
            (Unrestricted, StabilityMode::Off),
            (RestrictedOpen, StabilityMode::First),
            (Generalized, StabilityMode::First),
        ] {
            assert_eq!(o.stability.mode_of(reference), mode);
            let off = GxtbOptions::parse("gxtb", &with(&[("scf_stability", "off")])).unwrap();
            assert_eq!(off.stability.mode_of(reference), StabilityMode::Off);
            let first = GxtbOptions::parse("gxtb", &with(&[("scf_stability", "first")])).unwrap();
            assert_eq!(first.stability.mode_of(reference), StabilityMode::First);
            let every = CalculatorOptions {
                stability: 5,
                ..with(&[])
            };
            let every = GxtbOptions::parse("gxtb", &every).unwrap();
            assert_eq!(every.stability.mode_of(reference), StabilityMode::Off);
        }
        let o = GxtbOptions::parse("gxtb", &with(&[("scf_stability", "follow")])).unwrap();
        assert_eq!(o.stability.mode, Some(StabilityMode::Follow));
        let every = CalculatorOptions {
            stability: 5,
            stability_external: "switch".to_string(),
            ..with(&[("scf_stability", "report")])
        };
        let o = GxtbOptions::parse("gxtb", &every).unwrap();
        assert_eq!(
            o.stability,
            StabilitySettings {
                every: 5,
                external: ExternalMode::Switch,
                mode: Some(StabilityMode::Report),
            }
        );
        assert!(GxtbOptions::parse("gxtb", &with(&[("scf_stability", "x")])).is_err());
        assert!(GxtbOptions::parse(
            "gxtb",
            &with(&[("scf_stability", "report"), ("etemp", "300")])
        )
        .is_err());
        let wrong = CalculatorOptions {
            stability_external: "sometimes".to_string(),
            ..with(&[])
        };
        assert!(GxtbOptions::parse("gxtb", &wrong).is_err());
    }
}
