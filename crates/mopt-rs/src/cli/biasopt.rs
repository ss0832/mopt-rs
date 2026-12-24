//! `run_biasopt`: the constants of bias potentials as parameters of a model, in three stages
//! that each run on their own.
//!
//! The model is a surface (a calculator) with bias potentials whose constants are written as
//! placeholders, `-cp {well} {distance} {angle} 1 2,3,4 5,6`, and a set of stationary points
//! of that surface (minima and transition states, each started from a structure file). At
//! given parameters every stationary point is re-optimized with `optmain` and the exact
//! derivatives of `-bias_derivatives` are taken there. That gives the named quantities of the
//! model with their derivatives in the parameters:
//!
//! | Quantity | What | Derivatives |
//! |---|---|---|
//! | `E_<name>` | the energy with the bias of stationary point `<name>` | gradient and Hessian, exact |
//! | `E0_<name>` | its energy without the bias | gradient, exact (`g0 . dx*/dp`) |
//! | a measure | a geometric expression of the optimized structure (`dist(1,2)/ang`) | gradient, exact |
//! | `pop_<name>` | the population of minimum `<name>` in the kinetic network of the stationary points at a time | gradient (`dp/dE` of `kinetics::derivative` with `dE/dp`) |
//! | a parameter | its own value | exact |
//!
//! The stages (`--stage`):
//!
//! - `learn`: for every species of `training`, the parameters that reproduce its reference
//!   values (a weighted sum of squares of expressions against targets), written as one row
//!   of `species_parameters.csv`.
//! - `optimize`: the parameters that minimize `objective` (any expression of the
//!   quantities: a barrier, a selectivity ratio) inside their ranges (logarithmic barriers)
//!   and `inequalities` (`c <= 0`), written to `biasopt_parameters.csv`.
//! - `match`: the species of a table ranked by their distance from a set of parameters
//!   (`species_ranking.csv`).
//! - `evaluate`: the quantities and their derivatives at the parameters as given.
//! - `all` (the default): the stages whose sections the settings have, in that order; a later
//!   stage takes the result of an earlier one where its own input is not given.
//!
//! A placeholder is `{name}` or `{factor*name}`. A parameter that stands in one place moves
//! alone; the same parameter in several places moves them together (a group with one value,
//! or with values in a fixed ratio through the factors).
//!
//! The idea of a ligand as a few constants of a model potential that are optimized for a
//! reaction and then matched to real ligands is the virtual-ligand strategy: W. Matsuoka,
//! Y. Harabuchi, S. Maeda, ACS Catal. 2022, 12, 3752 (doi:10.1021/acscatal.2c00267; the
//! virtual ligand with an electronic and a steric metric, and the cone potential);
//! W. Matsuoka, Y. Harabuchi, Y. Nagata, S. Maeda, Org. Biomol. Chem. 2023, 21, 3132
//! (doi:10.1039/D3OB00398A; the steric metric as a 12-6 Lennard-Jones potential);
//! W. Matsuoka, T. Oki, R. Yamada et al., ACS Catal. 2024, 14, 16297
//! (doi:10.1021/acscatal.4c06003; virtual ligand-assisted optimization). Those papers are the
//! source of the idea; the code here (the derivatives, the objectives as expressions, the
//! barrier functions, the stages) was written for mopt-rs and is not taken from them.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use faer::{Col, Mat};

use super::bias::BiasRegistry;
use super::bias_constants::ConstantResults;
use super::biasopt_ranking::{Entry, Ranking, PLACE};
use super::optmain::{self, OptmainConfig};
use super::spec;
use crate::core_infra::arg_parser::{parse_atom_list, ParsedArgs};
use crate::core_infra::json::JsonValue;
use crate::core_infra::log::{Level, Logger};
use crate::domain::{MolecularSystem, Position, SpinCharge, Units};
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::io::xyz::read_xyz_file;
use crate::kinetics::derivative::{derivatives, Parameter as RateParameter};
use crate::kinetics::network::{Bottleneck, KineticNetwork, KineticState};
use crate::kinetics::{KineticsParts, KineticsSettings};
use crate::pes::bias::ExpressionBias;
use crate::pes::registry::CalculatorRegistry;
use crate::pes::term::TermContext;
use crate::workflow::bias_opt::species::BUILTIN;
use crate::workflow::bias_opt::{
    minimize, BarrierSettings, Distance, Domain, Evaluation, Expression, Quantity, Sample, Scaling,
    SpeciesTable,
};
use crate::workflow::model_ligand;

/// The file of the optimized parameters.
pub const PARAMETERS_FILE: &str = "biasopt_parameters.csv";
/// The file of the accepted points of an optimization.
pub const HISTORY_FILE: &str = "biasopt_history.csv";
/// The file of the quantities with their derivatives.
pub const QUANTITIES_FILE: &str = "biasopt_quantities.csv";
/// The table of the species.
pub const SPECIES_FILE: &str = "species_parameters.csv";
/// The fit of every species.
pub const FIT_FILE: &str = "species_fit.csv";
/// The parameters of the species without one of the data they were fitted to: the columns of
/// [`SPECIES_FILE`] that differ, and several rows per species.
pub const LEFT_OUT_FILE: &str = "species_parameters_left_out.csv";
/// The ranking of the species.
pub const RANKING_FILE: &str = "species_ranking.csv";

/// A stage of the command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Every stage the settings have a section for.
    All,
    /// The quantities at the parameters as given.
    Evaluate,
    /// The parameters of the species from their training data.
    Learn,
    /// The parameters that minimize the objective.
    Optimize,
    /// The species nearest to a set of parameters.
    Match,
}

impl Stage {
    fn parse(name: &str) -> MoptResult<Self> {
        match name {
            "all" => Ok(Self::All),
            "evaluate" => Ok(Self::Evaluate),
            "learn" => Ok(Self::Learn),
            "optimize" => Ok(Self::Optimize),
            "match" => Ok(Self::Match),
            other => Err(MoptError::parse(format!(
                "--stage {other}: all, evaluate, learn, optimize, or match"
            ))),
        }
    }
}

/// The command line of `run_biasopt`.
#[derive(Debug, Clone)]
pub struct BiasoptConfig {
    /// The settings file (JSON).
    pub settings: PathBuf,
    /// The stage.
    pub stage: Stage,
    /// The directory of the results.
    pub output: PathBuf,
}

impl BiasoptConfig {
    /// From the parsed command line.
    pub fn from_args(p: &ParsedArgs) -> MoptResult<Self> {
        let settings = match p.positionals.as_slice() {
            [one] => PathBuf::from(one),
            _ => {
                return Err(MoptError::parse(
                    "run_biasopt takes one settings file (JSON)",
                ))
            }
        };
        Ok(Self {
            settings,
            stage: Stage::parse(p.get_str("stage", "all"))?,
            output: PathBuf::from(p.get_str("output_dir", "biasopt_result")),
        })
    }
}

/// A parameter of the model.
#[derive(Debug, Clone)]
struct Parameter {
    name: String,
    value: f64,
    lower: f64,
    upper: f64,
    fixed: bool,
}

/// A stationary point of the model.
#[derive(Debug, Clone)]
struct Structure {
    name: String,
    file: PathBuf,
    args: Vec<String>,
    saddle_order: usize,
    /// The atoms of every kind of model substituents (`caps`); empty where it has none.
    cap_atoms: Vec<String>,
    /// `fixed`: the energies of the structure as it is, without an optimization.
    fixed: bool,
    /// `lone_pair`: the atom (0-based) whose lone pair is the quantity `LP_<name>`.
    lone_pair: Option<usize>,
    /// `cut`: the substituents of the file that become model atoms.
    cut: Option<CutRequest>,
}

/// What of a structure is replaced by model atoms.
#[derive(Debug, Clone, Default)]
pub(super) struct CutRequest {
    donors: Vec<usize>,
    pub(super) bonds: Vec<[usize; 2]>,
    /// The distance of the model atoms (Bohr).
    pub(super) distance: Option<f64>,
}

impl CutRequest {
    /// `{"donors": "1,20"}` or `{"bonds": ["1,5", "1,9"]}`, both with `"distance"` (Angstrom).
    pub(super) fn read(v: &JsonValue, what: &str) -> MoptResult<Self> {
        const KEYS: [&str; 3] = ["donors", "bonds", "distance"];
        let object = v
            .as_object()
            .filter(|o| o.keys().all(|k| KEYS.contains(&k.as_str())))
            .ok_or_else(|| {
                MoptError::config(format!(
                    "{what} is an object of donors or bonds, and distance"
                ))
            })?;
        Ok(Self {
            donors: match object.get("donors").map(|d| (d.as_usize(), d.as_str())) {
                None => Vec::new(),
                Some((Some(k), _)) if k > 0 => vec![k - 1],
                Some((_, Some(text))) => parse_atom_list(what, text, None)?,
                Some(_) => return Err(MoptError::config(format!("{what}.donors names atoms"))),
            },
            bonds: strings(object.get("bonds"), &format!("{what}.bonds"))?
                .iter()
                .map(|t| match parse_atom_list(what, t, None)?.as_slice() {
                    [a, b] => Ok([*a, *b]),
                    _ => Err(MoptError::config(format!(
                        "{what}.bonds: '{t}' is no pair of atoms (the atom that stays, the first \
                         one of the substituent)"
                    ))),
                })
                .collect::<MoptResult<_>>()?,
            distance: object
                .get("distance")
                .map(|x| number(x, &format!("{what}.distance")))
                .transpose()?
                .map(|x| x * Units::ANGSTROM_TO_BOHR),
        })
    }

    fn apply(&self, sys: &MolecularSystem) -> MoptResult<model_ligand::Model> {
        let cuts = model_ligand::find_cuts(sys, &self.donors, &self.bonds)?;
        model_ligand::cut(sys, &cuts, self.distance)
    }
}

/// A place of the bias options that a parameter fills.
#[derive(Debug, Clone)]
struct Slot {
    flag: String,
    argument: usize,
    field: usize,
    parameter: usize,
    factor: f64,
}

/// A step of the kinetic network.
#[derive(Debug, Clone)]
struct Step {
    ts: String,
    between: [String; 2],
}

/// The kinetic network of the stationary points.
#[derive(Debug, Clone)]
struct Kinetics {
    temperature: f64,
    time: f64,
    start: String,
    solver: String,
    steps: Vec<Step>,
}

/// A target of the training data of a species.
#[derive(Debug, Clone)]
struct Target {
    expression: String,
    value: f64,
    weight: f64,
}

/// Add `setting` to the settings of the calculator (`-calc_opt`) among the arguments `args`.
pub(super) fn add_calculator_setting(args: &mut Vec<String>, setting: String) {
    let known = ["-calc_opt", "--calc_option"];
    match args.iter().position(|a| known.contains(&a.as_str())) {
        Some(at) => args.insert(at + 1, setting),
        None => args.extend([known[0].to_string(), setting]),
    }
}

/// The settings of a run.
#[derive(Debug, Clone)]
struct Settings {
    base: PathBuf,
    /// What is computed (a reaction), the heading of the page.
    title: Option<String>,
    common: Vec<String>,
    structures: Vec<Structure>,
    /// The bias options, each flag once, with their arguments as written (placeholders).
    bias: Vec<(String, Vec<String>)>,
    parameters: Vec<Parameter>,
    slots: Vec<Slot>,
    /// The kinds of model substituents of g-xTB (`caps`).
    caps: Vec<CapKind>,
    measures: Vec<(String, String, String)>,
    kinetics: Option<Kinetics>,
    objective: Option<String>,
    inequalities: Vec<String>,
    optimizer: JsonValue,
    /// `"free_energy": true`: the Gibbs free energies `G_<name>` are quantities too.
    free_energy: bool,
    /// `"free_energy_third_derivatives"`: the derivative of a free energy with the analytic
    /// third derivatives of the calculator where it has them (`"auto"`, the default), always
    /// (`true`, a calculator without them refused), or never (`false`).
    free_energy_third: super::bias_constants::CubicTerm,
    training: Vec<(String, Vec<Target>, Vec<(String, f64)>)>,
    matching: Option<JsonValue>,
    /// `model_ligand`: the real ligands whose model atoms the stage `learn` fits
    /// ([`super::biasopt_ligand`]).
    model_ligand: Option<JsonValue>,
}

/// A kind of model substituents in the settings: `{"atoms": "2-4", "level": "{lev}", "potential":
/// "{pot}"}`, its parameters numbers or placeholders.
#[derive(Debug, Clone)]
struct CapKind {
    /// Its atoms (1-based), where a structure does not name its own.
    atoms: String,
    /// The parameters as written: their place in `CapParameter::ALL` and the text.
    values: Vec<(usize, String)>,
}

impl CapKind {
    /// The kinds of the settings `v`; their placeholders become `slots`.
    fn read(
        v: Option<&JsonValue>,
        parameters: &[Parameter],
        slots: &mut Vec<Slot>,
    ) -> MoptResult<Vec<Self>> {
        use crate::pes::native::gxtb::caps::CapParameter;
        let Some(v) = v else { return Ok(Vec::new()) };
        let list = v.as_array().ok_or_else(|| {
            MoptError::config(
                "caps is a list of kinds: [{\"atoms\": \"2-4\", \"level\": \"{lev}\"}]",
            )
        })?;
        let mut out = Vec::new();
        for (kind, item) in list.iter().enumerate() {
            let object = item
                .as_object()
                .ok_or_else(|| MoptError::config("caps: every kind is an object"))?;
            let mut own = Self {
                atoms: String::new(),
                values: Vec::new(),
            };
            for (key, value) in object {
                if key == "atoms" {
                    own.atoms = value
                        .as_str()
                        .ok_or_else(|| MoptError::config("caps: atoms is a text (\"2-4\")"))?
                        .to_string();
                    continue;
                }
                let p = CapParameter::named(key)?;
                let field = CapParameter::ALL.iter().position(|q| *q == p).unwrap_or(0);
                let text = match (value.as_f64(), value.as_str()) {
                    (Some(x), _) => x.to_string(),
                    (None, Some(s)) => s.to_string(),
                    (None, None) => {
                        return Err(MoptError::config(format!(
                            "caps: {key} is a number or a placeholder {{name}}"
                        )))
                    }
                };
                if let Some(parsed) = placeholder(&text) {
                    let (name, factor) = parsed?;
                    let parameter =
                        parameters
                            .iter()
                            .position(|p| p.name == name)
                            .ok_or_else(|| {
                                MoptError::config(format!(
                                    "caps: the placeholder {{{name}}} has no entry in parameters"
                                ))
                            })?;
                    slots.push(Slot {
                        flag: super::bias_constants::CAPS_FLAG.to_string(),
                        argument: kind,
                        field,
                        parameter,
                        factor,
                    });
                }
                own.values.push((field, text));
            }
            out.push(own);
        }
        Ok(out)
    }

    /// `ATOMS@key=value,...` with the parameters at `values`.
    fn text(&self, atoms: &str, parameters: &[Parameter], values: &[f64]) -> MoptResult<String> {
        use crate::pes::native::gxtb::caps::CapParameter;
        let mut items = Vec::new();
        for (field, text) in &self.values {
            let value = match placeholder(text) {
                Some(parsed) => {
                    let (name, factor) = parsed?;
                    let k = parameters.iter().position(|p| p.name == name).unwrap_or(0);
                    (factor * values[k]).to_string()
                }
                None => text.clone(),
            };
            items.push(format!("{}={value}", CapParameter::ALL[*field].name()));
        }
        if items.is_empty() {
            items.push("level=0".to_string());
        }
        Ok(format!("{atoms}@{}", items.join(",")))
    }
}

fn is_identifier(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .enumerate()
            .all(|(i, c)| c == '_' || c.is_ascii_alphabetic() || (i > 0 && c.is_ascii_digit()))
}

fn number(v: &JsonValue, what: &str) -> MoptResult<f64> {
    v.as_f64()
        .filter(|x| !x.is_nan())
        .ok_or_else(|| MoptError::config(format!("{what} must be a number")))
}

fn strings(v: Option<&JsonValue>, what: &str) -> MoptResult<Vec<String>> {
    match v {
        None => Ok(Vec::new()),
        Some(v) => v
            .as_string_vec()
            .ok_or_else(|| MoptError::config(format!("{what} must be a list of words"))),
    }
}

/// `{name}` or `{factor*name}` (also `{name*factor}`): the parameter and the factor.
fn placeholder(field: &str) -> Option<MoptResult<(String, f64)>> {
    // A named parameter `name={...}` (as after the expression of -ubias) holds its
    // placeholder after the `=`.
    let field = &field[super::bias_constants::named_prefix(field)..];
    let inner = field.trim().strip_prefix('{')?.strip_suffix('}')?;
    let parts: Vec<&str> = inner.split('*').map(str::trim).collect();
    Some(match parts.as_slice() {
        [name] if is_identifier(name) => Ok(((*name).to_string(), 1.0)),
        [a, b] => match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(f), Err(_)) if is_identifier(b) => Ok(((*b).to_string(), f)),
            (Err(_), Ok(f)) if is_identifier(a) => Ok(((*a).to_string(), f)),
            _ => Err(MoptError::config(format!(
                "'{field}': a placeholder is {{name}} or {{factor*name}}"
            ))),
        },
        _ => Err(MoptError::config(format!(
            "'{field}': a placeholder is {{name}} or {{factor*name}}"
        ))),
    })
}

impl Settings {
    /// The heading of the page of `stage`.
    fn heading(&self, stage: &str) -> String {
        match &self.title {
            Some(title) => format!("{title} \u{b7} {stage}"),
            None => format!("run_biasopt \u{b7} {stage}"),
        }
    }

    fn read(path: &Path) -> MoptResult<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| MoptError::config(format!("cannot read {}: {e}", path.display())))?;
        let doc = JsonValue::parse(&text).context(path.display())?;
        let base = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        Self::from_json(&doc, base).context(path.display())
    }

    fn from_json(doc: &JsonValue, base: PathBuf) -> MoptResult<Self> {
        let object = doc
            .as_object()
            .ok_or_else(|| MoptError::config("the settings must be a JSON object"))?;
        const KEYS: [&str; 16] = [
            "title",
            "model_ligand",
            "caps",
            "free_energy",
            "free_energy_third_derivatives",
            "optmain",
            "structures",
            "bias",
            "parameters",
            "measures",
            "kinetics",
            "objective",
            "inequalities",
            "optimizer",
            "training",
            "match",
        ];
        if let Some(unknown) = object.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(MoptError::config(format!(
                "unknown key '{unknown}' (the keys: {})",
                KEYS.join(", ")
            )));
        }
        // The parameters.
        let mut parameters = Vec::new();
        if let Some(map) = doc.get("parameters").and_then(JsonValue::as_object) {
            for (name, v) in map {
                if !is_identifier(name) {
                    return Err(MoptError::config(format!(
                        "parameter '{name}': a name is letters, digits, and _ from a letter on"
                    )));
                }
                let (value, lower, upper, fixed) = match v {
                    JsonValue::Number(x) => (*x, f64::NEG_INFINITY, f64::INFINITY, false),
                    _ => (
                        number(
                            v.get("value").unwrap_or(&JsonValue::Null),
                            &format!("parameters.{name}.value"),
                        )?,
                        v.get("lower")
                            .map(|x| number(x, &format!("parameters.{name}.lower")))
                            .transpose()?
                            .unwrap_or(f64::NEG_INFINITY),
                        v.get("upper")
                            .map(|x| number(x, &format!("parameters.{name}.upper")))
                            .transpose()?
                            .unwrap_or(f64::INFINITY),
                        v.get("fixed").and_then(JsonValue::as_bool).unwrap_or(false),
                    ),
                };
                if !fixed && !(lower < value && value < upper) {
                    return Err(MoptError::config(format!(
                        "parameter '{name}': the value {value} must be strictly inside its \
                         range ({lower}, {upper})"
                    )));
                }
                parameters.push(Parameter {
                    name: name.clone(),
                    value,
                    lower,
                    upper,
                    fixed,
                });
            }
        }
        // The bias options: every flag once, its arguments in the order written.
        let registry = BiasRegistry::new();
        let known = registry.options();
        let mut bias: Vec<(String, Vec<String>)> = Vec::new();
        for token in strings(doc.get("bias"), "bias")? {
            let bare = token.trim_start_matches('-');
            let is_flag = token.starts_with('-')
                && bare.chars().next().is_some_and(|c| c.is_ascii_alphabetic());
            if is_flag {
                let flag = known
                    .iter()
                    .find(|(flag, key)| {
                        *flag == token || key == bare || flag.trim_start_matches('-') == bare
                    })
                    .map(|(flag, _)| flag.clone())
                    .ok_or_else(|| MoptError::config(format!("bias: unknown option '{token}'")))?;
                if !bias.iter().any(|(f, _)| *f == flag) {
                    bias.push((flag.clone(), Vec::new()));
                }
                // Further arguments of a flag given again follow those of the first.
                let at = bias.iter().position(|(f, _)| *f == flag).unwrap_or(0);
                let entry = bias.remove(at);
                bias.push(entry);
            } else {
                match bias.last_mut() {
                    Some((_, args)) => args.push(token),
                    None => {
                        return Err(MoptError::config(format!(
                            "bias: '{token}' comes before any option"
                        )))
                    }
                }
            }
        }
        let mut slots = Vec::new();
        for (flag, args) in &bias {
            for (argument, token) in args.iter().enumerate() {
                for (field, text) in token.split(',').enumerate() {
                    if let Some(parsed) = placeholder(text) {
                        let (name, factor) = parsed?;
                        let parameter =
                            parameters
                                .iter()
                                .position(|p| p.name == name)
                                .ok_or_else(|| {
                                    MoptError::config(format!(
                                    "bias: the placeholder {{{name}}} has no entry in parameters"
                                ))
                                })?;
                        slots.push(Slot {
                            flag: flag.clone(),
                            argument,
                            field,
                            parameter,
                            factor,
                        });
                    }
                }
            }
        }
        let caps = CapKind::read(doc.get("caps"), &parameters, &mut slots)?;
        // The stationary points.
        let mut structures = Vec::new();
        if let Some(map) = doc.get("structures").and_then(JsonValue::as_object) {
            for (name, v) in map {
                if !is_identifier(name) {
                    return Err(MoptError::config(format!(
                        "structure '{name}': a name is letters, digits, and _ from a letter on"
                    )));
                }
                let file = match v {
                    JsonValue::String(s) => s.clone(),
                    _ => v
                        .get("file")
                        .and_then(JsonValue::as_str)
                        .ok_or_else(|| {
                            MoptError::config(format!("structures.{name} needs a file"))
                        })?
                        .to_string(),
                };
                structures.push(Structure {
                    name: name.clone(),
                    file: base.join(file),
                    args: strings(v.get("optmain"), &format!("structures.{name}.optmain"))?,
                    cap_atoms: match v.get("caps") {
                        Some(x) => {
                            let own = strings(Some(x), &format!("structures.{name}.caps"))?;
                            if own.len() != caps.len() {
                                return Err(MoptError::config(format!(
                                    "structures.{name}.caps names the atoms of {} kinds of model \
                                     substituents, and there are {}",
                                    own.len(),
                                    caps.len()
                                )));
                            }
                            own
                        }
                        None => caps.iter().map(|c| c.atoms.clone()).collect(),
                    },
                    fixed: v.get("fixed").and_then(JsonValue::as_bool).unwrap_or(false),
                    lone_pair: match v.get("lone_pair") {
                        None => None,
                        Some(x) => match x.as_usize() {
                            Some(k) if k > 0 => Some(k - 1),
                            _ => {
                                return Err(MoptError::config(format!(
                                    "structures.{name}.lone_pair is the number of an atom"
                                )))
                            }
                        },
                    },
                    cut: v
                        .get("cut")
                        .map(|x| CutRequest::read(x, &format!("structures.{name}.cut")))
                        .transpose()?,
                    saddle_order: v
                        .get("saddle_order")
                        .map(|x| {
                            x.as_usize().ok_or_else(|| {
                                MoptError::config(format!(
                                    "structures.{name}.saddle_order must be a whole number"
                                ))
                            })
                        })
                        .transpose()?
                        .unwrap_or(0),
                });
            }
        }
        let structure_named = |name: &str| structures.iter().any(|s| s.name == name);
        let mut measures = Vec::new();
        if let Some(map) = doc.get("measures").and_then(JsonValue::as_object) {
            for (name, v) in map {
                let structure = v.get("structure").and_then(JsonValue::as_str);
                let expression = v.get("expression").and_then(JsonValue::as_str);
                let (Some(structure), Some(expression), true) =
                    (structure, expression, is_identifier(name))
                else {
                    return Err(MoptError::config(format!(
                        "measures.{name} needs a name of letters, a structure, and an expression"
                    )));
                };
                if !structure_named(structure) {
                    return Err(MoptError::config(format!(
                        "measures.{name}: no structure '{structure}'"
                    )));
                }
                ExpressionBias::parse(expression).context(format!("measures.{name}"))?;
                measures.push((name.clone(), structure.to_string(), expression.to_string()));
            }
        }
        let kinetics = match doc.get("kinetics") {
            None => None,
            Some(k) => {
                let mut steps = Vec::new();
                for (i, step) in k
                    .get("steps")
                    .and_then(JsonValue::as_array)
                    .unwrap_or(&[])
                    .iter()
                    .enumerate()
                {
                    let ts = step.get("ts").and_then(JsonValue::as_str);
                    let between = step.get("between").and_then(JsonValue::as_string_vec);
                    match (ts, between.as_deref()) {
                        (Some(ts), Some([a, b]))
                            if structure_named(ts) && structure_named(a) && structure_named(b) =>
                        {
                            steps.push(Step {
                                ts: ts.to_string(),
                                between: [a.clone(), b.clone()],
                            });
                        }
                        _ => {
                            return Err(MoptError::config(format!(
                                "kinetics.steps[{i}] needs \"ts\" and \"between\" (two names), \
                                 all of them structures"
                            )))
                        }
                    }
                }
                let start = k
                    .get("start")
                    .and_then(JsonValue::as_str)
                    .filter(|s| steps.iter().any(|st| st.between.iter().any(|b| b == s)))
                    .ok_or_else(|| {
                        MoptError::config(
                            "kinetics.start must name a minimum of one of kinetics.steps",
                        )
                    })?;
                Some(Kinetics {
                    temperature: k
                        .get("temperature")
                        .map(|x| number(x, "kinetics.temperature"))
                        .transpose()?
                        .unwrap_or(298.15),
                    time: k
                        .get("time")
                        .map(|x| number(x, "kinetics.time"))
                        .transpose()?
                        .unwrap_or(1.0),
                    start: start.to_string(),
                    solver: k
                        .get("solver")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("expm")
                        .to_string(),
                    steps,
                })
            }
        };
        let mut training = Vec::new();
        if let Some(map) = doc.get("training").and_then(JsonValue::as_object) {
            for (species, v) in map {
                let mut targets = Vec::new();
                for (i, t) in v
                    .get("targets")
                    .and_then(JsonValue::as_array)
                    .unwrap_or(&[])
                    .iter()
                    .enumerate()
                {
                    let what = format!("training.{species}.targets[{i}]");
                    targets.push(Target {
                        expression: t
                            .get("expression")
                            .and_then(JsonValue::as_str)
                            .ok_or_else(|| {
                                MoptError::config(format!("{what} needs an expression"))
                            })?
                            .to_string(),
                        value: number(
                            t.get("value").unwrap_or(&JsonValue::Null),
                            &format!("{what}.value"),
                        )?,
                        weight: t
                            .get("weight")
                            .map(|x| number(x, &format!("{what}.weight")))
                            .transpose()?
                            .unwrap_or(1.0),
                    });
                }
                if targets.is_empty() {
                    return Err(MoptError::config(format!(
                        "training.{species} needs targets (expression, value, weight)"
                    )));
                }
                let mut start = Vec::new();
                if let Some(map) = v.get("start").and_then(JsonValue::as_object) {
                    for (name, x) in map {
                        start.push((
                            name.clone(),
                            number(x, &format!("training.{species}.start.{name}"))?,
                        ));
                    }
                }
                training.push((species.clone(), targets, start));
            }
        }
        let settings = Self {
            base,
            common: strings(doc.get("optmain"), "optmain")?,
            structures,
            bias,
            parameters,
            slots,
            measures,
            caps,
            kinetics,
            objective: doc
                .get("objective")
                .and_then(JsonValue::as_str)
                .map(str::to_string),
            inequalities: strings(doc.get("inequalities"), "inequalities")?,
            optimizer: doc.get("optimizer").cloned().unwrap_or(JsonValue::Null),
            free_energy: doc
                .get("free_energy")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false),
            free_energy_third: doc
                .get("free_energy_third_derivatives")
                .map(super::bias_constants::CubicTerm::parse)
                .transpose()?
                .unwrap_or(super::bias_constants::CubicTerm::Auto),
            training,
            matching: doc.get("match").cloned(),
            title: match doc.get("title") {
                None => None,
                Some(t) => Some(
                    t.as_str()
                        .ok_or_else(|| MoptError::config("title is a text"))?
                        .to_string(),
                ),
            },
            model_ligand: doc.get("model_ligand").cloned(),
        };
        if settings.model_ligand.is_some() && !settings.training.is_empty() {
            return Err(MoptError::config(
                "training and model_ligand both say what the stage learn fits: give one of them",
            ));
        }
        for s in &settings.structures {
            if s.lone_pair.is_some() && !s.fixed {
                return Err(MoptError::config(format!(
                    "structures.{}.lone_pair needs \"fixed\": true: how an orbital energy \
                     follows an optimized structure is not available",
                    s.name
                )));
            }
            if s.fixed && settings.free_energy {
                return Err(MoptError::config(format!(
                    "structures.{}: a fixed structure has no free energy (free_energy)",
                    s.name
                )));
            }
        }
        // The names of the quantities are the variables of the objective, the inequalities and
        // the targets: checked here, so that every stage refuses a measure or a parameter named
        // like a function or a constant of the grammar (a measure `bla` is the descriptor
        // `bla`), not only the stages with an objective.
        Expression::parse("0", &settings.quantity_names()).context(
            "the names of the structures, measures and parameters (variables of the objective)",
        )?;
        Ok(settings)
    }

    /// A warning when the populations of `rcmc` enter an objective, an inequality, or a
    /// target: they are the snapshot after the last step of the contraction whose reference
    /// time does not exceed the time, and the reference times move with the rates, so a
    /// population jumps where one crosses it.
    fn rcmc_warning(&self) -> Option<String> {
        let kinetics = self.kinetics.as_ref()?;
        if !kinetics.solver.eq_ignore_ascii_case("rcmc") {
            return None;
        }
        let mut expressions = self.objective.iter().chain(&self.inequalities).chain(
            self.training
                .iter()
                .flat_map(|t| t.1.iter().map(|x| &x.expression)),
        );
        expressions.any(|e| e.contains("pop_")).then(|| {
            "kinetics.solver rcmc: a population is the snapshot after the last step of the \
             contraction whose reference time does not exceed kinetics.time; the reference \
             times move with the rates, so a population jumps where one crosses that time, \
             and its gradient says nothing about the jump. For an objective, an inequality, \
             or a target of populations, expm (the default) is smooth in the parameters, and \
             propagate to within its tolerance."
                .to_string()
        })
    }

    /// The indices of the parameters that move.
    fn free(&self) -> Vec<usize> {
        (0..self.parameters.len())
            .filter(|&k| !self.parameters[k].fixed)
            .collect()
    }

    /// The names of the quantities, in the order [`Model::evaluate`] gives them.
    fn quantity_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for s in &self.structures {
            names.push(format!("E_{}", s.name));
            names.push(format!("E0_{}", s.name));
            if s.lone_pair.is_some() {
                names.push(format!("LP_{}", s.name));
            }
            if self.free_energy {
                names.push(format!("G_{}", s.name));
            }
        }
        names.extend(self.measures.iter().map(|m| m.0.clone()));
        if let Some(k) = &self.kinetics {
            for name in minima_of(k) {
                names.push(format!("pop_{name}"));
            }
        }
        names.extend(self.parameters.iter().map(|p| p.name.clone()));
        names
    }

    /// The quantities that are no free parameter, with their places in [`Self::quantity_names`]:
    /// the columns of the tables that list the free parameters before them.
    fn other_quantities(&self) -> Vec<(usize, String)> {
        let free: Vec<&str> = self
            .free()
            .into_iter()
            .map(|k| self.parameters[k].name.as_str())
            .collect();
        self.quantity_names()
            .into_iter()
            .enumerate()
            .filter(|(_, name)| !free.contains(&name.as_str()))
            .collect()
    }

    /// `optimizer.max_displacement` (Angstrom; 0.5): how far the atoms of a stationary point
    /// may end from those at the last accepted parameters.
    fn max_displacement(&self) -> MoptResult<f64> {
        match self.optimizer.get("max_displacement") {
            Some(v) => {
                let d = number(v, "optimizer.max_displacement")?;
                if d > 0.0 {
                    Ok(d)
                } else {
                    Err(MoptError::config(
                        "optimizer.max_displacement must be positive",
                    ))
                }
            }
            None => Ok(0.5),
        }
    }

    /// The table that `optimizer.domain` names.
    fn domain_table(&self) -> Option<&str> {
        let given = self.optimizer.get("domain")?;
        given
            .as_str()
            .or_else(|| given.get("table").and_then(JsonValue::as_str))
    }

    /// `optimizer.domain`: the part of the space of the free parameters that the species of a table
    /// fill (the file, or `{"table": file, "margin": 0.1}`).
    fn domain(&self) -> MoptResult<Option<Domain>> {
        let given = match self.optimizer.get("domain") {
            None | Some(JsonValue::Null | JsonValue::Bool(false)) => return Ok(None),
            Some(v) => v,
        };
        if let Some(object) = given.as_object() {
            if let Some(unknown) = object.keys().find(|k| *k != "table" && *k != "margin") {
                return Err(MoptError::config(format!(
                    "optimizer.domain: unknown key '{unknown}' (the keys: table, margin)"
                )));
            }
        }
        let file = self
            .domain_table()
            .ok_or_else(|| {
                MoptError::config("optimizer.domain is the file of a table of species, or {\"table\": file, \"margin\": number}")
            })?;
        let margin = given
            .get("margin")
            .map(|v| number(v, "optimizer.domain.margin"))
            .transpose()?
            .unwrap_or(0.1);
        let table = SpeciesTable::named(file, &self.base)?;
        let names: Vec<String> = self
            .free()
            .iter()
            .map(|&k| self.parameters[k].name.clone())
            .collect();
        let columns = names
            .iter()
            .map(|name| {
                table
                    .parameters
                    .iter()
                    .position(|p| p == name)
                    .ok_or_else(|| {
                        MoptError::config(format!(
                        "optimizer.domain: {file} has no column '{name}' (fix the parameter or \
                         give it a range without a domain)"
                    ))
                    })
            })
            .collect::<MoptResult<Vec<_>>>()?;
        let rows: Vec<Vec<f64>> = table
            .species
            .iter()
            .map(|(_, v)| columns.iter().map(|&c| v[c]).collect())
            .collect();
        Domain::of(&names, &rows, margin)
            .context("optimizer.domain")
            .map(Some)
    }

    /// The settings of the barrier method for the free parameters.
    fn barrier(&self) -> MoptResult<BarrierSettings> {
        let free = self.free();
        let mut b = BarrierSettings::new(
            free.iter().map(|&k| self.parameters[k].lower).collect(),
            free.iter().map(|&k| self.parameters[k].upper).collect(),
        );
        let o = &self.optimizer;
        let get = |key: &str| {
            o.get(key)
                .map(|x| number(x, &format!("optimizer.{key}")))
                .transpose()
        };
        if let Some(object) = o.as_object() {
            const KEYS: [&str; 8] = [
                "domain",
                "max_evaluations",
                "mu",
                "shrink",
                "mu_min",
                "tolerance",
                "max_step",
                "max_displacement",
            ];
            if let Some(unknown) = object.keys().find(|k| !KEYS.contains(&k.as_str())) {
                return Err(MoptError::config(format!(
                    "optimizer: unknown key '{unknown}' (the keys: {})",
                    KEYS.join(", ")
                )));
            }
        }
        if let Some(v) = get("max_evaluations")? {
            b.max_evaluations = v.max(1.0) as usize;
        }
        b.mu = get("mu")?;
        if let Some(v) = get("shrink")? {
            b.shrink = v;
        }
        if let Some(v) = get("mu_min")? {
            b.mu_min = v;
        }
        if let Some(v) = get("tolerance")? {
            b.tolerance = v;
        }
        if let Some(v) = get("max_step")? {
            b.max_step = v;
        }
        Ok(b)
    }
}

/// The minima of the network, in the order of their first appearance in its steps.
fn minima_of(k: &Kinetics) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in k.steps.iter().flat_map(|s| s.between.iter()) {
        if !out.contains(name) {
            out.push(name.clone());
        }
    }
    out
}

/// What the model keeps of a stationary point at the last parameters it was found at.
#[derive(Debug, Clone)]
struct Reference {
    system: MolecularSystem,
    parameters: Vec<f64>,
    /// `dx*/dp` of every free parameter.
    response: Vec<Col<f64>>,
}

/// The model at a set of parameters.
#[derive(Debug, Clone)]
struct Point {
    quantities: Vec<Quantity>,
    structures: Vec<MolecularSystem>,
    /// What the evaluation has to say beyond its numbers (a stationary point whose own
    /// symmetry number, rotor, or vibrations differ from those its free energy keeps).
    notes: Vec<String>,
}

struct Model<'a> {
    settings: &'a Settings,
    registry: &'a CalculatorRegistry,
    log: Logger,
    dir: PathBuf,
    free: Vec<usize>,
    /// The second lines of the structure files (charge and multiplicity, or a comment).
    headers: Vec<String>,
    starts: Vec<MolecularSystem>,
    /// The atoms of every kind of model substituents in every structure.
    cap_atoms: Vec<Vec<String>>,
    /// Whether the second derivatives of quantities that have none count as zero (the Hessian of
    /// a sum of squares is then that of Gauss and Newton).
    gauss_newton: bool,
    /// The stationary points at the last accepted parameters ([`Model::commit`]).
    references: Vec<Option<Reference>>,
    /// Those of the last evaluation, which become the references when it is accepted.
    pending: Vec<Option<Reference>>,
    /// The largest displacement of an atom (Bohr) by which a stationary point may differ from
    /// the one at the last accepted parameters and still count as the same point.
    max_move: f64,
    evaluations: usize,
    /// With free energies: the symmetry number, the rotor, and the number of vibrations of
    /// every stationary point, taken at its first evaluation and kept, so that its free energy
    /// does not jump where its point group, its shape, or a soft vibration changes.
    choices: Vec<Option<crate::vib::ThermoChoices>>,
    /// Whether a stationary point has had its note that it differs from what it keeps.
    noted: Vec<bool>,
}

impl<'a> Model<'a> {
    fn new(
        settings: &'a Settings,
        registry: &'a CalculatorRegistry,
        dir: &Path,
        log: &Logger,
    ) -> MoptResult<Self> {
        if settings.structures.is_empty() {
            return Err(MoptError::config(
                "the settings need structures (the stationary points of the model)",
            ));
        }
        let mut headers = Vec::new();
        let mut starts = Vec::new();
        let mut cap_atoms = Vec::new();
        for s in &settings.structures {
            let text = std::fs::read_to_string(&s.file)
                .map_err(|e| MoptError::config(format!("cannot read {}: {e}", s.file.display())))?;
            headers.push(text.lines().nth(1).unwrap_or("").trim().to_string());
            let mut start =
                read_xyz_file(&s.file, SpinCharge::default(), None).context(s.file.display())?;
            let mut own = s.cap_atoms.clone();
            if let Some(request) = &s.cut {
                let model = request
                    .apply(&start)
                    .context(format!("structures.{}.cut", s.name))?;
                let named = |atoms: &[usize]| {
                    atoms
                        .iter()
                        .map(|a| (a + 1).to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                };
                log.info(&format!(
                    "structure '{}': {} atoms, the model atoms are {}; the others are the atoms {} \
                     of {}",
                    s.name,
                    model.system.n_atoms(),
                    named(&model.caps),
                    named(&model.kept),
                    s.file.display()
                ));
                if let [one] = own.as_mut_slice() {
                    if one.trim().is_empty() {
                        *one = named(&model.caps);
                    }
                }
                start = model.system;
            }
            cap_atoms.push(own);
            starts.push(start);
        }
        Ok(Self {
            settings,
            registry,
            log: log.clone(),
            // Absolute, so that the run directories of the optimizations are named after the
            // structure alone: with a relative input, `optmain` repeats the directories of
            // the input in the name of its run directory.
            dir: if dir.is_absolute() {
                dir.to_path_buf()
            } else {
                std::env::current_dir().map_or_else(|_| dir.to_path_buf(), |here| here.join(dir))
            },
            free: settings.free(),
            headers,
            starts,
            cap_atoms,
            gauss_newton: false,
            references: vec![None; settings.structures.len()],
            pending: vec![None; settings.structures.len()],
            max_move: settings.max_displacement()? * Units::ANGSTROM_TO_BOHR,
            evaluations: 0,
            choices: vec![None; settings.structures.len()],
            noted: vec![false; settings.structures.len()],
        })
    }

    /// The last evaluation was accepted: its stationary points are where the next evaluations
    /// start from and what they are compared with.
    fn commit(&mut self) {
        for (reference, pending) in self.references.iter_mut().zip(&mut self.pending) {
            if let Some(p) = pending.take() {
                *reference = Some(p);
            }
        }
    }

    /// The values of all parameters with the free ones at `free`.
    fn all_values(&self, free: &[f64]) -> Vec<f64> {
        let mut values: Vec<f64> = self.settings.parameters.iter().map(|p| p.value).collect();
        for (&k, &v) in self.free.iter().zip(free) {
            values[k] = v;
        }
        values
    }

    /// The bias options with the parameters at `values`, as arguments of `optmain`.
    fn bias_arguments(&self, values: &[f64]) -> MoptResult<Vec<String>> {
        let mut out = Vec::new();
        for (flag, args) in &self.settings.bias {
            out.push(flag.clone());
            for token in args {
                let fields: Vec<String> = token
                    .split(',')
                    .map(|text| match placeholder(text) {
                        Some(parsed) => {
                            let (name, factor) = parsed?;
                            let k = self
                                .settings
                                .parameters
                                .iter()
                                .position(|p| p.name == name)
                                .unwrap_or(0);
                            let prefix = &text[..super::bias_constants::named_prefix(text)];
                            Ok(format!("{prefix}{}", factor * values[k]))
                        }
                        None => Ok(text.to_string()),
                    })
                    .collect::<MoptResult<_>>()?;
                out.push(fields.join(","));
            }
        }
        Ok(out)
    }

    /// The structure file of stationary point `k` for the free parameters `free`: the last
    /// structure found, moved along `dx*/dp` to the new parameters where that is a small
    /// move; the structure of the settings the first time.
    fn start_of(&self, k: usize, free: &[f64]) -> MolecularSystem {
        let Some(reference) = &self.references[k] else {
            return self.starts[k].clone();
        };
        let mut shift = Col::<f64>::zeros(reference.system.dof());
        for (j, r) in reference.response.iter().enumerate() {
            shift += r * faer::Scale(free[j] - reference.parameters[j]);
        }
        let largest = (0..shift.nrows() / 3)
            .map(|a| (0..3).map(|c| shift[3 * a + c].powi(2)).sum::<f64>().sqrt())
            .fold(0.0_f64, f64::max);
        let mut out = reference.system.clone();
        // Beyond 0.3 Angstrom the linear response is no guide; the last structure is.
        if largest.is_finite() && largest <= 0.3 * Units::ANGSTROM_TO_BOHR {
            for a in reference.system.atoms() {
                let p = reference.system.position(a).value();
                out.set_position(
                    a,
                    Position::new([
                        p[0] + shift[a.dof(0)],
                        p[1] + shift[a.dof(1)],
                        p[2] + shift[a.dof(2)],
                    ]),
                );
            }
        }
        out
    }

    /// The gradient in the free parameters of a quantity with the derivative `of(result)`
    /// in every written constant.
    fn in_parameters(&self, d: &ConstantResults, of: &dyn Fn(usize) -> f64) -> Col<f64> {
        let mut out = Col::<f64>::zeros(self.free.len());
        for (i, r) in d.results.iter().enumerate() {
            for slot in self.slots_of(&r.constant) {
                if let Some(j) = self.free.iter().position(|&k| k == slot.parameter) {
                    out[j] += slot.factor * of(i);
                }
            }
        }
        out
    }

    /// The arguments of `optmain` for structure `k` in the file `input` at the parameters `values`.
    fn arguments(
        &self,
        k: usize,
        input: &str,
        values: &[f64],
        bias: &[String],
    ) -> MoptResult<Vec<String>> {
        let s = &self.settings.structures[k];
        let mut args = vec![input.to_string()];
        args.extend(self.settings.common.iter().cloned());
        args.extend(s.args.iter().cloned());
        args.extend(bias.iter().cloned());
        let kinds = self
            .settings
            .caps
            .iter()
            .zip(&self.cap_atoms[k])
            .filter(|(_, atoms)| !atoms.trim().is_empty())
            .map(|(c, atoms)| c.text(atoms, &self.settings.parameters, values))
            .collect::<MoptResult<Vec<_>>>()?;
        if !kinds.is_empty() {
            add_calculator_setting(&mut args, format!("caps={}", kinds.join(";")));
        }
        Ok(args)
    }

    /// Every place of a free parameter in structure `k` must have its exact derivative in `d`.
    fn check_places(&self, k: usize, d: &ConstantResults) -> MoptResult<()> {
        for slot in &self.settings.slots {
            if !self.free.contains(&slot.parameter) {
                continue;
            }
            // A kind of model substituents that this structure does not have.
            if slot.flag == super::bias_constants::CAPS_FLAG
                && self.cap_atoms[k][slot.argument].trim().is_empty()
            {
                continue;
            }
            let at = |c: &super::bias_constants::BiasConstant| {
                c.flag == slot.flag && c.argument == slot.argument && c.field == slot.field
            };
            if !d.results.iter().any(|r| at(&r.constant)) {
                let why = d
                    .skipped
                    .iter()
                    .find(|(c, _)| at(c))
                    .map_or("the option does not read it as a constant", |(_, w)| {
                        w.as_str()
                    });
                return Err(MoptError::config(format!(
                    "parameter '{}' ({} argument {}): no exact derivative: {why}",
                    self.settings.parameters[slot.parameter].name,
                    slot.flag,
                    slot.argument + 1
                )));
            }
        }
        Ok(())
    }

    /// The energies of the fixed structure `k` (and its lone pair) with their derivatives: the
    /// energy with the bias for the kinetic network, and the quantities.
    fn fixed(
        &self,
        k: usize,
        values: &[f64],
        bias: &[String],
    ) -> MoptResult<((f64, Col<f64>), Vec<Quantity>)> {
        let s = &self.settings.structures[k];
        let what = || format!("structure '{}'", s.name);
        let args = self.arguments(k, &s.file.to_string_lossy(), values, bias)?;
        let parsed = super::option::parser("optmain", spec::OPTMAIN)
            .parse(&args)
            .context(what())?;
        let config = OptmainConfig::from_args(&parsed).context(what())?;
        let mut sys = self.starts[k].clone();
        sys.spin_charge = config.state.of_file(&s.file).context(what())?;
        let calc = self
            .registry
            .create(&config.calculator, &config.calculator_options, &sys)
            .context(what())?;
        let energy = calc
            .evaluate(&sys, &crate::domain::EvalRequest::ENERGY_ONLY)
            .context(what())?
            .energy
            .value();
        let ctx = TermContext::at_iteration(0, &sys);
        let registry = BiasRegistry::new();
        let mut added = 0.0;
        for (flag, tokens) in &config.bias_options {
            for term in super::bias_constants::option_terms(&registry, flag, tokens, &sys)? {
                added += term
                    .evaluate(&sys, &ctx, false)
                    .context(what())?
                    .energy
                    .value();
            }
        }
        let mut d = super::bias_constants::constant_results(
            &registry,
            &config.bias_options,
            &sys,
            &ctx,
            None,
            false,
        )
        .context(what())?;
        let of_bias = d.results.len();
        let own = calc.parameter_derivatives(&sys).context(what())?;
        super::bias_constants::add_calculator_constants(&mut d, own.clone(), None)?;
        self.check_places(k, &d)?;
        let zero = self
            .gauss_newton
            .then(|| Mat::<f64>::zeros(self.free.len(), self.free.len()));
        let gradient = self.in_parameters(&d, &|i| d.results[i].derivative.d_energy);
        let mut out = vec![
            Quantity {
                name: format!("E_{}", s.name),
                value: energy + added,
                gradient: gradient.clone(),
                hessian: zero.clone(),
            },
            Quantity {
                name: format!("E0_{}", s.name),
                value: energy,
                gradient: self.in_parameters(&d, &|i| {
                    if i < of_bias {
                        0.0
                    } else {
                        d.results[i].derivative.d_energy
                    }
                }),
                hessian: zero.clone(),
            },
        ];
        if let Some(donor) = s.lone_pair {
            let orbitals = calc.orbitals(&sys).context(what())?.ok_or_else(|| {
                MoptError::unsupported(format!(
                    "structure '{}': the calculator hands out no orbitals for its lone pair",
                    s.name
                ))
            })?;
            let at = model_ligand::lone_pair(&orbitals, donor).context(what())?;
            out.push(Quantity {
                name: format!("LP_{}", s.name),
                value: orbitals.alpha.energies[at],
                gradient: self.in_parameters(&d, &|i| {
                    i.checked_sub(of_bias)
                        .and_then(|j| own[j].d_orbital_energies.first()?.get(at).copied())
                        .unwrap_or(0.0)
                }),
                hessian: zero,
            });
        }
        Ok(((energy + added, gradient), out))
    }

    fn slots_of<'s>(
        &'s self,
        c: &'s super::bias_constants::BiasConstant,
    ) -> impl Iterator<Item = &'s Slot> + 's {
        self.settings
            .slots
            .iter()
            .filter(move |s| s.flag == c.flag && s.argument == c.argument && s.field == c.field)
    }

    /// The model at the free parameters `free`: every stationary point re-optimized, and the
    /// quantities with their derivatives.
    fn evaluate(&mut self, free: &[f64]) -> MoptResult<Point> {
        self.evaluations += 1;
        let values = self.all_values(free);
        let bias = self.bias_arguments(&values)?;
        let dir = self
            .dir
            .join("evaluations")
            .join(format!("eval_{:04}", self.evaluations));
        let count = self.free.len();
        let mut quantities = Vec::new();
        let mut systems = Vec::new();
        let mut energies: Vec<(f64, Col<f64>)> = Vec::new();
        let mut responses: Vec<Vec<Col<f64>>> = Vec::new();
        let mut notes = Vec::new();
        for (k, s) in self.settings.structures.iter().enumerate() {
            if s.fixed {
                let (energy, found) = self.fixed(k, &values, &bias)?;
                energies.push(energy);
                quantities.extend(found);
                systems.push(self.starts[k].clone());
                responses.push(vec![Col::zeros(self.starts[k].dof()); count]);
                continue;
            }
            let sub = dir.join(&s.name);
            std::fs::create_dir_all(&sub)?;
            let start = self.start_of(k, free);
            let input = sub.join(format!("{}.xyz", s.name));
            let mut text = format!("{}\n{}\n", start.n_atoms(), self.headers[k]);
            for a in start.atoms() {
                let p = start.position(a).value();
                let _ = writeln!(
                    text,
                    "{} {:.12} {:.12} {:.12}",
                    start.element(a).symbol(),
                    p[0] * Units::BOHR_TO_ANGSTROM,
                    p[1] * Units::BOHR_TO_ANGSTROM,
                    p[2] * Units::BOHR_TO_ANGSTROM
                );
            }
            std::fs::write(&input, text)?;
            let mut args = self.arguments(k, &input.to_string_lossy(), &values, &bias)?;
            if s.saddle_order > 0
                && !s
                    .args
                    .iter()
                    .any(|a| a == "-order" || a == "--saddle_order")
            {
                args.push("-order".to_string());
                args.push(s.saddle_order.to_string());
            }
            args.push("-bias_derivatives".to_string());
            let parsed = super::option::parser("optmain", spec::OPTMAIN)
                .parse(&args)
                .context(format!("structure '{}'", s.name))?;
            let mut config =
                OptmainConfig::from_args(&parsed).context(format!("structure '{}'", s.name))?;
            config.bias_free_energy = self.settings.free_energy;
            config.bias_free_energy_third = self.settings.free_energy_third;
            config.bias_free_energy_choices = self.choices[k];
            let mut runs = optmain::run_with(&config, &sub, None, self.registry)
                .context(format!("structure '{}'", s.name))?;
            // A minimum that became a saddle point (a methyl group that turns the other way with
            // these parameters) is left along the negative curvature.
            let too_many = |run: &optmain::OptmainResult| {
                run.converged
                    && run.summary.as_ref().is_some_and(|r| {
                        r.bias_derivatives.as_ref().is_some_and(|d| {
                            d.negative_curvatures.is_some_and(|n| n > s.saddle_order)
                        })
                    })
            };
            if config.settings.mode_kill.is_none() && runs.first().is_some_and(too_many) {
                self.log.info(&format!(
                    "structure '{}': more negative curvatures than {}; it goes on along them",
                    s.name, s.saddle_order
                ));
                config.settings.mode_kill =
                    Some(crate::opt::mode_kill::ModeKillSettings::default());
                runs = optmain::run_with(&config, &sub, None, self.registry)
                    .context(format!("structure '{}'", s.name))?;
            }
            let run = runs
                .first()
                .ok_or_else(|| MoptError::calc(format!("structure '{}': no run", s.name)))?;
            // Stopped by its user (a stop file, Ctrl-C): the whole run stops, the point is
            // not one where the model fails.
            if run.interrupted {
                return Err(MoptError::interrupted(format!(
                    "run_biasopt: the optimization of structure '{}' was stopped by its user \
                     in {}",
                    s.name,
                    run.directory.display()
                )));
            }
            let summary = run
                .summary
                .as_ref()
                .filter(|_| run.converged)
                .ok_or_else(|| {
                    MoptError::calc(format!(
                        "structure '{}': the optimization did not converge (see {})",
                        s.name,
                        run.directory.display()
                    ))
                })?;
            let d = summary.bias_derivatives.as_ref().ok_or_else(|| {
                MoptError::calc(format!(
                    "structure '{}': no derivatives in the constants of the bias options",
                    s.name
                ))
            })?;
            if d.negative_curvatures.is_some_and(|n| n != s.saddle_order) {
                return Err(MoptError::calc(format!(
                    "structure '{}': the stationary point has {} negative curvatures, not {} \
                     (it is no longer the point the model asks for)",
                    s.name,
                    d.negative_curvatures.unwrap_or(0),
                    s.saddle_order
                )));
            }
            self.check_places(k, d)?;
            let response: Vec<Col<f64>> = (0..count)
                .map(|j| {
                    let mut dx = Col::<f64>::zeros(summary.system.dof());
                    for r in &d.results {
                        let Some(resp) = &r.response else { continue };
                        for slot in self.slots_of(&r.constant) {
                            if self.free[j] == slot.parameter {
                                dx += &resp.d_structure * faer::Scale(slot.factor);
                            }
                        }
                    }
                    dx
                })
                .collect();
            // The energy with the bias: gradient dE/dp, Hessian d2E*/dp dp'.
            let gradient = self.in_parameters(d, &|i| d.results[i].derivative.d_energy);
            let hessian = d.d2_stationary.as_ref().map(|m| {
                let mut h = Mat::<f64>::zeros(count, count);
                for (ia, ra) in d.results.iter().enumerate() {
                    for sa in self.slots_of(&ra.constant) {
                        let Some(ja) = self.free.iter().position(|&p| p == sa.parameter) else {
                            continue;
                        };
                        for (ib, rb) in d.results.iter().enumerate() {
                            for sb in self.slots_of(&rb.constant) {
                                if let Some(jb) = self.free.iter().position(|&p| p == sb.parameter)
                                {
                                    h[(ja, jb)] += sa.factor * sb.factor * m[(ia, ib)];
                                }
                            }
                        }
                    }
                }
                h
            });
            energies.push((summary.biased_energy.value(), gradient.clone()));
            quantities.push(Quantity {
                name: format!("E_{}", s.name),
                value: summary.biased_energy.value(),
                gradient,
                hessian,
            });
            quantities.push(Quantity {
                name: format!("E0_{}", s.name),
                value: summary.energy.value(),
                gradient: self.in_parameters(d, &|i| {
                    d.results[i]
                        .response
                        .as_ref()
                        .map_or(0.0, |r| r.d_unbiased_energy)
                }),
                hessian: None,
            });
            if self.settings.free_energy {
                let f = d.free_energy.as_ref().ok_or_else(|| {
                    MoptError::config(format!(
                        "structure '{}': no free energy (it is not computed with constraints \
                         or in a periodic cell)",
                        s.name
                    ))
                })?;
                // The symmetry number, rotor, and vibrations of the first evaluation are kept;
                // where the structure gives others later, that is said once, and the free
                // energy goes on with those of the start (it does not jump).
                match self.choices[k] {
                    None => self.choices[k] = Some(f.choices),
                    Some(kept) if f.found != kept && !self.noted[k] => {
                        let note = format!(
                            "structure '{}': at evaluation {} it has the point group {} and \
                             gives {}; its free energy keeps {} of the start",
                            s.name,
                            self.evaluations,
                            f.point_group,
                            super::bias_constants::choices_text(&f.found),
                            super::bias_constants::choices_text(&kept)
                        );
                        self.log.warn(&note);
                        notes.push(note);
                        self.noted[k] = true;
                    }
                    Some(_) => {}
                }
                let gradient = self.in_parameters(d, &|i| f.d_gibbs[i]);
                // The kinetic network takes the free energies where they are asked for.
                if let Some(last) = energies.last_mut() {
                    *last = (f.gibbs, gradient.clone());
                }
                quantities.push(Quantity {
                    name: format!("G_{}", s.name),
                    value: f.gibbs,
                    gradient,
                    hessian: None,
                });
            }
            // The same stationary point as at the last accepted parameters: an optimization
            // that ends in another minimum or saddle point (a bond that broke, a ligand that
            // moved to another site) is not a value of the model at these parameters.
            if let Some(reference) = &self.references[k] {
                let (aligned, _) = crate::coord::alignment::kabsch_align_bohr(
                    &summary.system,
                    &reference.system,
                    false,
                )?;
                let moved = reference
                    .system
                    .atoms()
                    .map(|a| {
                        let (x, y) = (
                            aligned.position(a).value(),
                            reference.system.position(a).value(),
                        );
                        (0..3).map(|c| (x[c] - y[c]).powi(2)).sum::<f64>().sqrt()
                    })
                    .fold(0.0_f64, f64::max);
                if moved > self.max_move {
                    let (moved, allowed) = (
                        moved * Units::BOHR_TO_ANGSTROM,
                        self.max_move * Units::BOHR_TO_ANGSTROM,
                    );
                    return Err(MoptError::calc(format!(
                        "structure '{}': the optimization ended {moved:.2} Angstrom (largest \
                         atom) from the stationary point of the last accepted parameters, more \
                         than max_displacement = {allowed:.2}; it is taken as another \
                         stationary point",
                        s.name
                    )));
                }
            }
            self.pending[k] = Some(Reference {
                system: summary.system.clone(),
                parameters: free.to_vec(),
                response: response.clone(),
            });
            systems.push(summary.system.clone());
            responses.push(response);
        }
        // The measures: a geometric expression of an optimized structure.
        for (name, structure, expression) in &self.settings.measures {
            let k = self
                .settings
                .structures
                .iter()
                .position(|s| s.name == *structure)
                .unwrap_or(0);
            let sys = &systems[k];
            let term = ExpressionBias::parse(expression)?.into_term();
            let out = term
                .evaluate(sys, &TermContext::at_iteration(0, sys), false)
                .context(format!("measure '{name}'"))?;
            quantities.push(Quantity {
                name: name.clone(),
                value: out.energy.value(),
                gradient: Col::from_fn(count, |j| out.gradient_bohr.transpose() * &responses[k][j]),
                hessian: None,
            });
        }
        if let Some(k) = &self.settings.kinetics {
            quantities.extend(self.populations(k, &energies)?);
        }
        for (k, p) in self.settings.parameters.iter().enumerate() {
            let at = self.free.iter().position(|&f| f == k);
            quantities.push(Quantity {
                name: p.name.clone(),
                value: values[k],
                gradient: Col::from_fn(count, |j| if Some(j) == at { 1.0 } else { 0.0 }),
                hessian: Some(Mat::zeros(count, count)),
            });
        }
        Ok(Point {
            quantities,
            structures: systems,
            notes,
        })
    }

    /// The populations of the minima of the network at its time, with their derivatives in
    /// the parameters through the energies (with the bias) of the stationary points.
    fn populations(&self, k: &Kinetics, energies: &[(f64, Col<f64>)]) -> MoptResult<Vec<Quantity>> {
        let index = |name: &str| {
            self.settings
                .structures
                .iter()
                .position(|s| s.name == name)
                .unwrap_or(0)
        };
        let minima = minima_of(k);
        let mut net = KineticNetwork::default();
        for (i, name) in minima.iter().enumerate() {
            net.states
                .push(KineticState::with_energy(i, name, energies[index(name)].0));
        }
        for (i, step) in k.steps.iter().enumerate() {
            let ends = [&step.between[0], &step.between[1]]
                .map(|n| minima.iter().position(|m| m == n).unwrap_or(0));
            net.bottlenecks.push(Bottleneck::saddle(
                i,
                &step.ts,
                ends,
                energies[index(&step.ts)].0,
            ));
        }
        net.source = "run_biasopt".to_string();
        let mut settings = KineticsSettings::default();
        settings.conditions.temperature = k.temperature;
        settings.solver.clone_from(&k.solver);
        let start = minima.iter().position(|m| *m == k.start).unwrap_or(0);
        let d = derivatives(
            &net,
            &settings,
            &KineticsParts::default(),
            &[(start, 1.0)],
            &[k.time],
        )
        .context("kinetics")?;
        let count = self.free.len();
        let mut out = Vec::new();
        for name in &minima {
            let Some(at) = d.labels.iter().position(|l| l == name) else {
                return Err(MoptError::calc(format!(
                    "kinetics: the model of the network has no state '{name}'"
                )));
            };
            let mut gradient = Col::<f64>::zeros(count);
            for (m, info) in d.parameters.iter().enumerate() {
                let of = match info.parameter {
                    RateParameter::StateEnergy(j) => Some(index(&minima[j])),
                    RateParameter::BottleneckEnergy(e) => Some(index(&k.steps[e].ts)),
                    _ => None,
                };
                if let Some(of) = of {
                    gradient += &energies[of].1 * faer::Scale(d.d_populations[m][0][at]);
                }
            }
            out.push(Quantity {
                name: format!("pop_{name}"),
                value: d.populations[0][at],
                gradient,
                hessian: None,
            });
        }
        Ok(out)
    }
}

fn sample(value: crate::workflow::bias_opt::ExpressionValue) -> Sample {
    Sample {
        value: value.value,
        gradient: value.gradient,
        hessian: value.hessian,
    }
}

/// The result of a minimization over the parameters.
struct Fit {
    values: Vec<f64>,
    objective: f64,
    converged: bool,
    evaluations: usize,
    reason: String,
    point: Option<Point>,
}

/// Every evaluation of the model during a minimization, accepted or not.
pub const TRIALS_FILE: &str = "biasopt_trials.csv";
/// The page that shows a minimization: the objective, the parameters, and the quantities over
/// the accepted points.
pub const REPORT_FILE: &str = "biasopt_report.html";

/// An accepted point of a minimization.
#[derive(Debug, Clone)]
struct Row {
    evaluations: usize,
    mu: f64,
    objective: f64,
    inequality: Option<f64>,
    gradient: f64,
    exact: bool,
    /// The free parameters.
    parameters: Vec<f64>,
    /// The quantities, in the order of [`Settings::quantity_names`].
    quantities: Vec<f64>,
}

/// What a minimization shows while it runs: every evaluation as a line of [`TRIALS_FILE`],
/// every accepted point as a line of the history file, as a frame of
/// `path_<structure>.xyz` for every stationary point, and in [`REPORT_FILE`], which is
/// written again at every accepted point (open it, and reload it, while the run goes on).
struct Progress<'a> {
    settings: &'a Settings,
    title: String,
    objective: String,
    dir: PathBuf,
    history_path: PathBuf,
    rows: Vec<Row>,
    trials: String,
    /// What the reader of the result must know.
    warnings: Vec<String>,
}

impl<'a> Progress<'a> {
    fn new(
        settings: &'a Settings,
        title: &str,
        objective: &str,
        dir: &Path,
        history_path: PathBuf,
    ) -> Self {
        let mut trials = String::from("run,evaluation,outcome,objective");
        for k in settings.free() {
            let _ = write!(trials, ",{}", settings.parameters[k].name);
        }
        for (_, name) in settings.other_quantities() {
            let _ = write!(trials, ",{name}");
        }
        trials.push('\n');
        Self {
            settings,
            title: title.to_string(),
            objective: objective.to_string(),
            dir: dir.to_path_buf(),
            history_path,
            rows: Vec::new(),
            trials,
            warnings: Vec::new(),
        }
    }

    /// Evaluation `index` at the free parameters `p`: the objective and the point, or why the
    /// model could not be evaluated there.
    fn trial(
        &mut self,
        index: usize,
        p: &[f64],
        outcome: Result<(f64, &Point), &MoptError>,
        log: &Logger,
    ) {
        let (status, objective) = match &outcome {
            Ok((value, point)) if !point.notes.is_empty() => (
                format!(
                    "evaluated; {}",
                    point.notes.join("; ").replace(['"', '\n'], " ")
                ),
                format!("{value:.12e}"),
            ),
            Ok((value, _)) => ("evaluated".to_string(), format!("{value:.12e}")),
            Err(e) => (
                format!("failed: {}", e.to_string().replace(['"', '\n'], " ")),
                String::new(),
            ),
        };
        let _ = write!(
            self.trials,
            "{},{index},\"{status}\",{objective}",
            self.title
        );
        for v in p {
            let _ = write!(self.trials, ",{v}");
        }
        if let Ok((_, point)) = &outcome {
            for (k, _) in self.settings.other_quantities() {
                if let Some(q) = point.quantities.get(k) {
                    let _ = write!(self.trials, ",{:.12e}", q.value);
                }
            }
        }
        self.trials.push('\n');
        // A line that cannot be written must not stop the minimization.
        let _ = std::fs::write(self.dir.join(TRIALS_FILE), &self.trials);
        if let Err(e) = outcome {
            log.info(&format!(
                "{}: evaluation {index} failed, the step is shortened ({e})",
                self.title
            ));
        }
    }

    /// The accepted point `it` with the model `point` there: a line of `history`, a frame of
    /// every path, and the page.
    fn accepted(
        &mut self,
        it: &crate::workflow::bias_opt::BarrierIteration,
        point: &Point,
        history: &mut String,
    ) -> MoptResult<()> {
        let row = Row {
            evaluations: it.evaluations,
            mu: it.mu,
            objective: it.objective,
            inequality: it.largest_inequality,
            gradient: it.gradient,
            exact: it.exact_hessian,
            parameters: it.parameters.clone(),
            quantities: point.quantities.iter().map(|q| q.value).collect(),
        };
        let _ = write!(
            history,
            "{},{},{:.6e},{:.12e},{},{:.6e},{}",
            self.title,
            row.evaluations,
            row.mu,
            row.objective,
            row.inequality
                .map_or_else(String::new, |c| format!("{c:.6e}")),
            row.gradient,
            row.exact
        );
        for v in &row.parameters {
            let _ = write!(history, ",{v}");
        }
        for (k, _) in self.settings.other_quantities() {
            if let Some(v) = row.quantities.get(k) {
                let _ = write!(history, ",{v:.12e}");
            }
        }
        history.push('\n');
        std::fs::write(&self.history_path, &*history)?;
        // The stationary points at this accepted point, one frame each.
        for (s, sys) in self.settings.structures.iter().zip(&point.structures) {
            let path = self.dir.join(format!("path_{}.xyz", s.name));
            let frame = crate::io::xyz::format_xyz_system(sys, None);
            if self.rows.is_empty() {
                std::fs::write(&path, frame)?;
            } else {
                use std::io::Write as _;
                std::fs::OpenOptions::new()
                    .append(true)
                    .create(true)
                    .open(&path)?
                    .write_all(frame.as_bytes())?;
            }
        }
        self.rows.push(row);
        std::fs::write(self.dir.join(REPORT_FILE), self.html("running"))?;
        Ok(())
    }

    /// The page with the status the minimization ended with.
    fn finish(&self, status: &str) -> MoptResult<()> {
        std::fs::write(self.dir.join(REPORT_FILE), self.html(status))?;
        Ok(())
    }

    /// What the names of the objective and the charts stand for (`E_ts`, `E0_ts`, ...).
    fn names_explained(&self) -> String {
        use super::autots_report::escape;
        let s = self.settings;
        let mut rows = String::new();
        let mut row = |name: String, text: String| {
            let _ = write!(
                rows,
                "<tr><td><code>{}</code></td><td>{}</td></tr>",
                escape(&name),
                escape(&text)
            );
        };
        for x in &s.structures {
            let kind = match (x.fixed, x.saddle_order) {
                (true, _) => "the structure as it is".to_string(),
                (false, 0) => "the minimum".to_string(),
                (false, 1) => "the transition state".to_string(),
                (false, n) => format!("the saddle point of order {n}"),
            };
            let file = x
                .file
                .file_name()
                .map_or_else(String::new, |f| f.to_string_lossy().into_owned());
            row(
                format!("E_{}", x.name),
                format!(
                    "energy (Hartree) of {kind} \u{201c}{}\u{201d}, started from {file}, on the surface \
                     of the model: the calculator and the bias potentials together",
                    x.name
                ),
            );
            row(
                format!("E0_{}", x.name),
                "energy (Hartree) of the same structure without the bias potentials".to_string(),
            );
            if x.lone_pair.is_some() {
                row(
                    format!("LP_{}", x.name),
                    "energy of the lone pair of the donor atom in that structure".to_string(),
                );
            }
            if s.free_energy {
                row(
                    format!("G_{}", x.name),
                    "Gibbs free energy (Hartree) of that structure".to_string(),
                );
            }
        }
        format!(
            "<section class=\"card glass\" id=\"names\"><h2>What the names mean</h2>\
             <div class=\"table-wrap\"><table><thead><tr><th>name</th><th>meaning</th></tr></thead>\
             <tbody>{rows}</tbody></table></div>\n<p class=\"note\">The parameters have the names of \
             the settings file. A unit in the objective divides by its size: \
             <code>(E_a - E_b)/kcalmol</code> is an energy difference in kcal/mol.</p></section>"
        )
    }

    /// The page: the objective, the parameters, and the quantities over the evaluations.
    fn html(&self, status: &str) -> String {
        use super::autots_report::{chart, escape, series, STYLE};
        use crate::core_infra::viz::color::Rgb;
        use crate::core_infra::viz::figure::PlotStyle;
        const COLORS: [Rgb; 6] = [
            Rgb::BLUE,
            Rgb::RED,
            Rgb::EMERALD,
            Rgb::AMBER,
            Rgb::MAGENTA,
            Rgb::SLATE,
        ];
        let s = self.settings;
        let free = s.free();
        let names = s.quantity_names();
        let xs: Vec<f64> = self.rows.iter().map(|r| r.evaluations as f64).collect();
        let line = |label: &str, ys: Vec<f64>, k: usize| {
            series(
                label,
                xs.clone(),
                ys,
                COLORS[k % COLORS.len()],
                PlotStyle::LinePoints,
            )
        };
        let mut body = String::new();
        // The objective, and its logarithm where it is positive throughout.
        let objective: Vec<f64> = self.rows.iter().map(|r| r.objective).collect();
        body.push_str("<section class=\"card glass\" id=\"objective\"><h2>Objective</h2>");
        body.push_str(&chart(
            "Objective at the accepted points",
            "evaluations of the model",
            "objective",
            vec![line("objective", objective.clone(), 0)],
        ));
        if objective.iter().all(|v| *v > 0.0) && objective.len() > 1 {
            body.push_str(&chart(
                "Objective, logarithm",
                "evaluations of the model",
                "log10 objective",
                vec![line(
                    "log10 objective",
                    objective.iter().map(|v| v.log10()).collect(),
                    1,
                )],
            ));
        }
        body.push_str(&chart(
            "Barrier weight and gradient of the merit function",
            "evaluations of the model",
            "log10",
            vec![
                line(
                    "log10 barrier weight",
                    self.rows.iter().map(|r| r.mu.max(1e-300).log10()).collect(),
                    2,
                ),
                line(
                    "log10 scaled gradient",
                    self.rows
                        .iter()
                        .map(|r| r.gradient.max(1e-300).log10())
                        .collect(),
                    3,
                ),
            ],
        ));
        body.push_str("</section>");
        // Every free parameter with its range.
        body.push_str("<section class=\"card glass\" id=\"parameters\"><h2>Parameters</h2>");
        for (j, &k) in free.iter().enumerate() {
            let p = &s.parameters[k];
            let mut all = vec![line(
                p.name.as_str(),
                self.rows.iter().map(|r| r.parameters[j]).collect(),
                j,
            )];
            for (bound, label) in [(p.lower, "lower bound"), (p.upper, "upper bound")] {
                if bound.is_finite() {
                    all.push(series(
                        label,
                        xs.clone(),
                        vec![bound; xs.len()],
                        Rgb::SLATE,
                        PlotStyle::LinePoints,
                    ));
                }
            }
            body.push_str(&chart(
                &format!("Parameter {}", p.name),
                "evaluations of the model",
                &p.name,
                all,
            ));
        }
        body.push_str("</section>");
        // The quantities: energies against the first point, the others as they are.
        let column = |q: usize| -> Vec<f64> { self.rows.iter().map(|r| r.quantities[q]).collect() };
        let parameter_names: Vec<&str> = s.parameters.iter().map(|p| p.name.as_str()).collect();
        body.push_str("<section class=\"card glass\" id=\"quantities\"><h2>Quantities</h2>");
        for (prefix, title) in [
            ("E_", "Energies with the bias, change from the first point"),
            (
                "E0_",
                "Energies without the bias, change from the first point",
            ),
        ] {
            let lines: Vec<_> = names
                .iter()
                .enumerate()
                .filter(|(_, n)| n.starts_with(prefix))
                .enumerate()
                .map(|(k, (q, n))| {
                    let ys = column(q);
                    let first = ys.first().copied().unwrap_or(0.0);
                    line(
                        n.as_str(),
                        ys.iter()
                            .map(|v| (v - first) * Units::HARTREE_TO_KCAL_MOL)
                            .collect(),
                        k,
                    )
                })
                .collect();
            if !lines.is_empty() {
                body.push_str(&chart(title, "evaluations of the model", "kcal/mol", lines));
            }
        }
        let populations: Vec<_> = names
            .iter()
            .enumerate()
            .filter(|(_, n)| n.starts_with("pop_"))
            .enumerate()
            .map(|(k, (q, n))| line(n.as_str(), column(q), k))
            .collect();
        if !populations.is_empty() {
            body.push_str(&chart(
                "Populations of the kinetic network",
                "evaluations of the model",
                "population",
                populations,
            ));
        }
        for (q, n) in names.iter().enumerate() {
            let other = !n.starts_with("E_")
                && !n.starts_with("E0_")
                && !n.starts_with("pop_")
                && !parameter_names.contains(&n.as_str());
            if other {
                body.push_str(&chart(
                    &format!("Measure {n}"),
                    "evaluations of the model",
                    n,
                    vec![line(n.as_str(), column(q), q)],
                ));
            }
        }
        body.push_str("</section>");
        body.push_str(&self.names_explained());
        // The accepted points as a table.
        let mut table = String::from(
            "<table><thead><tr><th>evaluations</th><th>objective</th><th>barrier weight</th>\
             <th>gradient</th><th>Hessian</th>",
        );
        for &k in &free {
            let _ = write!(table, "<th>{}</th>", escape(&s.parameters[k].name));
        }
        table.push_str("</tr></thead><tbody>");
        for r in &self.rows {
            let _ = write!(
                table,
                "<tr><td>{}</td><td>{:.8e}</td><td>{:.2e}</td><td>{:.2e}</td><td>{}</td>",
                r.evaluations,
                r.objective,
                r.mu,
                r.gradient,
                if r.exact { "exact" } else { "BFGS" }
            );
            for v in &r.parameters {
                let _ = write!(table, "<td>{v:.8}</td>");
            }
            table.push_str("</tr>");
        }
        table.push_str("</tbody></table>");
        let paths: Vec<String> = s
            .structures
            .iter()
            .map(|x| format!("<code>path_{}.xyz</code>", escape(&x.name)))
            .collect();
        format!(
            "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
             <meta http-equiv=\"Content-Security-Policy\" \
             content=\"default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; \
             style-src 'unsafe-inline'; img-src data: blob:; font-src data:; \
             base-uri 'none'; form-action 'none'\">\n\
             <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
             <title>{heading}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n<main>\n\
             <div class=\"hero\"><h1>{heading}</h1>\n\
             <p>mopt-rs {version} · {status} · {points} accepted point(s) · {free} free \
             parameter(s) · {structures} stationary point(s)</p>\n\
             <p>Objective: <code>{objective}</code></p></div>\n{warnings}{place}{end}{body}\n\
             <section class=\"card glass\" id=\"points\"><h2>Accepted points</h2>\
             <div class=\"table-wrap\">{table}</div>\n\
             <p class=\"note\">Every evaluation of the model, the rejected trials and the \
             failed ones included, is a line of <code>{trials}</code>; the accepted points with \
             every quantity are in <code>{history}</code>; the stationary points at the \
             accepted points are the frames of {paths}; the optimizations behind every \
             evaluation are in <code>evaluations/</code>. This page is written again at every \
             accepted point.</p></section>\n</main>\n</body>\n</html>\n",
            warnings = self
                .warnings
                .iter()
                .map(|w| format!("<p class=\"warn\">{}</p>", escape(w)))
                .collect::<String>(),
            heading = escape(&s.heading(&self.title)),
            place = PLACE.0,
            end = PLACE.1,
            version = crate::VERSION,
            status = escape(status),
            points = self.rows.len(),
            free = free.len(),
            structures = s.structures.len(),
            objective = escape(&self.objective),
            trials = TRIALS_FILE,
            history = escape(
                &self
                    .history_path
                    .file_name()
                    .map_or_else(String::new, |f| f.to_string_lossy().into_owned())
            ),
            paths = paths.join(", "),
        )
    }
}

/// Minimize `objective` (with `inequalities`) over the free parameters from `start` (all
/// parameters); the accepted points go to `history` and, with every trial, to `progress`.
#[allow(clippy::too_many_arguments)]
fn fit(
    model: &mut Model<'_>,
    objective: &Expression,
    inequalities: &[Expression],
    start: &[f64],
    history: &mut String,
    progress: &mut Progress<'_>,
    log: &Logger,
    domain: Option<Domain>,
) -> MoptResult<Fit> {
    let settings = model.settings;
    let free = settings.free();
    let mut barrier = settings.barrier()?;
    let begin: Vec<f64> = free.iter().map(|&k| start[k]).collect();
    if let Some(d) = domain {
        // A range that is given counts, the domain has the others.
        for j in 0..free.len() {
            if barrier.lower[j] == f64::NEG_INFINITY {
                barrier.lower[j] = d.lower[j];
            }
            if barrier.upper[j] == f64::INFINITY {
                barrier.upper[j] = d.upper[j];
            }
        }
        let outside = d.inequality(&begin).value;
        if outside >= 0.0 {
            let mean: Vec<String> = free
                .iter()
                .zip(d.centre())
                .map(|(&k, v)| format!("{} = {v:.6}", settings.parameters[k].name))
                .collect();
            return Err(MoptError::config(format!(
                "optimizer.domain: the start lies outside what the species fill ({:.2} times as far \
                 from their mean as its edge); start for example from the mean: {}",
                (outside + 1.0).sqrt(),
                mean.join(", ")
            )));
        }
        barrier.domain = Some(d);
    }
    let unlimited: Vec<&str> = (0..free.len())
        .filter(|&j| barrier.lower[j].is_infinite() || barrier.upper[j].is_infinite())
        .map(|j| settings.parameters[free[j]].name.as_str())
        .collect();
    if !unlimited.is_empty() {
        log.warn(&format!(
            "no barrier keeps {} from growing without limit (give \"lower\" and \"upper\")",
            unlimited.join(", ")
        ));
    }
    if free.is_empty() {
        return Err(MoptError::config(
            "no parameter is free to move (every one is fixed)",
        ));
    }
    let label = progress.title.clone();
    // The last point that was evaluated, the last one that was accepted, and the progress,
    // shared by the two callbacks; the model likewise (the second callback commits it).
    let state = std::cell::RefCell::new((
        None::<(Vec<f64>, Point)>,
        None::<(Vec<f64>, Point)>,
        progress,
    ));
    let model = std::cell::RefCell::new(model);
    let result = {
        let mut count = 0_usize;
        let mut evaluate = |p: &[f64]| -> MoptResult<Evaluation> {
            count += 1;
            let outcome = model.borrow_mut().evaluate(p).and_then(|point| {
                let out = Evaluation {
                    objective: sample(objective.evaluate(&point.quantities)?),
                    inequalities: inequalities
                        .iter()
                        .map(|c| c.evaluate(&point.quantities).map(sample))
                        .collect::<MoptResult<_>>()?,
                };
                Ok((out, point))
            });
            let mut shared = state.borrow_mut();
            match outcome {
                Ok((out, point)) => {
                    shared
                        .2
                        .trial(count, p, Ok((out.objective.value, &point)), log);
                    shared.0 = Some((p.to_vec(), point));
                    Ok(out)
                }
                Err(e) => {
                    shared.2.trial(count, p, Err(&e), log);
                    Err(e)
                }
            }
        };
        let mut report = |it: &crate::workflow::bias_opt::BarrierIteration| -> MoptResult<()> {
            let mut shared = state.borrow_mut();
            let (last, accepted, progress) = &mut *shared;
            if let Some((_, point)) = last.as_ref() {
                progress.accepted(it, point, history)?;
            }
            accepted.clone_from(last);
            model.borrow_mut().commit();
            let mut text = format!(
                "{label}: evaluation {}, objective {:.10e}, barrier weight {:.2e}, gradient {:.2e}:",
                it.evaluations, it.objective, it.mu, it.gradient
            );
            for (j, v) in it.parameters.iter().enumerate() {
                let _ = write!(text, " {} = {v:.8}", settings.parameters[free[j]].name);
            }
            log.info(&text);
            Ok(())
        };
        minimize(&begin, &barrier, &mut evaluate, &mut report)?
    };
    let (_, accepted, progress) = state.into_inner();
    let mut values = start.to_vec();
    for (&k, &v) in free.iter().zip(&result.parameters) {
        values[k] = v;
    }
    // What the barriers hold: the objective would go on falling there.
    let mut held: Vec<String> = Vec::new();
    for (j, &v) in result.parameters.iter().enumerate() {
        let (l, u) = (barrier.lower[j], barrier.upper[j]);
        let near = 1e-3 * (u - l);
        let end = if v - l < near {
            Some(("lower", l))
        } else if u - v < near {
            Some(("upper", u))
        } else {
            None
        };
        if let Some((which, at)) = end.filter(|_| near.is_finite()) {
            let name = &settings.parameters[free[j]].name;
            held.push(format!("{name} at its {which} end {at:.6}"));
        }
    }
    if let Some(d) = &barrier.domain {
        if d.inequality(&result.parameters).value > -1e-2 {
            held.push("the parameters together at the edge of the domain".into());
        }
    }
    if !held.is_empty() {
        progress.warnings.push(format!(
            "held by the barriers, not by the objective: {}",
            held.join("; ")
        ));
    }
    // The model at the result: the last accepted point (the last evaluation may have been a
    // rejected trial).
    let point = accepted.map(|(_, point)| point);
    if let Some(point) = &point {
        progress.warnings.extend(merged(settings, point));
    }
    for warning in &progress.warnings {
        log.warn(warning);
    }
    progress.finish(&format!(
        "{} after {} evaluations ({})",
        if result.converged {
            "converged"
        } else {
            "not converged"
        },
        result.evaluations,
        result.reason
    ))?;
    Ok(Fit {
        values,
        objective: result.evaluation.objective.value,
        converged: result.converged,
        evaluations: result.evaluations,
        reason: result.reason,
        point,
    })
}

/// The stationary points of `point` that have become one structure: between them there is no
/// barrier any more.
fn merged(settings: &Settings, point: &Point) -> Vec<String> {
    merged_pairs(settings, point)
        .into_iter()
        .map(|(a, b)| {
            format!(
                "the stationary points {a} and {b} have become one structure: what lies between \
                 them (a barrier) has vanished at these parameters, and the model says no \
                 more about it than that"
            )
        })
        .collect()
}

/// The names of the stationary points of `point` that are one structure, in pairs.
fn merged_pairs(settings: &Settings, point: &Point) -> Vec<(String, String)> {
    /// The largest difference of a distance between two atoms of one structure (Bohr).
    const SAME: f64 = 0.05;
    let distances = |sys: &MolecularSystem| -> Vec<f64> {
        let x = sys.coords_flat_bohr();
        let n = sys.n_atoms();
        (0..n)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| {
                (0..3)
                    .map(|c| (x[3 * i + c] - x[3 * j + c]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect()
    };
    let mut out = Vec::new();
    for (i, a) in point.structures.iter().enumerate() {
        for (j, b) in point.structures.iter().enumerate().take(i) {
            let (one, other) = (&settings.structures[i], &settings.structures[j]);
            if one.fixed || other.fixed || a.elements != b.elements || a.n_atoms() < 2 {
                continue;
            }
            let (da, db) = (distances(a), distances(b));
            if da.iter().zip(&db).all(|(p, q)| (p - q).abs() < SAME) {
                out.push((other.name.clone(), one.name.clone()));
            }
        }
    }
    out
}

fn history_header(settings: &Settings) -> String {
    let mut out = String::from(
        "run,evaluations,barrier_weight,objective,largest_inequality,gradient,exact_hessian",
    );
    for k in settings.free() {
        let _ = write!(out, ",{}", settings.parameters[k].name);
    }
    // The quantities of the model at every accepted point (the fixed parameters among them; the
    // free ones have their columns already).
    for (_, name) in settings.other_quantities() {
        let _ = write!(out, ",{name}");
    }
    out.push('\n');
    out
}

fn write(dir: &Path, name: &str, body: &str) -> MoptResult<()> {
    std::fs::write(dir.join(name), body)
        .map_err(|e| MoptError::config(format!("cannot write {name}: {e}")))
}

/// The quantities of `point` with their gradients in the free parameters, as CSV.
fn quantities_csv(settings: &Settings, point: &Point) -> String {
    let free = settings.free();
    let mut out = String::from("quantity,value");
    for &k in &free {
        let _ = write!(out, ",d/d {}", settings.parameters[k].name);
    }
    out.push_str(",second_derivatives\n");
    for q in &point.quantities {
        let _ = write!(out, "{},{:.12e}", q.name, q.value);
        for j in 0..free.len() {
            let _ = write!(out, ",{:.10e}", q.gradient[j]);
        }
        let _ = writeln!(out, ",{}", if q.hessian.is_some() { "exact" } else { "" });
    }
    out
}

fn parameters_csv(settings: &Settings, values: &[f64]) -> String {
    let mut out = String::from("parameter,value,lower,upper,fixed\n");
    for (p, v) in settings.parameters.iter().zip(values) {
        let _ = writeln!(out, "{},{v},{},{},{}", p.name, p.lower, p.upper, p.fixed);
    }
    out
}

/// The optimized structures of `point`, as `<prefix><name>.xyz` in `dir`.
fn write_structures(
    settings: &Settings,
    point: &Point,
    dir: &Path,
    prefix: &str,
) -> MoptResult<()> {
    for (s, sys) in settings.structures.iter().zip(&point.structures) {
        crate::io::xyz::write_xyz_file(dir.join(format!("{prefix}{}.xyz", s.name)), sys, None)?;
    }
    Ok(())
}

/// The result of a run.
#[derive(Debug, Clone, Default)]
pub struct BiasoptRun {
    /// The directory of the results.
    pub directory: PathBuf,
    /// The optimized parameters (`optimize`), by name.
    pub parameters: Vec<(String, f64)>,
    /// The objective there.
    pub objective: Option<f64>,
    /// Whether the optimization converged.
    pub converged: Option<bool>,
    /// The quantities of the model at the optimized parameters (`optimize`) or at the
    /// parameters as given (`evaluate`), by name.
    pub quantities: Vec<(String, f64)>,
    /// The table of the species (`learn`).
    pub species: Option<SpeciesTable>,
    /// The ranking (`match`): species and distance (or objective), the best first.
    pub ranking: Vec<(String, f64)>,
}

/// `learn`: the parameters of every species of the training data.
fn learn(
    settings: &Settings,
    registry: &CalculatorRegistry,
    dir: &Path,
    log: &Logger,
) -> MoptResult<SpeciesTable> {
    let names = settings.quantity_names();
    let columns: Vec<String> = settings.parameters.iter().map(|p| p.name.clone()).collect();
    // A table of an earlier run in the same directory is continued: its species keep their
    // rows, and a species that is fitted again starts from its row (training data that was
    // extended is fitted on from where the last fit ended, not from the start).
    let mut table = match SpeciesTable::read(&dir.join(SPECIES_FILE)) {
        Ok(earlier) if earlier.parameters == columns => {
            log.info(&format!(
                "Continuing {} of an earlier run ({} species).",
                SPECIES_FILE,
                earlier.species.len()
            ));
            earlier
        }
        _ => SpeciesTable::new(columns, Vec::new())?,
    };
    let mut history = history_header(settings);
    let mut fit_csv =
        String::from("species,target,reference,model,weight,converged,evaluations,objective\n");
    for (species, targets, start) in &settings.training {
        let source = targets
            .iter()
            .map(|t| format!("{} * (({}) - ({}))^2", t.weight, t.expression, t.value))
            .collect::<Vec<_>>()
            .join(" + ");
        let objective =
            Expression::parse(&source, &names).context(format!("training.{species}"))?;
        let mut begin: Vec<f64> = settings.parameters.iter().map(|p| p.value).collect();
        if let Some((_, row)) = table.species.iter().find(|(n, _)| n == species) {
            for (k, p) in settings.parameters.iter().enumerate() {
                // Inside the range of today's settings only; a fixed parameter keeps its value.
                if !p.fixed && row[k] > p.lower && row[k] < p.upper {
                    begin[k] = row[k];
                }
            }
        }
        for (name, value) in start {
            let k = settings
                .parameters
                .iter()
                .position(|p| p.name == *name)
                .ok_or_else(|| {
                    MoptError::config(format!("training.{species}.start: no parameter '{name}'"))
                })?;
            begin[k] = *value;
        }
        let sub = dir.join(format!("learn_{species}"));
        std::fs::create_dir_all(&sub)?;
        let mut model = Model::new(settings, registry, &sub, log)?;
        model.gauss_newton = true;
        let mut progress = Progress::new(
            settings,
            species,
            &source,
            &sub,
            dir.join("learn_history.csv"),
        );
        let out = fit(
            &mut model,
            &objective,
            &[],
            &begin,
            &mut history,
            &mut progress,
            log,
            None,
        )
        .context(format!("species '{species}'"))?;
        log.info(&format!(
            "Species {species}: {} after {} evaluations ({}), sum of squares {:.6e}",
            if out.converged {
                "converged"
            } else {
                "not converged"
            },
            out.evaluations,
            out.reason,
            out.objective
        ));
        if let Some(point) = &out.point {
            write_structures(settings, point, &sub, "")?;
            for t in targets {
                let model_value = Expression::parse(&t.expression, &names)?
                    .evaluate(&point.quantities)?
                    .value;
                let _ = writeln!(
                    fit_csv,
                    "{species},\"{}\",{:.10e},{model_value:.10e},{},{},{},{:.6e}",
                    t.expression, t.value, t.weight, out.converged, out.evaluations, out.objective
                );
            }
        }
        table.set(species, out.values)?;
        // The table grows with every species, so that a run that stops keeps what it has.
        write(dir, SPECIES_FILE, &table.to_csv())?;
        write(dir, FIT_FILE, &fit_csv)?;
        write(dir, "learn_history.csv", &history)?;
    }
    log.info(&format!(
        "Parameters of {} species: {}",
        table.species.len(),
        dir.join(SPECIES_FILE).display()
    ));
    Ok(table)
}

/// The stage `learn` with the settings of `file`.
pub(super) fn learn_from(
    file: &Path,
    registry: &CalculatorRegistry,
    dir: &Path,
    log: &Logger,
) -> MoptResult<SpeciesTable> {
    learn(&Settings::read(file)?, registry, dir, log)
}

/// `optimize`: the parameters that minimize the objective.
fn optimize(
    settings: &Settings,
    registry: &CalculatorRegistry,
    dir: &Path,
    log: &Logger,
) -> MoptResult<Fit> {
    let names = settings.quantity_names();
    let source = settings
        .objective
        .as_deref()
        .ok_or_else(|| MoptError::config("the stage optimize needs \"objective\""))?;
    let objective = Expression::parse(source, &names).context("objective")?;
    let inequalities = settings
        .inequalities
        .iter()
        .map(|c| Expression::parse(c, &names).context("inequalities"))
        .collect::<MoptResult<Vec<_>>>()?;
    let mut model = Model::new(settings, registry, dir, log)?;
    let begin: Vec<f64> = settings.parameters.iter().map(|p| p.value).collect();
    let mut history = history_header(settings);
    log.info(&format!("Objective: {source}"));
    let mut progress = Progress::new(settings, "optimize", source, dir, dir.join(HISTORY_FILE));
    let out = fit(
        &mut model,
        &objective,
        &inequalities,
        &begin,
        &mut history,
        &mut progress,
        log,
        settings.domain()?,
    )?;
    write(dir, HISTORY_FILE, &history)?;
    write(dir, PARAMETERS_FILE, &parameters_csv(settings, &out.values))?;
    if let Some(point) = &out.point {
        write(dir, QUANTITIES_FILE, &quantities_csv(settings, point))?;
        write_structures(settings, point, dir, "optimized_")?;
    }
    let mut text = format!(
        "Optimization of the parameters: {} after {} evaluations ({}); objective {:.10e}.",
        if out.converged {
            "converged"
        } else {
            "not converged"
        },
        out.evaluations,
        out.reason,
        out.objective
    );
    for (p, v) in settings.parameters.iter().zip(&out.values) {
        let _ = write!(
            text,
            "\n  {} = {v:.10}{}",
            p.name,
            if p.fixed { " (fixed)" } else { "" }
        );
    }
    log.info(&text);
    Ok(out)
}

/// How far the objective of a species can be trusted (`match` with `"by": "objective"`).
struct Trust {
    /// The parameters of the species without one of their data each.
    left_out: Option<SpeciesTable>,
    /// The error to be expected, an expression of the names.
    error: Option<(Expression, Vec<String>, Vec<usize>)>,
    /// The largest error that passes.
    largest: Option<f64>,
    /// Whether a species above it is taken out of the ranking (or only marked).
    drop: bool,
}

/// The name of the spread of the objective in `expected_error`.
const SPREAD: &str = "spread";

impl Trust {
    /// `beside` is the table of the species, whose neighbour [`LEFT_OUT_FILE`] is read when no
    /// other file is given.
    fn read(m: &JsonValue, base: &Path, beside: &Path, table: &SpeciesTable) -> MoptResult<Self> {
        let left_out = match m.get("left_out").and_then(JsonValue::as_str) {
            Some(path) => Some(SpeciesTable::named(path, base)?),
            None if m
                .get("table")
                .and_then(JsonValue::as_str)
                .is_some_and(|t| t.starts_with(BUILTIN)) =>
            {
                m.get("table")
                    .and_then(JsonValue::as_str)
                    .map(SpeciesTable::builtin_left_out)
                    .transpose()?
                    .flatten()
            }
            None => {
                let own = beside.with_file_name(LEFT_OUT_FILE);
                own.is_file()
                    .then(|| SpeciesTable::read(&own))
                    .transpose()?
            }
        };
        let error = m
            .get("expected_error")
            .map(|v| {
                let source = v.as_str().ok_or_else(|| {
                    MoptError::config("match.expected_error is an expression (a text)")
                })?;
                // Only the columns that it names: another may be called like a function.
                let columns: Vec<usize> = (0..table.parameters.len())
                    .filter(|&c| uses(source, &table.parameters[c]))
                    .collect();
                let names: Vec<String> = std::iter::once(SPREAD.to_string())
                    .chain(columns.iter().map(|&c| table.parameters[c].clone()))
                    .collect();
                Ok::<_, MoptError>((
                    Expression::parse(source, &names).context("match.expected_error")?,
                    names,
                    columns,
                ))
            })
            .transpose()?;
        let largest = m
            .get("max_error")
            .map(|v| number(v, "match.max_error"))
            .transpose()?;
        let drop = match m.get("drop_uncertain") {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| MoptError::config("match.drop_uncertain is true or false"))?,
        };
        if drop && largest.is_none() {
            return Err(MoptError::config(
                "match.drop_uncertain needs match.max_error",
            ));
        }
        Ok(Self {
            left_out,
            error,
            largest,
            drop,
        })
    }

    /// The standard error of the objective when one of the data of the parameters is left out
    /// (the jackknife, to first order), from its `gradient` in the parameters `names`; `None`
    /// without such data for the species.
    fn spread(
        &self,
        table: &SpeciesTable,
        species: &str,
        row: &[f64],
        gradient: &[(String, f64)],
    ) -> Option<f64> {
        let left_out = self.left_out.as_ref()?;
        let change: Vec<f64> = left_out
            .species
            .iter()
            .filter(|s| s.0 == species)
            .map(|(_, values)| {
                gradient
                    .iter()
                    .filter_map(|(name, g)| {
                        let own = table.parameters.iter().position(|p| p == name)?;
                        let other = left_out.parameters.iter().position(|p| p == name)?;
                        Some(g * (values[other] - row[own]))
                    })
                    .sum()
            })
            .collect();
        let n = change.len() as f64;
        (change.len() > 1).then(|| {
            let mean = change.iter().sum::<f64>() / n;
            ((n - 1.0) / n * change.iter().map(|c| (c - mean).powi(2)).sum::<f64>()).sqrt()
        })
    }

    /// The error to be expected: that of the expression, or the spread where there is none.
    fn expected(&self, spread: Option<f64>, row: &[f64]) -> MoptResult<Option<f64>> {
        let Some((expression, names, columns)) = &self.error else {
            return Ok(spread);
        };
        if spread.is_none() && uses(expression.source(), SPREAD) {
            return Ok(None);
        }
        let all: Vec<Quantity> = names
            .iter()
            .zip(std::iter::once(spread.unwrap_or(0.0)).chain(columns.iter().map(|&c| row[c])))
            .map(|(name, value)| Quantity {
                name: name.clone(),
                value,
                gradient: faer::Col::zeros(0),
                hessian: None,
            })
            .collect();
        Ok(Some(expression.evaluate(&all)?.value))
    }
}

/// Whether the expression `source` has the name `name`.
fn uses(source: &str, name: &str) -> bool {
    source
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|word| word == name)
}

/// A species in the ranking by the objective.
struct ByObjective {
    species: String,
    value: f64,
    quantities: Vec<Quantity>,
    spread: Option<f64>,
    expected: Option<f64>,
    ranked: bool,
    remark: String,
}

/// `match` with `"by": "objective"`: the species of `table` by the objective that the model gives
/// with their parameters, every stationary point optimized again, with the error to be expected.
/// A species at whose parameters the model cannot be evaluated comes last, with the reason.
fn by_objective(
    settings: &Settings,
    registry: &CalculatorRegistry,
    table: &SpeciesTable,
    trust: &Trust,
    from: &str,
    dir: &Path,
    log: &Logger,
) -> MoptResult<Vec<(String, f64)>> {
    let names = settings.quantity_names();
    let source = settings.objective.as_deref().ok_or_else(|| {
        MoptError::config("match: the ranking by the objective needs \"objective\"")
    })?;
    let objective = Expression::parse(source, &names).context("objective")?;
    let free = settings.free();
    let of_table = |k: usize| {
        let name = &settings.parameters[k].name;
        table.parameters.iter().position(|p| p == name)
    };
    for (c, name) in table.parameters.iter().enumerate() {
        let Some(p) = settings.parameters.iter().find(|p| p.name == *name) else {
            log.info(&format!(
                "match: the model has no parameter '{name}'; this column of the table is not used"
            ));
            continue;
        };
        if p.fixed && table.species.iter().any(|s| s.1[c] != p.value) {
            return Err(MoptError::config(format!(
                "match: '{name}' is fixed in the settings at another value than in the table"
            )));
        }
    }
    let mut found: Vec<ByObjective> = Vec::new();
    for (species, row) in &table.species {
        // Every species starts from the structures as given, so that the order of the table does
        // not matter.
        let mut model = Model::new(
            settings,
            registry,
            &dir.join(format!("match_{species}")),
            log,
        )?;
        let p: Vec<f64> = free
            .iter()
            .map(|&k| of_table(k).map_or(settings.parameters[k].value, |c| row[c]))
            .collect();
        let at = model
            .evaluate(&p)
            .and_then(|point| Ok((objective.evaluate(&point.quantities)?, point)));
        match at {
            Ok((value, point)) => {
                write_structures(settings, &point, dir, &format!("match_{species}_"))?;
                let gradient: Vec<(String, f64)> = free
                    .iter()
                    .zip(value.gradient.iter())
                    .map(|(&k, g)| (settings.parameters[k].name.clone(), *g))
                    .collect();
                let spread = trust.spread(table, species, row, &gradient);
                let expected = trust.expected(spread, row)?;
                let above = match (expected, trust.largest) {
                    (Some(e), Some(most)) if e > most => {
                        format!("the expected error {e:.4} is above {most}")
                    }
                    (None, Some(_)) => "no expected error is known".to_string(),
                    _ => String::new(),
                };
                let ranked = above.is_empty() || !trust.drop;
                let mut remarks = merged_pairs(settings, &point)
                    .into_iter()
                    .map(|(a, b)| {
                        format!("{a} and {b} have become one structure (no barrier between them)")
                    })
                    .collect::<Vec<_>>();
                if !above.is_empty() {
                    remarks.push(above);
                }
                found.push(ByObjective {
                    species: species.clone(),
                    value: value.value,
                    quantities: point.quantities,
                    spread,
                    expected,
                    ranked,
                    remark: remarks.join("; "),
                });
            }
            Err(e) => {
                log.warn(&format!(
                    "match: no value of the objective for {species}: {e}"
                ));
                let why = e.to_string().replace(['"', '\n'], " ");
                found.push(ByObjective {
                    species: species.clone(),
                    value: f64::INFINITY,
                    quantities: Vec::new(),
                    spread: None,
                    expected: None,
                    ranked: false,
                    remark: why,
                });
            }
        }
    }
    found.sort_by(|a, b| b.ranked.cmp(&a.ranked).then(a.value.total_cmp(&b.value)));
    let mut csv = format!(
        "rank,species,objective,{},spread,expected_error,remark\n",
        names.join(",")
    );
    let mut text = format!("Species by the objective {source} at their parameters:");
    for (i, f) in found.iter().enumerate() {
        let rank = if f.ranked {
            (i + 1).to_string()
        } else {
            String::new()
        };
        let _ = write!(csv, "{rank},{},{:.10e}", f.species, f.value);
        let values = names
            .iter()
            .map(|name| {
                f.quantities
                    .iter()
                    .find(|q| q.name == *name)
                    .map(|q| q.value)
            })
            .chain([f.spread, f.expected]);
        for v in values {
            csv.push(',');
            if let Some(v) = v {
                let _ = write!(csv, "{v:.10}");
            }
        }
        let _ = writeln!(csv, ",\"{}\"", f.remark);
        let _ = write!(
            text,
            "\n  {}. {} ({:.6e}{}){}{}",
            if f.ranked { rank.as_str() } else { "-" },
            f.species,
            f.value,
            f.expected
                .map_or_else(String::new, |e| format!(" +- {e:.2e}")),
            if f.remark.is_empty() { "" } else { ": " },
            f.remark
        );
    }
    log.info(&text);
    write(dir, RANKING_FILE, &csv)?;
    // The columns of the table that this model has: the others had no part in the values.
    let used: Vec<usize> = (0..table.parameters.len())
        .filter(|&k| {
            settings
                .parameters
                .iter()
                .any(|p| p.name == table.parameters[k])
        })
        .collect();
    let columns: Vec<String> = used.iter().map(|&k| table.parameters[k].clone()).collect();
    Ranking {
        heading: settings.heading("match"),
        table: from.to_string(),
        by: source.to_string(),
        objective: true,
        columns: &columns,
        point: None,
        entries: found
            .iter()
            .map(|f| Entry {
                species: f.species.clone(),
                value: f.value,
                error: f.expected,
                ranked: f.ranked,
                remark: f.remark.clone(),
                parameters: table
                    .species
                    .iter()
                    .find(|s| s.0 == f.species)
                    .map_or_else(Vec::new, |s| used.iter().map(|&k| s.1[k]).collect()),
            })
            .collect(),
    }
    .write(&dir.join(REPORT_FILE))?;
    Ok(found
        .into_iter()
        .filter(|f| f.ranked || !f.value.is_finite())
        .map(|f| (f.species, f.value))
        .collect())
}

/// `match`: the species of a table by their distance from a set of parameters, or by the
/// objective of the model with their parameters.
fn matching(
    settings: &Settings,
    registry: &CalculatorRegistry,
    learned: Option<&SpeciesTable>,
    optimized: Option<&[f64]>,
    dir: &Path,
    log: &Logger,
) -> MoptResult<Vec<(String, f64)>> {
    let empty = JsonValue::empty_object();
    let m = settings.matching.as_ref().unwrap_or(&empty);
    // Without a table of its own, that of the stage learn, or that of the domain of the search.
    let given = m.get("table").and_then(JsonValue::as_str).or_else(|| {
        let own = learned.is_some() || dir.join(SPECIES_FILE).is_file();
        settings.domain_table().filter(|_| !own)
    });
    let from = match given {
        Some(name) if name.starts_with(BUILTIN) => {
            format!("built into mopt-rs ({})", &name[BUILTIN.len()..])
        }
        Some(path) => Path::new(path)
            .file_name()
            .map_or_else(|| path.to_string(), |f| f.to_string_lossy().into_owned()),
        None => format!("{SPECIES_FILE} of the stage learn"),
    };
    let table = match (given, learned) {
        (Some(name), _) => SpeciesTable::named(name, &settings.base)?,
        (None, Some(t)) => t.clone(),
        (None, None) => {
            let own = dir.join(SPECIES_FILE);
            if !own.is_file() {
                return Err(MoptError::config(format!(
                    "the stage match needs match.table (a CSV file of the species), or {} of \
                     the stage learn in the output directory",
                    SPECIES_FILE
                )));
            }
            SpeciesTable::read(&own)?
        }
    };
    match m.get("by").map(|v| v.as_str().unwrap_or("")) {
        None => {}
        Some(by) if by.eq_ignore_ascii_case("distance") => {}
        Some(by) if by.eq_ignore_ascii_case("objective") => {
            let beside = m
                .get("table")
                .and_then(JsonValue::as_str)
                .map_or_else(|| dir.join(SPECIES_FILE), |path| settings.base.join(path));
            let trust = Trust::read(m, &settings.base, &beside, &table)?;
            return by_objective(settings, registry, &table, &trust, &from, dir, log);
        }
        Some(_) => {
            return Err(MoptError::config(
                "match.by is \"distance\" or \"objective\"",
            ))
        }
    }
    // The distance from a result of the stage optimize is over the parameters of the model; the
    // other columns of the table say nothing about it. A point given by name has them all.
    let table = if m.get("point").is_some() {
        table
    } else {
        let kept: Vec<usize> = (0..table.parameters.len())
            .filter(|&c| {
                settings
                    .parameters
                    .iter()
                    .any(|p| p.name == table.parameters[c])
            })
            .collect();
        if kept.is_empty() || kept.len() == table.parameters.len() {
            table
        } else {
            let left: Vec<&str> = (0..table.parameters.len())
                .filter(|c| !kept.contains(c))
                .map(|c| table.parameters[c].as_str())
                .collect();
            log.info(&format!(
                "match: columns of the table that are no parameters of the model are not used: {}",
                left.join(", ")
            ));
            SpeciesTable::new(
                kept.iter().map(|&c| table.parameters[c].clone()).collect(),
                table
                    .species
                    .iter()
                    .map(|(name, row)| (name.clone(), kept.iter().map(|&c| row[c]).collect()))
                    .collect(),
            )?
        }
    };
    // The point: given by name, read from a file of the stage optimize, or its result.
    let mut point: Vec<Option<f64>> = vec![None; table.parameters.len()];
    let mut set = |name: &str, value: f64| {
        if let Some(k) = table.parameters.iter().position(|p| p == name) {
            point[k] = Some(value);
        }
    };
    if let Some(map) = m.get("point").and_then(JsonValue::as_object) {
        for (name, v) in map {
            set(name, number(v, &format!("match.point.{name}"))?);
        }
    } else if let Some(values) = optimized {
        for (p, v) in settings.parameters.iter().zip(values) {
            set(&p.name, *v);
        }
    } else {
        let file = m
            .get("point_file")
            .and_then(JsonValue::as_str)
            .map_or_else(|| dir.join(PARAMETERS_FILE), |f| settings.base.join(f));
        let text = std::fs::read_to_string(&file).map_err(|e| {
            MoptError::config(format!(
                "the stage match needs match.point (values by name), match.point_file, or {} \
                 of the stage optimize: cannot read {}: {e}",
                PARAMETERS_FILE,
                file.display()
            ))
        })?;
        for line in text.lines().skip(1) {
            let mut fields = line.split(',');
            if let (Some(name), Some(Ok(value))) =
                (fields.next(), fields.next().map(str::parse::<f64>))
            {
                set(name.trim(), value);
            }
        }
    }
    let point: Vec<f64> = point
        .iter()
        .zip(&table.parameters)
        .map(|(v, name)| {
            v.ok_or_else(|| {
                MoptError::config(format!(
                    "match: the point has no value of the parameter '{name}' of the table"
                ))
            })
        })
        .collect::<MoptResult<_>>()?;
    let distance = Distance::parse(
        m.get("distance")
            .and_then(JsonValue::as_str)
            .unwrap_or("euclidean"),
        m.get("rows").and_then(JsonValue::as_usize),
        m.get("permute_rows")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
    )?;
    let scaling = Scaling::parse(
        m.get("scaling")
            .and_then(JsonValue::as_str)
            .unwrap_or("range"),
    )?;
    let weights = match m.get("weights").and_then(JsonValue::as_object) {
        Some(map) => {
            let mut w = vec![1.0; table.parameters.len()];
            for (name, v) in map {
                let k = table
                    .parameters
                    .iter()
                    .position(|p| p == name)
                    .ok_or_else(|| {
                        MoptError::config(format!("match.weights: no parameter '{name}'"))
                    })?;
                w[k] = number(v, &format!("match.weights.{name}"))?;
            }
            Some(w)
        }
        None => None,
    };
    let ranked = table.rank(&point, distance, scaling, weights.as_deref())?;
    let mut csv = String::from("rank,species,distance");
    for p in &table.parameters {
        let _ = write!(csv, ",scaled difference in {p}");
    }
    csv.push('\n');
    let mut text = format!(
        "Species by their {} distance (scaling {}) from the parameters:",
        distance.name(),
        m.get("scaling")
            .and_then(JsonValue::as_str)
            .unwrap_or("range")
    );
    for (i, r) in ranked.iter().enumerate() {
        let _ = write!(csv, "{},{},{:.10e}", i + 1, r.species, r.distance);
        for d in &r.differences {
            let _ = write!(csv, ",{d:.6e}");
        }
        csv.push('\n');
        let _ = write!(text, "\n  {}. {} ({:.6})", i + 1, r.species, r.distance);
    }
    log.info(&text);
    write(dir, RANKING_FILE, &csv)?;
    Ranking {
        heading: settings.heading("match"),
        table: from,
        by: format!("{} distance", distance.name()),
        objective: false,
        columns: &table.parameters,
        point: Some(point),
        entries: ranked
            .iter()
            .map(|r| Entry {
                species: r.species.clone(),
                value: r.distance,
                error: None,
                ranked: true,
                remark: String::new(),
                parameters: table
                    .species
                    .iter()
                    .find(|s| s.0 == r.species)
                    .map_or_else(Vec::new, |s| s.1.clone()),
            })
            .collect(),
    }
    .write(&dir.join(REPORT_FILE))?;
    Ok(ranked
        .into_iter()
        .map(|r| (r.species, r.distance))
        .collect())
}

/// Run `run_biasopt` with the calculators of `registry`.
pub fn run_with(
    config: &BiasoptConfig,
    console: Option<Level>,
    registry: &CalculatorRegistry,
) -> MoptResult<BiasoptRun> {
    let settings = Settings::read(&config.settings)?;
    let dir = config.output.clone();
    std::fs::create_dir_all(&dir)?;
    let log = match console {
        Some(level) => Logger::console(level),
        None => Logger::silent(),
    };
    log.add_file(dir.join("mopt.log"), Level::Debug)?;
    log.info(&format!(
        "run_biasopt: {} parameters ({} free), {} stationary points, {} places in the bias \
         options",
        settings.parameters.len(),
        settings.free().len(),
        settings.structures.len(),
        settings.slots.len()
    ));
    if let Some(warning) = settings.rcmc_warning() {
        log.warn(&warning);
    }
    let mut run = BiasoptRun {
        directory: dir.clone(),
        ..BiasoptRun::default()
    };
    let wants = |stage: Stage, present: bool| {
        config.stage == stage || (config.stage == Stage::All && present)
    };
    if config.stage == Stage::Evaluate {
        let mut model = Model::new(&settings, registry, &dir, &log)?;
        let begin: Vec<f64> = settings
            .free()
            .iter()
            .map(|&k| settings.parameters[k].value)
            .collect();
        let point = model.evaluate(&begin)?;
        write(&dir, QUANTITIES_FILE, &quantities_csv(&settings, &point))?;
        write_structures(&settings, &point, &dir, "optimized_")?;
        run.quantities = point
            .quantities
            .iter()
            .map(|q| (q.name.clone(), q.value))
            .collect();
        let mut text = String::from("Quantities of the model at the parameters as given:");
        for q in &point.quantities {
            let _ = write!(text, "\n  {} = {:.10}", q.name, q.value);
        }
        log.info(&text);
    }
    if wants(
        Stage::Learn,
        !settings.training.is_empty() || settings.model_ligand.is_some(),
    ) {
        run.species = Some(match &settings.model_ligand {
            Some(section) => super::biasopt_ligand::learn(
                section,
                &settings.base,
                &settings.common,
                registry,
                &dir,
                &log,
            )?,
            None if settings.training.is_empty() => {
                return Err(MoptError::config(
                    "the stage learn needs \"training\" or \"model_ligand\"",
                ))
            }
            None => learn(&settings, registry, &dir, &log)?,
        });
    }
    let mut optimized = None;
    if wants(Stage::Optimize, settings.objective.is_some()) {
        let out = optimize(&settings, registry, &dir, &log)?;
        run.parameters = settings
            .parameters
            .iter()
            .zip(&out.values)
            .map(|(p, v)| (p.name.clone(), *v))
            .collect();
        run.objective = Some(out.objective);
        run.converged = Some(out.converged);
        if let Some(point) = &out.point {
            run.quantities = point
                .quantities
                .iter()
                .map(|q| (q.name.clone(), q.value))
                .collect();
        }
        optimized = Some(out.values);
    }
    // A search within the species of a table ends with the ones nearest to its result, also
    // without a section match.
    let nearest = optimized.is_some() && settings.domain_table().is_some();
    if nearest || wants(Stage::Match, settings.matching.is_some()) {
        run.ranking = matching(
            &settings,
            registry,
            run.species.as_ref(),
            optimized.as_deref(),
            &dir,
            &log,
        )?;
    }
    log.info(&format!("run_biasopt is finished: {}", dir.display()));
    log.flush();
    Ok(run)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn settings(text: &str) -> MoptResult<Settings> {
        Settings::from_json(&JsonValue::parse(text).unwrap(), PathBuf::from("."))
    }

    #[test]
    fn placeholders_tie_parameters_to_places() {
        let s = settings(
            r#"{"structures": {"a": "a.xyz"},
                "bias": ["-kp", "{k}", "{r0}", "1,2", "-kp", "{2*k}", "1.5", "3,4",
                         "-wp", "1.0", "1", "2", "0.5,{b},1.5,{1.5*b}"],
                "parameters": {"k": {"value": 0.1, "lower": 0, "upper": 1}, "r0": 1.2,
                               "b": {"value": 1.0, "fixed": true}}}"#,
        )
        .unwrap();
        // The two -kp groups are one option; the parameters are in the order of their names.
        assert_eq!(s.bias.len(), 2);
        assert_eq!(s.bias[0].0, "-kp");
        assert_eq!(s.bias[0].1.len(), 6);
        let names: Vec<&str> = s.parameters.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["b", "k", "r0"]);
        assert_eq!(s.free(), [1, 2]);
        let of = |parameter: usize| -> Vec<(usize, usize, f64)> {
            s.slots
                .iter()
                .filter(|x| x.parameter == parameter)
                .map(|x| (x.argument, x.field, x.factor))
                .collect()
        };
        assert_eq!(of(1), [(0, 0, 1.0), (3, 0, 2.0)]);
        assert_eq!(of(2), [(1, 0, 1.0)]);
        assert_eq!(of(0), [(3, 1, 1.0), (3, 3, 1.5)]);
        assert!(s.quantity_names().contains(&"E0_a".to_string()));
    }

    #[test]
    fn bad_settings_are_refused_with_the_reason() {
        let no_parameter = settings(r#"{"bias": ["-kp", "{k}", "1.2", "1,2"]}"#);
        assert!(no_parameter.unwrap_err().to_string().contains("{k}"));
        let outside = settings(r#"{"parameters": {"k": {"value": 2, "lower": 0, "upper": 1}}}"#);
        assert!(outside.unwrap_err().to_string().contains("inside"));
        assert!(settings(r#"{"bias": ["-nosuch", "1"]}"#).is_err());
        assert!(settings(r#"{"objektive": "1"}"#).is_err());
        assert!(settings(r#"{"parameters": {"2k": 1.0}}"#).is_err());
        // A measure or a parameter named like a function or a constant of the grammar is
        // refused by every stage (2.4.0 refused it only where an objective was parsed).
        let measure = settings(
            r#"{"structures": {"a": "a.xyz"},
                "measures": {"bla": {"structure": "a", "expression": "dist(1,2)"}}}"#,
        );
        assert!(measure.unwrap_err().to_string().contains("'bla'"));
        assert!(settings(r#"{"parameters": {"deg": 1.0}}"#).is_err());
        assert!(settings(
            r#"{"structures": {"a": "a.xyz"},
                "measures": {"alternation": {"structure": "a", "expression": "ring_bla([1-6])"}}}"#,
        )
        .is_ok());
        assert!(placeholder("{k*l}").unwrap().is_err());
        assert!(placeholder("1.5").is_none());
        assert_eq!(
            placeholder("{k*0.5}").unwrap().unwrap(),
            ("k".to_string(), 0.5)
        );
    }
}
