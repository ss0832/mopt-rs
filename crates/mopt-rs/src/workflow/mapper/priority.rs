//! Which node of the network is explored next (extension point): an [`ExplorationPriority`]
//! chooses among the minima that still have tasks. Every rule of the existing
//! [`crate::workflow::explore::PriorityRegistry`] (Boltzmann, tabu, water filling, ...) is one
//! through [`SamplingAdapter`], which passes the energies and visit counts of the candidates;
//! the kinetic rules of `kinetics_beyond_tst.md` (section 3.11) will be further
//! implementations that read the network. Rules are registered by name in an
//! [`ExplorationPriorityRegistry`].
//!
//! Built in: `boltzmann` (the default: `P_i` proportional to `exp(-(E_i - E_min) / k_B T)` at
//! the temperature of the run, MultiOptPy's `temperature_K`), `tabu` (the same with a visit
//! penalty), the other names of the existing registry, and `kinetics` ([`KineticPriority`]:
//! the minimum with the highest kinetic score, by default the population at the time of
//! interest as MultiOptPy's `--use_rcmc`, with a solver of [`crate::kinetics`]). The name
//! `rcmc` is refused with a pointer to `kinetics`, in which RCMC is one of the solvers.
//!
//! MultiOptPy: `Wrapper/mapper.py:ExplorationQueue`, `BoltzmannQueue` and
//!  `Utils/rcmc.py:RCMCQueue`.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::sync::Arc;

use super::network::{Level, Network};
use crate::core_infra::rng::Rng;
use crate::domain::Quantity;
use crate::error::{MoptError, MoptResult};
use crate::kinetics::conditions::{Clamp, EnergyKind};
use crate::kinetics::contract::TimeRule;
use crate::kinetics::egme::{Bath, CollisionModel};
use crate::kinetics::observe::{scores_observed, Score};
use crate::kinetics::{initial_populations, prepare, KineticsParts, KineticsSettings};
use crate::workflow::explore::{
    Boltzmann, EqRecord, PenalizedBoltzmann, PriorityRegistry, SamplingPriority,
};
use crate::workflow::kinetics::kinetic_network;

/// A node that can be explored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// The node.
    pub node: usize,
    /// Its energy (Hartree; the free energy where the node has one).
    pub energy: f64,
    /// Jobs started from it so far.
    pub visits: usize,
    /// Tasks it has left.
    pub untried: usize,
}

/// The choice of the node to explore next.
pub trait ExplorationPriority: Send {
    /// Its name in the registry.
    fn name(&self) -> &str;

    /// The candidate (index into `candidates`, which is never empty) to explore in job
    /// `job`, or `None` to end the search. A rule that scores candidates returns the one with
    /// the highest score.
    fn select(
        &mut self,
        network: &Network,
        candidates: &[Candidate],
        job: usize,
        rng: &mut Rng,
    ) -> MoptResult<Option<usize>>;

    /// Candidate weights or scores in their original order for the last choice.
    fn last_scores(&self) -> &[f64] {
        &[]
    }

    /// CSV of the last RCMC contraction used for a queue decision.
    fn contraction(&self) -> Option<&str> {
        None
    }

    /// Why the last [`Self::select`] chose what it chose, for the log (`None`: it does not
    /// say).
    fn reason(&self) -> Option<String> {
        None
    }

    /// The populations of the states that the last [`Self::select`] computed (`None`: a rule
    /// without kinetics, or a network without a transition state yet).
    fn populations(&self) -> Option<&PriorityPopulations> {
        None
    }

    /// The exploration ended with `network`: what [`Self::populations`] and
    /// [`Self::contraction`] give is to be of it, not of the network of the last choice. `rng` is
    /// a generator of its own, so that no later choice changes. Nothing by default.
    fn finish(&mut self, network: &Network, rng: &mut Rng) -> MoptResult<()> {
        let _ = (network, rng);
        Ok(())
    }
}

/// The populations of the kinetics of a choice of the kinetic priority: those of every state
/// at the time of interest, from the start of the priority, on the network as it stood.
#[derive(Debug, Clone, PartialEq)]
pub struct PriorityPopulations {
    /// The solver that gave them (`rcmc`, `propagate`, ...).
    pub solver: String,
    /// The score of the choice (`population`, `residence`, ...).
    pub score: String,
    /// The time of interest (s).
    pub time: f64,
    /// The temperature (K).
    pub temperature: f64,
    /// The job the choice was for.
    pub job: usize,
    /// No choice: the populations at the end of the exploration ([`ExplorationPriority::finish`]).
    pub at_end: bool,
    /// The jobs of the network the kinetics was of.
    pub finished_jobs: usize,
    /// Every state: its node, label, and population.
    pub states: Vec<(usize, String, f64)>,
}

/// What a scoring of the network records besides the scores.
struct Capture {
    job: usize,
    at_end: bool,
    contraction: Option<String>,
    populations: Option<PriorityPopulations>,
}

/// A rule of [`crate::workflow::explore`] as a priority of the mapper.
pub struct SamplingAdapter {
    rule: Box<dyn SamplingPriority>,
    weights: Vec<f64>,
}

impl SamplingAdapter {
    /// Choose with `rule`.
    pub fn new(rule: Box<dyn SamplingPriority>) -> Self {
        Self {
            rule,
            weights: Vec::new(),
        }
    }
}

impl ExplorationPriority for SamplingAdapter {
    fn name(&self) -> &str {
        self.rule.name()
    }

    fn select(
        &mut self,
        _network: &Network,
        candidates: &[Candidate],
        job: usize,
        rng: &mut Rng,
    ) -> MoptResult<Option<usize>> {
        let pool: Vec<EqRecord> = candidates
            .iter()
            .map(|c| EqRecord {
                energy: Quantity::new(c.energy),
                visits: c.visits,
            })
            .collect();
        self.rule.on_trial(job);
        let (pick, weights) = self.rule.select_with_weights(&pool, rng);
        self.weights = weights;
        Ok(pick)
    }

    fn last_scores(&self) -> &[f64] {
        &self.weights
    }
}

/// What a priority is made with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrioritySettings {
    /// Temperature (K) of the Boltzmann weights.
    pub temperature: f64,
}

/// Makes a priority.
pub type ExplorationPriorityFactory =
    Arc<dyn Fn(&PrioritySettings) -> MoptResult<Box<dyn ExplorationPriority>> + Send + Sync>;

/// Makes a priority that takes settings of its own (`KEY=VALUE`, e.g. the `kinetics_*` keys
/// of the mapper without the prefix).
pub type ExplorationPriorityOptionsFactory = Arc<
    dyn Fn(&PrioritySettings, &BTreeMap<String, String>) -> MoptResult<Box<dyn ExplorationPriority>>
        + Send
        + Sync,
>;

/// Makes the priority of a whole name that starts with a prefix (`python:MODULE:CLASS`).
pub type ExplorationPriorityPrefixFactory = Arc<
    dyn Fn(
            &str,
            &PrioritySettings,
            &BTreeMap<String, String>,
        ) -> MoptResult<Box<dyn ExplorationPriority>>
        + Send
        + Sync,
>;

enum Factory {
    Plain(ExplorationPriorityFactory),
    WithOptions(ExplorationPriorityOptionsFactory),
}

/// Priorities by name.
pub struct ExplorationPriorityRegistry {
    entries: Vec<(String, Factory)>,
    prefixes: Vec<(String, ExplorationPriorityPrefixFactory)>,
}

/// The message of the name `rcmc`.
pub const RCMC_RENAMED: &str = "the priority of the mapper from the kinetics is priority=kinetics \
     (MultiOptPy's --use_rcmc selects it with the solver rcmc), with the solver chosen by \
     kinetics_solver: propagate (the default of priority=kinetics), rcmc (the published RCMC), \
     legacy_rcmc (MultiOptPy's numbers), expm";

/// The kinetic priority (`priority=kinetics`): the minimum with the highest kinetic score in
/// the network as it stands, from the rate constants and solver of its settings. A network
/// without a transition state yet gives no kinetics; the lowest minimum is chosen then, as in
/// MultiOptPy.
pub struct KineticPriority {
    settings: KineticsSettings,
    score: Score,
    time: f64,
    start: Option<usize>,
    parts: KineticsParts,
    /// The combinations of conditions the jobs take in turn ([`KineticChoice::rotation`]; one
    /// without lists).
    rotation: Vec<KineticChoice>,

    /// Why the last choice was made ([`ExplorationPriority::reason`]).
    last: Option<String>,
    last_scores: Vec<f64>,
    contraction: Option<String>,
    populations: Option<PriorityPopulations>,
}

/// The minima named with their scores in the reason of a kinetic choice.
const NAMED_SCORES: usize = 3;

/// The keys of the kinetic priority (without the prefix `kinetics_`).
pub const KINETIC_KEYS: &[&str] = &[
    "score",
    "solver",
    "time",
    "temperature",
    "start",
    "energy",
    "clamp",
    "time_rule",
    "tolerance",
    "rate_theory",
    "corrections",
    "kappa",
    "pressure",
    "concentration",
    "model",
    "egme_grain",
    "egme_above",
    "collision_model",
    "energy_transfer",
    "collision_frequency",
    "bath",
    "lennard_jones",
    "cooling_rate",
    "hot_threshold",
];

/// The kinetic models the mapper takes (`kinetics_model`): `canonical`, the default (thermal
/// minima, the rate constants of the rate theory); `egme`, the energy-grained master equation
/// with collisions with a bath gas at the pressure of the run (fall-off; its collisions named by
/// `kinetics_collision_model`, `kinetics_energy_transfer`, and `kinetics_collision_frequency`
/// or `kinetics_bath` with `kinetics_lennard_jones`); `two_grain`, a hot grain of every
/// intermediate formed with more energy than its exits need, cooled at `kinetics_cooling_rate`.
/// The solvers (RCMC among them) run on the grains; the populations and scores are those of
/// the nodes.
pub const MAPPER_MODELS: [&str; 3] = ["canonical", "egme", "two_grain"];

/// The rate theory of the kinetics of the mapper when `kinetics_rate_theory` names none
/// (2.4.0; `eyring` with electronic energies before): free energies from the wavenumbers that the
/// nodes keep, the electronic energy where a node has none ([`crate::kinetics::rate::AutoEnergy`]).
pub const DEFAULT_RATE_THEORY: &str = "auto";

/// The kinetics that the `kinetics_*` settings choose: the settings of the rate constants and
/// the solver, the score, the time of interest, and the start (shared by `priority=kinetics`
/// and the kinetics at the end of a run, `kinetics=on`).
#[derive(Debug, Clone)]
pub struct KineticChoice {
    /// The rate theory, corrections, conditions, and solver.
    pub settings: KineticsSettings,
    /// The score of a minimum.
    pub score: Score,
    /// The time of interest (s).
    pub time: f64,
    /// The node the population starts in (`None`: the node of the first input).
    pub start: Option<usize>,
}

/// The `kinetics_*` settings that may be lists, rotated over the jobs of a run
/// ([`KineticChoice::rotation`]).
pub const ROTATED_KEYS: [&str; 4] = ["temperature", "time", "rate_theory", "score"];

/// The values of a setting given as a list: a JSON array (`[200, 300, 400]`, as the settings
/// file gives it) or values separated by `;` (`200;300;400`, as `-map_opt` may); `None` for one
/// value.
pub fn listed(v: &str) -> Option<Vec<String>> {
    let t = v.trim();
    if let Some(inner) = t.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        return Some(
            inner
                .split(',')
                .map(|x| x.trim().trim_matches('"').to_string())
                .filter(|x| !x.is_empty())
                .collect(),
        );
    }
    t.contains(';').then(|| {
        t.split(';')
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect()
    })
}

impl KineticChoice {
    /// The combinations of conditions that the jobs of a run take in turn: where
    /// [`ROTATED_KEYS`] are lists of `n` values (a list of one value goes with every
    /// combination), job `k` takes combination `k mod n`. Lists of other lengths, empty lists,
    /// and lists of other settings are refused.
    pub fn rotation(temperature: f64, options: &BTreeMap<String, String>) -> MoptResult<Vec<Self>> {
        let mut lists: Vec<(&str, Vec<String>)> = Vec::new();
        for (key, v) in options {
            if let Some(items) = listed(v) {
                if !ROTATED_KEYS.contains(&key.as_str()) {
                    return Err(MoptError::parse(format!(
                        "kinetics_{key} takes one value; the settings that may be lists (rotated \
                         over the jobs) are kinetics_{}",
                        ROTATED_KEYS.join(", kinetics_")
                    )));
                }
                if items.is_empty() {
                    return Err(MoptError::parse(format!("kinetics_{key}: an empty list")));
                }
                lists.push((key.as_str(), items));
            }
        }
        let n = lists.iter().map(|(_, l)| l.len()).max().unwrap_or(1);
        if let Some((key, l)) = lists.iter().find(|(_, l)| l.len() != 1 && l.len() != n) {
            return Err(MoptError::parse(format!(
                "kinetics_{key} has {} values and another list {n}: every list of the rotated \
                 conditions has one value or the same number",
                l.len()
            )));
        }
        (0..n)
            .map(|k| {
                let mut o = options.clone();
                for (key, l) in &lists {
                    o.insert(
                        (*key).to_string(),
                        l[if l.len() == 1 { 0 } else { k }].clone(),
                    );
                }
                Self::new(temperature, &o)
            })
            .collect()
    }

    /// From the temperature of the run and the `kinetics_*` options (without the prefix);
    /// unknown keys and names are refused. A list of [`ROTATED_KEYS`] gives its first value
    /// here (the kinetics at the end of a run; the priority rotates them,
    /// [`Self::rotation`]).
    pub fn new(temperature: f64, options: &BTreeMap<String, String>) -> MoptResult<Self> {
        let first: BTreeMap<String, String> = options
            .iter()
            .map(|(k, v)| {
                let one = match listed(v) {
                    Some(items) if ROTATED_KEYS.contains(&k.as_str()) => {
                        items.into_iter().next().unwrap_or_default()
                    }
                    _ => v.clone(),
                };
                (k.clone(), one)
            })
            .collect();
        let options = &first;
        let mut settings = KineticsSettings::default();
        settings.conditions.temperature = temperature;
        settings.rate_theory = DEFAULT_RATE_THEORY.to_string();
        let mut score = Score::Population;
        let mut time = 1.0;
        let mut start = None;
        let number = |key: &str, v: &str| -> MoptResult<f64> {
            v.trim().parse::<f64>().map_err(|_| {
                MoptError::parse(format!("kinetics_{key} must be a number, not '{v}'"))
            })
        };
        for (key, v) in options {
            match key.as_str() {
                "score" => score = Score::parse(v)?,
                "solver" => settings.solver = v.trim().to_ascii_lowercase(),
                "time" => time = number(key, v)?,
                "temperature" => settings.conditions.temperature = number(key, v)?,
                "pressure" => settings.conditions.pressure = number(key, v)?,
                "concentration" => settings.conditions.concentration = Some(number(key, v)?),
                "start" => {
                    start = Some(v.trim().trim_start_matches("EQ").parse().map_err(|_| {
                        MoptError::parse(format!("kinetics_start is a node number, not '{v}'"))
                    })?)
                }
                "energy" => settings.conditions.energy = EnergyKind::parse(v)?,
                "clamp" => settings.conditions.clamp = Clamp::parse(v)?,
                "time_rule" => settings.solver_settings.time_rule = TimeRule::parse(v)?,
                "tolerance" => settings.solver_settings.tolerance = number(key, v)?,
                "rate_theory" => settings.rate_theory = v.trim().to_ascii_lowercase(),
                "corrections" => {
                    settings.corrections = v
                        .split(',')
                        .map(|c| c.trim().to_ascii_lowercase())
                        .filter(|c| !c.is_empty() && c != "none")
                        .collect()
                }
                "kappa" => {
                    settings.rate.kappa = Some(number(key, v)?);
                    if !settings.corrections.iter().any(|c| c == "kappa") {
                        settings.corrections.push("kappa".to_string());
                    }
                }
                "model" => settings.model = v.trim().to_ascii_lowercase(),
                "egme_grain" => settings.model_settings.egme.grain = number(key, v)?,
                "egme_above" => settings.model_settings.egme.above_kt = number(key, v)?,
                "collision_model" | "energy_transfer" => {}
                "collision_frequency" => {
                    settings.model_settings.egme.frequency = Some(number(key, v)?)
                }
                "bath" => settings.model_settings.egme.bath = Some(Bath::parse(v)?),
                "lennard_jones" => {
                    let pair: Vec<f64> = v
                        .split(':')
                        .map(|x| x.trim().parse::<f64>())
                        .collect::<Result<_, _>>()
                        .unwrap_or_default();
                    settings.model_settings.egme.lennard_jones = match pair[..] {
                        [s, e] if s > 0.0 && e > 0.0 => Some((s, e)),
                        _ => {
                            return Err(MoptError::parse(format!(
                                "kinetics_lennard_jones is SIGMA:EPS (Angstrom, K; positive), \
                                 not '{v}'"
                            )))
                        }
                    }
                }
                "cooling_rate" => settings.model_settings.hot.cooling = Some(number(key, v)?),
                "hot_threshold" => settings.model_settings.hot.threshold = number(key, v)?,
                other => {
                    return Err(MoptError::parse(format!(
                        "unknown setting kinetics_{other} of the kinetics of the mapper \
                         (kinetics_{})",
                        KINETIC_KEYS.join(", kinetics_")
                    )))
                }
            }
        }
        if !(time > 0.0 && time.is_finite()) {
            return Err(MoptError::parse(format!(
                "kinetics_time must be positive (got {time})"
            )));
        }
        settings.conditions.check()?;
        model_checks(&mut settings, options)?;
        let parts = KineticsParts::default();
        // Unknown names are refused before the run starts.
        parts
            .solvers
            .create(&settings.solver, &settings.solver_settings)?;
        parts
            .theories
            .create(&settings.rate_theory, &settings.rate)?;
        for c in &settings.corrections {
            parts.corrections.create(c, &settings.rate)?;
        }
        Ok(Self {
            settings,
            score,
            time,
            start,
        })
    }
}

/// The model of `settings` against [`MAPPER_MODELS`], and what it needs, before the run
/// starts: `egme` its collisions (the collision model, `exponential_down` by default with
/// `kinetics_energy_transfer`, or `strong`; their frequency, given or from the bath gas and the
/// Lennard-Jones constants of the molecules), `two_grain` its cooling rate. The settings of a
/// model that is not chosen are refused, so that none is taken for a part of the run.
fn model_checks(
    settings: &mut KineticsSettings,
    options: &BTreeMap<String, String>,
) -> MoptResult<()> {
    let model = settings.model.clone();
    if !MAPPER_MODELS.contains(&model.as_str()) {
        return Err(MoptError::parse(format!(
            "kinetics_model={model}: the mapper takes {} (canonical, the default)",
            MAPPER_MODELS.join(", ")
        )));
    }
    if model != "canonical" && settings.solver == "legacy_rcmc" {
        return Err(MoptError::parse(format!(
            "kinetics_solver=legacy_rcmc gives MultiOptPy's numbers of the canonical model; with \
             kinetics_model={model} use rcmc (the contraction of the grains), propagate, or expm"
        )));
    }
    let given = |keys: &[&str]| -> Option<String> {
        keys.iter()
            .find(|k| options.contains_key(**k))
            .map(|k| format!("kinetics_{k}"))
    };
    let egme_keys = [
        "egme_grain",
        "egme_above",
        "collision_model",
        "energy_transfer",
        "collision_frequency",
        "bath",
        "lennard_jones",
    ];
    let hot_keys = ["cooling_rate", "hot_threshold"];
    if model != "egme" {
        if let Some(k) = given(&egme_keys) {
            return Err(MoptError::parse(format!(
                "{k} is a setting of kinetics_model=egme (the model is {model})"
            )));
        }
    }
    if model != "two_grain" {
        if let Some(k) = given(&hot_keys) {
            return Err(MoptError::parse(format!(
                "{k} is a setting of kinetics_model=two_grain (the model is {model})"
            )));
        }
    }
    let positive = |name: &str, x: f64| -> MoptResult<()> {
        if x > 0.0 && x.is_finite() {
            Ok(())
        } else {
            Err(MoptError::parse(format!(
                "kinetics_{name} must be positive (got {x})"
            )))
        }
    };
    match model.as_str() {
        "egme" => {
            let e = &mut settings.model_settings.egme;
            positive("egme_grain", e.grain)?;
            positive("egme_above", e.above_kt)?;
            let name = options
                .get("collision_model")
                .map_or("exponential_down", |v| v.trim());
            let alpha = match options.get("energy_transfer") {
                Some(v) => Some(v.trim().parse::<f64>().map_err(|_| {
                    MoptError::parse(format!(
                        "kinetics_energy_transfer must be a number (cm^-1), not '{v}'"
                    ))
                })?),
                None => None,
            };
            let exponential = matches!(
                name.to_ascii_lowercase().as_str(),
                "exponential_down" | "exp_down"
            );
            if exponential && alpha.is_none() {
                return Err(MoptError::parse(
                    "kinetics_model=egme: the collision model exponential_down needs the mean \
                     energy transferred downwards, kinetics_energy_transfer (cm^-1, e.g. 200 for \
                     N2 or Ar); kinetics_collision_model=strong needs none",
                ));
            }
            e.collision = Some(CollisionModel::parse(name, alpha)?);
            if let Some(f) = e.frequency {
                positive("collision_frequency", f)?;
                if e.bath.is_some() || e.lennard_jones.is_some() {
                    return Err(MoptError::parse(
                        "kinetics_collision_frequency gives the collisions; kinetics_bath and \
                         kinetics_lennard_jones compute them: name one or the other",
                    ));
                }
            } else if e.bath.is_none() || e.lennard_jones.is_none() {
                return Err(MoptError::parse(
                    "kinetics_model=egme needs the frequency of the collisions: \
                     kinetics_collision_frequency (1/s), or the bath gas kinetics_bath=SIGMA:EPS:MASS \
                     (Angstrom, K, amu; e.g. 3.62:97.5:28.0 for N2) with the Lennard-Jones constants \
                     of the molecules kinetics_lennard_jones=SIGMA:EPS (Angstrom, K), at the \
                     pressure of the run (pressure_Pa or kinetics_pressure)",
                ));
            }
        }
        "two_grain" => {
            match settings.model_settings.hot.cooling {
                Some(c) => positive("cooling_rate", c)?,
                None => {
                    return Err(MoptError::parse(
                        "kinetics_model=two_grain needs the cooling rate of a hot intermediate, \
                         kinetics_cooling_rate (1/s; of the order of 1e11 to 1e12 in solution)",
                    ))
                }
            }
            positive("hot_threshold", settings.model_settings.hot.threshold)?;
        }
        _ => {}
    }
    Ok(())
}

impl KineticPriority {
    /// From the settings of the run and the `kinetics_*` options (without the prefix).
    pub fn new(s: &PrioritySettings, options: &BTreeMap<String, String>) -> MoptResult<Self> {
        let rotation = KineticChoice::rotation(s.temperature, options)?;
        let choice = KineticChoice::new(s.temperature, options)?;
        Ok(Self {
            settings: choice.settings,
            score: choice.score,
            time: choice.time,
            start: choice.start,
            parts: KineticsParts::default(),
            rotation,
            last: None,
            last_scores: Vec::new(),
            contraction: None,
            populations: None,
        })
    }

    /// The scores of the minima of `network` by node number.
    pub fn scores(&self, network: &Network, rng: &mut Rng) -> MoptResult<BTreeMap<usize, f64>> {
        self.score_network(network, rng, None)
    }

    fn score_network(
        &self,
        network: &Network,
        rng: &mut Rng,
        mut snapshot: Option<&mut Capture>,
    ) -> MoptResult<BTreeMap<usize, f64>> {
        let net = kinetic_network(network, Level::Exploration);
        let mut out = BTreeMap::new();
        if net.bottlenecks.is_empty() || net.states.is_empty() {
            return Ok(out);
        }
        let prepared = prepare(&net, &self.settings, &self.parts)?;
        let rates = &prepared.rates;
        let lowest = (0..rates.states.len()).fold(0, |b, i| {
            if rates.state_energies[i] < rates.state_energies[b] {
                i
            } else {
                b
            }
        });
        let given = self
            .start
            .or_else(|| network.inputs.iter().find_map(|i| i.node))
            .and_then(|id| net.index_of(id))
            .and_then(|k| rates.index_of(k));
        let start_id = net.states[rates.states[given.unwrap_or(lowest)]].id;
        // The model may resolve the states into finer ones (the grains of egme and two_grain):
        // the solvers run on those, from the thermal distribution of the start, and their
        // populations and scores are summed back onto the states.
        let evolution = &prepared.evolution;
        let p0 = evolution.expand(&initial_populations(&net, rates, &[(start_id, 1.0)])?);
        let mut settings = self.settings.solver_settings;
        settings.legacy_start_known = given.is_some();
        let mut solver = self
            .parts
            .solvers
            .create(&self.settings.solver, &settings)?;
        let visits: Vec<usize> = rates
            .states
            .iter()
            .map(|&k| network.visits(net.states[k].id))
            .collect();
        let visits: Vec<usize> = match evolution {
            crate::kinetics::solve::Evolution::Resolved(r) => {
                r.owner.iter().map(|&o| visits[o]).collect()
            }
            _ => visits,
        };
        let resolved = matches!(evolution, crate::kinetics::solve::Evolution::Resolved(_));
        // The contraction of RCMC, and the populations at the time of interest (the last
        // output time of every solution the score is observed by) for the report.
        let observing = snapshot.is_some();
        // The superstates of grains have no labels of nodes: they are not written.
        let contracting =
            !resolved && matches!(self.settings.solver.as_str(), "rcmc" | "legacy_rcmc");
        let mut seen: Option<(String, Vec<f64>)> = None;
        let mut capture = |solution: &crate::kinetics::solve::KineticSolution| {
            if let Some(c) = snapshot.as_mut() {
                if contracting {
                    c.contraction = crate::workflow::kinetics::contraction_csv(
                        solution,
                        &rates.labels,
                        self.settings.conditions.temperature,
                        c.job,
                    );
                }
            }
            if let Some(last) = solution.populations.last() {
                seen = Some((solution.solver.clone(), evolution.fold(last)));
            }
        };
        let v = scores_observed(
            solver.as_mut(),
            evolution,
            &p0,
            self.time,
            self.score,
            Some(&visits),
            rng,
            observing.then_some(&mut capture),
        )?;
        let v = evolution.fold(&v);
        for (i, &k) in rates.states.iter().enumerate() {
            out.insert(net.states[k].id, v[i]);
        }
        if let (Some(c), Some((used, p))) = (snapshot, seen) {
            c.populations = Some(PriorityPopulations {
                solver: if used.is_empty() {
                    self.settings.solver.clone()
                } else {
                    used
                },
                score: self.score.name().to_string(),
                time: self.time,
                temperature: self.settings.conditions.temperature,
                job: c.job,
                at_end: c.at_end,
                finished_jobs: network.jobs.len(),
                states: rates
                    .states
                    .iter()
                    .enumerate()
                    .map(|(i, &k)| {
                        (
                            net.states[k].id,
                            rates.labels.get(i).cloned().unwrap_or_default(),
                            p.get(i).copied().unwrap_or(f64::NAN),
                        )
                    })
                    .collect(),
            });
        }
        Ok(out)
    }
}

impl ExplorationPriority for KineticPriority {
    fn name(&self) -> &str {
        "kinetics"
    }

    fn last_scores(&self) -> &[f64] {
        &self.last_scores
    }

    fn reason(&self) -> Option<String> {
        self.last.clone()
    }

    fn contraction(&self) -> Option<&str> {
        self.contraction.as_deref()
    }

    fn populations(&self) -> Option<&PriorityPopulations> {
        self.populations.as_ref()
    }

    fn finish(&mut self, network: &Network, rng: &mut Rng) -> MoptResult<()> {
        let mut capture = Capture {
            job: network.jobs.len(),
            at_end: true,
            contraction: None,
            populations: None,
        };
        self.score_network(network, rng, Some(&mut capture))?;
        self.contraction = capture.contraction;
        self.populations = capture.populations;
        Ok(())
    }

    fn select(
        &mut self,
        network: &Network,
        candidates: &[Candidate],
        job: usize,
        rng: &mut Rng,
    ) -> MoptResult<Option<usize>> {
        // The conditions of this job: combination `job mod n` of the rotated ones.
        let n = self.rotation.len();
        let turn = if n > 1 {
            let k = job % n;
            let c = &self.rotation[k];
            self.settings = c.settings.clone();
            self.score = c.score;
            self.time = c.time;
            Some(format!(
                "conditions {} of {n} ({} K, {:e} s, {}, {}); ",
                k + 1,
                c.settings.conditions.temperature,
                c.time,
                c.settings.rate_theory,
                c.score.name()
            ))
        } else {
            None
        };
        let mut capture = Capture {
            job,
            at_end: false,
            contraction: None,
            populations: None,
        };
        let score = self.score_network(network, rng, Some(&mut capture))?;
        self.contraction = capture.contraction;
        self.populations = capture.populations;
        self.last = Some(if score.is_empty() {
            "kinetics: no transition state yet, the lowest minimum".to_string()
        } else {
            let mut ranked: Vec<(&usize, &f64)> = score.iter().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(a.1).then(a.0.cmp(b.0)));
            let named: Vec<String> = ranked
                .iter()
                .take(NAMED_SCORES)
                .map(|(id, v)| {
                    let label = network
                        .node(**id)
                        .map_or_else(|_| format!("node {id}"), |n| n.label());
                    format!("{label} {v:.3e}")
                })
                .collect();
            format!(
                "kinetics by {} ({:?} after {:e} s): {}",
                self.settings.solver,
                self.score,
                self.time,
                named.join(", ")
            )
        });
        if let (Some(turn), Some(last)) = (turn, self.last.as_mut()) {
            last.insert_str(0, &turn);
        }
        self.last_scores = candidates
            .iter()
            .map(|c| {
                if score.is_empty() {
                    -c.energy
                } else {
                    score.get(&c.node).copied().unwrap_or(0.0)
                }
            })
            .collect();
        // Keep the first maximum, including ties in the lowest-energy fallback.
        Ok((0..self.last_scores.len()).reduce(|best, i| {
            if self.last_scores[i] > self.last_scores[best] {
                i
            } else {
                best
            }
        }))
    }
}

impl ExplorationPriorityRegistry {
    /// `boltzmann` and `tabu` at the temperature of the run, the other rules of
    /// [`PriorityRegistry`] with their own settings, and `kinetics`.
    pub fn builtin() -> Self {
        let mut r = Self {
            entries: Vec::new(),
            prefixes: Vec::new(),
        };
        let sampling = PriorityRegistry::default();
        for name in sampling.names() {
            let key = name.to_string();
            r.register(
                name,
                Arc::new(move |_: &PrioritySettings| {
                    Ok(Box::new(SamplingAdapter::new(
                        PriorityRegistry::default().create(&key)?,
                    )) as Box<dyn ExplorationPriority>)
                }),
            );
        }
        r.register(
            "boltzmann",
            Arc::new(|s: &PrioritySettings| {
                Ok(Box::new(SamplingAdapter::new(Box::new(Boltzmann {
                    temperature: s.temperature,
                }))) as Box<dyn ExplorationPriority>)
            }),
        );
        r.register(
            "tabu",
            Arc::new(|s: &PrioritySettings| {
                Ok(Box::new(SamplingAdapter::new(Box::new(PenalizedBoltzmann {
                    temperature: s.temperature,
                    alpha: 0.5,
                }))) as Box<dyn ExplorationPriority>)
            }),
        );
        r.register_with_options(
            super::goal::RrtPriority::NAME,
            Arc::new(|_: &PrioritySettings, o: &BTreeMap<String, String>| {
                Ok(Box::new(super::goal::RrtPriority::new(
                    super::goal::RrtSettings::parse(o)?,
                )) as Box<dyn ExplorationPriority>)
            }),
        );
        r.register_with_options(
            super::pareto::ParetoPriority::NAME,
            Arc::new(|_: &PrioritySettings, o: &BTreeMap<String, String>| {
                Ok(Box::new(super::pareto::ParetoPriority::new(o)?)
                    as Box<dyn ExplorationPriority>)
            }),
        );
        r.register_with_options(
            "kinetics",
            Arc::new(|s: &PrioritySettings, o: &BTreeMap<String, String>| {
                Ok(Box::new(KineticPriority::new(s, o)?) as Box<dyn ExplorationPriority>)
            }),
        );
        r
    }

    /// Register (or replace) a priority.
    pub fn register(&mut self, name: &str, factory: ExplorationPriorityFactory) {
        let key = name.to_ascii_lowercase();
        self.entries.retain(|(k, _)| *k != key);
        self.entries.push((key, Factory::Plain(factory)));
    }

    /// Register (or replace) a priority that takes settings of its own.
    pub fn register_with_options(
        &mut self,
        name: &str,
        factory: ExplorationPriorityOptionsFactory,
    ) {
        let key = name.to_ascii_lowercase();
        self.entries.retain(|(k, _)| *k != key);
        self.entries.push((key, Factory::WithOptions(factory)));
    }

    /// Register (or replace) the priorities whose names start with `prefix`; the factory gets
    /// the whole name as it was written.
    pub fn register_prefix(&mut self, prefix: &str, factory: ExplorationPriorityPrefixFactory) {
        self.prefixes.retain(|(p, _)| p != prefix);
        self.prefixes.push((prefix.to_string(), factory));
    }

    /// Whether the priority `name` takes settings of its own (`None`: no such priority).
    pub fn takes_options(&self, name: &str) -> Option<bool> {
        if self.prefixes.iter().any(|(p, _)| name.starts_with(p)) {
            return Some(true);
        }
        let key = name.to_ascii_lowercase();
        self.entries
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, f)| matches!(f, Factory::WithOptions(_)))
    }

    /// The registered names.
    pub fn names(&self) -> Vec<&str> {
        self.entries.iter().map(|(k, _)| k.as_str()).collect()
    }

    /// The priority `name` with `settings`.
    pub fn create(
        &self,
        name: &str,
        settings: &PrioritySettings,
    ) -> MoptResult<Box<dyn ExplorationPriority>> {
        self.create_with(name, settings, &BTreeMap::new())
    }

    /// The priority `name` with `settings` and its own `options`.
    pub fn create_with(
        &self,
        name: &str,
        settings: &PrioritySettings,
        options: &BTreeMap<String, String>,
    ) -> MoptResult<Box<dyn ExplorationPriority>> {
        if !(settings.temperature.is_finite() && settings.temperature > 0.0) {
            return Err(MoptError::parse(format!(
                "the temperature of the priority of the mapper must be positive (got {})",
                settings.temperature
            )));
        }
        if let Some((_, factory)) = self.prefixes.iter().find(|(p, _)| name.starts_with(p)) {
            return factory(name, settings, options);
        }
        let key = name.to_ascii_lowercase();
        let Some((_, factory)) = self.entries.iter().find(|(k, _)| *k == key) else {
            if key == "rcmc" {
                return Err(MoptError::unsupported(format!(
                    "priority=rcmc: {RCMC_RENAMED}"
                )));
            }
            let python = if name.starts_with("python:") {
                "; a priority of a Python class (python:MODULE:CLASS) runs from the Python \
                 package, not from the command line of the Rust binary"
            } else {
                ""
            };
            return Err(MoptError::parse(format!(
                "unknown priority '{name}' of the mapper (available: {}){python}",
                self.names().join(", ")
            )));
        };
        match factory {
            Factory::Plain(f) => {
                if let Some(k) = options.keys().next() {
                    return Err(MoptError::parse(format!(
                        "the priority '{name}' takes no settings of its own ({k} was given)"
                    )));
                }
                f(settings)
            }
            Factory::WithOptions(f) => f(settings, options),
        }
    }
}

impl Default for ExplorationPriorityRegistry {
    fn default() -> Self {
        Self::builtin()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::Units;

    #[test]
    fn the_registry_has_the_existing_rules_and_refuses_rcmc() {
        let reg = ExplorationPriorityRegistry::default();
        let s = PrioritySettings { temperature: 300.0 };
        for name in ["boltzmann", "tabu", "water_filling", "boltzmann_heated"] {
            assert_eq!(reg.create(name, &s).unwrap().name(), name);
        }
        let e = reg.create("rcmc", &s).err().unwrap();
        assert!(matches!(e, MoptError::Unsupported(_)), "{e}");
        assert!(e.to_string().contains("priority=kinetics"), "{e}");
        // The kinetic priority and its settings.
        let options = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        };
        assert_eq!(reg.create("kinetics", &s).unwrap().name(), "kinetics");
        let ok = options(&[
            ("score", "residence"),
            ("solver", "rcmc"),
            ("time", "1e-6"),
            ("start", "EQ0"),
            ("corrections", "wigner,eckart"),
            ("kappa", "0.5"),
        ]);
        assert!(reg.create_with("kinetics", &s, &ok).is_ok());
        for bad in [
            options(&[("score", "nope")]),
            options(&[("solver", "nope")]),
            options(&[("time", "-1")]),
            options(&[("nope", "1")]),
            options(&[("corrections", "nope")]),
        ] {
            assert!(reg.create_with("kinetics", &s, &bad).is_err(), "{bad:?}");
        }
        // Settings of the kinetic priority are refused by the others.
        assert!(reg
            .create_with("boltzmann", &s, &options(&[("time", "1")]))
            .is_err());
        // Without a transition state the lowest candidate is chosen.
        let mut kinetic = reg.create("kinetics", &s).unwrap();
        let few = [
            Candidate {
                node: 0,
                energy: 0.0,
                visits: 0,
                untried: 1,
            },
            Candidate {
                node: 1,
                energy: -1.0,
                visits: 0,
                untried: 1,
            },
        ];
        let mut rng0 = Rng::from_seed(1);
        assert_eq!(
            kinetic
                .select(&Network::default(), &few, 0, &mut rng0)
                .unwrap(),
            Some(1)
        );
        assert!(reg.create("nope", &s).is_err());
        assert!(reg
            .create("boltzmann", &PrioritySettings { temperature: 0.0 })
            .is_err());
        // A low minimum is chosen far more often than one 3 kcal/mol above it.
        let mut rule = reg.create("boltzmann", &s).unwrap();
        let candidates = [
            Candidate {
                node: 0,
                energy: 0.0,
                visits: 0,
                untried: 1,
            },
            Candidate {
                node: 4,
                energy: 3.0 * Units::KCAL_MOL_TO_HARTREE,
                visits: 0,
                untried: 1,
            },
        ];
        let mut rng = Rng::from_seed(5);
        let net = Network::default();
        let low = (0..400)
            .filter(|k| rule.select(&net, &candidates, *k, &mut rng).unwrap() == Some(0))
            .count();
        assert!(low > 380, "{low}");
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod rotation_tests {
    use super::*;

    fn options(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn the_grained_models_take_their_settings() {
        let plain = KineticChoice::new(300.0, &options(&[])).unwrap();
        assert_eq!(plain.settings.model, "canonical");
        let o = options(&[
            ("model", "egme"),
            ("collision_model", "exponential_down"),
            ("energy_transfer", "200"),
            ("bath", "3.62:97.5:28.0"),
            ("lennard_jones", "5.0:400"),
            ("egme_grain", "30"),
            ("egme_above", "25"),
            ("pressure", "2e5"),
        ]);
        let c = KineticChoice::new(300.0, &o).unwrap();
        let e = c.settings.model_settings.egme;
        assert_eq!(c.settings.model, "egme");
        assert_eq!((e.grain, e.above_kt), (30.0, 25.0));
        assert_eq!(
            e.collision,
            Some(CollisionModel::ExponentialDown { alpha: 200.0 })
        );
        assert_eq!(e.lennard_jones, Some((5.0, 400.0)));
        assert_eq!(e.bath.map(|b| b.mass), Some(28.0));
        assert_eq!(c.settings.conditions.pressure, 2e5);
        let o = options(&[
            ("model", "egme"),
            ("collision_model", "strong"),
            ("collision_frequency", "1e10"),
        ]);
        let c = KineticChoice::new(300.0, &o).unwrap();
        assert_eq!(
            c.settings.model_settings.egme.collision,
            Some(CollisionModel::Strong)
        );
        assert_eq!(c.settings.model_settings.egme.frequency, Some(1e10));
        let o = options(&[("model", "two_grain"), ("cooling_rate", "1e12")]);
        let c = KineticChoice::new(300.0, &o).unwrap();
        assert_eq!(c.settings.model_settings.hot.cooling, Some(1e12));
        for bad in [
            vec![("model", "semi_markov")],
            vec![("model", "egme"), ("energy_transfer", "200")],
            vec![
                ("model", "egme"),
                ("collision_model", "strong"),
                ("collision_frequency", "1e10"),
                ("bath", "3.62:97.5:28.0"),
                ("lennard_jones", "5.0:400"),
            ],
            vec![("model", "egme"), ("lennard_jones", "5.0")],
            vec![("model", "two_grain"), ("cooling_rate", "-1")],
            vec![("hot_threshold", "0.2")],
        ] {
            assert!(
                KineticChoice::new(300.0, &options(&bad)).is_err(),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn lists_of_conditions_are_taken_in_turn_by_the_jobs() {
        assert_eq!(listed("[200,300,400]").unwrap(), vec!["200", "300", "400"]);
        assert_eq!(listed("1e-4; 1e-3").unwrap(), vec!["1e-4", "1e-3"]);
        assert!(listed("300").is_none());
        let o = options(&[
            ("temperature", "[200,300,400]"),
            ("time", "[0.0001,0.001,0.1]"),
            ("score", "residence"),
        ]);
        let r = KineticChoice::rotation(300.0, &o).unwrap();
        assert_eq!(r.len(), 3);
        assert_eq!(r[2].settings.conditions.temperature, 400.0);
        assert_eq!(r[1].time, 1e-3);
        assert!(r.iter().all(|c| c.score == Score::Residence));
        // The kinetics at the end takes the first combination.
        let first = KineticChoice::new(300.0, &o).unwrap();
        assert_eq!(first.settings.conditions.temperature, 200.0);
        // One value goes with every combination; other lengths are refused, and so are lists
        // of settings that are not rotated.
        let one = options(&[("temperature", "[250]"), ("time", "[1,2]")]);
        let r = KineticChoice::rotation(300.0, &one).unwrap();
        assert_eq!(r.len(), 2);
        assert!(r.iter().all(|c| c.settings.conditions.temperature == 250.0));
        let bad = options(&[("temperature", "[200,300,400]"), ("time", "[1,2]")]);
        assert!(KineticChoice::rotation(300.0, &bad).is_err());
        let not = options(&[("solver", "[rcmc,expm]")]);
        assert!(KineticChoice::rotation(300.0, &not).is_err());
        // The priority says which combination a job took.
        let mut p = KineticPriority::new(&PrioritySettings { temperature: 300.0 }, &o).unwrap();
        let network = Network::default();
        let mut rng = Rng::from_seed(1);
        let _ = p.select(&network, &[], 4, &mut rng).unwrap();
        let reason = p.reason().unwrap();
        assert!(reason.starts_with("conditions 2 of 3 (300 K"), "{reason}");
    }
}
