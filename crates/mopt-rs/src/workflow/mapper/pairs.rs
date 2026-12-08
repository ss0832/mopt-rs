//! Exploring between minima (`method=ds_afir`, `gsm`, `fsm`, `ieip`, `idpp`, `geodesic`): the
//! input minima are joined pair by pair by a two-point method of
//! [`crate::workflow::pair_search`], the maxima of its path are followed to transition states
//! and their IRCs as for the other methods, and every minimum that appears on the way is paired
//! with the known minima and queued in its turn.
//!
//! The pairs, recomputed whenever the network changes (so that a restart gives the same jobs):
//!
//! - **The inputs**: neighbours in the order of the inputs (`A-B`, `B-C`, ...; `method_pairs=all`:
//!   every pair of inputs).
//! - **The minima found on the way**: each with every known minimum, or with the
//!   `method_pair_neighbors` nearest ones (the distance after the best superposition and
//!   numbering of identical atoms, as in [`super::connect`]).
//! - Left out: a pair already joined by a transition state of the exploration, and a pair whose
//!   `method_attempts` attempts (2) are used up. A pair is tried again (up to that number)
//!   while it is not joined, with twice the images of the attempt before where the method has
//!   images; an end of an IRC that is not the minimum aimed at is a new minimum and is paired
//!   with it like any other.
//!
//! A pair is a task of its newer minimum (the higher number; the other where that one is
//! excluded), so the priority of the run chooses which minimum goes next, and the tasks of a
//! minimum are taken nearest pair first.
//!
//! `idpp` and `geodesic` are the chain of `nebmain` from that first path: relaxed with the
//! settings of step 2 when the settings file has `step2_settings`, or only evaluated along the
//! interpolation (one iteration) when it has none; its maxima are the guesses.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Mutex;

use super::configuration::Configuration;
use super::connect::{matched, squared_distance};
use super::follow::Guess;
use super::method::{ExplorationMethod, Job, JobContext, JobOutcome, PairSearchRequest, Task};
use super::method_names::{between_minima, BETWEEN_KEY};
use super::network::{Level, Network, Node, NodeKind};
use crate::core_infra::json::JsonValue;
use crate::error::{MoptError, MoptResult};
use crate::workflow::pair_search::{Ends, PairMethodRegistry};

/// Attempts of one pair when `method_attempts` is not given.
pub const DEFAULT_ATTEMPTS: usize = 2;

/// The images of a method that has them, on the first attempt, when `method_path_images` is
/// not given; attempt `k` doubles them `k - 1` times.
pub const DEFAULT_IMAGES: usize = 10;

/// Which pairs of the inputs are joined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputPairs {
    /// Neighbours in the order of the inputs (`method_pairs=adjacent`, the default).
    Adjacent,
    /// Every pair (`method_pairs=all`).
    All,
}

/// The settings of the method (`method_KEY=VALUE`).
#[derive(Debug, Clone, PartialEq)]
pub struct MinimaPairsSettings {
    /// The name the run gave (`ds_afir`, `gsm`, `fsm`, `ieip`, `idpp`, `geodesic`).
    pub name: String,
    /// The two-point method of the registry that runs it.
    pub registry: String,
    /// Its settings (`method_path_KEY`, and what the name implies).
    pub path_settings: Vec<(String, String)>,
    /// Which pairs of the inputs are joined.
    pub input_pairs: InputPairs,
    /// The nearest known minima a minimum found on the way is paired with (0: all).
    pub neighbors: usize,
    /// Attempts of one pair.
    pub attempts: usize,
}

impl MinimaPairsSettings {
    /// From the `method_*` settings `extra` (without the prefix) and the `step2_settings` of the
    /// settings file (`nebmain`'s settings as compact JSON; the chain of `idpp` and `geodesic`).
    pub fn parse(extra: &BTreeMap<String, String>, step2: Option<&str>) -> MoptResult<Self> {
        let given = extra.get(BETWEEN_KEY).ok_or_else(|| {
            MoptError::parse(format!(
                "the mapper method {}: the method between minima is named by method=NAME ({})",
                MinimaPairs::NAME,
                super::method_names::BETWEEN_MINIMA
                    .iter()
                    .map(|(n, _)| *n)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })?;
        let name = between_minima(given)
            .ok_or_else(|| MoptError::parse(format!("no method between minima '{given}'")))?;
        let (registry, first_path) = match name {
            "ds_afir" => ("dsafir", None),
            "idpp" => ("neb", Some("idpp")),
            "geodesic" => ("neb", Some("geodesic")),
            other => (other, None),
        };
        let mut s = Self {
            name: name.to_string(),
            registry: registry.to_string(),
            path_settings: Vec::new(),
            input_pairs: InputPairs::Adjacent,
            neighbors: 0,
            attempts: DEFAULT_ATTEMPTS,
        };
        let whole = |key: &str, v: &str, least: usize| -> MoptResult<usize> {
            v.trim()
                .parse()
                .ok()
                .filter(|&n: &usize| n >= least)
                .ok_or_else(|| {
                    MoptError::parse(format!(
                        "method_{key} is a whole number of at least {least}, not '{v}'"
                    ))
                })
        };
        for (k, v) in extra {
            match k.as_str() {
                BETWEEN_KEY => {}
                "pairs" => {
                    s.input_pairs = match v.trim().to_ascii_lowercase().as_str() {
                        "adjacent" => InputPairs::Adjacent,
                        "all" => InputPairs::All,
                        other => {
                            return Err(MoptError::parse(format!(
                                "method_pairs is adjacent (neighbours in the order of the \
                                 inputs) or all (every pair of inputs), not '{other}'"
                            )))
                        }
                    }
                }
                "pair_neighbors" => s.neighbors = whole(k, v, 0)?,
                "attempts" => s.attempts = whole(k, v, 1)?,
                _ => match k.strip_prefix("path_") {
                    Some(key) if !key.is_empty() => {
                        s.path_settings.push((key.to_string(), v.clone()));
                    }
                    _ => {
                        return Err(MoptError::parse(format!(
                            "method={name}: unknown setting method_{k} (keys: method_pairs, \
                             method_pair_neighbors, method_attempts, method_path_KEY)"
                        )))
                    }
                },
            }
        }
        let method = PairMethodRegistry::default().get(&s.registry)?;
        if method.ends() == Ends::One {
            return Err(MoptError::parse(format!(
                "method={name}: {} starts from one structure",
                method.name()
            )));
        }
        let known = method.keys();
        for (k, _) in &s.path_settings {
            if !known.iter().any(|(key, _)| key == k) {
                return Err(MoptError::parse(format!(
                    "method_path_{k}: {} has no setting {k} (its keys: {})",
                    method.name(),
                    known.iter().map(|(k, _)| *k).collect::<Vec<_>>().join(", ")
                )));
            }
        }
        if let Some(path) = first_path {
            if s.path_settings.iter().any(|(k, _)| k == "path") {
                return Err(MoptError::parse(format!(
                    "method={name} makes the first path by {path}; method_path_path names another"
                )));
            }
            s.path_settings.push(("path".to_string(), path.to_string()));
            let has = |key: &str| s.path_settings.iter().any(|(k, _)| k == key);
            match step2 {
                Some(json) if !has("settings") => {
                    s.path_settings
                        .push(("settings".to_string(), json.to_string()));
                }
                // Without step 2 the chain is evaluated along the interpolation once.
                None if !has("iterations") => {
                    s.path_settings
                        .push(("iterations".to_string(), "1".to_string()));
                }
                _ => {}
            }
        }
        Ok(s)
    }
}

/// A pair to join: the two minima, which of them runs it, the attempt, and their distance.
#[derive(Debug, Clone, PartialEq)]
struct PairTask {
    pair: [usize; 2],
    runner: usize,
    other: usize,
    attempt: usize,
    distance: f64,
}

/// The plan of a network, kept until the network changes.
#[derive(Default)]
struct Cache {
    key: Option<(usize, usize, usize)>,
    tasks: Vec<PairTask>,
    /// `D^2` of pairs (structures never change).
    distances: HashMap<[usize; 2], f64>,
}

/// The method.
pub struct MinimaPairs {
    settings: MinimaPairsSettings,
    top_n: usize,
    images_key: bool,
    cache: Mutex<Cache>,
}

/// The key of the attempts of a pair: `pairs:A:B:` (`A < B`), the attempt after it.
fn pair_key(pair: [usize; 2]) -> String {
    format!("pairs:{}:{}:", pair[0], pair[1])
}

fn ordered(a: usize, b: usize) -> [usize; 2] {
    if a < b {
        [a, b]
    } else {
        [b, a]
    }
}

impl MinimaPairs {
    /// The name in the registry (the names of the runs are those of
    /// [`super::method_names::BETWEEN_MINIMA`]).
    pub const NAME: &'static str = "pairs";

    /// The method with `settings`, optimizing the `top_n` highest guesses of every pair.
    pub fn new(settings: MinimaPairsSettings, top_n: usize) -> MoptResult<Self> {
        if top_n == 0 {
            return Err(MoptError::parse("top_n_candidates (-n) must be at least 1"));
        }
        let method = PairMethodRegistry::default().get(&settings.registry)?;
        let images_key = method.keys().iter().any(|(k, _)| *k == "images");
        Ok(Self {
            settings,
            top_n,
            images_key,
            cache: Mutex::new(Cache::default()),
        })
    }

    /// Attempts of each pair so far, from the finished jobs.
    fn attempts(network: &Network) -> HashMap<[usize; 2], usize> {
        let mut out: HashMap<[usize; 2], usize> = HashMap::new();
        for j in &network.jobs {
            let Some(rest) = j.task.strip_prefix("pairs:") else {
                continue;
            };
            let mut parts = rest.split(':');
            let (Some(a), Some(b)) = (
                parts.next().and_then(|x| x.parse().ok()),
                parts.next().and_then(|x| x.parse().ok()),
            ) else {
                continue;
            };
            *out.entry(ordered(a, b)).or_insert(0) += 1;
        }
        out
    }

    fn plan(&self, network: &Network) -> MoptResult<Vec<PairTask>> {
        let key = (
            network.nodes.len(),
            network.ts_edges.len(),
            network.jobs.len(),
        );
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| MoptError::config("the plan of the pairs of minima is poisoned"))?;
        if cache.key == Some(key) {
            return Ok(cache.tasks.clone());
        }
        let tasks = self.compute(network, &mut cache.distances)?;
        cache.key = Some(key);
        cache.tasks.clone_from(&tasks);
        Ok(tasks)
    }

    fn compute(
        &self,
        network: &Network,
        distances: &mut HashMap<[usize; 2], f64>,
    ) -> MoptResult<Vec<PairTask>> {
        let minima: Vec<usize> = network
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Minimum && n.level == Level::Exploration)
            .map(|n| n.id)
            .collect();
        // The minima of the inputs in the order of the inputs (an input that went to the minimum
        // of an input before it adds none).
        let mut starts: Vec<usize> = Vec::new();
        for id in network
            .inputs
            .iter()
            .filter(|i| !i.goal)
            .filter_map(|i| i.node)
        {
            if minima.contains(&id) && !starts.contains(&id) {
                starts.push(id);
            }
        }
        let joined: BTreeSet<[usize; 2]> = network
            .ts_edges
            .iter()
            .filter(|e| e.level == Level::Exploration)
            .map(|e| ordered(e.ends[0], e.ends[1]))
            .collect();
        let tried = Self::attempts(network);
        let runnable = |id: usize| network.nodes.get(id).is_some_and(|n| n.excluded.is_none());
        let mut distance = |pair: [usize; 2]| -> MoptResult<f64> {
            if let Some(&d) = distances.get(&pair) {
                return Ok(d);
            }
            let d = squared_distance(
                network.node(pair[0])?,
                network.node(pair[1])?,
                &network.held.atoms,
            )?;
            distances.insert(pair, d);
            Ok(d)
        };
        // The pairs of the inputs, then each minimum found on the way with the known ones.
        let mut pairs: BTreeSet<[usize; 2]> = BTreeSet::new();
        match self.settings.input_pairs {
            InputPairs::Adjacent => {
                for w in starts.windows(2) {
                    pairs.insert(ordered(w[0], w[1]));
                }
            }
            InputPairs::All => {
                for (k, &a) in starts.iter().enumerate() {
                    for &b in &starts[k + 1..] {
                        pairs.insert(ordered(a, b));
                    }
                }
            }
        }
        for &m in minima.iter().filter(|id| !starts.contains(id)) {
            let mut others: Vec<(f64, usize)> = Vec::new();
            for &o in minima.iter().filter(|&&o| o != m) {
                others.push((distance(ordered(m, o))?, o));
            }
            others.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            if self.settings.neighbors > 0 {
                others.truncate(self.settings.neighbors);
            }
            for (_, o) in others {
                pairs.insert(ordered(m, o));
            }
        }
        let mut tasks = Vec::new();
        for pair in pairs {
            let attempts = tried.get(&pair).copied().unwrap_or(0);
            if joined.contains(&pair) || attempts >= self.settings.attempts {
                continue;
            }
            let (runner, other) = match (runnable(pair[1]), runnable(pair[0])) {
                (true, _) => (pair[1], pair[0]),
                (false, true) => (pair[0], pair[1]),
                (false, false) => continue,
            };
            tasks.push(PairTask {
                pair,
                runner,
                other,
                attempt: attempts + 1,
                distance: distance(pair)?,
            });
        }
        tasks.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.pair.cmp(&b.pair)));
        Ok(tasks)
    }
}

impl ExplorationMethod for MinimaPairs {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn tasks_follow_network(&self) -> bool {
        true
    }

    fn tasks(&self, node: &Node, network: &Network) -> MoptResult<Vec<Task>> {
        if node.kind != NodeKind::Minimum {
            return Ok(Vec::new());
        }
        Ok(self
            .plan(network)?
            .into_iter()
            .filter(|t| t.runner == node.id)
            .map(|t| {
                let label = |id: usize| {
                    network
                        .node(id)
                        .map_or_else(|_| format!("node {id}"), Node::label)
                };
                let mut p = BTreeMap::new();
                p.insert("other".to_string(), JsonValue::Number(t.other as f64));
                p.insert("attempt".to_string(), JsonValue::Number(t.attempt as f64));
                Task {
                    key: format!("{}{}", pair_key(t.pair), t.attempt),
                    description: format!(
                        "{} between {} and {} (attempt {})",
                        self.settings.name,
                        label(t.runner),
                        label(t.other),
                        t.attempt
                    ),
                    parameters: JsonValue::Object(p),
                }
            })
            .collect())
    }

    fn run(&self, job: &Job, ctx: &mut JobContext<'_>) -> MoptResult<JobOutcome> {
        let number = |key: &str| {
            job.task
                .parameters
                .get(key)
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| {
                    MoptError::parse(format!(
                        "{}: the task '{}' has no {key}",
                        self.settings.name, job.task.key
                    ))
                })
        };
        let (other, attempt) = (number("other")?, number("attempt")?);
        // The far end with its identical atoms numbered as in the start, so that the path does
        // not exchange them.
        let end = match (
            job.start.structure(),
            ctx.network.node(other)?.system.structure(),
        ) {
            (Some(a), Some(b)) => {
                Configuration::Structure(matched(a, b, &ctx.network.held.atoms)?.0)
            }
            _ => ctx.network.node(other)?.system.clone(),
        };
        let mut settings = self.settings.path_settings.clone();
        if attempt > 1 && self.images_key {
            let base = settings
                .iter()
                .find(|(k, _)| k == "images")
                .and_then(|(_, v)| v.trim().parse::<usize>().ok())
                .unwrap_or(DEFAULT_IMAGES);
            settings.retain(|(k, _)| k != "images");
            let factor = 1usize << (attempt - 1).min(8);
            settings.push(("images".to_string(), (base * factor).to_string()));
        }
        let name = &self.settings.name;
        let other_label = ctx
            .network
            .node(other)
            .map_or_else(|_| format!("node {other}"), Node::label);
        let search = ctx.jobs.pair_search(
            &PairSearchRequest {
                label: format!("{name} towards {other_label} (attempt {attempt})"),
                job: job.id,
                method: self.settings.registry.clone(),
                structures: vec![job.start.clone(), end],
                settings,
                dissociation_scale: None,
                dissociation_atoms: None,
            },
            ctx.frames,
        )?;
        if search.interrupted {
            return Ok(JobOutcome::stopped());
        }
        let mut outcome = JobOutcome::default();
        if search.estimates.is_empty() {
            outcome.warnings.push(format!(
                "{name} gave no transition-state estimate towards {other_label} ({})",
                search.end
            ));
            return Ok(outcome);
        }
        let (path, converged) = (search.path, search.converged);
        let mut estimates = search.estimates;
        estimates.sort_by(|a, b| b.energy.total_cmp(&a.energy));
        let guesses: Vec<Guess> = estimates
            .into_iter()
            .take(self.top_n)
            .enumerate()
            .map(|(m, e)| Guess {
                system: e.system,
                origin: format!("{name} maximum {} towards {other_label}", m + 1),
            })
            .collect();
        if !super::peak::follow_with_peak(
            job,
            ctx,
            &guesses,
            &path,
            &format!("{name} towards {other_label}"),
            converged,
            &mut outcome,
        )? {
            return Ok(JobOutcome::stopped());
        }
        Ok(outcome)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn settings(pairs: &[(&str, &str)], step2: Option<&str>) -> MoptResult<MinimaPairsSettings> {
        let extra: BTreeMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        MinimaPairsSettings::parse(&extra, step2)
    }

    #[test]
    fn the_settings_are_read_and_checked() {
        let s = settings(&[("between", "gsm")], None).unwrap();
        assert_eq!((s.registry.as_str(), s.attempts), ("gsm", DEFAULT_ATTEMPTS));
        assert_eq!(s.input_pairs, InputPairs::Adjacent);
        let s = settings(
            &[
                ("between", "DS-AFIR"),
                ("pairs", "all"),
                ("pair_neighbors", "3"),
                ("attempts", "4"),
            ],
            None,
        )
        .unwrap();
        assert_eq!(s.registry, "dsafir");
        assert_eq!(
            (s.input_pairs, s.neighbors, s.attempts),
            (InputPairs::All, 3, 4)
        );
        // IDPP and the geodesic path are the chain of nebmain from that first path: relaxed by
        // step 2 when it is given, evaluated once when it is not.
        let s = settings(&[("between", "idpp")], None).unwrap();
        assert_eq!(s.registry, "neb");
        assert!(s
            .path_settings
            .contains(&("path".to_string(), "idpp".to_string())));
        assert!(s
            .path_settings
            .contains(&("iterations".to_string(), "1".to_string())));
        let s = settings(&[("between", "geodesic")], Some("{\"NSTEP\": 5}")).unwrap();
        assert!(s
            .path_settings
            .contains(&("path".to_string(), "geodesic".to_string())));
        assert!(s.path_settings.iter().any(|(k, _)| k == "settings"));
        assert!(!s.path_settings.iter().any(|(k, _)| k == "iterations"));
        // What is not a setting, or not one of the method, is refused.
        assert!(settings(&[], None).is_err());
        assert!(settings(&[("between", "afir_ts")], None).is_err());
        assert!(settings(&[("between", "gsm"), ("pairs", "some")], None).is_err());
        assert!(settings(&[("between", "gsm"), ("attempts", "0")], None).is_err());
        assert!(settings(&[("between", "gsm"), ("nope", "1")], None).is_err());
        assert!(settings(&[("between", "gsm"), ("path_nope", "1")], None).is_err());
        assert!(settings(&[("between", "idpp"), ("path_path", "linear")], None).is_err());
    }
}
