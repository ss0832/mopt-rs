//! The kinetics at the end of a run of `run_mapper` (`-map_opt kinetics=on`): when the
//! exploration ends (not when it is interrupted), the kinetics of the level-1 network runs with
//! the `kinetics_*` settings (those of `priority=kinetics`), and its files go to
//! `RUN_DIR/kinetics/`: the files of `run_kinetics` and [`SUMMARY_FILE`], which the report of
//! the run reads (`docs/source/mapper_design.md`, "Kinetic parameters from the mapper").
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::mapper_report_data::{KineticPopulations, KineticRun, PopulationChoice};
use crate::core_infra::json::JsonValue;
use crate::core_infra::log::Logger;
use crate::error::{MoptError, MoptResult};
use crate::kinetics::KineticsParts;
use crate::workflow::kinetics::{kinetic_network, run_job, KineticsJob, KineticsRun, Report};
use crate::workflow::mapper::network::Level;
use crate::workflow::mapper::priority::PriorityPopulations;
use crate::workflow::mapper::store::write_whole;
use crate::workflow::mapper::{ExplorationEnd, KineticChoice, MapperObserver, Network};

/// The directory of the kinetics in the run directory.
pub const KINETICS_DIR: &str = "kinetics";

/// The summary of the kinetics that the report reads, in [`KINETICS_DIR`].
pub const SUMMARY_FILE: &str = "kinetics_summary.json";

/// The format name of [`SUMMARY_FILE`].
pub const SUMMARY_FORMAT: &str = "mopt-rs mapper kinetics";

/// Decades of the output times below the time of interest: the times are
/// `10^-k kinetics_time` for `k` from this down to 0.
pub const OUTPUT_DECADES: i32 = 12;

/// The output times of a time of interest `time` (s), ascending, the last `time`.
pub fn output_times(time: f64) -> Vec<f64> {
    (0..=OUTPUT_DECADES)
        .rev()
        .map(|k| time * 10f64.powi(-k))
        .collect()
}

/// The kinetics at the end of a run, as an observer of its exploration.
pub struct EndKinetics {
    /// The combinations of conditions (the lists of [`crate::workflow::mapper::priority::ROTATED_KEYS`]
    /// taken together; one without lists): every one is computed.
    choices: Vec<KineticChoice>,
    dir: Option<PathBuf>,
    log: Logger,
}

fn text(s: &str) -> JsonValue {
    JsonValue::String(s.to_string())
}

fn num(x: f64) -> JsonValue {
    if x.is_finite() {
        JsonValue::Number(x)
    } else {
        JsonValue::Null
    }
}

fn object(entries: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(
        entries
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

impl EndKinetics {
    /// The kinetics of the `kinetics_*` settings `options` (without the prefix) at the
    /// temperature of the run `temperature` (K); what is unknown is refused here.
    pub fn new(options: &BTreeMap<String, String>, temperature: f64) -> MoptResult<Self> {
        Ok(Self {
            choices: KineticChoice::rotation(temperature, options)?,
            dir: None,
            log: Logger::silent(),
        })
    }

    /// Write to the run directory `dir` and tell `log`.
    pub fn set_directory(&mut self, dir: &Path, log: Logger) {
        self.dir = Some(dir.to_path_buf());
        self.log = log;
    }

    /// The settings of the combination `choice` as the summary records them.
    fn settings_entry(choice: &KineticChoice, start: Option<usize>) -> JsonValue {
        let s = &choice.settings;
        object(vec![
            ("temperature_K", num(s.conditions.temperature)),
            ("time_s", num(choice.time)),
            (
                "start_node",
                start.map_or(JsonValue::Null, |id| JsonValue::Number(id as f64)),
            ),
            ("energy", text(s.conditions.energy.name())),
            ("clamp", text(s.conditions.clamp.name())),
            ("rate_theory", text(&s.rate_theory)),
            (
                "corrections",
                JsonValue::Array(s.corrections.iter().map(|c| text(c)).collect()),
            ),
            ("solver", text(&s.solver)),
            ("model", text(&s.model)),
            ("pressure_Pa", num(s.conditions.pressure)),
            ("score", text(choice.score.name())),
        ])
    }

    /// The start node: the setting, or the node of the first input.
    fn start(&self, network: &Network) -> Option<usize> {
        self.choices
            .first()
            .and_then(|c| c.start)
            .or_else(|| network.inputs.iter().find_map(|i| i.node))
    }

    /// Run the kinetics of `network` (whose file is in `dir`) into `dir/kinetics` for every
    /// combination of conditions (the first there, the others in `condition_K/` under it);
    /// returns the summary written to `dir/kinetics`: that of the first combination, with
    /// `conditions`, the summaries of all, where there are several.
    pub fn run(&self, dir: &Path, network: &Network) -> MoptResult<JsonValue> {
        let base = dir.join(KINETICS_DIR);
        let mut all = Vec::with_capacity(self.choices.len());
        for (k, choice) in self.choices.iter().enumerate() {
            let out = if k == 0 {
                base.clone()
            } else {
                base.join(condition_dir(k))
            };
            all.push(self.run_one(choice, k, dir, &out, network)?);
        }
        if all.len() == 1 {
            return Ok(all.remove(0));
        }
        let mut first = all[0].clone();
        if let JsonValue::Object(m) = &mut first {
            m.insert("conditions".to_string(), JsonValue::Array(all));
        }
        write_whole(
            &base.join(SUMMARY_FILE),
            (first.to_string_pretty() + "\n").as_bytes(),
        )?;
        Ok(first)
    }

    /// The kinetics of one combination of conditions (number `k` from 0) into `out`.
    fn run_one(
        &self,
        choice: &KineticChoice,
        k: usize,
        dir: &Path,
        out: &Path,
        network: &Network,
    ) -> MoptResult<JsonValue> {
        let out = out.to_path_buf();
        let start = self.start(network);
        let counts = |doc: &mut Vec<(&str, JsonValue)>| {
            doc.push(("jobs", JsonValue::Number(network.jobs.len() as f64)));
            doc.push(("nodes", JsonValue::Number(network.nodes.len() as f64)));
        };
        let mut doc = vec![
            ("format", text(SUMMARY_FORMAT)),
            ("version", JsonValue::Number(1.0)),
            ("settings", Self::settings_entry(choice, start)),
            ("condition", JsonValue::Number((k + 1) as f64)),
            ("condition_label", text(&condition_label(choice))),
        ];
        counts(&mut doc);
        let k = kinetic_network(network, Level::Exploration);
        if k.bottlenecks.is_empty() || k.states.is_empty() {
            doc.push(("computed", JsonValue::Bool(false)));
            doc.push((
                "reason",
                text("the network has no transition state (or no minimum) yet: no kinetics"),
            ));
            let summary = object(doc);
            write_whole(
                &out.join(SUMMARY_FILE),
                (summary.to_string_pretty() + "\n").as_bytes(),
            )?;
            return Ok(summary);
        }
        let job = KineticsJob {
            network: dir.to_path_buf(),
            level: Level::Exploration,
            annotations: None,
            settings: choice.settings.clone(),
            times: output_times(choice.time),
            initial: start.map(|id| vec![(id, 1.0)]).unwrap_or_default(),
            validate: None,
            sensitivity: None,
            uncertainty: None,
            priority: Some(choice.score),
            lump_conformers: false,
            spectrum: false,
            output: Some(out.clone()),
            report: Report::Kinetics,
            settings_document: Some(Self::settings_entry(choice, start).to_string_pretty()),
            cli_annotations: None,
            extras: Default::default(),
        };
        let run = run_job(&job, &KineticsParts::default(), &self.log)?;
        doc.push(("computed", JsonValue::Bool(true)));
        doc.extend(results(&run));
        let summary = object(doc);
        write_whole(
            &out.join(SUMMARY_FILE),
            (summary.to_string_pretty() + "\n").as_bytes(),
        )?;
        Ok(summary)
    }
}

/// The directory of the combination of conditions `k` (from 0; the first has none) under
/// [`KINETICS_DIR`].
pub fn condition_dir(k: usize) -> String {
    format!("condition_{}", k + 1)
}

/// A combination of conditions in words: `300 K, 1e-3 s, eyring, population`.
pub fn condition_label(choice: &KineticChoice) -> String {
    format!(
        "{} K, {:e} s, {}, {}",
        choice.settings.conditions.temperature,
        choice.time,
        choice.settings.rate_theory,
        choice.score.name()
    )
}

/// The times, the populations of every state, and the notes of `run`.
fn results(run: &KineticsRun) -> Vec<(&'static str, JsonValue)> {
    let rates = &run.prepared.rates;
    let sol = &run.solution;
    let states: Vec<JsonValue> = rates
        .states
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            object(vec![
                ("node", JsonValue::Number(run.network.states[k].id as f64)),
                ("label", text(&rates.labels[i])),
                (
                    "populations",
                    JsonValue::Array(
                        sol.populations
                            .iter()
                            .map(|p| num(p.get(i).copied().unwrap_or(f64::NAN)))
                            .collect(),
                    ),
                ),
            ])
        })
        .collect();
    let mut notes: Vec<JsonValue> = run.network.notes.iter().map(|n| text(n)).collect();
    notes.extend(rates.notes.iter().map(|n| text(n)));
    notes.extend(sol.notes.iter().map(|n| text(n)));
    vec![
        ("description", text(&rates.description)),
        ("solver_used", text(&sol.solver)),
        ("steps", JsonValue::Number(rates.steps.len() as f64)),
        (
            "times_s",
            JsonValue::Array(sol.times.iter().map(|&t| num(t)).collect()),
        ),
        ("states", JsonValue::Array(states)),
        ("notes", JsonValue::Array(notes)),
    ]
}

impl MapperObserver for EndKinetics {
    fn on_finish(&mut self, network: &Network, end: &ExplorationEnd) -> MoptResult<()> {
        if end.interrupted {
            return Ok(());
        }
        let Some(dir) = self.dir.clone() else {
            return Err(MoptError::config(
                "run_mapper: the kinetics at the end has no run directory",
            ));
        };
        let start = std::time::Instant::now();
        match self.run(&dir, network) {
            Ok(summary) => {
                if summary.get("computed").and_then(JsonValue::as_bool) == Some(true) {
                    self.log.info(&format!(
                        "Kinetics at the end ({:.2} s): {}; {}",
                        start.elapsed().as_secs_f64(),
                        final_line(&summary),
                        dir.join(KINETICS_DIR).display()
                    ));
                    if self.choices.len() > 1 {
                        self.log.info(&format!(
                            "Kinetics at the end: {} combinations of conditions ({}), the first \
                             in {KINETICS_DIR}/, the others in {KINETICS_DIR}/{}/ and on",
                            self.choices.len(),
                            self.choices
                                .iter()
                                .map(condition_label)
                                .collect::<Vec<_>>()
                                .join("; "),
                            condition_dir(1)
                        ));
                    }
                } else if let Some(reason) = summary.get("reason").and_then(JsonValue::as_str) {
                    self.log.info(&format!("Kinetics at the end: {reason}."));
                }
            }
            Err(e) => {
                // The run itself has ended well: its network stands, and the kinetics can be
                // computed afterwards with run_kinetics RUN_DIR.
                self.log.warn(&format!(
                    "The kinetics at the end could not be computed ({e}); run_kinetics {} \
                     computes it from the network file.",
                    dir.display()
                ));
                let doc = vec![
                    ("format", text(SUMMARY_FORMAT)),
                    ("version", JsonValue::Number(1.0)),
                    (
                        "settings",
                        self.choices.first().map_or(JsonValue::Null, |c| {
                            Self::settings_entry(c, self.start(network))
                        }),
                    ),
                    ("jobs", JsonValue::Number(network.jobs.len() as f64)),
                    ("nodes", JsonValue::Number(network.nodes.len() as f64)),
                    ("computed", JsonValue::Bool(false)),
                    ("reason", text(&format!("the kinetics failed: {e}"))),
                ];
                write_whole(
                    &dir.join(KINETICS_DIR).join(SUMMARY_FILE),
                    (object(doc).to_string_pretty() + "\n").as_bytes(),
                )?;
            }
        }
        Ok(())
    }
}

/// The states with the largest populations at the time of interest, for the log.
pub fn final_line(summary: &JsonValue) -> String {
    let mut last: Vec<(String, f64)> = summary
        .get("states")
        .and_then(JsonValue::as_array)
        .map(|states| {
            states
                .iter()
                .filter_map(|s| {
                    let label = s.get("label")?.as_str()?.to_string();
                    let p = s.get("populations")?.as_array()?.last()?.as_f64()?;
                    Some((label, p))
                })
                .collect()
        })
        .unwrap_or_default();
    last.sort_by(|a, b| b.1.total_cmp(&a.1));
    let time = summary
        .get("settings")
        .and_then(|s| s.get("time_s"))
        .and_then(JsonValue::as_f64)
        .unwrap_or(f64::NAN);
    format!(
        "populations after {time:e} s: {}",
        last.iter()
            .take(4)
            .map(|(l, p)| format!("{l} {:.1} %", 100.0 * p))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// The summary of the kinetics in the run directory `dir`, when there is one.
pub fn read_summary(dir: &Path) -> Option<JsonValue> {
    let content = std::fs::read_to_string(dir.join(KINETICS_DIR).join(SUMMARY_FILE)).ok()?;
    let doc = JsonValue::parse(&content).ok()?;
    (doc.get("format").and_then(JsonValue::as_str) == Some(SUMMARY_FORMAT)).then_some(doc)
}

/// The populations of the last choice of the kinetic priority, in the run directory (beside
/// `queue_priority.log`), which the report reads.
pub const QUEUE_POPULATIONS_FILE: &str = "queue_populations.json";

/// The format name of [`QUEUE_POPULATIONS_FILE`].
pub const QUEUE_POPULATIONS_FORMAT: &str = "mopt-rs mapper queue populations";

/// [`QUEUE_POPULATIONS_FILE`] of `p` as text.
pub fn queue_populations_text(p: &PriorityPopulations) -> String {
    let states = p
        .states
        .iter()
        .map(|(node, label, population)| {
            object(vec![
                ("node", JsonValue::Number(*node as f64)),
                ("label", text(label)),
                ("population", num(*population)),
            ])
        })
        .collect();
    let doc = object(vec![
        ("format", text(QUEUE_POPULATIONS_FORMAT)),
        ("version", JsonValue::Number(1.0)),
        ("solver", text(&p.solver)),
        ("score", text(&p.score)),
        ("time_s", num(p.time)),
        ("temperature_K", num(p.temperature)),
        ("job", JsonValue::Number(p.job as f64)),
        ("at_end", JsonValue::Bool(p.at_end)),
        ("jobs", JsonValue::Number(p.finished_jobs as f64)),
        ("states", JsonValue::Array(states)),
    ]);
    doc.to_string_pretty() + "\n"
}

/// The populations of [`QUEUE_POPULATIONS_FILE`] in `dir`, when there is one.
fn read_queue(dir: &Path) -> Option<KineticPopulations> {
    let content = std::fs::read_to_string(dir.join(QUEUE_POPULATIONS_FILE)).ok()?;
    let doc = JsonValue::parse(&content).ok()?;
    if doc.get("format").and_then(JsonValue::as_str) != Some(QUEUE_POPULATIONS_FORMAT) {
        return None;
    }
    let by_node = doc
        .get("states")?
        .as_array()?
        .iter()
        .filter_map(|s| Some((s.get("node")?.as_usize()?, s.get("population")?.as_f64()?)))
        .collect();
    Some(KineticPopulations {
        by_node,
        solver: doc.get("solver")?.as_str()?.to_string(),
        time: doc.get("time_s")?.as_f64()?,
        temperature: doc
            .get("temperature_K")
            .and_then(JsonValue::as_f64)
            .unwrap_or(f64::NAN),
        run: if doc.get("at_end").and_then(JsonValue::as_bool) == Some(true) {
            KineticRun::QueueEnd
        } else {
            KineticRun::Queue {
                job: doc.get("job").and_then(JsonValue::as_usize).unwrap_or(0),
            }
        },
        jobs: doc.get("jobs").and_then(JsonValue::as_usize),
    })
}

/// The populations of the summary of the kinetics at the end of the run, at the output time
/// nearest to `time` (on a logarithmic scale; `None`: the last, the time of interest).
pub fn summary_populations(summary: &JsonValue, time: Option<f64>) -> Option<KineticPopulations> {
    if summary.get("computed").and_then(JsonValue::as_bool) != Some(true) {
        return None;
    }
    let times: Vec<f64> = summary
        .get("times_s")?
        .as_array()?
        .iter()
        .map(|t| t.as_f64().unwrap_or(f64::NAN))
        .collect();
    let last = times.len().checked_sub(1)?;
    let at = time.map_or(last, |t| {
        (0..times.len())
            .filter(|&k| times[k] > 0.0)
            .min_by(|&a, &b| {
                (times[a] / t)
                    .ln()
                    .abs()
                    .total_cmp(&(times[b] / t).ln().abs())
            })
            .unwrap_or(last)
    });
    let by_node = summary
        .get("states")?
        .as_array()?
        .iter()
        .filter_map(|s| {
            let p = s.get("populations")?.as_array()?.get(at)?.as_f64()?;
            Some((s.get("node")?.as_usize()?, p))
        })
        .collect();
    let settings = summary.get("settings");
    let solver = summary
        .get("solver_used")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| settings?.get("solver")?.as_str())
        .unwrap_or("?")
        .to_string();
    Some(KineticPopulations {
        by_node,
        solver,
        time: times[at],
        temperature: settings
            .and_then(|s| s.get("temperature_K"))
            .and_then(JsonValue::as_f64)
            .unwrap_or(f64::NAN),
        run: KineticRun::End,
        jobs: summary.get("jobs").and_then(JsonValue::as_usize),
    })
}

/// The populations of a kinetics of the run in `dir` that the page shows by `choice`: the
/// kinetics at the end of the run (from `summary`) or that of the last choice of the kinetic
/// priority; by default the one of the larger network (the end on a tie). `None`: Boltzmann.
pub fn kinetic_populations(
    dir: &Path,
    summary: Option<&JsonValue>,
    choice: PopulationChoice,
    time: Option<f64>,
) -> Option<KineticPopulations> {
    let end = || summary.and_then(|s| summary_populations(s, time));
    match choice {
        PopulationChoice::Boltzmann => None,
        PopulationChoice::End => end(),
        PopulationChoice::Queue => read_queue(dir),
        PopulationChoice::Auto => match (end(), read_queue(dir)) {
            (Some(e), Some(q)) => {
                let newer = q.jobs.unwrap_or(0) > e.jobs.unwrap_or(0);
                Some(if newer { q } else { e })
            }
            (e, q) => e.or(q),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_output_times_end_at_the_time_of_interest() {
        let t = output_times(2.0);
        assert_eq!(t.len(), 13);
        assert!((t[0] - 2e-12).abs() < 1e-24);
        assert_eq!(t[12], 2.0);
        assert!(t.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn unknown_settings_are_refused_before_the_run() {
        let mut o = BTreeMap::new();
        o.insert("solver".to_string(), "nope".to_string());
        assert!(EndKinetics::new(&o, 300.0).is_err());
        o.clear();
        o.insert("time".to_string(), "1e-3".to_string());
        assert!(EndKinetics::new(&o, 300.0).is_ok());
    }
}
