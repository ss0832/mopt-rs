//! Exploration methods and priorities of the mapper written in Python
//! (`method=python:MODULE:CLASS`, `priority=python:MODULE:CLASS`): a Python class behind the
//! [`Proposer`] trait of `mopt_rs::workflow::mapper::plugin` or behind [`ExplorationPriority`],
//! through the functions of `mopt_rs.mapper_plugins` (which document the classes). The
//! commands of the Python package run `run_mapper` with [`parts`], whose registries resolve the
//! prefix `python:`; the calls take the GIL for their duration only.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-py (the Python interface of mopt-rs).
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::sync::Arc;

use faer::Col;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use mopt_rs::cli::mapper::MapperParts;
use mopt_rs::core_infra::json::JsonValue;
use mopt_rs::core_infra::rng::Rng;
use mopt_rs::domain::{Bohr, PeriodicCell, Units, Vector3};
use mopt_rs::error::{MoptError, MoptResult};
use mopt_rs::workflow::mapper::plugin::{Proposal, ProposalMethod, Proposer, DEFAULT_PATH_METHOD};
use mopt_rs::workflow::mapper::{
    Candidate, Configuration, ExplorationMethod, ExplorationPriority, Job, MethodSettings, Network,
    Node, PrioritySettings, Task,
};

const BRIDGE: &str = "mopt_rs.mapper_plugins";

/// The prefix of the names of the methods of Python classes.
pub const PREFIX: &str = "python:";

fn py_err(context: &str) -> impl Fn(PyErr) -> MoptError + '_ {
    move |e| super::interrupt::from_python(context, &e, MoptError::config)
}

/// The parts of the mapper of the commands of the Python package: the built-in ones, and the
/// methods and priorities of Python classes.
pub fn parts() -> MapperParts {
    let mut parts = MapperParts::default();
    parts.methods.register_prefix(PREFIX, Arc::new(make_method));
    parts
        .priorities
        .register_prefix(PREFIX, Arc::new(make_priority));
    parts
}

/// The priority `python:MODULE:CLASS` (`name`) with its settings (`priority_KEY=VALUE`).
fn make_priority(
    name: &str,
    s: &PrioritySettings,
    options: &BTreeMap<String, String>,
) -> MoptResult<Box<dyn ExplorationPriority>> {
    let spec = name.strip_prefix(PREFIX).unwrap_or(name);
    let object = Python::attach(|py| -> PyResult<Py<PyAny>> {
        let settings = PyDict::new(py);
        for (k, v) in options {
            settings.set_item(k, v)?;
        }
        let made =
            py.import(BRIDGE)?
                .getattr("make_priority")?
                .call1((spec, settings, s.temperature))?;
        Ok(made.unbind())
    })
    .map_err(py_err(name))?;
    Ok(Box::new(PyPriority {
        name: name.to_string(),
        object,
        scores: Vec::new(),
        reason: None,
    }))
}

/// A Python class of `mopt_rs.mapper_plugins` as a priority.
struct PyPriority {
    name: String,
    object: Py<PyAny>,
    scores: Vec<f64>,
    reason: Option<String>,
}

impl ExplorationPriority for PyPriority {
    fn name(&self) -> &str {
        &self.name
    }

    fn select(
        &mut self,
        network: &Network,
        candidates: &[Candidate],
        job: usize,
        rng: &mut Rng,
    ) -> MoptResult<Option<usize>> {
        type Choice = (Option<usize>, Vec<f64>, Option<String>);
        let random = rng.next_f64();
        let (node, scores, reason): Choice = Python::attach(|py| {
            let pool = candidates
                .iter()
                .map(|c| {
                    let n = network.nodes.get(c.node).ok_or_else(|| {
                        pyo3::exceptions::PyIndexError::new_err(format!("node {}", c.node))
                    })?;
                    let d = point_dict(py, &n.system, Some(c.node), &n.label(), c.energy)?;
                    d.set_item("visits", c.visits)?;
                    d.set_item("untried", c.untried)?;
                    Ok(d)
                })
                .collect::<PyResult<Vec<_>>>()?;
            let edges = network
                .ts_edges
                .iter()
                .map(|e| {
                    let d = PyDict::new(py);
                    d.set_item("ts", network.nodes.get(e.ts).map(Node::label))?;
                    d.set_item("energy", network.nodes.get(e.ts).map(|n| n.energy))?;
                    d.set_item("ends", e.ends)?;
                    d.set_item("barriers", e.barriers)?;
                    Ok(d)
                })
                .collect::<PyResult<Vec<_>>>()?;
            let state = PyDict::new(py);
            state.set_item("job", job)?;
            state.set_item("random", random)?;
            state.set_item("edges", edges)?;
            py.import(BRIDGE)?
                .getattr("select")?
                .call1((self.object.clone_ref(py), pool, state))?
                .extract()
        })
        .map_err(py_err(&self.name))?;
        self.scores = scores;
        self.reason = reason;
        // The bridge has checked that the node is one of the candidates.
        Ok(node.and_then(|id| candidates.iter().position(|c| c.node == id)))
    }

    fn last_scores(&self) -> &[f64] {
        &self.scores
    }

    fn reason(&self) -> Option<String> {
        self.reason.clone()
    }
}

/// The method `python:MODULE:CLASS` (`name`) with the settings of the run: `method_path` and
/// `method_path_KEY=VALUE` choose the chain method of its paths, every other `method_KEY` goes
/// to the class.
fn make_method(name: &str, s: &MethodSettings) -> MoptResult<Box<dyn ExplorationMethod>> {
    let spec = name.strip_prefix(PREFIX).unwrap_or(name);
    let path_method = s
        .extra
        .get("path")
        .cloned()
        .unwrap_or_else(|| DEFAULT_PATH_METHOD.to_string());
    let path_settings: Vec<(String, String)> = s
        .extra
        .iter()
        .filter_map(|(k, v)| k.strip_prefix("path_").map(|k| (k.to_string(), v.clone())))
        .collect();
    let fail = py_err(name);
    let object = Python::attach(|py| -> PyResult<Py<PyAny>> {
        let settings = PyDict::new(py);
        for (k, v) in &s.extra {
            if k != "path" && !k.starts_with("path_") {
                settings.set_item(k, v)?;
            }
        }
        let made = py
            .import(BRIDGE)?
            .getattr("make")?
            .call1((spec, settings))?;
        Ok(made.unbind())
    })
    .map_err(fail)?;
    Ok(Box::new(ProposalMethod::new(
        Box::new(PyProposer {
            name: name.to_string(),
            object,
        }),
        &path_method,
        path_settings,
        s.top_n,
    )))
}

/// A Python class of `mopt_rs.mapper_plugins` as a proposer.
struct PyProposer {
    name: String,
    object: Py<PyAny>,
}

/// A point of the network as the Python side sees it.
fn point_dict<'py>(
    py: Python<'py>,
    point: &Configuration,
    id: Option<usize>,
    label: &str,
    energy: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("id", id)?;
    d.set_item("label", label)?;
    d.set_item("energy", energy)?;
    match point {
        Configuration::Structure(sys) => {
            let symbols: Vec<&str> = sys.elements.iter().map(|e| e.symbol()).collect();
            let x = sys.coords_flat_bohr();
            let rows: Vec<[f64; 3]> = (0..sys.n_atoms())
                .map(|a| std::array::from_fn(|c| x[3 * a + c] * Units::BOHR_TO_ANGSTROM))
                .collect();
            let cell: Option<Vec<[f64; 3]>> = sys.active_cell().map(|c| {
                (0..3)
                    .map(|k| {
                        c.lattice_vector(k)
                            .value()
                            .map(|v| v * Units::BOHR_TO_ANGSTROM)
                    })
                    .collect()
            });
            d.set_item("symbols", symbols)?;
            d.set_item("positions", rows)?;
            d.set_item("charge", sys.spin_charge.charge)?;
            d.set_item("multiplicity", sys.spin_charge.multiplicity)?;
            d.set_item("cell", cell)?;
            d.set_item("variables", py.None())?;
        }
        Configuration::Variables(p) => {
            let values: Vec<f64> = p.values.iter().copied().collect();
            d.set_item("variables", values)?;
            d.set_item("names", p.names.as_ref().clone())?;
            d.set_item("symbols", py.None())?;
        }
    }
    Ok(d)
}

/// The point of a proposal: flat positions in Bohr (or the values of the variables), and the
/// lattice vectors in Bohr where it has a cell of its own.
type PyPoint = (Vec<f64>, Option<Vec<f64>>);

/// The configuration of a point of a proposal, like `start`.
fn configuration(start: &Configuration, (flat, cell): &PyPoint) -> MoptResult<Configuration> {
    let mut point = start.with_flat(&Col::from_fn(flat.len(), |i| flat[i]))?;
    if let (Some(cell), Configuration::Structure(sys)) = (cell, &mut point) {
        let periodic = sys.cell.as_ref().map_or([true; 3], |c| c.periodic_axes);
        let v = |k: usize| Vector3::<Bohr>::new([cell[3 * k], cell[3 * k + 1], cell[3 * k + 2]]);
        sys.cell = Some(PeriodicCell::from_lattice_vectors(
            v(0),
            v(1),
            v(2),
            periodic,
        )?);
    }
    Ok(point)
}

impl Proposer for PyProposer {
    fn name(&self) -> &str {
        &self.name
    }

    fn tasks(&self, node: &Node, _network: &Network) -> MoptResult<Vec<Task>> {
        let found: Vec<(String, String, String)> = Python::attach(|py| {
            let d = point_dict(py, &node.system, Some(node.id), &node.label(), node.energy)?;
            py.import(BRIDGE)?
                .getattr("tasks")?
                .call1((self.object.clone_ref(py), d))?
                .extract()
        })
        .map_err(py_err(&self.name))?;
        found
            .into_iter()
            .map(|(key, description, parameters)| {
                Ok(Task {
                    key,
                    description,
                    parameters: JsonValue::parse(&parameters)?,
                })
            })
            .collect()
    }

    fn propose(&self, job: &Job) -> MoptResult<Proposal> {
        type Found = (Vec<PyPoint>, Vec<Vec<PyPoint>>, Vec<String>);
        let (guesses, paths, notes): Found = Python::attach(|py| {
            let task = PyDict::new(py);
            task.set_item("key", &job.task.key)?;
            task.set_item("description", &job.task.description)?;
            let json = py.import("json")?;
            task.set_item(
                "parameters",
                json.getattr("loads")?
                    .call1((job.task.parameters.to_string_compact(),))?,
            )?;
            let d = PyDict::new(py);
            d.set_item("id", job.id)?;
            d.set_item("node", job.node)?;
            d.set_item("task", task)?;
            d.set_item(
                "start",
                point_dict(py, &job.start, Some(job.node), "start", 0.0)?,
            )?;
            py.import(BRIDGE)?
                .getattr("propose")?
                .call1((self.object.clone_ref(py), d))?
                .extract()
        })
        .map_err(py_err(&self.name))?;
        Ok(Proposal {
            guesses: guesses
                .iter()
                .map(|p| configuration(&job.start, p))
                .collect::<MoptResult<_>>()?,
            paths: paths
                .iter()
                .map(|path| {
                    path.iter()
                        .map(|p| configuration(&job.start, p))
                        .collect::<MoptResult<Vec<_>>>()
                })
                .collect::<MoptResult<_>>()?,
            notes,
        })
    }
}
