//! The energy decomposition of fragments (`mopt_rs::cli::edamain`,
//! `mopt_rs::workflow::fragment_analysis`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-py (the Python interface of mopt-rs).
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::err;

/// Run `edamain` with `args` (as on the command line, without the program name) and return, for
/// every input, its run directory, its fragments (atoms from 0), what the distortion is counted
/// from, and the analysis of every structure (Hartree, Bohr, e; the arc length in amu^(1/2) Bohr).
#[pyfunction]
#[pyo3(signature = (args, console = true, base = None))]
fn run_edamain<'py>(
    py: Python<'py>,
    args: Vec<String>,
    console: bool,
    base: Option<std::path::PathBuf>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    use mopt_rs::cli::edamain;
    use mopt_rs::core_infra::log::Level;
    let registry = super::pycalc::python_registry();
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let config = edamain::config_from_cli(&refs).map_err(err)?;
    let level = console.then_some(Level::Info);
    let base = base.unwrap_or_else(|| std::path::PathBuf::from("."));
    let runs = super::interrupt::interruptible(py, || {
        edamain::run_with(&config, &base, level, &registry)
    })?
    .map_err(err)?;
    let mut all = Vec::with_capacity(runs.len());
    for run in runs {
        let d = PyDict::new(py);
        d.set_item("directory", run.directory.to_string_lossy().into_owned())?;
        let mut fragments = Vec::with_capacity(run.fragments.len());
        for (k, f) in run.fragments.iter().enumerate() {
            let x = PyDict::new(py);
            x.set_item("atoms", f.atoms.clone())?;
            x.set_item("charge", f.spin_charge.charge)?;
            let m = i64::from(f.spin_charge.multiplicity);
            x.set_item("multiplicity", if f.beta { -m } else { m })?;
            if let Some(r) = run.analysis.references.get(k) {
                x.set_item("reference_energy", r.energy)?;
                x.set_item("reference_converged", r.converged)?;
                let c = r.system.coords_flat_bohr();
                x.set_item(
                    "reference_coordinates",
                    (0..c.nrows()).map(|i| c[i]).collect::<Vec<f64>>(),
                )?;
            }
            fragments.push(x);
        }
        d.set_item("fragments", fragments)?;
        let mut structures = Vec::with_capacity(run.numbers.len());
        for (k, s) in run.analysis.structures.iter().enumerate() {
            let x = PyDict::new(py);
            x.set_item("number", run.numbers[k])?;
            x.set_item("arc_length", run.coordinate[k])?;
            x.set_item("energy", s.energy)?;
            x.set_item("fragment_energies", s.fragments.clone())?;
            x.set_item("strain", s.strain.clone())?;
            x.set_item("interaction", s.interaction())?;
            x.set_item("relative_energy", s.relative_energy())?;
            x.set_item("distances", s.distances.clone())?;
            if let Some(t) = &s.terms {
                let p = PyDict::new(py);
                p.set_item("electrostatic", t.parts.electrostatic)?;
                p.set_item("exchange_repulsion", t.parts.exchange_repulsion)?;
                p.set_item("orbital", t.parts.orbital)?;
                p.set_item("dispersion", t.parts.dispersion)?;
                x.set_item("parts", p)?;
                x.set_item("charge_shift", t.charge_shift.clone())?;
                let states = PyDict::new(py);
                for state in &t.states {
                    let terms = PyDict::new(py);
                    for (name, value) in &state.terms {
                        terms.set_item(*name, *value)?;
                    }
                    states.set_item(&state.state, terms)?;
                }
                x.set_item("states", states)?;
            }
            structures.push(x);
        }
        d.set_item("structures", structures)?;
        all.push(d);
    }
    Ok(all)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_edamain, m)?)
}
