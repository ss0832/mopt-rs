//! Ctrl-C while a command or a run of the Python package is going on.
//!
//! Python delivers `KeyboardInterrupt` only to its main thread and only while that thread runs
//! Python code. A run that is all Rust (a built-in calculator) never did so: Ctrl-C had no
//! effect until the run ended. A run with a calculator of Python got the exception inside one
//! of its calculations, which then looked like a calculation that failed (a path search took
//! the image again). Here:
//!
//! - [`interruptible`] runs the work on a thread of its own, while the main thread asks Python
//!   for pending signals ten times a second. On `KeyboardInterrupt` it asks every run of the
//!   process to stop ([`mopt_rs::core_infra::interrupt::request`]), waits until the work has
//!   stopped at its next safe point (the files of the run are written, `--restart` continues),
//!   and raises the exception then. A second Ctrl-C ends the process at once.
//! - [`from_python`] turns a `KeyboardInterrupt` that a calculator or a callback of Python
//!   raised into [`MoptError::Interrupted`], which nothing takes for a failed calculation, and
//!   which goes back to Python as `KeyboardInterrupt` (`err` of the crate root).
//!
//! MultiOptPy: no counterpart (all of MultiOptPy is Python, where Ctrl-C raises
//! `KeyboardInterrupt` wherever the program is).
//!
//! This file is part of mopt-py (the Python interface of mopt-rs).
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use pyo3::exceptions::{PyKeyboardInterrupt, PyRuntimeError};
use pyo3::prelude::*;

use mopt_rs::core_infra::interrupt;
use mopt_rs::error::MoptError;

/// How often the main thread asks Python for pending signals.
const SIGNAL_PACE: Duration = Duration::from_millis(100);
/// How often it looks whether the work is done, in between.
const DONE_PACE: Duration = Duration::from_millis(2);
/// The stack of the thread of the work: that of a main thread (the work ran there up to
/// 2.1.1), and more.
const STACK_BYTES: usize = 64 << 20;
/// The exit code after a second Ctrl-C (128 + SIGINT).
const EXIT_SECOND_INTERRUPT: i32 = 130;

/// The calls of [`interruptible`] that are running (one inside another when a calculator or a
/// plugin of Python starts a run of its own): only the outermost one forgets the request.
static RUNNING: AtomicUsize = AtomicUsize::new(0);

/// The error of Python `e`, raised by `context` (a calculator, a callback): an interruption
/// when it is `KeyboardInterrupt`, else what `otherwise` makes of the message.
pub(crate) fn from_python(
    context: &str,
    e: &PyErr,
    otherwise: impl FnOnce(String) -> MoptError,
) -> MoptError {
    let interrupted = Python::with_gil(|py| e.is_instance_of::<PyKeyboardInterrupt>(py));
    if interrupted {
        MoptError::interrupted(format!(
            "the run was stopped by its user (Ctrl-C, in {context}); what was evaluated is kept, \
             --restart RUN_DIR continues"
        ))
    } else {
        otherwise(format!("{context}: {e}"))
    }
}

/// Whether the user asked the process to stop (Ctrl-C, or a stop file written into the
/// directory a command was started in): for the loops of Python that make many calculations
/// inside one evaluation (a Hessian by differences of an engine of Python), which raise
/// `KeyboardInterrupt` then.
#[pyfunction]
pub(crate) fn stop_requested() -> bool {
    interrupt::requested()
}

/// `body()`, run on a thread of its own with the GIL released here, so that Ctrl-C is seen
/// while it runs (see the module documentation). `Err(KeyboardInterrupt)` after the work has
/// stopped, when the user pressed Ctrl-C.
pub(crate) fn interruptible<T, F>(py: Python<'_>, body: F) -> PyResult<T>
where
    F: FnOnce() -> T + Send,
    T: Send,
{
    RUNNING.fetch_add(1, Ordering::SeqCst);
    let mut seen: Option<PyErr> = None;
    let joined: PyResult<std::thread::Result<T>> = std::thread::scope(|scope| {
        let handle = std::thread::Builder::new()
            .name("mopt-run".to_string())
            .stack_size(STACK_BYTES)
            .spawn_scoped(scope, body)
            .map_err(|e| PyRuntimeError::new_err(format!("no thread for the run: {e}")))?;
        loop {
            let done = py.allow_threads(|| {
                let since = Instant::now();
                while !handle.is_finished() && since.elapsed() < SIGNAL_PACE {
                    std::thread::sleep(DONE_PACE);
                }
                handle.is_finished()
            });
            if done {
                break;
            }
            // Only the main thread of Python gets signals; on another thread this is nothing.
            if let Err(e) = py.check_signals() {
                if !e.is_instance_of::<PyKeyboardInterrupt>(py) {
                    // Another exception of a signal handler of the user: it is theirs, after
                    // the run has stopped.
                    interrupt::request("a signal handler of Python raised an exception");
                    seen.get_or_insert(e);
                    continue;
                }
                if seen.is_some() || !interrupt::request("Ctrl-C") {
                    eprintln!("Second interrupt: exiting at once.");
                    std::process::exit(EXIT_SECOND_INTERRUPT);
                }
                eprintln!(
                    "Interrupt received: the run stops at its next safe point and can be \
                     continued with --restart RUN_DIR. Press Ctrl-C again to exit at once."
                );
                seen = Some(e);
            }
        }
        Ok(py.allow_threads(|| handle.join()))
    });
    let outermost = RUNNING.fetch_sub(1, Ordering::SeqCst) == 1;
    if seen.is_some() && outermost {
        // The stop is done: the next run of this interpreter starts without it.
        interrupt::reset();
    }
    let value = match joined? {
        Ok(value) => value,
        // A panic of the work goes on as one.
        Err(payload) => std::panic::resume_unwind(payload),
    };
    match seen {
        Some(e) => Err(e),
        None => Ok(value),
    }
}
