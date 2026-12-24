//! Leveled logging to the console and to files at the same time.
//!
//! A [`Logger`] writes every message to all of its sinks whose level admits it, e.g. the console
//! at `Info` and a job log file at `Debug`. Sinks are pluggable ([`LogSink`]); [`MemorySink`] keeps
//! lines for tests. Loggers are cheap to clone and can be shared between threads.
//!
//! MultiOptPy: `optimization.py:RunLogger` and the `print` calls of `Optimize._print_info`.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::error::{MoptError, MoptResult};

/// Message severity, from most to least severe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    /// Failures.
    Error,
    /// Problems that do not stop the run.
    Warn,
    /// Normal progress output.
    Info,
    /// Details for diagnosis.
    Debug,
}

impl Level {
    /// Parse `error`, `warn`/`warning`, `info`, or `debug` (case-insensitive).
    pub fn parse(s: &str) -> MoptResult<Self> {
        match s.to_ascii_lowercase().as_str() {
            "error" => Ok(Self::Error),
            "warn" | "warning" => Ok(Self::Warn),
            "info" => Ok(Self::Info),
            "debug" => Ok(Self::Debug),
            other => Err(MoptError::parse(format!("unknown log level '{other}'"))),
        }
    }

    fn prefix(self) -> &'static str {
        match self {
            Self::Error => "Error: ",
            Self::Warn => "Warning: ",
            Self::Info | Self::Debug => "",
        }
    }
}

/// Destination of log lines.
pub trait LogSink: Send {
    /// Write one line (without trailing newline).
    fn write_line(&mut self, level: Level, line: &str) -> std::io::Result<()>;

    /// Flush buffered output.
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }

    /// Told that a whole message of `level` was written: by default it is flushed at once.
    /// A sink for which a flush is costly may wait ([`FileSink`]).
    fn message_done(&mut self, level: Level) -> std::io::Result<()> {
        let _ = level;
        self.flush()
    }
}

/// The longest that lines written to a file by a run may wait in memory before they are
/// written out, where several are written within that time: the log, the trajectory, and the
/// profiles of an optimization. A write is cheap on a local Linux disk, but on a Windows disk
/// seen from WSL or on a network disk every single one is a round trip of one to two
/// milliseconds, and the half dozen an iteration made added up to about 14 ms per iteration,
/// twenty times the calculation itself with a fast calculator. With a calculator that takes
/// longer than this per evaluation nothing changes: every message is written when it is made.
pub const WRITE_PACE: std::time::Duration = std::time::Duration::from_millis(200);

/// Whether the console writes every line to standard error ([`console_to_stderr`]).
static CONSOLE_TO_STDERR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Send the lines of every console sink to standard error (`on`), or the usual lines back to
/// standard output: for an option that writes a result to standard output for a pipe
/// (`optmain -print_xyz | moledit -`), which the log must not mix with.
pub fn console_to_stderr(on: bool) {
    CONSOLE_TO_STDERR.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn console_on_stderr() -> bool {
    CONSOLE_TO_STDERR.load(std::sync::atomic::Ordering::Relaxed)
}

/// Standard output (standard error for errors and warnings, and for every line while
/// [`console_to_stderr`] is on).
///
/// The lines of a message for standard output are collected and written together when the
/// message is whole: standard output is written line by line otherwise, and the 20 to 30
/// lines of an iteration were as many writes. Where the output of a run is sent to a file on
/// a Windows disk seen from WSL or on a network disk (`optmain ... > out.log`), each of them
/// is a round trip of about half a millisecond, which came to 12 ms per iteration: more than
/// anything else a run did with a fast calculator (up to 2.1.1).
#[derive(Debug, Default)]
pub struct ConsoleSink {
    /// The lines of the message being written, for standard output.
    pending: String,
}

impl ConsoleSink {
    fn write_pending(&mut self) -> std::io::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        if console_on_stderr() {
            let mut err = std::io::stderr().lock();
            let written = err.write_all(self.pending.as_bytes());
            self.pending.clear();
            written?;
            return err.flush();
        }
        let mut out = std::io::stdout().lock();
        let written = out.write_all(self.pending.as_bytes());
        self.pending.clear();
        written?;
        out.flush()
    }
}

impl LogSink for ConsoleSink {
    fn write_line(&mut self, level: Level, line: &str) -> std::io::Result<()> {
        if level <= Level::Warn {
            // In the order in which they were said: what waits goes out first.
            self.write_pending()?;
            writeln!(std::io::stderr().lock(), "{}{line}", level.prefix())
        } else {
            self.pending.push_str(line);
            self.pending.push('\n');
            Ok(())
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.write_pending()?;
        if console_on_stderr() {
            std::io::stderr().flush()
        } else {
            std::io::stdout().flush()
        }
    }
}

impl Drop for ConsoleSink {
    fn drop(&mut self) {
        let _ = self.write_pending();
    }
}

/// A log file (appended to).
#[derive(Debug)]
pub struct FileSink {
    out: BufWriter<File>,
    /// When the file was written out last ([`WRITE_PACE`]).
    written: std::time::Instant,
    /// When the run of this log began: the log ends with its wall-clock time and the time of
    /// its end ([`RUN_LOG`]; `None`: any other file).
    run: Option<std::time::Instant>,
}

/// The name of the log of a run directory (`autots.log` for `run_autots`). However the run ends
/// (completed, interrupted, with an error), the last lines of the file are its wall-clock time
/// and the time of its end ([`crate::core_infra::clock::end_lines`]).
pub const RUN_LOG: &str = "mopt.log";

impl FileSink {
    /// Open `path` for appending, creating parent directories.
    pub fn append(path: impl AsRef<Path>) -> MoptResult<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self {
            out: BufWriter::new(file),
            written: std::time::Instant::now(),
            run: path
                .file_name()
                .is_some_and(|n| n == RUN_LOG || n == "autots.log")
                .then(std::time::Instant::now),
        })
    }
}

impl Drop for FileSink {
    fn drop(&mut self) {
        if let Some(start) = self.run {
            let _ = writeln!(self.out, "{}", super::clock::end_lines(start));
        }
        let _ = self.out.flush();
    }
}

impl LogSink for FileSink {
    fn write_line(&mut self, level: Level, line: &str) -> std::io::Result<()> {
        // A log is sent on with a question: it does not carry the name of the home directory.
        writeln!(
            self.out,
            "{}{}",
            level.prefix(),
            super::paths::hide_home(line)
        )
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.written = std::time::Instant::now();
        self.out.flush()
    }

    /// A message is in the file whole when this returns, unless the one before was written
    /// out less than [`WRITE_PACE`] ago: then it waits for the next message, for a warning or
    /// an error (written out at once), for [`Logger::flush`], or for the end of the run (the
    /// file is written out when it is closed). Up to 2.1.1 every message was written out.
    fn message_done(&mut self, level: Level) -> std::io::Result<()> {
        if level <= Level::Warn || self.written.elapsed() >= WRITE_PACE {
            self.flush()
        } else {
            Ok(())
        }
    }
}

/// Lines kept in memory (tests, embedding applications).
#[derive(Debug, Clone, Default)]
pub struct MemorySink {
    lines: Arc<Mutex<Vec<(Level, String)>>>,
}

impl MemorySink {
    /// Empty sink.
    pub fn new() -> Self {
        Self::default()
    }

    /// Lines written so far.
    pub fn lines(&self) -> Vec<(Level, String)> {
        self.lines.lock().map(|l| l.clone()).unwrap_or_default()
    }
}

impl LogSink for MemorySink {
    fn write_line(&mut self, level: Level, line: &str) -> std::io::Result<()> {
        if let Ok(mut l) = self.lines.lock() {
            l.push((level, line.to_string()));
        }
        Ok(())
    }
}

struct Entry {
    max_level: Level,
    sink: Box<dyn LogSink>,
}

/// Messages left by code that has no logger of its own, for the log of the run.
static NOTICES: Mutex<Vec<(Level, String)>> = Mutex::new(Vec::new());

/// Leave `msg` at `level` for the log of the run, from code that has no logger (a term of
/// the surface, the reader of an option): the next message that a logger with a sink writes
/// in this process is preceded by it. A run always writes further messages; one left after
/// the last of them is not written. In the unit tests of the crate nothing is left: they
/// share one process and compare the lines of their own loggers.
pub fn notice(level: Level, msg: &str) {
    if cfg!(test) {
        return;
    }
    if let Ok(mut pending) = NOTICES.lock() {
        pending.push((level, msg.to_string()));
    }
}

fn take_notices() -> Vec<(Level, String)> {
    NOTICES
        .lock()
        .map(|mut pending| std::mem::take(&mut *pending))
        .unwrap_or_default()
}

/// Logger writing to several sinks.
#[derive(Clone, Default)]
pub struct Logger {
    entries: Arc<Mutex<Vec<Entry>>>,
}

impl std::fmt::Debug for Logger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = self.entries.lock().map(|e| e.len()).unwrap_or(0);
        f.debug_struct("Logger").field("sinks", &n).finish()
    }
}

impl Logger {
    /// Logger without sinks (discards everything).
    pub fn silent() -> Self {
        Self::default()
    }

    /// Logger printing to the console up to `level`.
    pub fn console(level: Level) -> Self {
        let l = Self::default();
        l.add_sink(level, Box::new(ConsoleSink::default()));
        l
    }

    /// Add `sink` receiving messages up to `max_level`.
    pub fn add_sink(&self, max_level: Level, sink: Box<dyn LogSink>) {
        if let Ok(mut e) = self.entries.lock() {
            e.push(Entry { max_level, sink });
        }
    }

    /// Also write messages up to `max_level` to the file at `path` (appending).
    pub fn add_file(&self, path: impl AsRef<Path>, max_level: Level) -> MoptResult<()> {
        self.add_sink(max_level, Box::new(FileSink::append(path)?));
        Ok(())
    }

    /// Write `msg` (possibly several lines) at `level`. The messages left with [`notice`]
    /// since the last message of any logger are written first.
    pub fn log(&self, level: Level, msg: &str) {
        let Ok(mut entries) = self.entries.lock() else {
            return;
        };
        if !entries.is_empty() {
            for (at, pending) in take_notices() {
                for e in entries.iter_mut().filter(|e| at <= e.max_level) {
                    for line in pending.lines() {
                        let _ = e.sink.write_line(at, line);
                    }
                    let _ = e.sink.message_done(at);
                }
            }
        }
        for e in entries.iter_mut().filter(|e| level <= e.max_level) {
            for line in msg.lines() {
                // A failing sink (closed pipe, full disk) must not abort the computation.
                let _ = e.sink.write_line(level, line);
            }
            if msg.is_empty() {
                let _ = e.sink.write_line(level, "");
            }
            // A message is written whole: one write for its lines instead of one per line (the
            // structure of an iteration is one message of many lines). It is in the file when
            // the call returns, for users following a running job and for a run that is
            // killed, except where messages follow each other faster than `WRITE_PACE`.
            let _ = e.sink.message_done(level);
        }
    }

    /// `log(Error, msg)`.
    pub fn error(&self, msg: &str) {
        self.log(Level::Error, msg);
    }

    /// `log(Warn, msg)`.
    pub fn warn(&self, msg: &str) {
        self.log(Level::Warn, msg);
    }

    /// `log(Info, msg)`.
    pub fn info(&self, msg: &str) {
        self.log(Level::Info, msg);
    }

    /// `log(Debug, msg)`.
    pub fn debug(&self, msg: &str) {
        self.log(Level::Debug, msg);
    }

    /// Flush all sinks.
    pub fn flush(&self) {
        if let Ok(mut entries) = self.entries.lock() {
            for e in entries.iter_mut() {
                let _ = e.sink.flush();
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn levels_and_multiple_sinks() {
        let (all, info) = (MemorySink::new(), MemorySink::new());
        let log = Logger::silent();
        log.add_sink(Level::Debug, Box::new(all.clone()));
        log.add_sink(Level::Info, Box::new(info.clone()));
        log.debug("detail");
        log.info("a\nb");
        log.warn("careful");
        assert_eq!(all.lines().len(), 4);
        assert_eq!(info.lines().len(), 3);
        assert_eq!(info.lines()[0], (Level::Info, "a".to_string()));
    }

    #[test]
    fn the_log_of_a_run_ends_with_its_time() {
        let dir = std::env::temp_dir().join(format!("mopt_log_end_{}", std::process::id()));
        let path = dir.join(RUN_LOG);
        let log = Logger::silent();
        log.add_file(&path, Level::Info).unwrap();
        log.info("first");
        // A clone (a worker) that ends does not end the log.
        drop(log.clone());
        log.warn("second");
        drop(log);
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 4, "{text}");
        assert!(lines[2].starts_with("Total wall-clock time: "));
        assert!(lines[3].starts_with("Ended at: ") && lines[3].ends_with(" GMT (UTC+00:00)"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn file_sink_appends() {
        let dir = std::env::temp_dir().join(format!("mopt_log_test_{}", std::process::id()));
        let path = dir.join("job.log");
        let _ = std::fs::remove_file(&path);
        let log = Logger::silent();
        log.add_file(&path, Level::Info).unwrap();
        log.info("first");
        log.warn("second");
        log.debug("hidden");
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text, "first\nWarning: second\n");
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// A number as Python prints a float, which is how MultiOptPy's console shows numbers it
/// does not format: the shortest digits that give the number back, `.0` after a whole
/// number, and an exponent with a sign and two digits below `1e-4` and from `1e16` on
/// (`0.5`, `2.0`, `8.517104648778046e-07`).
pub fn python_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let magnitude = x.abs();
    if magnitude != 0.0 && !(1e-4..1e16).contains(&magnitude) {
        let text = format!("{x:e}");
        let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
        let (sign, digits) = match exponent.strip_prefix('-') {
            Some(digits) => ('-', digits),
            None => ('+', exponent),
        };
        return format!("{mantissa}e{sign}{digits:0>2}");
    }
    let text = format!("{x}");
    if text.contains('.') {
        text
    } else {
        format!("{text}.0")
    }
}

#[cfg(test)]
mod python_float_tests {
    use super::python_float;

    #[test]
    fn numbers_look_as_in_python() {
        for (x, expected) in [
            (0.5, "0.5"),
            (2.0, "2.0"),
            (0.0, "0.0"),
            (-3.0, "-3.0"),
            (0.1 + 0.2, "0.30000000000000004"),
            (8.517104648778046e-7, "8.517104648778046e-07"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1e16, "1e+16"),
            (1.5e300, "1.5e+300"),
            (123456789012345.0, "123456789012345.0"),
            (f64::INFINITY, "inf"),
        ] {
            assert_eq!(python_float(x), expected);
        }
        assert_eq!(python_float(f64::NAN), "nan");
    }
}
