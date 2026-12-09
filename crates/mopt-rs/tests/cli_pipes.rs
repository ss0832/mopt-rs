//! Results through a pipe into `moledit`, with the program itself: `optmain -print_xyz` (here
//! the transition state of HCN/HNC, which goes on into `ircmain` by the same pipe),
//! `ircmain -print_xyz`, `nebmain -print_xyz` and `freqmain -print_molden` write only their
//! result to standard output, the log to standard error, and `moledit -` makes the page of it
//! (`moledit_stdin_editor.html` beside `moledit_stdin.xyz` or `.molden`). Without the options
//! standard output keeps the log.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const GUESS: &str = "3\n0 1\nC 0.000 0.000 0.000\nN 1.190 0.000 0.000\nH 0.368 1.132 0.000\n";
const PATH: &str = "3\nHCN\nC 0.000 0.000 0.000\nN 1.156 0.000 0.000\nH -1.066 0.000 0.000\n\
3\nbridged\nC 0.000 0.000 0.000\nN 1.190 0.000 0.000\nH 0.368 1.132 0.000\n\
3\nHNC\nC 0.000 0.000 0.000\nN 1.170 0.000 0.000\nH 2.165 0.000 0.000\n";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_pipes_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `mopt ARGS` in `dir` with `input` on standard input: (exit code, standard output, error).
fn mopt(dir: &Path, args: &[&str], input: Option<&str>) -> (i32, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_mopt"))
        .args(args)
        .current_dir(dir)
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the program runs");
    // The input from a thread of its own, so that a large one and the outputs never wait on
    // each other (both outputs are read together by `wait_with_output`).
    let writer = input.map(|text| {
        let mut stdin = child.stdin.take().unwrap();
        let bytes = text.as_bytes().to_vec();
        std::thread::spawn(move || {
            let _ = stdin.write_all(&bytes);
        })
    });
    let out = child.wait_with_output().unwrap();
    if let Some(w) = writer {
        w.join().unwrap();
    }
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The frames of xyz text: every one a count, a comment and that many lines of atoms.
fn frames(text: &str) -> usize {
    let lines: Vec<&str> = text.lines().collect();
    let mut k = 0;
    let mut n = 0;
    while k < lines.len() {
        let count: usize = lines[k]
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("not xyz at line {}: {:?}", k + 1, lines[k]));
        for l in &lines[k + 2..k + 2 + count] {
            assert!(l.split_whitespace().count() >= 4, "{l}");
        }
        k += 2 + count;
        n += 1;
    }
    n
}

/// `moledit -` with `text` on standard input makes its page in `dir`.
fn into_moledit(dir: &Path, text: &str, saved: &str) {
    let (code, out, err) = mopt(dir, &["moledit", "-"], Some(text));
    assert_eq!(code, 0, "{out}\n{err}");
    assert!(dir.join(saved).is_file(), "{saved}");
    let page = std::fs::read_to_string(dir.join("moledit_stdin_editor.html")).unwrap();
    assert!(page.len() > 10_000);
    std::fs::remove_file(dir.join("moledit_stdin_editor.html")).unwrap();
}

#[test]
fn results_go_through_a_pipe_into_moledit() {
    let dir = scratch("all");
    std::fs::write(dir.join("guess.xyz"), GUESS).unwrap();
    std::fs::write(dir.join("path.xyz"), PATH).unwrap();

    // optmain: the transition state, only the structure on standard output.
    let (code, ts, log) = mopt(
        &dir,
        &[
            "optmain",
            "guess.xyz",
            "-os",
            "gfn0xtb",
            "-opt",
            "rsirfo_bofill",
            "-order",
            "1",
            "-fc",
            "1",
            "-tcc",
            "-print_xyz",
        ],
        None,
    );
    assert_eq!(code, 0, "{log}");
    assert_eq!(frames(&ts), 1, "{ts}");
    assert!(log.contains("All calculations were completed"), "{log}");
    assert!(!ts.contains("Optimized structure file path"));
    into_moledit(&dir, &ts, "moledit_stdin.xyz");

    // ircmain from that structure: the whole path, frames.
    std::fs::write(dir.join("ts.xyz"), &ts).unwrap();
    let (code, path, log) = mopt(
        &dir,
        &["ircmain", "ts.xyz", "-os", "gfn0xtb", "-print_xyz"],
        None,
    );
    assert_eq!(code, 0, "{log}");
    assert!(frames(&path) > 5, "{path}");
    into_moledit(&dir, &path, "moledit_stdin.xyz");

    // nebmain: the last chain.
    let (code, chain, log) = mopt(
        &dir,
        &[
            "nebmain",
            "path.xyz",
            "-os",
            "gfn0xtb",
            "-ns",
            "3",
            "-print_xyz",
        ],
        None,
    );
    assert_eq!(code, 0, "{log}");
    assert!(frames(&chain) >= 3, "{chain}");
    into_moledit(&dir, &chain, "moledit_stdin.xyz");

    // freqmain: the Molden file with the modes.
    let (code, molden, log) = mopt(
        &dir,
        &["freqmain", "ts.xyz", "-os", "gfn0xtb", "-print_molden"],
        None,
    );
    assert_eq!(code, 0, "{log}");
    assert!(
        molden.to_ascii_lowercase().contains("[molden format]") && molden.contains("[FREQ]"),
        "{molden}"
    );
    into_moledit(&dir, &molden, "moledit_stdin.molden");
    let (code, _, err) = mopt(
        &dir,
        &[
            "freqmain",
            "ts.xyz",
            "guess.xyz",
            "-os",
            "gfn0xtb",
            "-print_molden",
        ],
        None,
    );
    assert_ne!(code, 0);
    assert!(err.contains("one input"), "{err}");

    // Without the option standard output keeps the log, which moledit refuses with the reason.
    let (code, log, _) = mopt(&dir, &["optmain", "ts.xyz", "-os", "gfn0xtb"], None);
    assert_eq!(code, 0);
    assert!(log.contains("Optimized structure file path"), "{log}");
    let (code, _, err) = mopt(&dir, &["moledit", "-"], Some(&log));
    assert_ne!(code, 0);
    assert!(err.contains("-print_xyz"), "{err}");
    // The other commands do not take the option.
    let (code, _, err) = mopt(
        &dir,
        &["confsearch", "ts.xyz", "-os", "gfn0xtb", "-print_xyz"],
        None,
    );
    assert_ne!(code, 0);
    assert!(err.contains("print_xyz"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A reader that is gone before the result is written: the program ends without a panic and
/// writes its files as always; the usage of `mopt` into a closed pipe does not panic either.
/// An empty pipe into `moledit -` is refused with the reason. (A reader that stops in the
/// middle of a result, `| head -n 1`, is in `a_large_result_goes_through_the_pipe`.)
#[test]
fn a_pipe_closed_early_or_empty_is_no_crash() {
    let dir = scratch("closed");
    std::fs::write(
        dir.join("water.xyz"),
        "3\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n",
    )
    .unwrap();
    for args in [
        vec!["optmain", "water.xyz", "-os", "gfn0xtb", "-print_xyz"],
        vec!["freqmain", "water.xyz", "-os", "gfn0xtb", "-print_molden"],
    ] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_mopt"))
            .args(&args)
            .current_dir(&dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // The reader is gone before the calculation ends: the write meets a closed pipe.
        drop(child.stdout.take());
        let out = child.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {err}");
        assert!(!err.contains("panicked"), "{args:?}: {err}");
        assert!(
            err.contains("All calculations were completed"),
            "{args:?}: {err}"
        );
    }
    // The usage into a pipe that is closed at once.
    let mut child = Command::new(env!("CARGO_BIN_EXE_mopt"))
        .current_dir(&dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let out = child.wait_with_output().unwrap();
    assert!(
        !String::from_utf8_lossy(&out.stderr).contains("panicked"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    // `cat water.xyz | moledit -`: any xyz file, its state line kept.
    let water = std::fs::read_to_string(dir.join("water.xyz")).unwrap();
    into_moledit(&dir, &water, "moledit_stdin.xyz");
    assert_eq!(
        std::fs::read_to_string(dir.join("moledit_stdin.xyz")).unwrap(),
        water
    );
    // An empty pipe.
    let (code, _, err) = mopt(&dir, &["moledit", "-"], Some(""));
    assert_ne!(code, 0);
    assert!(err.contains("empty"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A result larger than the buffer of a pipe (64 KiB): the Molden file of the modes of octane
/// (26 atoms, 72 modes) goes through whole into `moledit -`.
#[test]
fn a_large_result_goes_through_the_pipe() {
    let dir = scratch("large");
    let (code, _, err) = mopt(
        &dir,
        &["moledit", "smiles", "CCCCCCCC", "-o", "octane.xyz"],
        None,
    );
    assert_eq!(code, 0, "{err}");
    let (code, molden, err) = mopt(
        &dir,
        &["freqmain", "octane.xyz", "-os", "gfn0xtb", "-print_molden"],
        None,
    );
    assert_eq!(code, 0, "{err}");
    assert!(molden.len() > 64 * 1024, "{} bytes", molden.len());
    let written = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().is_dir())
        .flat_map(|d| walk(&d.path()))
        .find(|p| p.file_name().is_some_and(|n| n == "octane.molden"))
        .expect("the run wrote octane.molden");
    assert_eq!(std::fs::read_to_string(written).unwrap(), molden);
    into_moledit(&dir, &molden, "moledit_stdin.molden");
    // `| head -n 1` on the same result: one line read, the pipe closed in the middle of the
    // file (it is larger than the buffer of the pipe), and the program ends without a panic.
    // The log goes to a file: a second pipe that nobody reads while the first line is awaited
    // would fill (the log of the run is larger than its buffer) and stop the program for good.
    {
        use std::io::{BufRead, BufReader};
        let log = dir.join("head.err");
        let mut child = Command::new(env!("CARGO_BIN_EXE_mopt"))
            .args(["freqmain", "octane.xyz", "-os", "gfn0xtb", "-print_molden"])
            .current_dir(&dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(std::fs::File::create(&log).unwrap())
            .spawn()
            .unwrap();
        let mut first = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut first)
            .unwrap();
        let status = child.wait().unwrap();
        let err = std::fs::read_to_string(&log).unwrap();
        assert!(first.to_ascii_lowercase().contains("molden"), "{first}");
        assert_eq!(status.code(), Some(0), "{err}");
        assert!(!err.contains("panicked"), "{err}");
        assert!(err.contains("All calculations were completed"), "{err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every file under `dir`.
fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out
}
