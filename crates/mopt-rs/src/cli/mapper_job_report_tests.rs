//! Tests of the page of a job of `run_mapper`: the points of `steps.csv` with and without the
//! energies with the bias potentials, the page of a job that runs and of one that was told
//! (its transition state with the animation of its mode, its IRC, its minima), and the modes
//! written when the job is told.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used)]

use super::*;
use crate::domain::{positions, Angstrom, Element, SpinCharge};
use crate::workflow::mapper::network::{ElectronicState, IrcSide, Level, NodeKind, Origin, TsEdge};
use crate::workflow::mapper::{FoundReaction, Stationary};

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mopt_mapper_job_report_{name}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("jobs/job_000000")).unwrap();
    dir
}

fn triangle(x: f64) -> MolecularSystem {
    MolecularSystem::new(
        vec![Element::from_atomic_number(18).unwrap(); 3],
        &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [x, 3.3, 0.0]]),
        SpinCharge::default(),
        None,
    )
    .unwrap()
}

fn node(kind: NodeKind, x: f64, kcal: f64) -> Node {
    let sys = triangle(x);
    let state = ElectronicState::of(&sys, 0);
    let mut n = Node::new(
        kind,
        Level::Exploration,
        sys.into(),
        kcal * Units::KCAL_MOL_TO_HARTREE,
        state,
        Origin::default(),
    );
    n.origin.job = Some(0);
    n
}

/// EQ0 (0) and EQ1 (2 kcal/mol), joined by TS0 (10 kcal/mol, one imaginary mode) that job 0
/// found from EQ0, with its IRC.
fn network() -> Network {
    let h = Units::KCAL_MOL_TO_HARTREE;
    let mut net = Network::new(vec![Element::from_atomic_number(18).unwrap(); 3]);
    let a = net.add_node(node(NodeKind::Minimum, 1.9, 0.0)).unwrap();
    let b = net.add_node(node(NodeKind::Minimum, 2.6, 2.0)).unwrap();
    let mut t = node(NodeKind::TransitionState, 2.2, 10.0);
    t.frequencies = Some(vec![-50.0, 20.0, 30.0]);
    let ts = net.add_node(t).unwrap();
    let side = |name: &str, e: [f64; 2]| IrcSide {
        name: name.to_string(),
        arc_lengths: vec![0.2, 0.8],
        energies: vec![e[0] * h, e[1] * h],
        end: "converged".to_string(),
        transverse: Vec::new(),
    };
    net.add_ts_edge(TsEdge {
        id: 0,
        level: Level::Exploration,
        ts,
        ends: [a, b],
        barriers: [10.0 * h, 8.0 * h],
        imaginary_wavenumber: Some(-50.0),
        irc: IrcPath {
            sides: vec![side("backward", [9.0, 1.0]), side("forward", [9.5, 3.0])],
            file: Some("paths/TS000000_irc.xyz".to_string()),
            possible_bifurcations: Vec::new(),
        },
        job: Some(0),
    })
    .unwrap();
    net.jobs.push(JobRecord {
        id: 0,
        node: a,
        method: "afir".to_string(),
        task: "afir:1:2".to_string(),
        description: "AFIR between atoms 1 and 3".to_string(),
        status: JobStatus::Done,
        new_nodes: vec![b, ts],
        new_edges: vec![0],
        found_new: true,
        found_lower: false,
        trajectory: None,
    });
    net
}

/// The stage `AFIR path` of three points, the energies with the bias rising above those
/// without it (`biased`: with the column of the bias).
fn steps(dir: &Path, biased: bool) {
    let mut text = if biased {
        format!("{STEPS_HEADER}\n")
    } else {
        "frame,label,energy_hartree\n".to_string()
    };
    for (k, (e, b)) in [(0.0, 0.01), (0.001, 0.02), (0.004, 0.035)]
        .iter()
        .enumerate()
    {
        if biased {
            let _ = writeln!(
                text,
                "{},\"AFIR path, a \"\"test\"\" iteration {k}\",{e},{b}",
                k + 1
            );
        } else {
            let _ = writeln!(
                text,
                "{},\"AFIR path, a \"\"test\"\" iteration {k}\",{e}",
                k + 1
            );
        }
    }
    fs::write(dir.join(STEPS_FILE), text).unwrap();
}

#[test]
fn the_points_are_read_with_and_without_the_bias() {
    let dir = scratch("steps");
    let job = dir.join("jobs/job_000000");
    steps(&job, true);
    let s = stages(&job.join(STEPS_FILE));
    assert_eq!(s.len(), 1);
    assert_eq!(s[0].name, "AFIR path, a \"test\"");
    assert_eq!(s[0].energies, vec![0.0, 0.001, 0.004]);
    assert_eq!(s[0].biased, vec![Some(0.01), Some(0.02), Some(0.035)]);
    assert!(s[0].has_bias());
    // An older run: one energy per point, no bias.
    steps(&job, false);
    let s = stages(&job.join(STEPS_FILE));
    assert_eq!(s[0].energies, vec![0.0, 0.001, 0.004]);
    assert!(s[0].biased.iter().all(Option::is_none) && !s[0].has_bias());
    // A row being written is left out.
    let mut text = fs::read_to_string(job.join(STEPS_FILE)).unwrap();
    text.push_str("4,\"AFIR path");
    fs::write(job.join(STEPS_FILE), text).unwrap();
    assert_eq!(stages(&job.join(STEPS_FILE))[0].energies.len(), 3);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_page_of_a_told_job_has_its_transition_state_mode_and_irc() {
    let dir = scratch("told");
    let job = dir.join("jobs/job_000000");
    steps(&job, true);
    let net = network();
    // The mode written when the job was told.
    let mode = NormalMode {
        wavenumber: -50.0,
        displacement: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    };
    let reaction = FoundReaction {
        ts: Stationary {
            index_wavenumbers: None,
            system: triangle(2.2).into(),
            energy: 0.0,
            wavenumbers: None,
            dissociation: None,
        },
        imaginary_wavenumber: Some(-50.0),
        ends: [None, None],
        branches: Vec::new(),
        saddle_ends: [None, None],
        bifurcation_ends: Vec::new(),
        mode: Some(mode),
    };
    let outcome = JobOutcome {
        reactions: vec![reaction],
        ..JobOutcome::default()
    };
    let told = Told {
        new_edges: vec![(0, 0)],
        ..Told::default()
    };
    write_modes(&job, &net, &outcome, &told).unwrap();
    let rows = modes(&job);
    assert_eq!(rows, vec![(2, -50.0, "ts_mode_TS0.molden".to_string())]);
    // The Molden file holds the structure and the mode.
    let molden = crate::io::molden::read_molden_file(&job.join("ts_mode_TS0.molden")).unwrap();
    let read = molden.modes.unwrap();
    assert_eq!(read.wavenumbers, vec![-50.0]);
    assert_eq!(read.displacements[0][6], 1.0);
    // The atom that moves is 0.3 Angstrom away at a quarter of the period of the animation.
    let frames = mode_animation(&job.join("ts_mode_TS0.molden")).unwrap();
    assert_eq!(frames.lines().count(), MODE_FRAMES * 5);
    let x = |frame: usize| -> f64 {
        frames
            .lines()
            .nth(5 * frame + 4)
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap()
    };
    let most = (0..MODE_FRAMES)
        .map(|k| (x(k) - x(0)).abs())
        .fold(0.0, f64::max);
    assert!((most - 0.3).abs() < 0.01, "{most}");
    // The IRC path of the run directory.
    fs::create_dir_all(dir.join("paths")).unwrap();
    fs::write(
        dir.join("paths/TS000000_irc.xyz"),
        "3\nback\nAr 0 0 0\nAr 3.8 0 0\nAr 1.9 3.3 0\n3\nts\nAr 0 0 0\nAr 3.8 0 0\nAr 2.2 3.3 0\n",
    )
    .unwrap();
    write(
        &job,
        0,
        "AFIR between atoms 1 and 3",
        "Finished",
        false,
        Some(&net),
    )
    .unwrap();
    let html = fs::read_to_string(job.join("job_report.html")).unwrap();
    for part in [
        "class=\"topbar glass\"",
        "data-theme-choice=\"dark\"",
        "id=\"summary\"",
        "<th>barrier from end 1</th>",
        "<span class=\"pill ok\">transition state</span>",
        "<td class=\"num\">10.00</td><td class=\"num\">8.00</td><td class=\"num\">2.00</td>",
        "Energy diagram of the transition states of the job",
        "with the bias (shifted)",
        "id=\"step3\"",
        "TS0: the imaginary mode, 50.0i cm⁻¹ (animated).",
        "Energy along the IRC of TS0",
        "From EQ0 through TS0 to EQ1 (animated).",
        "id=\"minima\"",
        "<td>EQ1</td>",
        "id=\"evaluations\"",
        "window.moptViewer",
    ] {
        assert!(html.contains(part), "{part}");
    }
    // What the page of 2.1.1 linked is linked: the file of the whole IRC path (the priorities
    // of the queue only where the run has them).
    assert!(html.contains("<a href=\"../../paths/TS000000_irc.xyz\">The whole IRC path</a>"));
    assert!(!html.contains("queue_priority.log") && !html.contains("warning(s) of the job"));
    // Without the column of the bias (an older run): one curve, and the page still stands.
    // A warning of the job is in view (not folded away), and the queue is linked once the
    // run has written it.
    steps(&job, false);
    let mut warned = net.clone();
    warned
        .warnings
        .push(crate::workflow::mapper::network::NetworkWarning {
            job: Some(0),
            message: "the transition-state search from guess 2 did not converge".to_string(),
        });
    fs::write(dir.join("queue_priority.log"), "queue\n").unwrap();
    write(&job, 0, "AFIR", "Finished", false, Some(&warned)).unwrap();
    let html = fs::read_to_string(job.join("job_report.html")).unwrap();
    assert!(!html.contains("with the bias (shifted)") && html.contains("id=\"step3\""));
    assert!(html.contains(
        "<p class=\"warn\">1 warning(s) of the job:</p><ul><li>the transition-state search \
         from guess 2 did not converge</li></ul>"
    ));
    assert!(html.contains("<a href=\"../../queue_priority.log\">Queue priority</a>"));
    // The index in the same style.
    index(
        &dir,
        &BTreeMap::from([(0, IndexRow::told(&net, 0).unwrap())]),
    )
    .unwrap();
    let list = fs::read_to_string(dir.join("jobs/index.html")).unwrap();
    assert!(list.contains("class=\"topbar glass\"") && list.contains("job_000000/job_report.html"));
    assert!(list.contains("<span class=\"pill ok\">done</span>"));
    // Nothing runs: the page is not loaded again.
    assert!(!list.contains("http-equiv=\"refresh\"") && !list.contains("Running now"));
    assert!(list.contains("1 job page(s): 0 running, 1 done, 0 failed"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_page_of_a_running_job_shows_what_its_files_have() {
    let dir = scratch("running");
    let job = dir.join("jobs/job_000000");
    // Not even a point yet.
    write(&job, 0, "AFIR", "Started", false, None).unwrap();
    let html = fs::read_to_string(job.join("job_report.html")).unwrap();
    assert!(html.contains("No point of the job has been saved yet"));
    steps(&job, true);
    write(&job, 0, "AFIR", "In progress", false, None).unwrap();
    let html = fs::read_to_string(job.join("job_report.html")).unwrap();
    assert!(html.contains("has not been told yet") && html.contains("In progress"));
    assert!(html.contains("Energy along AFIR path") && !html.contains("id=\"step3\""));
    let _ = fs::remove_dir_all(&dir);
}
