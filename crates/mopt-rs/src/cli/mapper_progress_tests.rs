//! Tests of the live reports of `run_mapper`: the index of the jobs says where every job is,
//! also while others run.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.2).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used)]

use super::*;
use crate::core_infra::json::JsonValue;
use crate::domain::{positions, Angstrom, Element, MolecularSystem, SpinCharge};
use crate::workflow::mapper::network::{ElectronicState, JobRecord, Level, Node, NodeKind, Origin};
use crate::workflow::mapper::Task;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mopt_mapper_progress_{name}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn pair() -> MolecularSystem {
    MolecularSystem::new(
        vec![Element::from_atomic_number(18).unwrap(); 2],
        &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]),
        SpinCharge::default(),
        None,
    )
    .unwrap()
}

fn network() -> Network {
    let mut net = Network::new(vec![Element::from_atomic_number(18).unwrap(); 2]);
    let sys = pair();
    let state = ElectronicState::of(&sys, 0);
    net.add_node(Node::new(
        NodeKind::Minimum,
        Level::Exploration,
        sys.into(),
        0.0,
        state,
        Origin::default(),
    ))
    .unwrap();
    net
}

fn job(id: usize) -> Job {
    Job {
        id,
        node: 0,
        task: Task {
            key: format!("afir:{id}"),
            description: format!("AFIR number {id}"),
            parameters: JsonValue::Null,
        },
        start: pair().into(),
        state: 0,
        roots: Vec::new(),
    }
}

fn tell(net: &mut Network, id: usize, status: JobStatus) {
    net.jobs.push(JobRecord {
        id,
        node: 0,
        method: "afir".to_string(),
        task: format!("afir:{id}"),
        description: format!("AFIR number {id}"),
        status,
        new_nodes: Vec::new(),
        new_edges: Vec::new(),
        found_new: false,
        found_lower: false,
        trajectory: None,
    });
}

/// The cells of the row of job `id` in the table of all jobs of the index.
fn row(dir: &Path, id: usize) -> String {
    let html = std::fs::read_to_string(dir.join("jobs/index.html")).unwrap();
    let all = html.split("id=\"jobs\"").nth(1).unwrap().to_string();
    let start = all.find(&format!(">Job {id}</a>")).unwrap();
    all[start..start + all[start..].find("</tr>").unwrap()].to_string()
}

fn page(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("jobs/index.html")).unwrap()
}

#[test]
fn the_index_keeps_the_state_of_every_job_while_others_start_and_run() {
    let dir = scratch("index");
    let mut net = network();
    let mut progress = JobProgress::new(&dir, false);
    progress.after_inputs(&net).unwrap();
    let (first, second, third) = (job(0), job(1), job(2));
    progress.on_start(&Source::Job(&first)).unwrap();
    progress.on_start(&Source::Job(&second)).unwrap();
    for (k, label) in ["AFIR path point 1", "AFIR path point 2"]
        .iter()
        .enumerate()
    {
        progress
            .on_frame_energies(
                &Source::Job(&first),
                &pair().into(),
                0.001 * k as f64,
                None,
                label,
            )
            .unwrap();
    }
    // Both run; the row of the first says what it does, from which node.
    assert!(page(&dir).contains("2 job page(s): 2 running, 0 done, 0 failed"));
    assert!(page(&dir).contains("http-equiv=\"refresh\" content=\"30\""));
    let text = row(&dir, 0);
    assert!(
        text.contains("<td>EQ0</td>")
            && text.contains(">running<")
            && text.contains("AFIR path · 1 point(s)"),
        "{text}"
    );
    // The first ends, and waits for the second.
    progress.on_end(&Source::Job(&first)).unwrap();
    let text = row(&dir, 0);
    assert!(
        text.contains("ended, not told yet") && text.contains("2 point(s)"),
        "{text}"
    );
    // Both are told; the start of the next job does not take their states away (2.2.1 wrote
    // the index without the network then: every job was shown as running).
    tell(&mut net, 0, JobStatus::Done);
    tell(&mut net, 1, JobStatus::Failed("no path".to_string()));
    progress.after_batch(&net, &[0, 1]).unwrap();
    assert!(!page(&dir).contains("http-equiv=\"refresh\""));
    progress.on_start(&Source::Job(&third)).unwrap();
    assert!(page(&dir).contains("3 job page(s): 1 running, 1 done, 1 failed"));
    assert!(row(&dir, 0).contains("<span class=\"pill ok\">done</span>"));
    let text = row(&dir, 1);
    assert!(
        text.contains("<span class=\"pill bad\">failed</span>") && text.contains("no path"),
        "{text}"
    );
    assert!(row(&dir, 2).contains(">running<"));
    // A run that ends by an error leaves no job that runs.
    drop(progress);
    assert!(row(&dir, 2).contains("interrupted"));
    assert!(!page(&dir).contains("http-equiv=\"refresh\""));
    let job_page = std::fs::read_to_string(dir.join("jobs/job_000002/job_report.html")).unwrap();
    assert!(job_page.contains("Interrupted: this page shows what the files of the job have"));
    // A restart: the jobs that were told are there before the next starts.
    let mut again = JobProgress::new(&dir, false);
    again.after_inputs(&net).unwrap();
    again.on_start(&Source::Job(&third)).unwrap();
    assert!(row(&dir, 0).contains(">done<") && row(&dir, 2).contains(">running<"));
    again
        .on_finish(
            &net,
            &ExplorationEnd {
                reason: None,
                interrupted: true,
            },
        )
        .unwrap();
    assert!(row(&dir, 2).contains("interrupted"));
    let _ = std::fs::remove_dir_all(&dir);
}
