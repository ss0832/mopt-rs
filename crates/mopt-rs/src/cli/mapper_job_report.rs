//! The page of one job of `run_mapper` (`jobs/job_NNNNNN/job_report.html`), made like that of
//! `run_autots` ([`super::autots_report`]: its top bar, themes, tables, charts, level diagram
//! and structure viewer) from the files of the job and the network:
//!
//! - a summary: every transition state the job found with its imaginary wavenumber, its
//!   status, the ends of its IRC, both barriers and the reaction energy, and the level diagram
//!   of each between its two ends;
//! - step 1: every stage of the job (an AFIR path, an optimization, an IRC side, ...) with the
//!   energy along it, and where the stage had bias potentials the energy with them beside the
//!   energy without them, and its frames (animated);
//! - step 2: the bands of a NEB of the job, one iteration after another;
//! - step 3: a card per transition state with its imaginary mode animated, its wavenumber and
//!   the verdict of its frequencies;
//! - step 4: the energy along the IRC of every transition state against the arc length, and
//!   its path (animated);
//! - the new minima, and the points of every stage.
//!
//! The page is written when the job starts, while it runs (what the files have so far), and
//! when it ends; `run_mapper --report RUN_DIR` writes every one again from the files of the
//! run. `jobs/index.html` lists the jobs in the same style, with those that run now and what
//! they have done so far.
//!
//! The files of a job it reads: `steps.csv` (every point: its stage, its energy, and with the
//! bias potentials of the stage `biased_energy_hartree`, a column that older runs do not
//! have), the stage trajectories of `trajectories.csv`, the NEB bands, and [`MODES_FILE`] (the
//! imaginary mode of every transition state, written when the job is told).
//!
//! MultiOptPy: Wrapper/mapper.py and the AutoTS workflow.
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use super::autots::BandProfile;
use super::autots_report::{
    band_history, chart, escape, kcal, levels, series, Viewers, LABEL_CONTROLS, STYLE, VIEWER,
};
use crate::core_infra::clock::DateTime;
use crate::core_infra::viz::{color::Rgb, figure::PlotStyle};
use crate::domain::{MolecularSystem, Units};
use crate::error::MoptResult;
use crate::workflow::mapper::method::NormalMode;
use crate::workflow::mapper::network::{IrcPath, JobRecord, JobStatus, Network, Node};
use crate::workflow::mapper::observers::{frame_stage, job_log_file, stage_file};
use crate::workflow::mapper::{JobOutcome, Told};

/// The points of a job, in the directory of the job.
pub(super) const STEPS_FILE: &str = "steps.csv";

/// The head of [`STEPS_FILE`]; that of older runs has no `biased_energy_hartree`.
pub(super) const STEPS_HEADER: &str = "frame,label,energy_hartree,biased_energy_hartree";

/// The imaginary modes of the transition states of a job, in the directory of the job: a row
/// `node,label,wavenumber_cm1,file` per transition state, `file` the Molden file of the mode
/// beside it (`ts_mode_TS<k>.molden`: the structure and the mode; runs before mopt-rs 2.4.0
/// wrote an xyz animation, which the page still reads).
pub(super) const MODES_FILE: &str = "ts_modes.csv";

/// Frames of the animation of a mode.
const MODE_FRAMES: usize = 20;

/// The largest displacement of an atom in the animation of a mode (Angstrom).
const MODE_AMPLITUDE: f64 = 0.3;

/// The most frames of an IRC path in the page.
const IRC_FRAMES: usize = 40;

pub(super) fn publish(path: &Path, text: &str) -> MoptResult<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let temp = path.with_extension(format!(
        "{}.{}.part",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&temp, text)?;
    fs::rename(temp, path)?;
    Ok(())
}

/// A page in the style of the AutoTS report: `head` (more of the head of the document), the
/// top bar with `nav` and the theme switch, the hero (`title`, the line `line`, a note `state`), then `body`, the models of its viewers
/// and the viewer script.
fn shell(
    title: &str,
    head: &str,
    nav: &str,
    line: &str,
    state: &str,
    body: &str,
    models: &str,
) -> String {
    format!(
        r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
{head}<title>{title}</title>
<style>{STYLE}</style>
</head>
<body>
<header class="topbar glass"><div class="topbar-inner">
<div class="brand">{title}</div>
<nav aria-label="Sections">{nav}</nav>
<div class="seg" role="group" aria-label="Theme"><button type="button" data-theme-choice="auto">Auto</button><button type="button" data-theme-choice="light">Light</button><button type="button" data-theme-choice="dark">Dark</button></div>
</div></header>
<main>
<div class="hero">
<h1>{title}</h1>
<p>{line}</p>
{state}
<div class="toolrow"><span class="seg-label">Molecules</span><div class="seg" role="group" aria-label="Display style of every molecule"><button type="button" data-style-choice="ball">Ball and stick</button><button type="button" data-style-choice="stick">Sticks</button><button type="button" data-style-choice="spacefill">Space-filling</button><button type="button" data-style-choice="wire">Wireframe</button></div>{LABEL_CONTROLS}</div>
</div>
{body}
<section class="card glass" id="credits"><h2>Rights and credits</h2><p>This page was generated by mopt-rs {version}, Copyright © 2023–2026 ss0832, free software under the GNU General Public License, version 3 or later (GPL-3.0-or-later), with no warranty. The structure viewer, the style and the code embedded in this page are part of mopt-rs, under the same license. The structures, energies and other results on this page are the output of the calculation that was run; mopt-rs claims no rights to them.</p></section>
</main>
<script type="application/json" id="models">{models}</script>
<script type="application/json" id="page-info">{{"layers":null}}</script>
{VIEWER}
</body>
</html>
"##,
        version = crate::VERSION,
    )
}

/// The status of a job as a pill.
fn status_pill(job: Option<&JobRecord>, status: &str) -> String {
    match job.map(|j| &j.status) {
        Some(JobStatus::Done) => "<span class=\"pill ok\">done</span>".to_string(),
        Some(JobStatus::Failed(_)) => "<span class=\"pill bad\">failed</span>".to_string(),
        None => format!("<span class=\"pill\">{}</span>", escape(status)),
    }
}

/// Where a job of the index is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum JobState {
    /// Its calculation runs.
    Running,
    /// Its calculation ended, and the jobs chosen together with it have not all ended.
    Waiting,
    /// Told, and done.
    Done,
    /// Told, and failed.
    Failed,
    /// Not told, and why.
    Untold(String),
}

impl JobState {
    fn pill(&self) -> String {
        match self {
            Self::Running => "<span class=\"pill\">running</span>".to_string(),
            Self::Waiting => "<span class=\"pill\">ended, not told yet</span>".to_string(),
            Self::Done => "<span class=\"pill ok\">done</span>".to_string(),
            Self::Failed => "<span class=\"pill bad\">failed</span>".to_string(),
            Self::Untold(why) => format!("<span class=\"pill\">{}</span>", escape(why)),
        }
    }

    /// Whether the job can still change (the run goes on).
    fn live(&self) -> bool {
        matches!(self, Self::Running | Self::Waiting)
    }
}

/// What the index says of a job.
#[derive(Debug, Clone)]
pub(super) struct IndexRow {
    /// The label of the node it starts from.
    pub(super) from: String,
    /// What it does.
    pub(super) task: String,
    /// Where it is.
    pub(super) state: JobState,
    /// What it found, or what it has done so far.
    pub(super) found: String,
}

impl IndexRow {
    /// The row of the job `id` that the network has (`None`: it was not told).
    pub(super) fn told(network: &Network, id: usize) -> Option<Self> {
        let job = network.jobs.iter().rev().find(|j| j.id == id)?;
        let found = format!(
            "{} node(s), {} transition state(s)",
            job.new_nodes.len(),
            job.new_edges.len()
        );
        let (state, found) = match &job.status {
            JobStatus::Done => (JobState::Done, found),
            JobStatus::Failed(reason) => (JobState::Failed, format!("{found}; {reason}")),
        };
        Some(Self {
            from: network
                .node(job.node)
                .map_or_else(|_| "—".to_string(), Node::label),
            task: job.description.clone(),
            state,
            found,
        })
    }

    /// The row of a job that was not told, for the reason `why`.
    pub(super) fn untold(why: &str) -> Self {
        Self {
            from: "—".to_string(),
            task: String::new(),
            state: JobState::Untold(why.to_string()),
            found: "—".to_string(),
        }
    }
}

/// Seconds between two loads of the index by the browser while a job runs.
const INDEX_REFRESH: u32 = 30;

/// The time now as HTML: in UTC, and in the time zone of the reader where scripts run.
fn written_at() -> String {
    let now = DateTime::now_utc();
    let iso = format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        now.year, now.month, now.day, now.hour, now.minute, now.second
    );
    format!(
        "<time datetime=\"{iso}\">{} UTC</time>",
        iso.replace('T', " ").trim_end_matches('Z')
    )
}

/// Shows the times of a page in the time zone of the reader.
const LOCAL_TIMES: &str = "<script>document.querySelectorAll('time[datetime]').forEach(function \
     (t) { var d = new Date(t.getAttribute('datetime')); if (!isNaN(d)) t.textContent = \
     d.toLocaleString(); });</script>";

/// The page of a job, in its directory.
pub(super) const PAGE_FILE: &str = "job_report.html";

/// The page `html` of a job as it stays beside the removed directory of the job
/// (`jobs/job_000003.html`, [`super::mapper_job_files`]): the links out of the directory from
/// one level higher, those to the files of `moved` (the name in the directory, the file
/// relative to the run directory) to where these are now, and the text alone of the links to
/// files that are gone.
pub(super) fn kept_page(html: &str, moved: &[(String, String)]) -> String {
    const HREF: &str = "href=\"";
    let mut out = String::with_capacity(html.len() + 300);
    let mut rest = html;
    while let Some(at) = rest.find("<a ") {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let Some(end) = rest.find('>') else {
            break;
        };
        let (tag, after) = rest.split_at(end + 1);
        let link = tag.find(HREF).and_then(|k| {
            let from = k + HREF.len();
            Some((from, from + tag[from..].find('"')?))
        });
        let Some((from, to)) = link else {
            out.push_str(tag);
            rest = after;
            continue;
        };
        let target = &tag[from..to];
        let now = if let Some(up) = target.strip_prefix("../") {
            Some(up.to_string())
        } else if target.starts_with('#') || target.contains(':') {
            Some(target.to_string())
        } else {
            moved
                .iter()
                .find(|(name, _)| name == target)
                .map(|(_, file)| format!("../{file}"))
        };
        match now {
            Some(now) => {
                out.push_str(&tag[..from]);
                out.push_str(&now);
                out.push_str(&tag[to..]);
                rest = after;
            }
            None => match after.find("</a>") {
                Some(close) => {
                    out.push_str(&after[..close]);
                    rest = &after[close + "</a>".len()..];
                }
                None => rest = after,
            },
        }
    }
    out.push_str(rest);
    out.replacen(
        "<div class=\"toolrow\">",
        "<p class=\"note\">The files of the job (the trajectories of its stages, the bands of its \
         searches) were removed when its results were in the network; this page has what it read \
         from them. -map_opt job_files=keep keeps them.</p><div class=\"toolrow\">",
        1,
    )
}

/// The link of job `id` in the index: its page in its directory, the page that stayed of it,
/// or its log.
fn job_link(root: &Path, id: usize) -> String {
    let page = format!("job_{id:06}/{PAGE_FILE}");
    let kept = format!("job_{id:06}.html");
    let log = format!("job_{id:06}.log");
    [page, kept, log]
        .into_iter()
        .find(|file| root.join("jobs").join(file).is_file())
        .map_or_else(
            || format!("Job {id}"),
            |file| format!("<a href=\"{file}\">Job {id}</a>"),
        )
}

/// `jobs/index.html`: every job with a page: the state of each, what the network says of those
/// that were told, and what those that run have done so far.
pub(super) fn index(root: &Path, jobs: &BTreeMap<usize, IndexRow>) -> MoptResult<()> {
    let dir = root.join("jobs");
    fs::create_dir_all(&dir)?;
    let row = |id: usize, job: &IndexRow| {
        format!(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            job_link(root, id),
            escape(&job.from),
            escape(&job.task),
            job.state.pill(),
            escape(&job.found)
        )
    };
    let table = |rows: &str| {
        format!(
            "<div class=\"table-wrap\"><table><thead><tr><th>job</th><th>from</th><th>task</th>\
             <th>status</th><th>found, or so far</th></tr></thead><tbody>{rows}</tbody></table>\
             </div>"
        )
    };
    let live: Vec<(&usize, &IndexRow)> = jobs.iter().filter(|(_, j)| j.state.live()).collect();
    let count = |wanted: fn(&JobState) -> bool| jobs.values().filter(|j| wanted(&j.state)).count();
    let mut body = String::new();
    if !live.is_empty() {
        let rows: String = live.iter().map(|(id, j)| row(**id, j)).collect();
        body.push_str(&format!(
            "<section class=\"card glass\" id=\"running\"><h2>Running now</h2>{}<p \
             class=\"note\">The points a job has saved so far and the minutes since it \
             started, as of the time above; the row of a job changes at most every 30 seconds. \
             This page is loaded again every {INDEX_REFRESH} seconds while a job runs.</p>\
             </section>",
            table(&rows)
        ));
    }
    let rows: String = jobs.iter().map(|(id, j)| row(*id, j)).collect();
    let _ = write!(
        body,
        "<section class=\"card glass\" id=\"jobs\"><h2>Jobs</h2>{}<p class=\"note\">Every job \
         of the run with its own page (the stages of the job, the transition states it found \
         with their imaginary modes and IRCs, its new minima). Jobs that were chosen together are \
         told together: until the last of them has ended, the others say \u{201c}ended, not told \
         yet\u{201d}.</p></section>",
        table(&rows)
    );
    let html = shell(
        "Mapper jobs",
        &if live.is_empty() {
            String::new()
        } else {
            format!("<meta http-equiv=\"refresh\" content=\"{INDEX_REFRESH}\">")
        },
        "<a href=\"../mapper_report.html\">Network</a><a href=\"#jobs\">Jobs</a>\
         <a href=\"#credits\">Credits</a>",
        &format!(
            "mopt-rs {} · {} job page(s): {} running, {} done, {} failed · written {} · \
             <a href=\"../mapper_report.html\">the network</a>",
            crate::VERSION,
            jobs.len(),
            live.len(),
            count(|s| *s == JobState::Done),
            count(|s| *s == JobState::Failed),
            written_at()
        ),
        "",
        &format!("{body}{LOCAL_TIMES}"),
        "{}",
    );
    publish(&dir.join("index.html"), &html)
}

/// The points of one stage of a job.
struct Stage {
    name: String,
    /// The energy of every point without the bias potentials (Hartree).
    energies: Vec<f64>,
    /// With them, where [`STEPS_FILE`] has them.
    biased: Vec<Option<f64>>,
}

impl Stage {
    /// Whether the bias potentials moved the energy of a point of the stage.
    fn has_bias(&self) -> bool {
        self.energies
            .iter()
            .zip(&self.biased)
            .any(|(e, b)| b.is_some_and(|b| (b - e).abs() > 1e-9))
    }
}

/// The stages of [`STEPS_FILE`] in their order (nothing when it cannot be read). Rows of
/// older runs have no energy with the bias potentials; a row being written is left out.
fn stages(path: &Path) -> Vec<Stage> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let mut lines = BufReader::new(file).lines();
    let with_bias = lines
        .next()
        .and_then(Result::ok)
        .is_some_and(|head| head.split(',').count() >= 4);
    let mut out: Vec<Stage> = Vec::new();
    for row in lines.map_while(Result::ok) {
        let Some((_, rest)) = row.split_once(',') else {
            continue;
        };
        let (rest, biased) = if with_bias {
            let Some((rest, b)) = rest.rsplit_once(',') else {
                continue;
            };
            (rest, b.trim().parse::<f64>().ok())
        } else {
            (rest, None)
        };
        let Some((label, energy)) = rest.rsplit_once(',') else {
            continue;
        };
        let Ok(energy) = energy.trim().parse::<f64>() else {
            continue;
        };
        let label = label.trim_matches('"').replace("\"\"", "\"");
        let name = frame_stage(&label);
        match out.last_mut() {
            Some(stage) if stage.name == name => {
                stage.energies.push(energy);
                stage.biased.push(biased);
            }
            _ => out.push(Stage {
                name: name.to_string(),
                energies: vec![energy],
                biased: vec![biased],
            }),
        }
    }
    out
}

/// Stream complete XYZ frames, retaining their cell headers and both ends of the preview.
fn preview(path: &Path, count: usize, limit: usize) -> std::io::Result<(String, usize)> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut text = String::new();
    let mut line = String::new();
    let mut shown = 0;
    for i in 0..count {
        line.clear();
        reader.read_line(&mut line)?;
        let Ok(atoms) = line.trim().parse::<usize>() else {
            break;
        };
        let stride = count
            .saturating_sub(1)
            .div_ceil(limit.min(4000 / atoms.max(1)).max(2) - 1)
            .max(1);
        let keep = i % stride == 0 || i + 1 == count;
        let start = text.len();
        if keep {
            text.push_str(&line);
        }
        for _ in 0..=atoms {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                text.truncate(start);
                return Ok((text, shown));
            }
            if keep {
                text.push_str(&line);
            }
        }
        shown += usize::from(keep);
    }
    Ok((text, shown))
}

/// At most `most` frames of the xyz text `text` (the first, the last, and frames between at
/// equal steps).
fn thin_xyz(text: &str, most: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut frames: Vec<(usize, usize)> = Vec::new();
    let mut at = 0;
    while at < lines.len() {
        let Ok(n) = lines[at].trim().parse::<usize>() else {
            break;
        };
        if n > lines.len().saturating_sub(at + 2) {
            break;
        }
        frames.push((at, n));
        at += 2 + n;
    }
    if frames.is_empty() {
        return String::new();
    }
    let last = frames.len() - 1;
    let keep: Vec<usize> = if frames.len() <= most || most < 2 {
        (0..frames.len()).collect()
    } else {
        let mut k: Vec<usize> = (0..most).map(|q| q * last / (most - 1)).collect();
        k.dedup();
        k
    };
    let mut out = String::new();
    for k in keep {
        let (start, n) = frames[k];
        for line in &lines[start..start + 2 + n] {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// The energies of the page: kcal/mol from a reference, or the values of an objective of
/// plain variables as they are.
struct Scale {
    factor: f64,
    unit: &'static str,
    digits: usize,
}

impl Scale {
    fn of(variables: bool) -> Self {
        if variables {
            Self {
                factor: 1.0,
                unit: "objective",
                digits: 4,
            }
        } else {
            Self {
                factor: Units::HARTREE_TO_KCAL_MOL,
                unit: "kcal/mol",
                digits: 2,
            }
        }
    }
}

/// The energy along `stage` from `reference` (Hartree), and beside it the energy with the bias
/// potentials, shifted to start where the energy without them starts.
fn stage_chart(stage: &Stage, scale: &Scale, reference: f64, from: &str) -> String {
    let every = stage.energies.len().div_ceil(300).max(1);
    let keep = |i: usize| i.is_multiple_of(every) || i + 1 == stage.energies.len();
    let (mut xs, mut ys, mut bx, mut by) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let first_biased = stage.biased.iter().flatten().next().copied();
    let first = stage.energies.first().copied().unwrap_or(reference);
    for (i, e) in stage.energies.iter().enumerate() {
        if !keep(i) {
            continue;
        }
        xs.push((i + 1) as f64);
        ys.push((e - reference) * scale.factor);
        if let (Some(b), Some(b0)) = (stage.biased.get(i).copied().flatten(), first_biased) {
            bx.push((i + 1) as f64);
            by.push((b - b0 + first - reference) * scale.factor);
        }
    }
    let mut lines = vec![series(
        "without the bias",
        xs,
        ys,
        Rgb::BLUE,
        PlotStyle::LinePoints,
    )];
    if stage.has_bias() {
        lines.push(series(
            "with the bias (shifted)",
            bx,
            by,
            Rgb::RED,
            PlotStyle::LinePoints,
        ));
    }
    chart(
        &format!("Energy along {}", stage.name),
        "point of the stage",
        &format!("Relative energy ({}), {from}", scale.unit),
        lines,
    )
}

/// The imaginary wavenumber of a transition state as text (`523.1i`).
fn wave(w: f64) -> String {
    if w < 0.0 {
        format!("{:.1}i", -w)
    } else {
        format!("{w:.1}")
    }
}

/// What the vibrations of a transition state say: a pill, and a warning when it is not one of
/// one imaginary mode.
fn verdict(node: &Node, wavenumber: Option<f64>) -> (String, Option<String>) {
    let imaginary = node
        .index_wavenumbers
        .as_ref()
        .or(node.frequencies.as_ref())
        .map(|w| w.iter().filter(|v| **v < 0.0).count())
        .or(wavenumber.map(|_| 1));
    match imaginary {
        Some(1) => (
            "<span class=\"pill ok\">transition state</span>".to_string(),
            None,
        ),
        Some(n) => (
            format!("<span class=\"pill bad\">{n} imaginary</span>"),
            Some(format!(
                "Its Hessian has {n} imaginary modes, not one: it is not a transition state of \
                 one reaction coordinate."
            )),
        ),
        None => (
            "<span class=\"pill\">not analysed</span>".to_string(),
            Some("Its vibrations are not known.".to_string()),
        ),
    }
}

/// The energy along the IRC `irc` of a transition state at `top` (Hartree): the backward side
/// at negative arc lengths, the transition state at 0, the forward side at positive ones.
fn irc_points(irc: &IrcPath, top: f64, scale: &Scale) -> Vec<(f64, f64)> {
    let mut points: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    for side in &irc.sides {
        let sign = if side.name == "backward" { -1.0 } else { 1.0 };
        for (s, e) in side.arc_lengths.iter().zip(&side.energies) {
            points.push((sign * s, (e - top) * scale.factor));
        }
    }
    points.retain(|(s, e)| s.is_finite() && e.is_finite());
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    points
}

/// The rows of [`MODES_FILE`]: the node, the wavenumber and the file of every mode.
fn modes(dir: &Path) -> Vec<(usize, f64, String)> {
    let Ok(text) = fs::read_to_string(dir.join(MODES_FILE)) else {
        return Vec::new();
    };
    text.lines()
        .skip(1)
        .filter_map(|row| {
            let f: Vec<&str> = row.split(',').collect();
            let file = f.get(3)?.trim();
            // A file beside the page alone.
            let plain = !file.is_empty() && !file.contains(['/', '\\']) && !file.starts_with('.');
            plain.then_some(())?;
            Some((
                f[0].trim().parse().ok()?,
                f[2].trim().parse().ok()?,
                file.to_string(),
            ))
        })
        .collect()
}

/// The Molden file of `mode` at `sys` (the structure, the wavenumber, the displacements), or
/// `None` for a mode of another number of atoms or without displacement.
fn mode_molden(sys: &MolecularSystem, mode: &NormalMode, name: &str) -> Option<String> {
    let n = sys.n_atoms();
    let d = &mode.displacement;
    if d.len() != 3 * n
        || n == 0
        || !d.iter().any(|v| *v != 0.0)
        || !d.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let modes = crate::io::molden::MoldenModes {
        wavenumbers: vec![mode.wavenumber],
        displacements: vec![d.clone()],
        infrared: None,
    };
    crate::io::molden::molden_text(
        sys,
        None,
        Some(&modes),
        &[format!(
            "mopt-rs {}: the imaginary mode of {name}",
            crate::VERSION
        )],
    )
    .ok()
}

/// The animation of the first mode of the file `path` beside the page: [`MODE_FRAMES`] frames
/// of a period, the atom that moves most displaced by [`MODE_AMPLITUDE`] Angstrom at the
/// turning points. A Molden file (or the xyz animation of an older run, as it is).
fn mode_animation(path: &Path) -> Option<String> {
    if path.extension().is_some_and(|e| e == "xyz") {
        return fs::read_to_string(path).ok();
    }
    let file = crate::io::molden::read_molden_file(path).ok()?;
    let modes = file.modes?;
    let (w, d) = (modes.wavenumbers.first()?, modes.displacements.first()?);
    Some(crate::io::molden::mode_frames(
        &file.elements,
        &file.coords_bohr,
        1,
        *w,
        d,
        MODE_FRAMES,
        MODE_AMPLITUDE,
    ))
}

/// Write the imaginary modes of the transition states that `outcome` added to `network` (as
/// `told` says) into the directory `dir` of the job: a Molden file beside [`MODES_FILE`] and a
/// row in it.
pub(super) fn write_modes(
    dir: &Path,
    network: &Network,
    outcome: &JobOutcome,
    told: &Told,
) -> MoptResult<()> {
    let mut rows = String::new();
    let added = told
        .new_edges
        .iter()
        .map(|&(r, e)| (r, network.ts_edges.get(e).map(|e| e.ts)))
        .chain(
            told.new_open_edges
                .iter()
                .map(|&(r, e)| (r, network.open_ts_edges.get(e).map(|e| e.ts))),
        );
    for (reaction, ts) in added {
        let (Some(mode), Some(node)) = (
            outcome
                .reactions
                .get(reaction)
                .and_then(|r| r.mode.as_ref()),
            ts.and_then(|id| network.node(id).ok()),
        ) else {
            continue;
        };
        let Some(sys) = node.system.structure() else {
            continue;
        };
        let Some(text) = mode_molden(sys, mode, &node.label()) else {
            continue;
        };
        let file = format!("ts_mode_{}.molden", node.label());
        fs::create_dir_all(dir)?;
        publish(&dir.join(&file), &text)?;
        let _ = writeln!(
            rows,
            "{},{},{:.4},{file}",
            node.id,
            node.label(),
            mode.wavenumber
        );
    }
    if rows.is_empty() {
        return Ok(());
    }
    let path = dir.join(MODES_FILE);
    let before = fs::read_to_string(&path)
        .unwrap_or_else(|_| "node,label,wavenumber_cm1,file\n".to_string());
    publish(&path, &(before + &rows))
}

/// What the network has of the job `id`: its summary, its transition states (step 3), their
/// IRCs (step 4) and its new minima.
struct Found {
    summary: String,
    states: String,
    ircs: String,
    minima: String,
}

fn found(
    network: &Network,
    job: &JobRecord,
    dir: &Path,
    run: &Path,
    scale: &Scale,
    viewers: &mut Viewers,
) -> MoptResult<Found> {
    let start = network.node(job.node)?;
    let zero = start.energy;
    let rel = |e: f64| (e - zero) * scale.factor;
    let f = |v: f64| format!("{:.*}", scale.digits, v);
    let unit = scale.unit;
    let label = |id: usize| {
        network
            .node(id)
            .map_or_else(|_| "?".to_string(), Node::label)
    };
    let animations = modes(dir);
    // Every transition state of the job: its node, its ends where known, its barriers, its
    // wavenumber and its IRC.
    struct Ts<'a> {
        node: &'a Node,
        ends: [Option<usize>; 2],
        barriers: [Option<f64>; 2],
        wavenumber: Option<f64>,
        irc: &'a IrcPath,
    }
    let mut all: Vec<Ts<'_>> = Vec::new();
    for e in network.ts_edges.iter().filter(|e| e.job == Some(job.id)) {
        all.push(Ts {
            node: network.node(e.ts)?,
            ends: e.ends.map(Some),
            barriers: e.barriers.map(Some),
            wavenumber: e.imaginary_wavenumber,
            irc: &e.irc,
        });
    }
    for e in network
        .open_ts_edges
        .iter()
        .filter(|e| e.job == Some(job.id))
    {
        all.push(Ts {
            node: network.node(e.ts)?,
            ends: e.ends,
            barriers: e.barriers,
            wavenumber: e.imaginary_wavenumber,
            irc: &e.irc,
        });
    }
    let mut summary = format!(
        "<p class=\"note\">From {} ({} {unit} is its energy, {:.8} Hartree) · {} · {} new \
         node(s), {} transition state(s) found.</p>",
        start.label(),
        f(0.0),
        zero,
        escape(&job.method),
        job.new_nodes.len(),
        all.len()
    );
    if let JobStatus::Failed(why) = &job.status {
        let _ = write!(
            summary,
            "<p class=\"warn\">The job failed: {}</p>",
            escape(why)
        );
    }
    let mut groups: Vec<([f64; 3], [String; 3])> = Vec::new();
    if all.is_empty() {
        summary.push_str("<p class=\"note\">The job found no transition state.</p>");
    } else {
        summary.push_str(
            "<div class=\"table-wrap\"><table><thead><tr><th>transition state</th><th>energy \
             (Hartree)</th><th>imaginary wavenumber (cm⁻¹)</th><th>status</th><th>IRC ends</th>\
             <th>barrier from end 1</th><th>barrier from end 2</th><th>reaction energy</th>\
             </tr></thead><tbody>",
        );
        for t in &all {
            let (pill, _) = verdict(t.node, t.wavenumber);
            let end = |k: usize| t.ends[k].map_or_else(|| "— (not known)".to_string(), label);
            let energy_of = |k: usize| {
                t.ends[k]
                    .and_then(|id| network.node(id).ok())
                    .map(|n| n.energy)
            };
            let reaction = match (energy_of(0), energy_of(1)) {
                (Some(a), Some(b)) => Some((b - a) * scale.factor),
                _ => None,
            };
            let _ = write!(
                summary,
                "<tr><td>{}</td><td class=\"num\">{:.8}</td><td class=\"num\">{}</td><td>{pill}\
                 </td><td>{} → {}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td \
                 class=\"num\">{}</td></tr>",
                t.node.label(),
                t.node.energy,
                t.wavenumber.map_or_else(|| "—".to_string(), wave),
                end(0),
                end(1),
                kcal(t.barriers[0].map(|b| b * scale.factor)),
                kcal(t.barriers[1].map(|b| b * scale.factor)),
                kcal(reaction),
            );
            if let (Some(a), Some(b)) = (energy_of(0), energy_of(1)) {
                groups.push((
                    [rel(a), rel(t.node.energy), rel(b)],
                    [end(0), t.node.label(), end(1)],
                ));
            }
        }
        let _ = write!(
            summary,
            "</tbody></table></div><p class=\"note\">Barriers and reaction energies in {unit}; \
             the reaction energy is end 2 minus end 1, the ends those of the backward and the \
             forward side of the IRC.</p>"
        );
    }
    if !groups.is_empty() {
        let _ = write!(
            summary,
            "<figure><div class=\"table-wrap\">{}</div><figcaption>Energies in {unit} above {} \
             (the start of the job). Each transition state is drawn between the two minima of \
             its IRC.</figcaption></figure>",
            levels(
                &groups,
                "Energy diagram of the transition states of the job",
                1.0,
                1
            ),
            start.label()
        );
    }
    let warnings: Vec<String> = network
        .warnings
        .iter()
        .filter(|w| w.job == Some(job.id))
        .map(|w| format!("<li>{}</li>", escape(&w.message)))
        .collect();
    if !warnings.is_empty() {
        // In view, as on the page of 2.1.1 (not folded away: a job that is "done" with a
        // warning has found less than it looked for).
        let _ = write!(
            summary,
            "<p class=\"warn\">{} warning(s) of the job:</p><ul>{}</ul>",
            warnings.len(),
            warnings.concat()
        );
    }
    // Step 3: a card per transition state with its imaginary mode.
    let mut states = String::new();
    for t in &all {
        let (pill, warning) = verdict(t.node, t.wavenumber);
        let _ = write!(
            states,
            "<h3>{} · {} → {} {pill}</h3>",
            t.node.label(),
            t.ends[0].map_or_else(|| "?".to_string(), label),
            t.ends[1].map_or_else(|| "?".to_string(), label)
        );
        if let Some(w) = warning {
            let _ = write!(states, "<p class=\"warn\">{}</p>", escape(&w));
        }
        let animation = animations
            .iter()
            .find(|(id, _, _)| *id == t.node.id)
            .and_then(|(_, w, file)| Some((*w, mode_animation(&dir.join(file))?)));
        match animation {
            Some((w, text)) => states.push_str(&viewers.add_text(
                &format!("{}_mode", t.node.label()),
                text,
                true,
                false,
                &format!(
                    "{}: the imaginary mode, {} cm⁻¹ (animated).",
                    t.node.label(),
                    wave(w)
                ),
            )),
            None => states.push_str(&viewers.add_text(
                &t.node.label(),
                super::mapper_report_data::xyz_of(t.node),
                false,
                false,
                &format!(
                    "{}{}; its mode is not in the files of the job (a run before mopt-rs \
                     recorded the modes, or plain variables).",
                    t.node.label(),
                    t.wavenumber
                        .map_or_else(String::new, |w| format!(", {} cm⁻¹", wave(w)))
                ),
            )),
        }
    }
    // Step 4: the energy along every IRC and its path.
    let mut ircs = String::new();
    for t in &all {
        let points = irc_points(t.irc, t.node.energy, scale);
        let _ = write!(ircs, "<h3>IRC of {}</h3>", t.node.label());
        if points.len() > 1 {
            ircs.push_str(&chart(
                &format!("Energy along the IRC of {}", t.node.label()),
                "arc length (mass-weighted, Bohr amu^1/2; negative: the backward side)",
                &format!("{unit} (from the transition state)"),
                vec![series(
                    "IRC",
                    points.iter().map(|p| p.0).collect(),
                    points.iter().map(|p| p.1).collect(),
                    Rgb::BLUE,
                    PlotStyle::LinePoints,
                )],
            ));
        } else {
            ircs.push_str("<p class=\"note\">The network has no energies along this IRC.</p>");
        }
        let inside = |f: &str| {
            Path::new(f)
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
        };
        let path = t
            .irc
            .file
            .as_deref()
            .filter(|f| inside(f))
            .and_then(|f| fs::read_to_string(run.join(f)).ok())
            .map(|text| thin_xyz(&text, IRC_FRAMES))
            .filter(|text| !text.is_empty());
        if let Some(text) = path {
            ircs.push_str(&viewers.add_text(
                &format!("{}_irc", t.node.label()),
                text,
                true,
                true,
                &format!(
                    "From {} through {} to {} (animated).",
                    t.ends[0].map_or_else(|| "?".to_string(), label),
                    t.node.label(),
                    t.ends[1].map_or_else(|| "?".to_string(), label)
                ),
            ));
        }
        // The file of the whole path, as the page of 2.1.1 linked it.
        if let Some(file) = t
            .irc
            .file
            .as_deref()
            .filter(|f| inside(f) && run.join(f).is_file())
        {
            let _ = write!(
                ircs,
                "<p class=\"note\"><a href=\"../../{}\">The whole IRC path</a> (every point, as \
                 a file)</p>",
                escape(file)
            );
        }
        let mut ends = String::from("<ul>");
        for k in 0..2 {
            match t.ends[k].and_then(|id| network.node(id).ok()) {
                Some(n) => {
                    let _ = write!(
                        ends,
                        "<li>End {}: {}, {:.8} Hartree ({:+.*} {unit} from the transition \
                         state)</li>",
                        k + 1,
                        n.label(),
                        n.energy,
                        scale.digits,
                        (n.energy - t.node.energy) * scale.factor
                    );
                }
                None => {
                    let _ = write!(
                        ends,
                        "<li>End {}: not known (the minimization of that end did not converge)\
                         </li>",
                        k + 1
                    );
                }
            }
        }
        ends.push_str("</ul>");
        ircs.push_str(&ends);
    }
    // The new minima.
    let mut rows = String::new();
    for &id in &job.new_nodes {
        let Ok(n) = network.node(id) else {
            continue;
        };
        if n.kind.tag() != "EQ" {
            continue;
        }
        let low = n.frequencies.as_ref().map_or_else(
            || "—".to_string(),
            |w| {
                w.iter()
                    .take(3)
                    .map(|&v| wave(v))
                    .collect::<Vec<_>>()
                    .join(", ")
            },
        );
        let _ = write!(
            rows,
            "<tr><td>{}</td><td class=\"num\">{:.8}</td><td class=\"num\">{}</td><td>{low}</td>\
             <td>{}</td></tr>",
            n.label(),
            n.energy,
            f(rel(n.energy)),
            super::autots_static::download_link(
                &format!("{}.xyz", n.label()),
                &super::mapper_report_data::xyz_of(n),
                "Download .xyz",
                "dl"
            )
        );
    }
    let minima = if rows.is_empty() {
        "<p class=\"note\">The job found no new minimum.</p>".to_string()
    } else {
        format!(
            "<div class=\"table-wrap\"><table><thead><tr><th>minimum</th><th>energy (Hartree)\
             </th><th>{unit} above {}</th><th>lowest wavenumbers (cm⁻¹)</th><th></th></tr>\
             </thead><tbody>{rows}</tbody></table></div>",
            start.label()
        )
    };
    Ok(Found {
        summary,
        states,
        ircs,
        minima,
    })
}

/// The NEB bands of the job in `dir`: their history and the last band.
fn bands(dir: &Path, scale: &Scale, limit: usize, viewers: &mut Viewers) -> MoptResult<String> {
    let mut out = String::new();
    let mut folders: Vec<_> = fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("energy_plot.csv").is_file())
        .collect();
    folders.sort();
    for (run, bands) in folders.iter().enumerate() {
        let folder = escape(
            &bands
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
        );
        let Ok(energies) = fs::read_to_string(bands.join("energy_plot.csv")) else {
            continue;
        };
        let profiles: Vec<BandProfile> = energies
            .lines()
            .enumerate()
            .filter_map(|(i, row)| {
                let values = row
                    .split(',')
                    .map(|s| s.trim().parse::<f64>())
                    .collect::<Result<Vec<_>, _>>()
                    .ok()?;
                (!values.is_empty()).then_some(BandProfile {
                    run: run + 1,
                    iteration: i,
                    energies: values,
                })
            })
            .collect();
        let _ = write!(
            out,
            "<h3>Band {}</h3><p class=\"note\">{} saved iteration(s) · <a \
             href=\"{folder}/energy_plot.csv\">band energies</a> · <a \
             href=\"{folder}/path_length.csv\">path lengths</a></p>",
            run + 1,
            profiles.len()
        );
        out.push_str(&band_history(
            &profiles,
            "Band energy during the relaxation",
            &format!("{} (from the first image of the initial band)", scale.unit),
            scale.factor,
        ));
        if let Some(last) = profiles.last() {
            let file = format!("path_ITR_{}_neb/neb_path.xyz", last.iteration);
            if bands.join(&file).is_file() {
                if let Ok((xyz, shown)) = preview(&bands.join(&file), last.energies.len(), limit) {
                    out.push_str(&viewers.add_text(
                        "neb_band",
                        xyz,
                        true,
                        true,
                        &format!(
                            "The last saved band · {shown} of {} images (animated)",
                            last.energies.len()
                        ),
                    ));
                    let _ = write!(
                        out,
                        "<p class=\"note\"><a href=\"{folder}/{file}\">The whole band</a></p>"
                    );
                }
            }
        }
        // The band of every saved iteration, as the page of 2.1.1 linked them.
        let saved: Vec<String> = profiles
            .iter()
            .filter_map(|p| {
                let file = format!("path_ITR_{}_neb/neb_path.xyz", p.iteration);
                bands
                    .join(&file)
                    .is_file()
                    .then(|| format!("<a href=\"{folder}/{file}\">iteration {}</a>", p.iteration))
            })
            .collect();
        if saved.len() > 1 {
            let _ = write!(
                out,
                "<details><summary>The bands of the {} saved iterations</summary><p \
                 class=\"note\">{}</p></details>",
                saved.len(),
                saved.join(" · ")
            );
        }
    }
    Ok(out)
}

/// Write the page of job `id` in its directory `dir`: `task` names it, `status` says where it
/// is, `variables` whether its points are plain variables; `network` once it has been told
/// (`None` while it runs: the page has what its files have so far).
pub(super) fn write(
    dir: &Path,
    id: usize,
    task: &str,
    status: &str,
    variables: bool,
    network: Option<&Network>,
) -> MoptResult<()> {
    let run = dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("."));
    let stages = stages(&dir.join(STEPS_FILE));
    let limit = (150 / stages.len().max(1)).clamp(2, 24);
    let scale = Scale::of(variables);
    let mut viewers = Viewers::new();
    let job = network.and_then(|n| n.jobs.iter().rev().find(|j| j.id == id));
    let start = job.and_then(|j| network?.node(j.node).ok());
    // Step 1: the stages of the job.
    let mut steps = String::new();
    let mut points = String::new();
    let mut total = 0;
    for (i, stage) in stages.iter().enumerate() {
        let file = stage_file(i + 1, &stage.name, variables);
        let count = stage.energies.len();
        total += count;
        let (reference, from) = match start {
            Some(n) => (n.energy, format!("from {}", n.label())),
            None => (
                stage.energies.first().copied().unwrap_or(0.0),
                "from the first point".to_string(),
            ),
        };
        let _ = write!(
            steps,
            "<h3>{} · {}</h3><p class=\"note\">{count} point(s) · <a href=\"{file}\">the \
             trajectory</a>{}</p>",
            i + 1,
            escape(&stage.name),
            if stage.has_bias() {
                " · with bias potentials: the energy with them is shifted to start where the \
                 energy without them starts (a bias such as the AFIR function can have a large \
                 constant part)"
            } else {
                ""
            }
        );
        steps.push_str(&stage_chart(stage, &scale, reference, &from));
        if !variables {
            if let Ok((xyz, shown)) = preview(&dir.join(&file), count, limit) {
                steps.push_str(&viewers.add_text(
                    file.trim_end_matches(".xyz"),
                    xyz,
                    true,
                    true,
                    &format!(
                        "{} · {shown} of {count} saved frames (animated)",
                        stage.name
                    ),
                ));
            }
        }
        let low = stage.energies.iter().copied().fold(f64::INFINITY, f64::min);
        let _ = write!(
            points,
            "<tr><td>{}</td><td>{}</td><td class=\"num\">{count}</td><td class=\"num\">{:.8}\
             </td><td class=\"num\">{:.8}</td><td class=\"num\">{:.8}</td><td>{}</td></tr>",
            i + 1,
            escape(&stage.name),
            stage.energies.first().copied().unwrap_or(f64::NAN),
            stage.energies.last().copied().unwrap_or(f64::NAN),
            low,
            if stage.has_bias() { "yes" } else { "" }
        );
    }
    if stages.is_empty() {
        steps.push_str("<p class=\"note\">No point of the job has been saved yet.</p>");
    }
    let path = bands(dir, &scale, limit, &mut viewers)?;
    let found = match (network, job) {
        (Some(net), Some(j)) => Some(found(net, j, dir, run, &scale, &mut viewers)?),
        _ => None,
    };
    let running = "<p class=\"note\">The job has not been told yet (it is running, or the run \
                   stopped during it): what it found is shown when it ends.</p>";
    let section = |id: &str, title: &str, body: &str| {
        format!("<section class=\"card glass\" id=\"{id}\"><h2>{title}</h2>{body}</section>")
    };
    let mut body = section(
        "summary",
        "Summary",
        &found
            .as_ref()
            .map_or_else(|| running.to_string(), |f| f.summary.clone()),
    );
    body.push_str(&section("step1", "Step 1 · Stages of the job", &steps));
    if !path.is_empty() {
        body.push_str(&section("step2", "Step 2 · NEB bands", &path));
    }
    let empty = |text: &str, none: &str| {
        if text.is_empty() {
            format!("<p class=\"note\">{none}</p>")
        } else {
            text.to_string()
        }
    };
    if let Some(f) = &found {
        body.push_str(&section(
            "step3",
            "Step 3 · Transition states",
            &empty(&f.states, "The job found no transition state."),
        ));
        body.push_str(&section(
            "step4",
            "Step 4 · IRC",
            &empty(&f.ircs, "The job has no IRC."),
        ));
        body.push_str(&section("minima", "New minima", &f.minima));
    }
    body.push_str(&section(
        "evaluations",
        "Points of the stages",
        &format!(
            "<div class=\"table-wrap\"><table><thead><tr><th>#</th><th>stage</th><th>points</th>\
             <th>first energy (Hartree)</th><th>last energy</th><th>lowest energy</th><th>with \
             bias</th></tr></thead><tbody>{points}<tr><td></td><td>all</td><td \
             class=\"num\">{total}</td><td></td><td></td><td></td><td></td></tr></tbody></table>\
             </div><p class=\"note\">Every point is an evaluation of the surface that the job \
             saved (the energy without the bias potentials); <a href=\"{STEPS_FILE}\">{STEPS_FILE}\
             </a> has them all, <a href=\"trajectories.csv\">trajectories.csv</a> the files of \
             the stages, <a href=\"../../{log}\">the log of the job</a> what it did.</p>",
            log = job_log_file(id)
        ),
    ));
    let mut nav = String::from(
        "<a href=\"../index.html\">Jobs</a><a href=\"../../mapper_report.html\">Network</a>\
         <a href=\"#summary\">Summary</a><a href=\"#step1\">Stages</a>",
    );
    if !path.is_empty() {
        nav.push_str("<a href=\"#step2\">NEB</a>");
    }
    if found.is_some() {
        nav.push_str(
            "<a href=\"#step3\">Transition states</a><a href=\"#step4\">IRC</a>\
             <a href=\"#minima\">Minima</a>",
        );
    }
    nav.push_str("<a href=\"#evaluations\">Points</a>");
    // The priorities of the queue, as the page of 2.1.1 linked them.
    if run.join("queue_priority.log").is_file() {
        nav.push_str("<a href=\"../../queue_priority.log\">Queue priority</a>");
    }
    nav.push_str("<a href=\"#credits\">Credits</a>");
    let line = format!(
        "mopt-rs {} · {} · {} {}",
        crate::VERSION,
        escape(task),
        start.map_or_else(String::new, |n| format!("from {} ·", n.label())),
        status_pill(job, status)
    );
    let state = if job.is_some() {
        String::new()
    } else {
        format!(
            "<p class=\"warn\">{}: this page shows what the files of the job have so far, as of \
             {}. It is written again while the job runs and when it is told; the \
             <a href=\"../index.html\">list of the jobs</a> says which run now.</p>{LOCAL_TIMES}",
            escape(status),
            written_at()
        )
    };
    let html = shell(
        &format!("Mapper job {id}"),
        "",
        &nav,
        &line,
        &state,
        &body,
        &viewers.models_json(),
    );
    publish(&dir.join(PAGE_FILE), &html)
}

/// Write the pages of every job of the run directory `root` again from its files and
/// `network`, and their index.
pub(super) fn regenerate(root: &Path, network: &Network) -> MoptResult<()> {
    let jobs = root.join("jobs");
    if !jobs.is_dir() {
        return Ok(());
    }
    let mut rows = BTreeMap::new();
    for entry in fs::read_dir(&jobs)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(id) = name
            .to_str()
            .and_then(|s| s.strip_prefix("job_"))
            .and_then(|s| s.strip_suffix(".html").unwrap_or(s).parse::<usize>().ok())
        else {
            continue;
        };
        // The page that stayed of a job whose files are gone is as it was; the index has it.
        if entry.path().is_file() {
            if let Some(row) = IndexRow::told(network, id) {
                rows.entry(id).or_insert(row);
            }
            continue;
        }
        if !entry.path().join(STEPS_FILE).is_file() {
            continue;
        }
        let (task, status) = match network.jobs.iter().rev().find(|j| j.id == id) {
            Some(j) => (
                j.description.as_str(),
                match &j.status {
                    JobStatus::Done => "Finished",
                    JobStatus::Failed(reason) => reason.as_str(),
                },
            ),
            None => ("", "Last recorded progress"),
        };
        write(
            &entry.path(),
            id,
            task,
            status,
            network.variables.is_some(),
            Some(network),
        )?;
        rows.insert(
            id,
            IndexRow::told(network, id).unwrap_or_else(|| {
                IndexRow::untold("not told (it runs, or the run stopped during it)")
            }),
        );
    }
    if !rows.is_empty() {
        index(root, &rows)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "mapper_job_report_tests.rs"]
mod tests;
